#!/usr/bin/env python3
"""Full-Blooded BF16 MiniMax H3 2-Stage Sequential Video+Audio Worker for Dragon Studio.

Designed specifically for 128 GB Apple Silicon Unified Memory (Apple M5 Max MPS) as well as CUDA/ROCm:
- Stage 1 (`--stage encode-cond`, isolated child subprocess):
    Loads full-blooded BF16 `qwen3vl_32b_minimax_h3_bf16.safetensors` (~51.51 GB) + optional keyframe Video VAE,
    encodes layer-50 unnormalized multimodal conditioning + modality token tags, serializes `.cond.pt` to disk,
    records Stage 1 memory/runtime telemetry, and EXITS the subprocess so the OS reclaims 100% of the 51.5 GB
    Metal/MPS unified memory pages.
- Stage 2 (`--stage render-video`, fresh isolated child subprocess):
    Loads `.cond.pt` into a clean 128 GB pool, loads full-blooded BF16 `minimax_h3_fl2va_bf16.safetensors`
    (~66.28 GB 33B Omni Audio-Video DiT) + optional BF16 Turbo LoRA (`minimax_h3_fl2v_turbo_8step_*.safetensors`),
    jointly denoises 24fps video latents and 40Hz stereo audio latents, completely frees the 66.28 GB DiT from
    Metal/MPS memory, then sequentially decodes `minimax_h3_video_vae_fp16.safetensors` (5.21 GB) and
    `minimax_h3_audio_vae_fp32.safetensors` (0.61 GB) and muxes H.264 video + 32 kHz stereo AAC audio via `ffmpeg`.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import psutil


def get_mem_stats_gb() -> Dict[str, float]:
    proc = psutil.Process(os.getpid())
    rss_gb = proc.memory_info().rss / (1024 ** 3)
    mps_alloc_gb = 0.0
    mps_driver_gb = 0.0
    cuda_alloc_gb = 0.0
    try:
        import torch

        if hasattr(torch, "mps") and torch.backends.mps.is_available():
            mps_alloc_gb = torch.mps.current_allocated_memory() / (1024 ** 3)
            mps_driver_gb = torch.mps.driver_allocated_memory() / (1024 ** 3)
        elif torch.cuda.is_available():
            cuda_alloc_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    except Exception:
        pass
    return {
        "rss_gb": round(rss_gb, 3),
        "mps_allocated_gb": round(mps_alloc_gb, 3),
        "mps_driver_gb": round(mps_driver_gb, 3),
        "cuda_allocated_gb": round(cuda_alloc_gb, 3),
    }


def free_accelerator_memory() -> None:
    gc.collect()
    try:
        import comfy.model_management

        comfy.model_management.unload_all_models()
        comfy.model_management.soft_empty_cache()
    except Exception:
        pass
    gc.collect()
    try:
        import torch

        if hasattr(torch, "mps") and torch.backends.mps.is_available():
            torch.mps.synchronize()
            torch.mps.empty_cache()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    except Exception:
        pass


def freeze_module_grads(obj: Any) -> None:
    """Ensure requires_grad_(False) on all parameters so comfy_kitchen in-place RoPE works cleanly."""
    import torch.nn as nn

    seen: set[int] = set()
    stack = [obj]
    while stack:
        cur = stack.pop()
        if cur is None or id(cur) in seen:
            continue
        seen.add(id(cur))
        if isinstance(cur, nn.Module):
            cur.eval()
            cur.requires_grad_(False)
        for attr in ("model", "diffusion_model", "first_stage_model", "cond_stage_model", "patcher", "transformer"):
            child = getattr(cur, attr, None)
            if child is not None and id(child) not in seen:
                stack.append(child)


def detach_tree_to_cpu(obj: Any) -> Any:
    import torch

    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().contiguous()
    if isinstance(obj, dict):
        return {k: detach_tree_to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [detach_tree_to_cpu(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(detach_tree_to_cpu(v) for v in obj)
    return obj


def write_stereo_wav_pcm16(wav_path: Path, waveform_ch_len: np.ndarray, sample_rate: int = 32000) -> None:
    """Write [C, L] float32 [-1..1] audio array to 16-bit PCM WAV."""
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(waveform_ch_len, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim == 1:
        arr = arr[None, :]
    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
    arr = np.clip(arr, -1.0, 1.0)
    ch, n_samples = arr.shape
    pcm16 = (arr.T * 32767.0).round().astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(int(ch))
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm16.tobytes())


def mux_rgb_and_audio_to_mp4(
    frames_u8: np.ndarray,
    mp4_path: Path,
    fps: int = 24,
    wav_path: Optional[Path] = None,
) -> None:
    """Encode [F, H, W, 3] uint8 RGB frames (+ optional stereo WAV) into H.264 + AAC faststart MP4."""
    _, h, w, _ = frames_u8.shape
    mp4_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-r",
        str(fps),
        "-i",
        "-",
    ]
    if wav_path and wav_path.is_file() and wav_path.stat().st_size > 64:
        cmd += ["-i", str(wav_path)]
    cmd += [
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
    ]
    if wav_path and wav_path.is_file() and wav_path.stat().st_size > 64:
        cmd += ["-c:a", "aac", "-b:a", "192k", "-shortest"]
    cmd += ["-movflags", "+faststart", str(mp4_path)]

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    proc.stdin.write(np.ascontiguousarray(frames_u8).tobytes())
    proc.stdin.close()
    err_bytes = proc.stderr.read() if proc.stderr else b""
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg mux failed (rc={rc}): {err_bytes.decode('utf-8', errors='replace')[:300]}")


def load_rgb_image_tensor(path: str, width: int, height: int):
    import torch
    from PIL import Image

    im = Image.open(path).convert("RGB").resize((width, height), Image.LANCZOS)
    arr = np.asarray(im, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0)


def format_minimax_h3_prompt(raw_prompt: str, soundscape: str = "", music: str = "") -> str:
    """Upgrade a plain visual prompt to MiniMax H3's structured omni-modal Context-IR format if not already structured."""
    p = (raw_prompt or "").strip()
    if "integrated_multimodal_description:" in p or "overall_soundscape:" in p:
        return p
    snd = (
        soundscape.strip()
        or "Atmospheric live-action diegetic sound effects synchronized naturally with every physical movement, impact, and ambient environment."
    )
    mus = (
        music.strip()
        or "Cinematic dramatic film score underscoring the tension and pacing of the scene."
    )
    shot_p = p if p.startswith("[Shot") else f"[Shot 1] {p}"
    return (
        f"integrated_multimodal_description: {shot_p}\n"
        f"overall_soundscape: {snd}\n"
        f"non_diegetic_music: {mus}"
    )


def run_stage1_encode_cond(args: argparse.Namespace) -> int:
    import torch

    sys.path.insert(0, str(Path(args.comfy_dir).resolve()))
    import comfy.model_management as mm
    import comfy.sd
    import comfy.utils
    import folder_paths
    from comfy_extras.nodes_minimax_h3 import MiniMaxH3ImageToVideo, align_frame_count

    t0 = time.time()
    te_path = Path(os.path.expanduser(args.text_encoder)).resolve()
    if not te_path.is_file():
        raise FileNotFoundError(f"MiniMax H3 Qwen3-VL-32B BF16 text encoder not found: {te_path}")

    use_mps = args.te_device == "mps" and hasattr(torch, "mps") and torch.backends.mps.is_available()
    load_dev = torch.device("mps") if use_mps else mm.get_torch_device()
    model_opts: Dict[str, Any] = {}
    if use_mps:
        model_opts = {"load_device": torch.device("mps"), "offload_device": torch.device("cpu")}
    elif args.te_device == "cpu":
        model_opts = {"load_device": torch.device("cpu"), "offload_device": torch.device("cpu")}

    structured_prompt = format_minimax_h3_prompt(args.prompt)
    aligned_frames = align_frame_count(max(5, int(args.frames)))
    width = max(32, (int(args.width) // 32) * 32)
    height = max(32, (int(args.height) // 32) * 32)

    print(
        f"[stage1/encode-cond] Loading full-blooded BF16 Qwen3-VL-32B ({te_path.name}, "
        f"{te_path.stat().st_size / 1e9:.3f} GB) on {load_dev}...",
        flush=True,
    )

    clip = None
    vae = None
    try:
        with torch.inference_mode():
            t_load = time.time()
            clip = comfy.sd.load_clip(
                ckpt_paths=[str(te_path)],
                embedding_directory=folder_paths.get_folder_paths("embeddings"),
                clip_type=comfy.sd.CLIPType.MINIMAX,
                model_options=model_opts,
            )
            freeze_module_grads(clip)
            load_sec = time.time() - t_load

            first_img = None
            last_img = None
            if args.init_first_frame and Path(args.init_first_frame).is_file():
                first_img = load_rgb_image_tensor(args.init_first_frame, width, height)
            if args.init_last_frame and Path(args.init_last_frame).is_file():
                last_img = load_rgb_image_tensor(args.init_last_frame, width, height)

            if first_img is not None or last_img is not None:
                vvae_path = Path(os.path.expanduser(args.video_vae)).resolve()
                sd_v, meta_v = comfy.utils.load_torch_file(str(vvae_path), return_metadata=True)
                vae = comfy.sd.VAE(sd=sd_v, metadata=meta_v)
                freeze_module_grads(vae)
                del sd_v

            t_enc = time.time()
            try:
                node_out = MiniMaxH3ImageToVideo.execute(
                    clip=clip,
                    vae=vae,
                    prompt=structured_prompt,
                    width=width,
                    height=height,
                    length=aligned_frames,
                    first_frame=first_img,
                    last_frame=last_img,
                )
            except Exception as exc:
                if use_mps:
                    print(f"[stage1/encode-cond] MPS fallback triggered ({exc}); retrying on CPU...", flush=True)
                    del clip
                    free_accelerator_memory()
                    clip = comfy.sd.load_clip(
                        ckpt_paths=[str(te_path)],
                        embedding_directory=folder_paths.get_folder_paths("embeddings"),
                        clip_type=comfy.sd.CLIPType.MINIMAX,
                        model_options={"load_device": torch.device("cpu"), "offload_device": torch.device("cpu")},
                    )
                    freeze_module_grads(clip)
                    node_out = MiniMaxH3ImageToVideo.execute(
                        clip=clip,
                        vae=vae,
                        prompt=structured_prompt,
                        width=width,
                        height=height,
                        length=aligned_frames,
                        first_frame=first_img,
                        last_frame=last_img,
                    )
                else:
                    raise
            enc_sec = time.time() - t_enc
            cond = node_out.result[0]
            cond_cpu = detach_tree_to_cpu(cond)
            peak_mem = get_mem_stats_gb()

            emb_tensor = cond_cpu[0][0]
            cond_path = Path(os.path.expanduser(args.cond_cache)).resolve()
            cond_path.parent.mkdir(parents=True, exist_ok=True)
            stage1_stats = {
                "text_encoder_file": str(te_path),
                "text_encoder_size_gb": round(te_path.stat().st_size / 1e9, 3),
                "device": str(load_dev),
                "cond_shape": list(emb_tensor.shape),
                "cond_dtype": str(emb_tensor.dtype),
                "load_sec": round(load_sec, 2),
                "encode_sec": round(enc_sec, 2),
                "total_stage1_sec": round(time.time() - t0, 2),
                "memory_peak": peak_mem,
            }
            payload = {
                "cond": cond_cpu,
                "width": width,
                "height": height,
                "frames": aligned_frames,
                "prompt": structured_prompt,
                "stage1_stats": stage1_stats,
            }
            torch.save(payload, str(cond_path))
            if args.stats_json:
                Path(args.stats_json).write_text(json.dumps(stage1_stats, ensure_ascii=False, indent=2), encoding="utf-8")
            print(
                f"[stage1/encode-cond] Saved conditioning {list(emb_tensor.shape)} ({emb_tensor.dtype}) -> {cond_path} "
                f"in {stage1_stats['total_stage1_sec']:.2f}s | mem={peak_mem}",
                flush=True,
            )
    finally:
        del clip, vae
        free_accelerator_memory()
    return 0


def run_stage2_render_video(args: argparse.Namespace) -> int:
    import torch
    from PIL import Image

    sys.path.insert(0, str(Path(args.comfy_dir).resolve()))
    import comfy.sample
    import comfy.samplers
    import comfy.sd
    import comfy.utils
    from comfy_extras.nodes_audio import vae_decode_audio
    from comfy_extras.nodes_custom_sampler import BasicScheduler, Guider_Basic, Noise_RandomNoise
    from comfy_extras.nodes_minimax_h3 import _empty_av_latent
    from nodes import VAEDecode

    t0 = time.time()
    cond_path = Path(os.path.expanduser(args.cond_cache)).resolve()
    if not cond_path.is_file():
        raise FileNotFoundError(f"Conditioning bundle not found: {cond_path}")

    dit_path = Path(os.path.expanduser(args.dit)).resolve()
    vvae_path = Path(os.path.expanduser(args.video_vae)).resolve()
    avae_path = Path(os.path.expanduser(args.audio_vae)).resolve()
    for label, p in (("33B DiT BF16", dit_path), ("Video VAE", vvae_path), ("Audio VAE", avae_path)):
        if not p.is_file():
            raise FileNotFoundError(f"MiniMax H3 {label} file missing: {p}")

    bundle = torch.load(str(cond_path), map_location="cpu", weights_only=False)
    cond = bundle["cond"]
    width = int(bundle.get("width") or args.width)
    height = int(bundle.get("height") or args.height)
    frames = int(bundle.get("frames") or args.frames)
    stage1_stats = bundle.get("stage1_stats") or {}

    mem_before = get_mem_stats_gb()
    print(
        f"[stage2/render-video] Fresh unified-memory pool ready (mem_before={mem_before}). "
        f"Loading full-blooded BF16 33B DiT ({dit_path.name}, {dit_path.stat().st_size / 1e9:.3f} GB)...",
        flush=True,
    )

    model = None
    guider = None
    samples = None
    step_times: List[float] = []

    with torch.inference_mode():
        t_dit_load = time.time()
        model = comfy.sd.load_diffusion_model(str(dit_path))
        freeze_module_grads(model)
        dit_load_sec = time.time() - t_dit_load

        applied_lora = ""
        lora_sec = 0.0
        if args.turbo_lora and not args.no_turbo_lora:
            lora_p = Path(os.path.expanduser(args.turbo_lora)).resolve()
            if lora_p.is_file() and float(args.lora_strength) != 0.0:
                t_l = time.time()
                print(
                    f"[stage2/render-video] Applying BF16 Turbo LoRA ({lora_p.name}, strength={args.lora_strength})...",
                    flush=True,
                )
                lora_sd, lora_meta = comfy.utils.load_torch_file(str(lora_p), safe_load=True, return_metadata=True)
                model, _ = comfy.sd.load_lora_for_models(
                    model, None, lora_sd, float(args.lora_strength), 0.0, lora_metadata=lora_meta
                )
                del lora_sd
                freeze_module_grads(model)
                applied_lora = str(lora_p)
                lora_sec = time.time() - t_l

        latent_dict, aligned_frames = _empty_av_latent(width, height, frames)
        steps = max(1, int(args.steps))
        seed = int(args.seed)

        sampler = comfy.samplers.ksampler(args.sampler_name)
        sigmas = BasicScheduler.execute(model, args.scheduler_name, steps, 1.0).result[0]
        guider = Guider_Basic(model)
        guider.set_conds(cond)

        latent_image = comfy.sample.fix_empty_latent_channels(guider.model_patcher, latent_dict["samples"])
        latent_for_noise = latent_dict.copy()
        latent_for_noise["samples"] = latent_image
        noise = Noise_RandomNoise(seed).generate_noise(latent_for_noise)

        last_step_ts = [time.time()]
        peak_dit_mem: List[Dict[str, float]] = [get_mem_stats_gb()]

        def _cb(step: int, _x0: Any, _x: Any, total_steps: int) -> None:
            now = time.time()
            dt = now - last_step_ts[0]
            last_step_ts[0] = now
            step_times.append(round(dt, 2))
            m_cur = get_mem_stats_gb()
            peak_dit_mem[0] = m_cur
            print(
                f"[step {step + 1}/{total_steps}] minimax_h3 ({dt:.2f}s/step | "
                f"mps={m_cur['mps_allocated_gb']:.1f}GB driver={m_cur['mps_driver_gb']:.1f}GB rss={m_cur['rss_gb']:.1f}GB)",
                flush=True,
            )

        print(
            f"[stage2/render-video] Sampling {width}x{height} x {aligned_frames}f @ {args.fps}fps "
            f"(steps={steps}, sampler={args.sampler_name}, scheduler={args.scheduler_name}, seed={seed})...",
            flush=True,
        )
        t_sample = time.time()
        raw_samples = guider.sample(
            noise,
            latent_image,
            sampler,
            sigmas,
            callback=_cb,
            disable_pbar=True,
            seed=seed,
        )
        sample_sec = time.time() - t_sample
        samples = detach_tree_to_cpu(raw_samples)
        del raw_samples, noise, latent_image, latent_for_noise, latent_dict, guider, model, cond
        free_accelerator_memory()
        mem_after_dit_free = get_mem_stats_gb()
        print(
            f"[stage2/render-video] 33B DiT sampling done in {sample_sec:.2f}s; DiT unloaded (mem={mem_after_dit_free}).",
            flush=True,
        )

        # Decode 24fps video via MiniMaxH3VideoVAE (ViT3DDecoder)
        t_vdec = time.time()
        print(f"[stage2/render-video] Decoding video latents via {vvae_path.name}...", flush=True)
        sd_v, meta_v = comfy.utils.load_torch_file(str(vvae_path), return_metadata=True)
        video_vae = comfy.sd.VAE(sd=sd_v, metadata=meta_v)
        freeze_module_grads(video_vae)
        del sd_v
        imgs = VAEDecode().decode(video_vae, {"samples": samples})[0]
        frames_u8 = (imgs.float().clamp(0.0, 1.0).cpu().numpy() * 255.0).round().astype(np.uint8)
        vvae_mem = get_mem_stats_gb()
        del imgs, video_vae
        free_accelerator_memory()
        vdec_sec = time.time() - t_vdec

        # Decode 32 kHz stereo audio via MiniMaxH3AudioVAE
        t_adec = time.time()
        print(f"[stage2/render-video] Decoding 32kHz stereo audio latents via {avae_path.name}...", flush=True)
        sd_a, meta_a = comfy.utils.load_torch_file(str(avae_path), return_metadata=True)
        audio_vae = comfy.sd.VAE(sd=sd_a, metadata=meta_a)
        freeze_module_grads(audio_vae)
        del sd_a
        aud_out = vae_decode_audio(audio_vae, {"samples": samples})
        waveform_np = aud_out["waveform"][0].float().cpu().numpy()
        audio_sr = int(aud_out.get("sample_rate") or 32000)
        del aud_out, audio_vae, samples
        free_accelerator_memory()
        adec_sec = time.time() - t_adec

    out_mp4 = Path(os.path.expanduser(args.output)).resolve()
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    tmp_wav = out_mp4.with_suffix(".audio.tmp.wav")
    write_stereo_wav_pcm16(tmp_wav, waveform_np, sample_rate=audio_sr)

    if args.save_audio_wav:
        wav_dst = Path(os.path.expanduser(args.save_audio_wav)).resolve()
        wav_dst.parent.mkdir(parents=True, exist_ok=True)
        write_stereo_wav_pcm16(wav_dst, waveform_np, sample_rate=audio_sr)

    if args.save_head_frame and frames_u8.shape[0] >= 1:
        hp = Path(os.path.expanduser(args.save_head_frame)).resolve()
        hp.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(frames_u8[0]).save(hp)

    if args.save_tail_frame and frames_u8.shape[0] >= 1:
        tp = Path(os.path.expanduser(args.save_tail_frame)).resolve()
        tp.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(frames_u8[-1]).save(tp)

    mux_rgb_and_audio_to_mp4(frames_u8, out_mp4, fps=int(args.fps), wav_path=tmp_wav)
    tmp_wav.unlink(missing_ok=True)

    total_stage2_sec = time.time() - t0
    full_stats = {
        "engine": "minimax_h3_bf16_2stage",
        "output_mp4": str(out_mp4),
        "output_size_bytes": out_mp4.stat().st_size,
        "resolution": f"{frames_u8.shape[2]}x{frames_u8.shape[1]}",
        "frames": int(frames_u8.shape[0]),
        "fps": int(args.fps),
        "duration_sec": round(frames_u8.shape[0] / float(args.fps), 3),
        "audio_sample_rate": audio_sr,
        "audio_channels": int(waveform_np.shape[0]),
        "seed": seed,
        "steps": steps,
        "sampler": args.sampler_name,
        "scheduler": args.scheduler_name,
        "models_loaded": {
            "text_encoder_bf16": stage1_stats.get("text_encoder_file", args.text_encoder),
            "dit_33b_bf16": str(dit_path),
            "dit_33b_size_gb": round(dit_path.stat().st_size / 1e9, 3),
            "turbo_lora_bf16": applied_lora,
            "video_vae_fp16": str(vvae_path),
            "video_vae_size_gb": round(vvae_path.stat().st_size / 1e9, 3),
            "audio_vae_fp32": str(avae_path),
            "audio_vae_size_gb": round(avae_path.stat().st_size / 1e9, 3),
        },
        "stage1": stage1_stats,
        "stage2": {
            "dit_load_sec": round(dit_load_sec, 2),
            "lora_apply_sec": round(lora_sec, 2),
            "dit_sample_sec": round(sample_sec, 2),
            "step_times_sec": step_times,
            "video_vae_decode_sec": round(vdec_sec, 2),
            "audio_vae_decode_sec": round(adec_sec, 2),
            "total_stage2_sec": round(total_stage2_sec, 2),
            "mem_before_dit": mem_before,
            "mem_peak_dit": peak_dit_mem[0],
            "mem_after_dit_unload": mem_after_dit_free,
            "mem_video_vae": vvae_mem,
        },
        "total_pipeline_sec": round(float(stage1_stats.get("total_stage1_sec", 0.0)) + total_stage2_sec, 2),
    }
    stats_out = Path(os.path.expanduser(args.stats_json)).resolve() if args.stats_json else out_mp4.with_suffix(".stats.json")
    stats_out.write_text(json.dumps(full_stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[minimax_h3_worker] DONE -> {out_mp4} ({frames_u8.shape[0]}f @ {args.fps}fps + {audio_sr}Hz stereo, "
        f"total={full_stats['total_pipeline_sec']:.2f}s)",
        flush=True,
    )
    return 0


def run_two_stage_orchestrator(args: argparse.Namespace) -> int:
    out_mp4 = Path(os.path.expanduser(args.output)).resolve()
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cond_cache = (
        Path(os.path.expanduser(args.cond_cache)).resolve()
        if args.cond_cache
        else out_mp4.with_suffix(".cond.pt")
    )
    stats_path = (
        Path(os.path.expanduser(args.stats_json)).resolve()
        if args.stats_json
        else out_mp4.with_suffix(".stats.json")
    )

    script = str(Path(__file__).resolve())
    common = [
        "--comfy-dir",
        args.comfy_dir,
        "--dit",
        args.dit,
        "--text-encoder",
        args.text_encoder,
        "--video-vae",
        args.video_vae,
        "--audio-vae",
        args.audio_vae,
        "--prompt",
        args.prompt,
        "--width",
        str(args.width),
        "--height",
        str(args.height),
        "--frames",
        str(args.frames),
        "--fps",
        str(args.fps),
        "--steps",
        str(args.steps),
        "--seed",
        str(args.seed),
        "--sampler-name",
        args.sampler_name,
        "--scheduler-name",
        args.scheduler_name,
        "--te-device",
        args.te_device,
        "--cond-cache",
        str(cond_cache),
        "-o",
        str(out_mp4),
    ]
    if args.turbo_lora:
        common += ["--turbo-lora", args.turbo_lora, "--lora-strength", str(args.lora_strength)]
    if args.no_turbo_lora:
        common += ["--no-turbo-lora"]
    if args.init_first_frame:
        common += ["--init-first-frame", args.init_first_frame]
    if args.init_last_frame:
        common += ["--init-last-frame", args.init_last_frame]
    if args.save_head_frame:
        common += ["--save-head-frame", args.save_head_frame]
    if args.save_tail_frame:
        common += ["--save-tail-frame", args.save_tail_frame]
    if args.save_audio_wav:
        common += ["--save-audio-wav", args.save_audio_wav]

    if not (args.reuse_cond_cache and cond_cache.is_file()):
        cmd1 = [sys.executable, "-u", script, "--stage", "encode-cond"] + common
        rc1 = subprocess.call(cmd1)
        if rc1 != 0:
            return rc1
    else:
        print(f"[minimax_h3_worker] Reusing existing Stage-1 conditioning cache: {cond_cache}", flush=True)

    cmd2 = [sys.executable, "-u", script, "--stage", "render-video", "--stats-json", str(stats_path)] + common
    rc2 = subprocess.call(cmd2)
    if rc2 == 0 and not args.keep_cond_cache:
        cond_cache.unlink(missing_ok=True)
    return rc2


def build_arg_parser() -> argparse.ArgumentParser:
    default_h3_dir = "/Users/suremoon/workspace/llmoo/models/minimax-h3"
    ap = argparse.ArgumentParser(description="MiniMax H3 Full-Blooded BF16 2-Stage Video+Audio Worker")
    ap.add_argument("--stage", choices=["all", "encode-cond", "render-video"], default="all")
    ap.add_argument("--comfy-dir", default=os.path.expanduser("~/workspace/minimax-h3-video/ComfyUI"))
    ap.add_argument(
        "--dit",
        default=f"{default_h3_dir}/diffusion_models/minimax_h3_fl2va_bf16.safetensors",
        help="Full-blooded 33B BF16 MiniMax H3 FL2VA DiT safetensors (~66.28 GB)",
    )
    ap.add_argument(
        "--text-encoder",
        default=f"{default_h3_dir}/text_encoders/qwen3vl_32b_minimax_h3_bf16.safetensors",
        help="Full-blooded BF16 Qwen3-VL-32B layer-50 text encoder (~51.51 GB)",
    )
    ap.add_argument(
        "--video-vae",
        default=f"{default_h3_dir}/vae/minimax_h3_video_vae_fp16.safetensors",
        help="MiniMax H3 ViT3D Video VAE (~5.21 GB)",
    )
    ap.add_argument(
        "--audio-vae",
        default=f"{default_h3_dir}/vae/minimax_h3_audio_vae_fp32.safetensors",
        help="MiniMax H3 32kHz Stereo Audio VAE (~0.61 GB)",
    )
    ap.add_argument(
        "--turbo-lora",
        default=f"{default_h3_dir}/loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors",
        help="Optional BF16 8-step or 4-step Turbo LoRA",
    )
    ap.add_argument("--lora-strength", type=float, default=1.0)
    ap.add_argument("--no-turbo-lora", action="store_true", help="Run pure 20+ step un-LoRA'd BF16 base DiT")
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--negative-prompt", default="")
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=544)
    ap.add_argument("--frames", type=int, default=124, help="Snapped to 17k+5 @ 24fps (124 = 5.17s)")
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--seed", type=int, default=8801)
    ap.add_argument("--sampler-name", default="res_multistep")
    ap.add_argument("--scheduler-name", default="simple")
    ap.add_argument("--te-device", choices=["mps", "cpu", "auto"], default="mps")
    ap.add_argument("--init-first-frame", default="")
    ap.add_argument("--init-last-frame", default="")
    ap.add_argument("--save-head-frame", default="")
    ap.add_argument("--save-tail-frame", default="")
    ap.add_argument("--save-audio-wav", default="")
    ap.add_argument("--cond-cache", default="")
    ap.add_argument("--keep-cond-cache", action="store_true")
    ap.add_argument("--reuse-cond-cache", action="store_true")
    ap.add_argument("--stats-json", default="")
    ap.add_argument("-o", "--output", required=True)
    return ap


def main() -> int:
    args = build_arg_parser().parse_args()
    if args.stage == "encode-cond":
        return run_stage1_encode_cond(args)
    if args.stage == "render-video":
        return run_stage2_render_video(args)
    return run_two_stage_orchestrator(args)


if __name__ == "__main__":
    raise SystemExit(main())
