#!/usr/bin/env python3
"""Deterministic (Temperature=0 / Identical-Noise) PyTorch/ComfyUI vs llmoo Parity & Comparison Script.

Guarantees 100% deterministic apples-to-apples comparison between PyTorch/ComfyUI and llmoo:
- Video Diffusion (`--mode video`):
  * Generates ONE deterministic Gaussian noise tensor `z_T` (from `--seed` or `--random`),
    and passes the EXACT SAME `z_T` into BOTH PyTorch/ComfyUI AND `llmoo video --init-noise <f32>`
    with deterministic Euler ODE (`eta=0`, `teacache=0.0`) — exact diffusion equivalent of `temperature=0`!
  * Saves & compares BOTH:
    1) Final denoised pre-VAE latents (`cosine_similarity`, `RMSE`, `max_abs_diff`, per-frame `t=0..T-1`)
    2) Decoded RGB video frames (`PSNR dB`, `MAE`, `max_pixel_diff`, per-frame `PSNR`)
  * Synthesizes a labeled side-by-side `ffmpeg` comparison MP4 (left = `llmoo`, right = `PyTorch/ComfyUI`).
- LLM (`--mode llm`):
  * Runs greedy `temperature=0.0` decoding on BOTH `llmoo run --temp 0` and PyTorch/transformers
    (`do_sample=False, temperature=0.0`) and compares exact token/string outputs.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np


RANDOM_WESTERN_PROMPTS: List[str] = [
    (
        "Cinematic medium tracking shot inside a chandelier-lit European marble ballroom, "
        "26-year-old ruggedly handsome Caucasian man in a tailored obsidian trench coat walks calmly forward "
        "while a 27-year-old auburn-haired aristocratic woman in a flowing crimson satin evening gown steps beside him, "
        "warm golden highlights, crisp facial detail, 35mm anamorphic film grain"
    ),
    (
        "Dramatic golden-hour medium close-up on a misty Scottish stone cliff overlooking sunlit clouds, "
        "70-year-old distinguished European elder with a flowing silver beard and weathered navy wool cloak "
        "laughs heartily while handing a red wax-sealed parchment scroll to a young blonde traveler, "
        "cinematic shallow depth of field, natural skin texture"
    ),
    (
        "High-drama medium shot in an opulent mahogany library bathed in warm chandelier light, "
        "50-year-old haughty European matriarch in a royal-purple velvet gown, fur stole, and emerald necklace "
        "flings a parchment contract onto a polished marble table while a 24-year-old chestnut-haired woman in a pure-white silk dress watches anxiously"
    ),
    (
        "Cinematic street-level night shot outside a grand illuminated Parisian hotel, "
        "a fleet of sleek black luxury sedans arrives along a crimson carpet as disciplined Western bodyguards "
        "in tailored black suits open titanium briefcases gleaming with gold bullion under warm floodlights"
    ),
]

DEFAULT_NEG_PROMPT = (
    "blurry, lowres, deformed faces, extra limbs, watermark, subtitle burn-in, cartoon, anime, flicker"
)


def compute_tensor_metrics(a: np.ndarray, b: np.ndarray) -> Dict[str, float]:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    dot = float(np.dot(af, bf))
    na = float(np.linalg.norm(af))
    nb = float(np.linalg.norm(bf))
    cos = dot / (na * nb + 1e-12)
    diff = af - bf
    rmse = float(np.sqrt(np.mean(diff * diff)))
    mae = float(np.mean(np.abs(diff)))
    max_abs = float(np.max(np.abs(diff)))
    return {
        "cosine_similarity": round(cos, 6),
        "rmse": round(rmse, 6),
        "mae": round(mae, 6),
        "max_abs_diff": round(max_abs, 6),
    }


def compute_rgb_metrics(a_u8: np.ndarray, b_u8: np.ndarray) -> Dict[str, Any]:
    af = a_u8.astype(np.float64)
    bf = b_u8.astype(np.float64)
    diff = af - bf
    mse = float(np.mean(diff * diff))
    psnr = 99.0 if mse < 1e-12 else float(10.0 * math.log10((255.0 * 255.0) / mse))
    mae = float(np.mean(np.abs(diff)))
    max_diff = int(np.max(np.abs(diff)))
    per_frame_psnr: List[float] = []
    for t in range(min(a_u8.shape[0], b_u8.shape[0])):
        fmse = float(np.mean((af[t] - bf[t]) ** 2))
        fpsnr = 99.0 if fmse < 1e-12 else float(10.0 * math.log10((255.0 * 255.0) / fmse))
        per_frame_psnr.append(round(fpsnr, 2))
    return {
        "psnr_db": round(psnr, 2),
        "mae_u8": round(mae, 2),
        "max_pixel_diff": max_diff,
        "llmoo_mean": round(float(af.mean()), 2),
        "llmoo_std": round(float(af.std()), 2),
        "torch_mean": round(float(bf.mean()), 2),
        "torch_std": round(float(bf.std()), 2),
        "per_frame_psnr_first_mid_last": [
            per_frame_psnr[0],
            per_frame_psnr[len(per_frame_psnr) // 2],
            per_frame_psnr[-1],
        ]
        if per_frame_psnr
        else [],
    }


def decode_mp4_to_rgb_u8(mp4_path: Path, width: int, height: int) -> np.ndarray:
    cmd = [
        "ffmpeg", "-v", "error", "-i", str(mp4_path),
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    raw = subprocess.check_output(cmd)
    frame_bytes = width * height * 3
    n_frames = len(raw) // frame_bytes
    return np.frombuffer(raw[: n_frames * frame_bytes], dtype=np.uint8).reshape(n_frames, height, width, 3)


def encode_rgb_u8_to_mp4(frames_u8: np.ndarray, mp4_path: Path, fps: int = 24) -> None:
    T, H, W, _ = frames_u8.shape
    cmd = [
        "ffmpeg", "-v", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart",
        str(mp4_path),
    ]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert p.stdin is not None
    p.stdin.write(frames_u8.tobytes())
    p.stdin.close()
    rc = p.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg encode failed with rc={rc}")


def run_comfy_torch_ltx(
    comfy_dir: Path,
    dit_path: Path,
    t5_path: Path,
    vae_path: Path,
    prompt: str,
    neg_prompt: str,
    width: int,
    height: int,
    frames: int,
    fps: int,
    steps: int,
    cfg: float,
    seed: int,
    noise_nchw: np.ndarray,
    out_mp4: Path,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    import torch

    sys.path.insert(0, str(comfy_dir))
    sys.path.insert(0, str(comfy_dir / "custom_nodes"))

    import comfy.model_management
    import comfy.sample
    import comfy.samplers
    import comfy.sd
    import comfy.utils
    import folder_paths
    from comfy_extras.nodes_lt import LTXVScheduler
    from importlib import import_module

    gguf_mod = import_module("ComfyUI-GGUF.nodes")
    gguf_loader = import_module("ComfyUI-GGUF.loader")
    gguf_ops = import_module("ComfyUI-GGUF.ops")

    with torch.inference_mode():
        t_t5_0 = time.time()
        clip_sd = gguf_loader.gguf_clip_loader(str(t5_path))
        clip = comfy.sd.load_text_encoder_state_dicts(
            clip_type=comfy.sd.CLIPType.LTXV,
            state_dicts=[clip_sd],
            model_options={
                "custom_operations": gguf_ops.GGMLOps,
                "initial_device": comfy.model_management.text_encoder_offload_device(),
            },
            embedding_directory=folder_paths.get_folder_paths("embeddings"),
        )
        clip.patcher = gguf_mod.GGUFModelPatcher.clone(clip.patcher)
        c_pos = clip.encode_from_tokens_scheduled(clip.tokenize(prompt))
        c_neg = clip.encode_from_tokens_scheduled(clip.tokenize(neg_prompt))
        for c in c_pos:
            c[1]["frame_rate"] = float(fps)
        for c in c_neg:
            c[1]["frame_rate"] = float(fps)
        t5_ms = (time.time() - t_t5_0) * 1000.0
        del clip, clip_sd
        comfy.model_management.soft_empty_cache()

        ops = gguf_ops.GGMLOps()
        sd, _ = gguf_loader.gguf_sd_loader(str(dit_path))
        model = comfy.sd.load_diffusion_model_state_dict(sd, model_options={"custom_operations": ops})
        model = gguf_mod.GGUFModelPatcher.clone(model)
        vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(str(vae_path)))

        t_lat = (frames - 1) // 8 + 1
        h_lat = height // 32
        w_lat = width // 32
        latent = torch.zeros([1, 128, t_lat, h_lat, w_lat], device=comfy.model_management.intermediate_device())
        noise = torch.from_numpy(noise_nchw.copy()).to(dtype=torch.float32)
        sigmas = LTXVScheduler.execute(
            steps=steps, max_shift=2.05, base_shift=0.95, stretch=True, terminal=0.1, latent={"samples": latent}
        ).result[0]

        t_dit_0 = time.time()
        sampler = comfy.samplers.sampler_object("euler")
        guider = comfy.samplers.CFGGuider(model)
        guider.set_conds(c_pos, c_neg)
        guider.set_cfg(cfg)
        samples = guider.sample(noise, latent, sampler, sigmas, disable_pbar=True, seed=seed)
        dit_ms = (time.time() - t_dit_0) * 1000.0

        t_vae_0 = time.time()
        imgs = vae.decode(samples)
        vae_ms = (time.time() - t_vae_0) * 1000.0
        if imgs.ndim == 5:
            imgs = imgs[0]
        frames_u8 = (imgs.float().clamp(0, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
        encode_rgb_u8_to_mp4(frames_u8, out_mp4, fps=fps)

        # Convert Torch final latent [1, C, T, H, W] -> [T, H, W, C]
        lat_thwc = samples[0].float().cpu().numpy().transpose(1, 2, 3, 0).copy()

        # Release ComfyUI GPU VRAM completely before spawning llmoo subprocess
        del model, vae, samples, imgs, guider, sd, c_pos, c_neg, latent, noise, sigmas
        comfy.model_management.unload_all_models()
        comfy.model_management.soft_empty_cache()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return lat_thwc, frames_u8, {
            "t5_ms": round(t5_ms, 1),
            "dit_ms": round(dit_ms, 1),
            "vae_ms": round(vae_ms, 1),
        }


def run_llmoo_video(
    llmoo_bin: Path,
    backend: str,
    dit_path: Path,
    t5_path: Path,
    vae_path: Path,
    prompt: str,
    neg_prompt: str,
    width: int,
    height: int,
    frames: int,
    fps: int,
    steps: int,
    cfg: float,
    seed: int,
    noise_thwc_path: Path,
    final_lat_path: Path,
    out_mp4: Path,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    cmd = [
        str(llmoo_bin), "video",
        "-m", str(dit_path),
        "--t5", str(t5_path),
        "--vae", str(vae_path),
        "--backend", backend,
        "--width", str(width),
        "--height", str(height),
        "--frames", str(frames),
        "--fps", str(fps),
        "--steps", str(steps),
        "--cfg", str(cfg),
        "--scheduler", "euler",
        "--teacache", "0.0",
        "--seed", str(seed),
        "--init-noise", str(noise_thwc_path),
        "--save-final-latent", str(final_lat_path),
        "-p", prompt,
        "--negative-prompt", neg_prompt,
        "-o", str(out_mp4),
    ]
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    wall_ms = (time.time() - t0) * 1000.0
    t_lat = (frames - 1) // 8 + 1
    h_lat = height // 32
    w_lat = width // 32
    lat_thwc = np.fromfile(str(final_lat_path), dtype=np.float32).reshape(t_lat, h_lat, w_lat, 128)
    frames_u8 = decode_mp4_to_rgb_u8(out_mp4, width, height)
    return lat_thwc, frames_u8, {
        "wall_ms": round(wall_ms, 1),
        "stdout": (proc.stdout + "\n" + proc.stderr).strip()[-600:],
    }


def make_side_by_side_mp4(
    llmoo_mp4: Path,
    torch_mp4: Path,
    out_mp4: Path,
    left_label: str,
    right_label: str,
) -> None:
    def esc_dt(s: str) -> str:
        return s.replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")

    fc = (
        f"[0:v]drawbox=x=0:y=0:w=iw:h=34:color=black@0.7:t=fill,"
        f"drawtext=text='{esc_dt(left_label)}':x=12:y=9:fontsize=16:fontcolor=lime[v0];"
        f"[1:v]drawbox=x=0:y=0:w=iw:h=34:color=black@0.7:t=fill,"
        f"drawtext=text='{esc_dt(right_label)}':x=12:y=9:fontsize=16:fontcolor=yellow[v1];"
        f"[v0][v1]hstack=inputs=2[v]"
    )
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-i", str(llmoo_mp4),
            "-i", str(torch_mp4),
            "-filter_complex", fc,
            "-map", "[v]", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart",
            str(out_mp4),
        ],
        check=True,
    )


def run_llm_temp0_compare(args: argparse.Namespace) -> int:
    """Compare greedy temperature=0.0 LLM generation between PyTorch transformers and llmoo run."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    prompt = args.prompt.strip() or "Explain in three concise sentences why deterministic greedy decoding uses temperature=0."
    hf_dir = os.path.expanduser(args.hf_model)
    llmoo_model = os.path.expanduser(args.llmoo_model or hf_dir)
    max_tokens = int(args.max_tokens)

    print(f"[compare-llm] temp=0.0 (greedy) max_tokens={max_tokens} hf={hf_dir} llmoo={llmoo_model}")
    tok = AutoTokenizer.from_pretrained(hf_dir, trust_remote_code=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(hf_dir, torch_dtype=dtype, trust_remote_code=True).to(device).eval()
    with torch.inference_mode():
        inp = tok(prompt, return_tensors="pt").to(device)
        t0 = time.time()
        out_ids = model.generate(**inp, max_new_tokens=max_tokens, do_sample=False, temperature=0.0)
        torch_ms = (time.time() - t0) * 1000.0
        torch_new_ids = out_ids[0, inp["input_ids"].shape[1]:].tolist()
        torch_text = tok.decode(torch_new_ids, skip_special_tokens=True)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    cmd = [
        str(Path(os.path.expanduser(args.llmoo_bin))), "run",
        "-m", llmoo_model, "--backend", args.backend,
        "-p", prompt, "-n", str(max_tokens), "--temp", "0", "--top-k", "1",
    ]
    t1 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    llmoo_ms = (time.time() - t1) * 1000.0
    llmoo_text = proc.stdout.strip()

    # Exact prefix match length
    common_chars = 0
    for ca, cb in zip(torch_text.strip(), llmoo_text):
        if ca == cb:
            common_chars += 1
        else:
            break
    report = {
        "mode": "llm",
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "prompt": prompt,
        "exact_match": (torch_text.strip() == llmoo_text),
        "common_prefix_chars": common_chars,
        "torch_len_chars": len(torch_text.strip()),
        "llmoo_len_chars": len(llmoo_text),
        "torch_ms": round(torch_ms, 1),
        "llmoo_ms": round(llmoo_ms, 1),
        "torch_text": torch_text.strip(),
        "llmoo_text": llmoo_text,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Deterministic (temp=0 / identical z_T noise) PyTorch/ComfyUI vs llmoo numerical & video comparator"
    )
    ap.add_argument("--mode", choices=["video", "llm"], default="video")
    ap.add_argument("--hf-model", default="", help="HuggingFace model directory for --mode llm")
    ap.add_argument("--llmoo-model", default="", help="llmoo GGUF/safetensors path for --mode llm (defaults to --hf-model)")
    ap.add_argument("--max-tokens", type=int, default=64, help="Max new tokens for --mode llm")
    ap.add_argument("--comfy-dir", default=os.path.expanduser("~/workspace/minimax-h3-video/ComfyUI"))
    ap.add_argument("--llmoo-bin", default=os.path.expanduser("~/.local/bin/llmoo"))
    ap.add_argument("--backend", default="rocm")
    ap.add_argument("--dit", default=os.path.expanduser("~/models/llmoo_bench/ltx-video-2b-v0.9-F16.gguf"))
    ap.add_argument("--t5", default=os.path.expanduser("~/models/llmoo_bench/t5-v1_1-xxl-encoder-Q4_K_M.gguf"))
    ap.add_argument("--vae", default=os.path.expanduser("~/models/llmoo_bench/LTX-Video-VAE-BF16.safetensors"))
    ap.add_argument("--prompt", default="", help="Prompt text (or pass --random to pick one)")
    ap.add_argument("--negative-prompt", default=DEFAULT_NEG_PROMPT)
    ap.add_argument("--random", action="store_true", help="Pick a random Western prompt and random seed")
    ap.add_argument("--width", type=int, default=768)
    ap.add_argument("--height", type=int, default=512)
    ap.add_argument("--frames", type=int, default=33)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--cfg", type=float, default=3.5)
    ap.add_argument("--seed", type=int, default=-1)
    ap.add_argument("--out-dir", default=os.path.expanduser("~/dragon_studio_live/comparisons"))
    ap.add_argument("--out-name", default="", help="Output comparison MP4 basename")
    ap.add_argument("--keep-individual", action="store_true", help="Also keep separate llmoo & torch MP4s in out-dir")
    args = ap.parse_args()

    if args.mode == "llm":
        return run_llm_temp0_compare(args)

    seed = args.seed
    if args.random or seed < 0:
        seed = random.SystemRandom().randint(1000, 999999)
    prompt = args.prompt.strip()
    if args.random or not prompt:
        rng_p = random.Random(seed)
        prompt = rng_p.choice(RANDOM_WESTERN_PROMPTS)

    out_dir = Path(os.path.expanduser(args.out_dir)).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = args.out_name.strip() or f"compare_temp0_{args.width}x{args.height}_s{args.steps}_seed{seed}.mp4"
    if not tag.endswith(".mp4"):
        tag += ".mp4"
    out_cmp_mp4 = out_dir / tag
    out_json = out_cmp_mp4.with_suffix(".json")

    t_lat = (args.frames - 1) // 8 + 1
    h_lat = args.height // 32
    w_lat = args.width // 32

    # Generate ONE deterministic Gaussian noise tensor z_T [1, 128, T, H, W] -> shared by BOTH PyTorch & llmoo!
    # With Euler ODE (eta=0, teacache=0.0) and identical z_T, both engines run a 100% deterministic (temp=0) trajectory.
    rng = np.random.default_rng(seed)
    noise_nchw = rng.standard_normal((1, 128, t_lat, h_lat, w_lat)).astype(np.float32)
    noise_thwc = np.ascontiguousarray(noise_nchw[0].transpose(1, 2, 3, 0), dtype=np.float32)

    with tempfile.TemporaryDirectory(prefix="llmoo_torch_cmp_") as tmp:
        tmp_p = Path(tmp)
        noise_f32_path = tmp_p / "init_noise_thwc.f32"
        noise_thwc.tofile(str(noise_f32_path))
        llmoo_final_lat_path = tmp_p / "llmoo_final_thwc.f32"

        llmoo_mp4 = (out_dir / f"llmoo_{tag}") if args.keep_individual else (tmp_p / "llmoo.mp4")
        torch_mp4 = (out_dir / f"torch_{tag}") if args.keep_individual else (tmp_p / "torch.mp4")

        print(f"[compare] seed={seed} size={args.width}x{args.height} frames={args.frames} steps={args.steps} cfg={args.cfg}")
        print(f"[compare] prompt={prompt}")

        print("[1/3] Running PyTorch/ComfyUI (deterministic Euler + shared z_T noise)...")
        torch_lat, torch_rgb, torch_timing = run_comfy_torch_ltx(
            comfy_dir=Path(args.comfy_dir),
            dit_path=Path(args.dit),
            t5_path=Path(args.t5),
            vae_path=Path(args.vae),
            prompt=prompt,
            neg_prompt=args.negative_prompt,
            width=args.width,
            height=args.height,
            frames=args.frames,
            fps=args.fps,
            steps=args.steps,
            cfg=args.cfg,
            seed=seed,
            noise_nchw=noise_nchw,
            out_mp4=torch_mp4,
        )

        print("[2/3] Running llmoo video (deterministic Euler + exact same --init-noise z_T)...")
        llmoo_lat, llmoo_rgb, llmoo_timing = run_llmoo_video(
            llmoo_bin=Path(args.llmoo_bin),
            backend=args.backend,
            dit_path=Path(args.dit),
            t5_path=Path(args.t5),
            vae_path=Path(args.vae),
            prompt=prompt,
            neg_prompt=args.negative_prompt,
            width=args.width,
            height=args.height,
            frames=args.frames,
            fps=args.fps,
            steps=args.steps,
            cfg=args.cfg,
            seed=seed,
            noise_thwc_path=noise_f32_path,
            final_lat_path=llmoo_final_lat_path,
            out_mp4=llmoo_mp4,
        )

        lat_metrics = compute_tensor_metrics(llmoo_lat, torch_lat)
        per_t_lat = [compute_tensor_metrics(llmoo_lat[t], torch_lat[t])["cosine_similarity"] for t in range(t_lat)]
        rgb_metrics = compute_rgb_metrics(llmoo_rgb, torch_rgb)

        print("[3/3] Synthesizing side-by-side ffmpeg comparison video...")
        left_lbl = (
            f"llmoo {args.backend} ({args.width}x{args.height} {args.steps}s cfg={args.cfg} "
            f"cos={lat_metrics['cosine_similarity']:.4f} PSNR={rgb_metrics['psnr_db']}dB)"
        )
        right_lbl = f"PyTorch ComfyUI ({args.width}x{args.height} {args.steps}s cfg={args.cfg} seed={seed} same-zT)"
        make_side_by_side_mp4(llmoo_mp4, torch_mp4, out_cmp_mp4, left_lbl, right_lbl)

        report = {
            "seed": seed,
            "deterministic_temp0_same_noise": True,
            "width": args.width,
            "height": args.height,
            "frames": args.frames,
            "fps": args.fps,
            "steps": args.steps,
            "cfg": args.cfg,
            "prompt": prompt,
            "negative_prompt": args.negative_prompt,
            "latent_parity": lat_metrics,
            "latent_per_t_cos": per_t_lat,
            "rgb_parity": rgb_metrics,
            "torch_timing": torch_timing,
            "llmoo_timing": llmoo_timing,
            "comparison_mp4": str(out_cmp_mp4),
        }
        out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
