#!/usr/bin/env python3
"""Standalone PyTorch / ComfyUI LTX-Video worker for Dragon Studio dual-engine support.

Invoked by DragonStudioEngine when `video_engine == "comfyui"` so users can generate,
preview, export, clean, and restore ComfyUI/PyTorch video slices completely independently
from `llmoo` slices inside the same Dragon Studio episode.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


def load_llat_file(path: Path, h_lat: int, w_lat: int, c_lat: int = 128) -> np.ndarray:
    """Load LLAT v1 or raw float32 latent file -> [T, H, W, C] float32 array."""
    raw = path.read_bytes()
    if len(raw) >= 20 and raw[:4] == b"LLAT":
        ver, fh, fw, fc = struct.unpack("<4I", raw[4:20])
        if ver != 1:
            raise ValueError(f"Unsupported LLAT version {ver} in {path}")
        arr = np.frombuffer(raw[20:], dtype=np.float32)
        h_use, w_use, c_use = (fh or h_lat), (fw or w_lat), (fc or c_lat)
    else:
        arr = np.frombuffer(raw, dtype=np.float32)
        h_use, w_use, c_use = h_lat, w_lat, c_lat
    slice_elems = h_use * w_use * c_use
    if slice_elems <= 0 or (arr.size % slice_elems) != 0:
        raise ValueError(f"Latent file {path} size {arr.size} not divisible by {h_use}x{w_use}x{c_use}")
    t_slices = arr.size // slice_elems
    return arr.reshape(t_slices, h_use, w_use, c_use).copy()


def save_llat_file(path: Path, lat_thwc: np.ndarray) -> None:
    """Save [T, H, W, C] float32 latents in LLAT v1 format compatible with llmoo."""
    arr = np.ascontiguousarray(lat_thwc, dtype=np.float32)
    _, h_lat, w_lat, c_lat = arr.shape
    path.parent.mkdir(parents=True, exist_ok=True)
    hdr = b"LLAT" + struct.pack("<4I", 1, int(h_lat), int(w_lat), int(c_lat))
    path.write_bytes(hdr + arr.tobytes())


def encode_rgb_u8_to_mp4(frames_u8: np.ndarray, mp4_path: Path, fps: int = 24) -> None:
    _, h, w, _ = frames_u8.shape
    mp4_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-v", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
        "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(mp4_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    proc.stdin.write(frames_u8.tobytes())
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg encode failed (rc={rc})")


def main() -> int:
    ap = argparse.ArgumentParser(description="ComfyUI PyTorch LTX-Video Worker with Rolling Latent-Prefix Continuation")
    ap.add_argument("--comfy-dir", default=os.path.expanduser("~/workspace/minimax-h3-video/ComfyUI"))
    ap.add_argument("--dit", required=True)
    ap.add_argument("--t5", required=True)
    ap.add_argument("--vae", required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--negative-prompt", default="")
    ap.add_argument("--chunk-prompts-json", default="", help="Optional JSON file containing list of per-hop beat prompts")
    ap.add_argument("--width", type=int, default=768)
    ap.add_argument("--height", type=int, default=512)
    ap.add_argument("--frames", type=int, default=97)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--cfg", type=float, default=3.5)
    ap.add_argument("--seed", type=int, default=7901)
    ap.add_argument("--init-latents", type=int, default=0, help=">0 enables rolling latent-prefix extension (e.g. 5 => 33f @ 24fps)")
    ap.add_argument("--prefix-latents", type=int, default=4, help="Previous latent frames reused as clean prefix (~1.33s @ 24fps)")
    ap.add_argument("--extend-latents", type=int, default=4, help="New latent frames generated per hop (+1.33s @ 24fps; 3 => +1.0s)")
    ap.add_argument("--prefix-noise-aug", type=float, default=0.05, help="denoise_mask on prefix latents [0..0.3]")
    ap.add_argument("--init-prefix-latent", default="", help="Optional LLAT/raw float32 prefix latents from previous same-scene shot")
    ap.add_argument("--save-tail-latent", default="", help="Optional LLAT path to save trailing latent frames for next shot")
    ap.add_argument("--tail-latent-frames", type=int, default=4, help="Number of trailing latent frames to save")
    ap.add_argument("--init-first-frame", default="")
    ap.add_argument("--boundary-strength", type=float, default=0.85)
    ap.add_argument("-o", "--output", required=True)
    args = ap.parse_args()

    comfy_dir = Path(os.path.expanduser(args.comfy_dir)).resolve()
    if not comfy_dir.is_dir():
        sys.stderr.write(f"ComfyUI directory not found: {comfy_dir}\n")
        return 2

    beat_prompts = [args.prompt]
    if args.chunk_prompts_json and Path(args.chunk_prompts_json).is_file():
        try:
            loaded_p = json.loads(Path(args.chunk_prompts_json).read_text(encoding="utf-8"))
            if isinstance(loaded_p, list):
                cleaned = [str(x).strip() for x in loaded_p if str(x).strip()]
                if cleaned:
                    beat_prompts = cleaned
        except Exception as exc:
            sys.stderr.write(f"[comfyui_worker] chunk_prompts_json load warning: {exc}\n")

    import gc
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

    t0 = time.time()
    model = None
    vae = None
    guider = None
    try:
        with torch.inference_mode():
            # 1) Encode ALL unique beat prompts + negative prompt ONCE, then unload T5!
            clip_sd = gguf_loader.gguf_clip_loader(args.t5)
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
            c_neg = clip.encode_from_tokens_scheduled(clip.tokenize(args.negative_prompt or ""))
            for c in c_neg:
                c[1]["frame_rate"] = float(args.fps)

            encoded_cache = {}
            c_pos_list = []
            for bp in beat_prompts:
                if bp not in encoded_cache:
                    enc = clip.encode_from_tokens_scheduled(clip.tokenize(bp))
                    for c in enc:
                        c[1]["frame_rate"] = float(args.fps)
                    encoded_cache[bp] = enc
                c_pos_list.append(encoded_cache[bp])

            del clip, clip_sd, encoded_cache
            comfy.model_management.unload_all_models()
            comfy.model_management.soft_empty_cache()

            # 2) Load DiT + VAE ONCE
            ops = gguf_ops.GGMLOps()
            sd, _ = gguf_loader.gguf_sd_loader(args.dit)
            model = comfy.sd.load_diffusion_model_state_dict(sd, model_options={"custom_operations": ops})
            model = gguf_mod.GGUFModelPatcher.clone(model)
            del sd
            vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(args.vae))

            t_lat_total = max(1, (args.frames - 1) // 8 + 1)
            h_lat = args.height // 32
            w_lat = args.width // 32
            inter_dev = comfy.model_management.intermediate_device()

            # Optional external multi-frame prefix latent from previous same-scene shot
            ext_prefix = None
            if args.init_prefix_latent and Path(args.init_prefix_latent).is_file():
                try:
                    arr_thwc = load_llat_file(Path(args.init_prefix_latent), h_lat, w_lat, 128)
                    if arr_thwc.shape[1] == h_lat and arr_thwc.shape[2] == w_lat and arr_thwc.shape[3] == 128:
                        ext_prefix = torch.from_numpy(arr_thwc.transpose(3, 0, 1, 2).copy()).unsqueeze(0).to(device=inter_dev, dtype=torch.float32)
                except Exception as exc:
                    sys.stderr.write(f"[comfyui_worker] init_prefix_latent ignored: {exc}\n")

            sampler = comfy.samplers.sampler_object("euler")
            guider = comfy.samplers.CFGGuider(model)
            guider.set_cfg(float(args.cfg))

            prefix_aug = float(max(0.0, min(0.45, args.prefix_noise_aug)))
            init_lat = int(args.init_latents)
            pref_lat = max(1, int(args.prefix_latents))
            ext_lat = max(1, int(args.extend_latents))
            use_rolling = (init_lat > 0 and t_lat_total > init_lat) or (ext_prefix is not None and ext_prefix.shape[2] >= 2)

            if not use_rolling:
                # Single-pass generation (backward compatible)
                latent = torch.zeros([1, 128, t_lat_total, h_lat, w_lat], device=inter_dev)
                noise_mask = None
                c_pos = c_pos_list[0]
                if ext_prefix is not None and ext_prefix.shape[2] >= 1:
                    p_cnt = min(ext_prefix.shape[2], max(1, t_lat_total - 1))
                    latent[:, :, :p_cnt] = ext_prefix[:, :, -p_cnt:]
                    noise_mask = torch.ones([1, 1, t_lat_total, 1, 1], device=inter_dev, dtype=torch.float32)
                    noise_mask[:, :, :p_cnt] = 0.0 if p_cnt == 1 else prefix_aug
                elif args.init_first_frame and Path(args.init_first_frame).is_file():
                    try:
                        from PIL import Image
                        from comfy_extras.nodes_lt import LTXVImgToVideo

                        im = Image.open(args.init_first_frame).convert("RGB").resize((args.width, args.height), Image.BICUBIC)
                        arr = np.asarray(im, dtype=np.float32) / 255.0
                        img_t = torch.from_numpy(arr).unsqueeze(0)
                        c_pos, c_neg, lat_dict = LTXVImgToVideo.execute(
                            positive=c_pos,
                            negative=c_neg,
                            vae=vae,
                            image=img_t,
                            width=args.width,
                            height=args.height,
                            length=args.frames,
                            batch_size=1,
                            strength=float(max(0.1, min(1.0, args.boundary_strength))),
                        ).result
                        latent = lat_dict["samples"]
                        noise_mask = lat_dict.get("noise_mask")
                    except Exception as exc:
                        sys.stderr.write(f"[comfyui_worker] first-frame conditioning skipped: {exc}\n")

                gen = torch.Generator(device="cpu").manual_seed(int(args.seed))
                noise = torch.randn(latent.shape, generator=gen, dtype=torch.float32)
                sigmas = LTXVScheduler.execute(
                    steps=args.steps, max_shift=2.05, base_shift=0.95, stretch=True, terminal=0.1,
                    latent={"samples": latent},
                ).result[0]

                def _cb(step: int, _x0, _x, total_steps: int) -> None:
                    print(f"[step {step + 1}/{total_steps}] comfyui", flush=True)

                guider.set_conds(c_pos, c_neg)
                sample_kwargs = {"callback": _cb, "disable_pbar": True, "seed": int(args.seed)}
                if noise_mask is not None:
                    sample_kwargs["denoise_mask"] = noise_mask
                accum_latents = guider.sample(noise, latent, sampler, sigmas, **sample_kwargs)
            else:
                # Native Rolling Latent-Prefix Sliding-Window Continuation!
                # Precompute exact hop plan so total_steps progress is 100% accurate.
                hop_plan = []
                sim_t = 0
                if ext_prefix is not None and ext_prefix.shape[2] >= 2:
                    p0 = min(int(ext_prefix.shape[2]), pref_lat)
                    e0 = min(ext_lat, t_lat_total)
                    hop_plan.append(("ext_prefix", p0, e0))
                    sim_t += e0
                else:
                    t0_lat = min(max(2, init_lat), t_lat_total)
                    hop_plan.append(("init", 0, t0_lat))
                    sim_t += t0_lat
                while sim_t < t_lat_total:
                    p_k = min(pref_lat, sim_t)
                    e_k = min(ext_lat, t_lat_total - sim_t)
                    hop_plan.append(("extend", p_k, e_k))
                    sim_t += e_k

                total_hops = len(hop_plan)
                total_steps_all = total_hops * args.steps
                accum_latents = None

                for hop_idx, (kind, p_k, e_k) in enumerate(hop_plan):
                    c_pos_h = c_pos_list[min(hop_idx, len(c_pos_list) - 1)]
                    hop_seed = int(args.seed) + hop_idx * 10007
                    t_win = p_k + e_k
                    latent_win = torch.zeros([1, 128, t_win, h_lat, w_lat], device=inter_dev, dtype=torch.float32)
                    noise_mask = None

                    if kind == "ext_prefix":
                        latent_win[:, :, :p_k] = ext_prefix[:, :, -p_k:]
                        noise_mask = torch.ones([1, 1, t_win, 1, 1], device=inter_dev, dtype=torch.float32)
                        noise_mask[:, :, :p_k] = prefix_aug
                    elif kind == "extend":
                        assert accum_latents is not None
                        latent_win[:, :, :p_k] = accum_latents[:, :, -p_k:]
                        noise_mask = torch.ones([1, 1, t_win, 1, 1], device=inter_dev, dtype=torch.float32)
                        noise_mask[:, :, :p_k] = prefix_aug
                    elif kind == "init" and ext_prefix is not None and ext_prefix.shape[2] == 1:
                        latent_win[:, :, :1] = ext_prefix[:, :, :1]
                        noise_mask = torch.ones([1, 1, t_win, 1, 1], device=inter_dev, dtype=torch.float32)
                        noise_mask[:, :, :1] = 0.0

                    gen = torch.Generator(device="cpu").manual_seed(hop_seed)
                    noise = torch.randn(latent_win.shape, generator=gen, dtype=torch.float32)
                    sigmas = LTXVScheduler.execute(
                        steps=args.steps, max_shift=2.05, base_shift=0.95, stretch=True, terminal=0.1,
                        latent={"samples": latent_win},
                    ).result[0]

                    def _make_cb(h_i: int):
                        def _cb(step: int, _x0, _x, _total_steps: int) -> None:
                            g_cur = h_i * args.steps + step + 1
                            print(f"[step {g_cur}/{total_steps_all}] comfyui hop {h_i + 1}/{total_hops}", flush=True)
                        return _cb

                    guider.set_conds(c_pos_h, c_neg)
                    sample_kwargs = {"callback": _make_cb(hop_idx), "disable_pbar": True, "seed": hop_seed}
                    if noise_mask is not None:
                        sample_kwargs["denoise_mask"] = noise_mask
                    win_out = guider.sample(noise, latent_win, sampler, sigmas, **sample_kwargs)
                    new_slice = win_out[:, :, p_k : p_k + e_k].clone()
                    accum_latents = new_slice if accum_latents is None else torch.cat([accum_latents, new_slice], dim=2)
                    del win_out, latent_win, noise, sigmas

            assert accum_latents is not None
            if args.save_tail_latent:
                tail_k = max(1, min(int(args.tail_latent_frames), int(accum_latents.shape[2])))
                tail_thwc = accum_latents[0, :, -tail_k:].float().cpu().numpy().transpose(1, 2, 3, 0)
                save_llat_file(Path(args.save_tail_latent), tail_thwc)

            # 3) Single seamless 3D Causal VAE decode over the ENTIRE accumulated latent sequence!
            imgs = vae.decode(accum_latents)
            if imgs.ndim == 5:
                imgs = imgs[0]
            frames_u8 = (imgs.float().clamp(0, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
            encode_rgb_u8_to_mp4(frames_u8, Path(args.output), fps=args.fps)
            del accum_latents, imgs, c_pos_list, c_neg
    finally:
        try:
            del model, vae, guider
        except Exception:
            pass
        try:
            comfy.model_management.unload_all_models()
            comfy.model_management.soft_empty_cache()
        except Exception:
            pass
        gc.collect()
        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass

    print(f"[comfyui_worker] done in {time.time() - t0:.2f}s -> {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
