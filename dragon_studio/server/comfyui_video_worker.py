#!/usr/bin/env python3
"""Standalone PyTorch / ComfyUI LTX-Video worker for Dragon Studio dual-engine support.

Invoked by DragonStudioEngine when `video_engine == "comfyui"` so users can generate,
preview, export, clean, and restore ComfyUI/PyTorch video slices completely independently
from `llmoo` slices inside the same Dragon Studio episode.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


def encode_rgb_u8_to_mp4(frames_u8: np.ndarray, mp4_path: Path, fps: int = 10) -> None:
    _, h, w, _ = frames_u8.shape
    mp4_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-v", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
        "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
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
    ap = argparse.ArgumentParser(description="ComfyUI PyTorch LTX-Video Worker for Dragon Studio")
    ap.add_argument("--comfy-dir", default=os.path.expanduser("~/workspace/minimax-h3-video/ComfyUI"))
    ap.add_argument("--dit", required=True)
    ap.add_argument("--t5", required=True)
    ap.add_argument("--vae", required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--negative-prompt", default="")
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--height", type=int, default=320)
    ap.add_argument("--frames", type=int, default=33)
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--cfg", type=float, default=3.5)
    ap.add_argument("--seed", type=int, default=7901)
    ap.add_argument("--init-first-frame", default="")
    ap.add_argument("--boundary-strength", type=float, default=0.85)
    ap.add_argument("-o", "--output", required=True)
    args = ap.parse_args()

    comfy_dir = Path(os.path.expanduser(args.comfy_dir)).resolve()
    if not comfy_dir.is_dir():
        sys.stderr.write(f"ComfyUI directory not found: {comfy_dir}\n")
        return 2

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
            c_pos = clip.encode_from_tokens_scheduled(clip.tokenize(args.prompt))
            c_neg = clip.encode_from_tokens_scheduled(clip.tokenize(args.negative_prompt or ""))
            for c in c_pos:
                c[1]["frame_rate"] = float(args.fps)
            for c in c_neg:
                c[1]["frame_rate"] = float(args.fps)
            del clip, clip_sd
            comfy.model_management.unload_all_models()
            comfy.model_management.soft_empty_cache()

            ops = gguf_ops.GGMLOps()
            sd, _ = gguf_loader.gguf_sd_loader(args.dit)
            model = comfy.sd.load_diffusion_model_state_dict(sd, model_options={"custom_operations": ops})
            model = gguf_mod.GGUFModelPatcher.clone(model)
            del sd
            vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(args.vae))

            t_lat = (args.frames - 1) // 8 + 1
            h_lat = args.height // 32
            w_lat = args.width // 32
            latent = torch.zeros([1, 128, t_lat, h_lat, w_lat], device=comfy.model_management.intermediate_device())
            noise_mask = None

            # Optional first-frame continuity conditioning via ComfyUI LTXVImgToVideo
            if args.init_first_frame and Path(args.init_first_frame).is_file():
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
                steps=args.steps,
                max_shift=2.05,
                base_shift=0.95,
                stretch=True,
                terminal=0.1,
                latent={"samples": latent},
            ).result[0]

            def _cb(step: int, _x0, _x, total_steps: int) -> None:
                print(f"[step {step + 1}/{total_steps}] comfyui", flush=True)

            sampler = comfy.samplers.sampler_object("euler")
            guider = comfy.samplers.CFGGuider(model)
            guider.set_conds(c_pos, c_neg)
            guider.set_cfg(float(args.cfg))
            sample_kwargs = {
                "callback": _cb,
                "disable_pbar": True,
                "seed": int(args.seed),
            }
            if noise_mask is not None:
                sample_kwargs["denoise_mask"] = noise_mask
            samples = guider.sample(noise, latent, sampler, sigmas, **sample_kwargs)
            imgs = vae.decode(samples)
            if imgs.ndim == 5:
                imgs = imgs[0]
            frames_u8 = (imgs.float().clamp(0, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
            encode_rgb_u8_to_mp4(frames_u8, Path(args.output), fps=args.fps)
            del samples, imgs, c_pos, c_neg, latent, noise, sigmas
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
