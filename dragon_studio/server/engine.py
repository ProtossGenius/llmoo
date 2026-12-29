"""Core multi-episode state manager, multi-stage character & ref-image resolver,
llmoo video/TTS subprocess driver, workspace temp cleanup & timestamp restoration,
hot-reload engine, and ffmpeg exporter.

100% llmoo inference backend:
- Video generation exclusively invokes `llmoo video` (LTX-Video-2B + LTX-VAE + T5/UMT5-XXL)
- Character portrait generation invokes `llmoo video --frames 1` (LTX T2I mode)
- Voice synthesis exclusively invokes `llmoo tts` (OuteTTS-0.3-500M + WavTokenizer-Large-75-F16)
"""

from __future__ import annotations

import base64
import copy
import hashlib
import json
import math
import os
import platform
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from .metrics import (
    analyze_video_math,
    analyze_wav_math,
    compute_boundary_frame_l1,
    compute_latent_continuity,
    extract_boundary_thumbnails,
)


def now_iso() -> str:
    return datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")


def file_sha256_short(path: str | Path) -> str:
    p = Path(path)
    if not p.is_file():
        return ""
    h = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()[:16]


def atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}.{threading.get_ident()}")
    raw = json.dumps(data, ensure_ascii=False, indent=2)
    tmp.write_text(raw, encoding="utf-8")
    os.replace(tmp, path)


def auto_detect_backend() -> str:
    env_b = os.environ.get("LLMOO_BACKEND", "").strip().lower()
    if env_b:
        return env_b
    if shutil.which("rocm-smi") or Path("/opt/rocm").exists():
        return "rocm"
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        return "mlx"
    if shutil.which("nvidia-smi"):
        return "cuda"
    return "auto"


def auto_detect_llmoo_bin(explicit: str = "", root_dir: Optional[Path] = None) -> str:
    candidates: List[Path] = []
    if explicit:
        candidates.append(Path(os.path.expanduser(explicit)))
    if root_dir:
        candidates.append(root_dir / "engine" / "bin" / "llmoo")
    home = Path.home()
    candidates.extend(
        [
            home / "workspace" / "llmoo" / "build_rocm" / "llmoo",
            home / "workspace" / "llmoo" / "build_mlx" / "llmoo",
            home / "workspace" / "llmoo" / "build_cuda" / "llmoo",
            home / "workspace" / "llmoo" / "build_cpu" / "llmoo",
            home / "workspace" / "llmoo" / "build" / "llmoo",
            Path("/usr/local/bin/llmoo"),
        ]
    )
    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand.resolve())
    w = shutil.which("llmoo")
    return w or (str(candidates[0]) if candidates else "llmoo")


def auto_detect_models(models_dir: Path) -> Dict[str, str]:
    """Discover real llmoo video + TTS + translator weights in models_dir."""
    found: Dict[str, str] = {
        "video_dit": "",
        "video_vae": "",
        "text_encoder": "",
        "tts_model": "",
        "tts_vocoder": "",
        "translator_model": "",
    }
    if not models_dir.is_dir():
        return found

    files = sorted(models_dir.iterdir(), key=lambda p: p.name.lower())
    preferred = {
        "video_dit": [
            "ltx-video-2b-v0.9-F16.gguf",
            "ltx-video-2b-v0.9.5-F16.gguf",
            "ltx-video-2b-v0.9-Q8_0.gguf",
        ],
        "video_vae": [
            "LTX-Video-VAE-BF16.safetensors",
            "ltx-video-vae-bf16.safetensors",
        ],
        "text_encoder": [
            "t5-v1_1-xxl-encoder-Q4_K_M.gguf",
            "t5-v1_1-xxl-encoder-Q8_0.gguf",
            "umt5-xxl-encoder-Q4_K_M.gguf",
            "umt5-xxl-encoder-Q8_0.gguf",
        ],
        "tts_model": [
            "OuteTTS-0.3-500M-Q8_0.gguf",
            "OuteTTS-0.3-500M-FP16.gguf",
            "OuteTTS-0.3-500M-Q5_1.gguf",
            "OuteTTS-0.3-500M-Q4_K_M.gguf",
            "OuteTTS-0.2-500M-Q8_0.gguf",
        ],
        "tts_vocoder": [
            "WavTokenizer-Large-75-F16.gguf",
            "WavTokenizer-Large-75-Q8_0.gguf",
            "WavTokenizer-Large-75-F32.gguf",
        ],
        "translator_model": [
            "translategemma-4b.gguf",
            "translategemma-4b-Q4_K_M.gguf",
            "translategemma-4b-Q8_0.gguf",
        ],
    }
    for key, names in preferred.items():
        for name in names:
            cand = models_dir / name
            if cand.is_file() and cand.stat().st_size > 1024:
                found[key] = str(cand)
                break

    for p in files:
        if not p.is_file() or p.stat().st_size < 1024:
            continue
        low = p.name.lower()
        if not found["video_dit"] and "ltx" in low and "vae" not in low and low.endswith((".gguf", ".safetensors")):
            found["video_dit"] = str(p)
        elif not found["video_vae"] and "ltx" in low and "vae" in low and low.endswith((".safetensors", ".gguf")):
            found["video_vae"] = str(p)
        elif not found["text_encoder"] and ("umt5" in low or "t5-v1" in low or "t5-xxl" in low or "t5_xxl" in low) and low.endswith((".gguf", ".safetensors")):
            found["text_encoder"] = str(p)
        elif not found["tts_model"] and ("outetts" in low or "oute-tts" in low) and low.endswith(".gguf"):
            found["tts_model"] = str(p)
        elif not found["tts_vocoder"] and "wavtokenizer" in low and low.endswith(".gguf"):
            found["tts_vocoder"] = str(p)
        elif not found["translator_model"] and "translategemma" in low and low.endswith(".gguf"):
            found["translator_model"] = str(p)
    return found


def format_srt_time(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000)))
    h = ms_total // 3600000
    ms_total %= 3600000
    m = ms_total // 60000
    ms_total %= 60000
    s = ms_total // 1000
    ms = ms_total % 1000
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def compute_target_frames_1p8k(target_dur: float, fps: float = 10.0) -> int:
    """Compute native LTX-Video 3D Causal VAE frame count of the form 1 + 8k."""
    eff_fps = max(1.0, float(fps or 10.0))
    req_dur = max(3.3 if eff_fps < 18.0 else 1.375, float(target_dur or 3.3))
    k = math.ceil((req_dur * eff_fps - 1.0) / 8.0)
    max_f = 169 if eff_fps >= 20.0 else 121
    return min(max_f, max(25, 1 + 8 * int(k)))


# ------------------------------------------------------------------
# CJK Protection & Bilingual Prompt Translation for T5-v1.1-XXL
# ------------------------------------------------------------------
_CJK_RE = re.compile(r"[\u3000-\u303f\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff00-\uffef]+")

_ZH_TO_EN_PHRASES: List[Tuple[str, str]] = [
    ("青云山", "misty Qingyun Mountain stone terrace above golden clouds"),
    ("苏家大厅", "opulent chandelier-lit Jiangcheng Su family marble banquet hall"),
    ("苏家", "opulent Su family marble mansion hall"),
    ("龙王殿", "gilded Imperial Dragon Banquet Hall beneath towering crystal chandeliers"),
    ("皇廷大酒店", "illuminated Jiangcheng Imperial Grand Pavilion exterior"),
    ("林轩", "26-year-old East Asian young man Lin Xuan"),
    ("北境龙王", "commanding East Asian Dragon King"),
    ("龙王", "commanding East Asian Dragon King"),
    ("白眉道长", "70-year-old East Asian Taoist grandmaster with long white eyebrows and silver beard"),
    ("师父", "elderly East Asian Taoist master in weathered indigo robes"),
    ("王美凤", "50-year-old haughty East Asian wealthy woman Wang Meifeng in royal-purple silk qipao"),
    ("丈母娘", "haughty wealthy matron in purple silk qipao and emerald jade necklace"),
    ("苏清雪", "24-year-old graceful East Asian young woman Su Qingxue in pure-white silk dress"),
    ("苏老爷子", "75-year-old East Asian silver-haired patriarch Su Zhennan in burgundy Tang suit"),
    ("苏振南", "75-year-old East Asian silver-haired patriarch Su Zhennan in burgundy Tang suit"),
    ("赵明诚", "32-year-old arrogant East Asian male doctor Zhao Mingcheng in white medical coat and gold spectacles"),
    ("燕倾城", "27-year-old commanding East Asian heiress Yan Qingcheng in floor-length crimson evening gown"),
    ("黑西装护卫", "eight disciplined East Asian bodyguards in tailored black suits and dark sunglasses"),
    ("护卫", "disciplined bodyguards in tailored black suits"),
    ("粗布衣", "faded ash-grey linen tunic and dark cloth trousers"),
    ("黑金", "tailored obsidian-black long trench coat with subtle dark gold dragon embroidery"),
    ("红礼服", "dramatic floor-length haute-couture crimson evening gown"),
    ("白裙", "elegant pure-white tailored silk midi dress"),
    ("紫旗袍", "royal-purple embroidered silk qipao"),
    ("唐装", "dark burgundy embroidered silk Tang suit"),
    ("白大褂", "crisp white medical coat over navy suit"),
    ("歪嘴一笑", "iconic confident crooked smirk curling upward at the corner of his mouth"),
    ("冷笑", "cold disdainful sneer"),
    ("大笑", "hearty lively laughter"),
    ("跪地", "dropping onto both knees on the polished marble floor"),
    ("单膝跪地", "dropping onto one knee in disciplined unison"),
    ("吐黑血", "violently spitting dark black blood and collapsing"),
    ("昏倒", "collapsing pale onto the grand leather sofa"),
    ("太乙九针", "flicking nine gleaming golden acupuncture needles with subtle warm golden qi shimmer"),
    ("金针", "gleaming golden acupuncture needles"),
    ("婚书", "ornate red brocade marriage scroll"),
    ("支票", "bank cheque flung aggressively"),
    ("保险箱", "gleaming brushed-titanium briefcases overflowing with cash, gold bullion bars, and crimson blood-ginseng"),
    ("踹飞", "ferocious high-heel flying kick sending her sprawling across polished marble"),
    ("倒数", "calmly raising right hand and counting down finger by finger"),
    ("特写", "dramatic cinematic close-up push-in"),
    ("近景", "intense close-medium shot"),
    ("中景", "dramatic medium shot"),
    ("全景", "grand sweeping wide establishing shot"),
    ("广角", "symmetrical wide cinematic angle"),
    ("仰拍", "epic low-angle upward shot"),
    ("跟拍", "smooth dynamic tracking camera"),
    ("逆光", "warm golden rim backlighting"),
    ("吊灯", "warm golden crystal chandelier lighting"),
    ("夜景", "dramatic night lighting with warm golden floodlights"),
    ("晨雾", "swirling golden dawn mountain mist"),
    ("震惊", "wide awestruck eyes in breathless disbelief"),
    ("悔恨", "pale humbled expression filled with deep regret"),
    ("哭求", "tears streaming down face while pleading desperately"),
    ("红毯", "long ceremonial crimson carpet"),
    ("豪车", "fleet of sleek black luxury sedans"),
    ("玉印", "ornate carved heirloom dragon seal box"),
    ("酒杯", "raised gleaming crystal wine goblet"),
]


def prompt_sha1(text: str) -> str:
    """Stable SHA-1 digest of a Chinese prompt string for translation_dirty tracking."""
    return hashlib.sha1((text or "").strip().encode("utf-8")).hexdigest()


def contains_cjk(text: str) -> bool:
    return bool(_CJK_RE.search(text or ""))


def strip_cjk(text: str) -> str:
    cleaned = _CJK_RE.sub(" ", text or "")
    cleaned = re.sub(r"\s*,\s*,+", ", ", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    return cleaned.strip(" ,;:-")


def translate_zh_to_en_prompt(
    zh_text: str,
    character_anchors: Optional[List[str]] = None,
    server_url: str = "",
    timeout_sec: float = 4.0,
    llmoo_bin: str = "",
    translator_model: str = "",
    backend: str = "",
) -> Dict[str, Any]:
    """Translate Chinese prompt to vivid Lightricks-style English for T5-v1.1-XXL (0 CJK tokens).

    Resolution order:
    1. Local `llmoo_server` (`http://127.0.0.1:8080/v1/chat/completions`, model `"translategemma-4b"`).
    2. Optional local `llmoo run -m .../translategemma-4b.gguf` CLI fallback when model exists.
    3. Rich deterministic offline bilingual visual phrase translator (0 CJK tokens, ideal for tests/offline).
    """
    raw = (zh_text or "").strip()
    if not raw:
        fallback_base = ", ".join(a.strip() for a in (character_anchors or []) if a and a.strip())
        if not fallback_base:
            fallback_base = "cinematic Chinese modern urban drama scene, East Asian actors, warm golden chandelier lighting, smooth camera motion"
        return {"text_en": strip_cjk(fallback_base), "source": "anchor_fallback"}

    if not contains_cjk(raw):
        return {"text_en": raw, "source": "passthrough"}

    user_prompt = (
        "Translate the following Chinese video prompt into a vivid English cinematic description "
        f"(output ONLY the English translation):\n{raw}"
    )

    url = (server_url or os.environ.get("LLMOO_TRANSLATE_URL", "http://127.0.0.1:8080/v1/chat/completions")).strip()
    if url and url.lower() not in ("off", "none", "disabled"):
        try:
            payload = {
                "model": os.environ.get("LLMOO_TRANSLATE_MODEL", "translategemma-4b"),
                "temperature": 0.2,
                "max_tokens": 512,
                "messages": [{"role": "user", "content": user_prompt}],
            }
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8"))
                    content = (
                        ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
                    ).strip()
                    content = strip_cjk(content.strip('"\' \n'))
                    if len(content) >= 12 and not contains_cjk(content):
                        return {"text_en": content, "source": "llmoo_server:translategemma-4b"}
        except Exception:
            pass

    # Fallback 1: local `llmoo run -m .../translategemma-4b.gguf` CLI if weights & binary exist
    if (
        llmoo_bin
        and translator_model
        and Path(llmoo_bin).is_file()
        and Path(translator_model).is_file()
        and os.environ.get("LLMOO_TRANSLATE_CLI", "1") != "0"
    ):
        try:
            cli_cmd = [
                llmoo_bin,
                "run",
                "-m",
                translator_model,
                "-p",
                user_prompt,
                "-n",
                "256",
                "--temp",
                "0.2",
            ]
            if backend and backend != "auto":
                cli_cmd += ["--backend", backend]
            proc = subprocess.run(cli_cmd, capture_output=True, text=True, timeout=45)
            if proc.returncode == 0 and proc.stdout.strip():
                lines = [ln.strip() for ln in proc.stdout.strip().splitlines() if ln.strip() and not ln.startswith("[")]
                cand = strip_cjk(" ".join(lines).strip('"\' '))
                if len(cand) >= 12 and not contains_cjk(cand):
                    return {"text_en": cand, "source": "llmoo_cli:translategemma-4b"}
        except Exception:
            pass

    # Fallback 2: Rich deterministic offline bilingual translator (zero CJK tokens!)
    matched_parts: List[str] = []
    seen_en: set[str] = set()
    for zh_k, en_v in _ZH_TO_EN_PHRASES:
        if zh_k in raw and en_v not in seen_en:
            matched_parts.append(en_v)
            seen_en.add(en_v)

    ascii_keep = strip_cjk(raw)
    pieces: List[str] = ["Cinematic live-action Chinese modern drama shot"]
    if matched_parts:
        pieces.extend(matched_parts)
    if character_anchors:
        for a in character_anchors:
            ca = strip_cjk(a)
            if ca and ca.lower() not in " ".join(pieces).lower():
                pieces.append(ca)
    if ascii_keep and len(ascii_keep) >= 3:
        pieces.append(ascii_keep)
    if len(pieces) == 1:
        pieces.append("expressive East Asian actors in dramatic modern urban palace lighting, crisp 35mm cinematography, fluid natural motion")
    else:
        pieces.append("35mm anamorphic film cinematography, rich warm golden highlights, natural skin texture, smooth filmic motion")

    final_en = strip_cjk(", ".join(pieces))
    return {"text_en": final_en, "source": "bilingual_fallback"}


# ------------------------------------------------------------------
# Multi-Stage Character Resolution
# ------------------------------------------------------------------
def extract_ref_image_rel(entry: Any) -> str:
    if isinstance(entry, str):
        return entry.strip()
    if isinstance(entry, dict):
        return str(entry.get("rel_path") or entry.get("path") or "").strip()
    return ""


def resolve_character_stage(
    char: Dict[str, Any],
    episode_id: str,
    timestamp_sec: float,
) -> Dict[str, Any]:
    """Resolve the active appearance stage for a character at (episode_id, timestamp_sec).

    Precedence rules:
    1. Exact `episode_id` match beats wildcard `"*"` (or empty/None).
    2. Among intervals `[start_sec, end_sec)` matching `timestamp_sec`:
       - Later `start_sec` wins over earlier `start_sec`.
       - Narrower finite interval beats open-ended or wider interval at the same `start_sec`.
    3. Graceful fallback if `timestamp_sec` falls outside all stage windows.
    """
    t = max(0.0, float(timestamp_sec or 0.0))
    ep = str(episode_id or "").strip()
    stages = list(char.get("stages") or [])
    if not stages:
        anchor = str(char.get("visual_anchor") or "").strip()
        return {
            "stage_id": f"{char.get('id', 'char')}_default",
            "label": "默认造型",
            "episode_id": "*",
            "start_sec": 0.0,
            "end_sec": None,
            "visual_prompt": char.get("role") or char.get("name") or "",
            "visual_prompt_en": strip_cjk(anchor) or "East Asian drama character, realistic film lighting",
            "ref_images": [],
        }

    matched: List[Tuple[Tuple[int, float, int, float, int], Dict[str, Any]]] = []
    ep_candidates: List[Tuple[int, float, int, Dict[str, Any]]] = []

    for idx, st in enumerate(stages):
        st_ep = str(st.get("episode_id") if st.get("episode_id") is not None else "*").strip()
        if st_ep == ep and ep != "":
            ep_rank = 2
        elif st_ep in ("*", ""):
            ep_rank = 1
        else:
            continue

        start = float(st.get("start_sec") if st.get("start_sec") not in (None, "") else 0.0)
        raw_end = st.get("end_sec")
        has_end = 1 if (raw_end not in (None, "")) else 0
        end = float(raw_end) if has_end else float("inf")

        ep_candidates.append((ep_rank, start, idx, st))

        if start - 1e-6 <= t and (not has_end or t < end - 1e-6):
            span = max(0.0, end - start) if has_end else 0.0
            key = (ep_rank, start, has_end, -span if has_end else 0.0, idx)
            matched.append((key, st))

    if matched:
        matched.sort(key=lambda pair: pair[0], reverse=True)
        return matched[0][1]

    if ep_candidates:
        # Prefer matching episode with latest start_sec <= t; else earliest stage in matching episode
        prior = [c for c in ep_candidates if c[1] <= t + 1e-6]
        if prior:
            prior.sort(key=lambda c: (c[0], c[1], c[2]), reverse=True)
            return prior[0][3]
        ep_candidates.sort(key=lambda c: (c[0], -c[1], c[2]), reverse=True)
        return ep_candidates[0][3]

    return stages[0]


DEFAULT_TIMELINE_SETTINGS: Dict[str, Any] = {
    "lead_in_sec": 0.18,
    "gap_sec": 0.22,
    "tail_sec": 0.22,
    "prevent_overlap": True,
    "auto_fit_shots": True,
    "auto_frames_from_audio": True,
    "auto_ripple_on_regen": True,
    "custom_layout_active": False,
}

VIDEO_ENGINES: Tuple[str, ...] = ("llmoo", "comfyui", "minimax_h3")
VIDEO_ENGINE_META: Dict[str, Dict[str, str]] = {
    "llmoo": {"id": "llmoo", "name": "llmoo", "label": "⚡ llmoo (C++ 原生)"},
    "comfyui": {"id": "comfyui", "name": "PyTorch / ComfyUI", "label": "🐍 PyTorch / ComfyUI"},
    "minimax_h3": {"id": "minimax_h3", "name": "MiniMax H3 (BF16 满血版)", "label": "🎬 MiniMax H3 (BF16 满血版)"},
}
ENGINE_SEG_KEYS: Tuple[str, ...] = (
    "status",
    "actual_duration_sec",
    "video_rel",
    "head_lat_rel",
    "tail_lat_rel",
    "head_thumb_rel",
    "tail_thumb_rel",
    "thumb_rel",
    "merged_start_sec",
    "merged_end_sec",
    "merged_duration_sec",
    "merged_export_mp4_rel",
    "slice_deleted",
    "last_ref_images",
    "last_resolved_stages",
    "last_continuity_applied",
    "continuity_from_prev",
    "frame_boundary_from_prev",
    "video_metrics",
    "h3_runtime_stats",
    "generation_ms",
    "engine_sha",
    "last_mode",
    "updated_at",
    "error",
)


def auto_detect_comfyui_python(explicit: str = "") -> str:
    cands = [
        explicit,
        os.environ.get("DRAGON_COMFY_PYTHON", ""),
        "/home/sream/miniconda3/envs/minimax_h3_video/bin/python",
    ]
    for c in cands:
        if c:
            p = Path(os.path.expanduser(c))
            if p.is_file() and os.access(p, os.X_OK):
                return str(p)
    return ""


def auto_detect_minimax_h3_python(explicit: str = "") -> str:
    cands = [
        explicit,
        os.environ.get("DRAGON_H3_PYTHON", ""),
        os.environ.get("DRAGON_COMFY_PYTHON", ""),
        sys.executable,
        "/opt/homebrew/Caskroom/miniconda/base/bin/python3",
        "/home/sream/miniconda3/envs/minimax_h3_video/bin/python",
    ]
    for c in cands:
        if c:
            p = Path(os.path.expanduser(c))
            if p.is_file() and os.access(p, os.X_OK):
                return str(p)
    return shutil.which("python3") or ""


def auto_detect_minimax_h3_models(models_dir: Path) -> Dict[str, str]:
    """Discover Full-Blooded BF16 MiniMax H3 weights (51.5GB Qwen3-VL-32B + 66.3GB 33B DiT + VAEs + Turbo LoRA)."""
    found: Dict[str, str] = {
        "dit": "",
        "text_encoder": "",
        "video_vae": "",
        "audio_vae": "",
        "turbo_lora": "",
    }
    roots = [
        Path(os.path.expanduser(os.environ.get("DRAGON_H3_MODELS_DIR", ""))) if os.environ.get("DRAGON_H3_MODELS_DIR") else None,
        models_dir / "minimax-h3",
        models_dir,
        Path("/Users/suremoon/workspace/llmoo/models/minimax-h3"),
        Path.home() / "workspace" / "llmoo" / "models" / "minimax-h3",
        Path.home() / "workspace" / "minimax-h3-video" / "ComfyUI" / "models",
    ]
    spec = {
        "dit": [
            "diffusion_models/minimax_h3_fl2va_bf16.safetensors",
            "minimax_h3_fl2va_bf16.safetensors",
            "diffusion_models/minimax_h3_fl2va_pruned_bf16.safetensors",
        ],
        "text_encoder": [
            "text_encoders/qwen3vl_32b_minimax_h3_bf16.safetensors",
            "qwen3vl_32b_minimax_h3_bf16.safetensors",
        ],
        "video_vae": [
            "vae/minimax_h3_video_vae_fp16.safetensors",
            "minimax_h3_video_vae_fp16.safetensors",
            "vae/minimax_h3_video_vae_int8_convrot.safetensors",
        ],
        "audio_vae": [
            "vae/minimax_h3_audio_vae_fp32.safetensors",
            "minimax_h3_audio_vae_fp32.safetensors",
        ],
        "turbo_lora": [
            "loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors",
            "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors",
            "loras/minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors",
            "minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors",
        ],
    }
    for key, rels in spec.items():
        for r in roots:
            if r is None or not r.is_dir():
                continue
            for rel in rels:
                cand = r / rel
                if cand.is_file() and cand.stat().st_size > 1024:
                    found[key] = str(cand.resolve())
                    break
            if found[key]:
                break
    return found


def auto_detect_comfyui_dir(explicit: str = "") -> str:
    cands = [
        explicit,
        os.environ.get("DRAGON_COMFY_DIR", ""),
        "~/workspace/minimax-h3-video/ComfyUI",
    ]
    for c in cands:
        if c:
            p = Path(os.path.expanduser(c))
            if p.is_dir():
                return str(p)
    return ""


class DragonStudioEngine:
    """Thread-safe controller for multi-episode Dragon Studio state, multi-stage characters,
    llmoo & ComfyUI dual-engine inference, workspace temp cleanup + timestamp restoration, and engine hot-reload."""

    def __init__(
        self,
        studio_root: Path,
        preset_path: Path,
        llmoo_bin: str = "",
        models_dir: str = "",
        backend: str = "",
        enable_idle_translator: bool = True,
        idle_translator_poll_sec: float = 0.5,
        comfyui_python: str = "",
        comfyui_dir: str = "",
        comfyui_worker_script: str = "",
        minimax_h3_python: str = "",
        minimax_h3_worker_script: str = "",
    ) -> None:
        self.studio_root = studio_root.resolve()
        self.preset_path = preset_path.resolve()
        self.models_dir = Path(os.path.expanduser(models_dir or "~/models/llmoo_bench")).resolve()
        self.backend = backend or auto_detect_backend()
        self.llmoo_bin = auto_detect_llmoo_bin(llmoo_bin, self.studio_root)
        self.comfyui_python = auto_detect_comfyui_python(comfyui_python)
        self.comfyui_dir = auto_detect_comfyui_dir(comfyui_dir)
        self.comfyui_worker_script = str(
            Path(os.path.expanduser(comfyui_worker_script)).resolve()
            if comfyui_worker_script
            else (Path(__file__).resolve().parent / "comfyui_video_worker.py")
        )
        self.minimax_h3_python = auto_detect_minimax_h3_python(minimax_h3_python)
        self.minimax_h3_worker_script = str(
            Path(os.path.expanduser(minimax_h3_worker_script)).resolve()
            if minimax_h3_worker_script
            else (Path(__file__).resolve().parent / "minimax_h3_video_worker.py")
        )
        self.minimax_h3_models: Dict[str, str] = auto_detect_minimax_h3_models(self.models_dir)
        self.enable_idle_translator = enable_idle_translator
        self.idle_translator_poll_sec = max(0.05, float(idle_translator_poll_sec))

        self.runtime_dir = self.studio_root / "runtime"
        self.segments_dir = self.studio_root / "segments"
        self.audio_dir = self.studio_root / "audio"
        self.voices_dir = self.studio_root / "voices"
        self.characters_dir = self.studio_root / "characters"
        self.exports_dir = self.studio_root / "exports"
        self.comparisons_dir = self.studio_root / "comparisons"
        self.engine_dir = self.studio_root / "engine"
        for d in (
            self.runtime_dir,
            self.segments_dir,
            self.audio_dir,
            self.voices_dir,
            self.characters_dir,
            self.exports_dir,
            self.comparisons_dir,
            self.engine_dir / "bin",
            self.engine_dir / "history",
        ):
            d.mkdir(parents=True, exist_ok=True)

        self.state_file = self.runtime_dir / "state.json"
        self.swarm_status_file = self.runtime_dir / "swarm_live_status.json"

        self._lock = threading.RLock()
        self._proc_lock = threading.Lock()
        self._active_proc: Optional[subprocess.Popen] = None
        self._cancel_event = threading.Event()
        self._reload_interrupt_event = threading.Event()
        self._queue_cond = threading.Condition(self._lock)
        self._queued_jobs: List[Dict[str, Any]] = []
        self._current_job: Optional[Dict[str, Any]] = None
        self._task_seq: int = 0
        self._task_id_counter: int = 0
        self._last_gpu_job_end_ts: float = 0.0
        self._gpu_cache: Tuple[float, Dict[str, Any]] = (0.0, {})

        self.preset = json.loads(self.preset_path.read_text(encoding="utf-8"))
        self.capabilities: Dict[str, Any] = {}
        self.models: Dict[str, str] = {}
        self.state: Dict[str, Any] = {}

        self._load_or_init_state()
        self.probe_engine()
        self._reconcile_disk_assets()
        self._save_state()

        self._worker_thread = threading.Thread(target=self._worker_loop, name="dragon-studio-worker", daemon=True)
        self._worker_thread.start()

        self._translator_stop = threading.Event()
        self._translator_wake = threading.Event()
        self._translator_active_item: Optional[str] = None
        self._translator_thread: Optional[threading.Thread] = None
        if self.enable_idle_translator:
            self._translator_thread = threading.Thread(
                target=self._idle_translator_loop,
                name="dragon-studio-idle-translator",
                daemon=True,
            )
            self._translator_thread.start()

        pending_resume = self.state.get("pending_resume_job")
        if isinstance(pending_resume, dict) and pending_resume.get("auto_resume"):
            self._append_event("engine", f"检测到上次未完成任务 ({pending_resume.get('type')})，自动断点续跑。")
            self.enqueue_job(pending_resume)

    def stop_idle_translator(self) -> None:
        self._translator_stop.set()
        self._translator_wake.set()

    # ------------------------------------------------------------------
    # Normalization, Dual-Engine Isolation & v1 -> v2 Migration
    # ------------------------------------------------------------------
    def _normalize_video_engine(self, eng: Optional[str] = None) -> str:
        raw = str(eng or self.state.get("active_video_engine") or "llmoo").strip().lower()
        if raw in ("minimax_h3", "minimax-h3", "minimax", "h3"):
            return "minimax_h3"
        if raw in ("pytorch", "torch", "comfy", "comfyui"):
            return "comfyui"
        if raw in ("llmoo", "native", "rocm", "mlx", "cuda", "cpu"):
            return "llmoo"
        if eng is not None and str(eng).strip() != "":
            raise ValueError(f"Unsupported video_engine: {eng!r} (expected 'llmoo', 'comfyui', or 'minimax_h3')")
        return "llmoo"

    def _active_video_engine_locked(self) -> str:
        eng = self._normalize_video_engine(self.state.get("active_video_engine"))
        self.state["active_video_engine"] = eng
        return eng

    def _ep_segments_rel_prefix(self, ep_id: str, video_engine: Optional[str] = None) -> str:
        eng = self._normalize_video_engine(video_engine)
        return f"segments/{ep_id}" if eng == "llmoo" else f"segments/{ep_id}/{eng}"

    def _ep_segments_dir(self, ep_id: str, video_engine: Optional[str] = None) -> Path:
        eng = self._normalize_video_engine(video_engine)
        d = (self.segments_dir / ep_id) if eng == "llmoo" else (self.segments_dir / ep_id / eng)
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _ep_audio_dir(self, ep_id: str) -> Path:
        d = self.audio_dir / ep_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _ep_export_mp4_rel(self, ep_id: str, video_engine: Optional[str] = None) -> str:
        eng = self._normalize_video_engine(video_engine)
        return f"exports/{ep_id}.mp4" if eng == "llmoo" else f"exports/{ep_id}_{eng}.mp4"

    def _ep_export_srt_rel(self, ep_id: str, video_engine: Optional[str] = None) -> str:
        eng = self._normalize_video_engine(video_engine)
        return f"exports/{ep_id}.srt" if eng == "llmoo" else f"exports/{ep_id}_{eng}.srt"

    def _ep_export_mp4(self, ep_id: str, video_engine: Optional[str] = None) -> Path:
        return self.studio_root / self._ep_export_mp4_rel(ep_id, video_engine)

    def _ep_export_srt(self, ep_id: str, video_engine: Optional[str] = None) -> Path:
        return self.studio_root / self._ep_export_srt_rel(ep_id, video_engine)

    def _default_seg_engine_state(self, ep_id: str, seg_id: str, eng: str) -> Dict[str, Any]:
        pfx = self._ep_segments_rel_prefix(ep_id, eng)
        return {
            "status": "pending",
            "actual_duration_sec": None,
            "video_rel": f"{pfx}/{seg_id}.mp4",
            "head_lat_rel": f"{pfx}/{seg_id}.head.lat",
            "tail_lat_rel": f"{pfx}/{seg_id}.tail.lat",
            "head_thumb_rel": f"{pfx}/{seg_id}_head.png",
            "tail_thumb_rel": f"{pfx}/{seg_id}_tail.png",
            "thumb_rel": f"{pfx}/{seg_id}.thumb.jpg",
            "merged_start_sec": None,
            "merged_end_sec": None,
            "merged_duration_sec": None,
            "merged_export_mp4_rel": "",
            "slice_deleted": False,
            "last_ref_images": [],
            "last_resolved_stages": [],
            "last_continuity_applied": {},
            "continuity_from_prev": {},
            "frame_boundary_from_prev": {},
            "video_metrics": {},
            "h3_runtime_stats": {},
            "generation_ms": 0.0,
            "engine_sha": "",
            "last_mode": "sequential",
            "updated_at": "",
            "error": "",
        }

    def _default_ep_export_state(self) -> Dict[str, Any]:
        return {"status": "idle", "mp4_rel": "", "srt_rel": "", "updated_at": "", "size_bytes": 0, "duration_sec": 0.0}

    def _ensure_segment_engine_states(self, seg: Dict[str, Any], ep_id: str) -> None:
        seg_id = str(seg["id"])
        es = seg.setdefault("engine_states", {})
        for eng in VIDEO_ENGINES:
            base = self._default_seg_engine_state(ep_id, seg_id, eng)
            if eng not in es or not isinstance(es[eng], dict):
                if eng == "llmoo":
                    # Seed llmoo engine state from legacy top-level segment fields
                    for k in ENGINE_SEG_KEYS:
                        if k in seg:
                            base[k] = copy.deepcopy(seg[k])
                es[eng] = base
            else:
                cur = es[eng]
                for k, v in base.items():
                    cur.setdefault(k, copy.deepcopy(v))
                # Always keep canonical engine-scoped paths
                for pk in ("video_rel", "head_lat_rel", "tail_lat_rel", "head_thumb_rel", "tail_thumb_rel", "thumb_rel"):
                    cur[pk] = base[pk]

    def _commit_episode_engine_locked(self, ep: Dict[str, Any], eng: Optional[str] = None) -> None:
        e = self._normalize_video_engine(eng)
        ep_id = ep["id"]
        ep.setdefault("engine_exports", {})[e] = copy.deepcopy(ep.get("export") or self._default_ep_export_state())
        ep.setdefault("engine_workspace_cleaned", {})[e] = bool(ep.get("workspace_cleaned", False))
        ep.setdefault("engine_cleaned_at", {})[e] = str(ep.get("cleaned_at", ""))
        for seg in ep["segments"]:
            self._ensure_segment_engine_states(seg, ep_id)
            st = seg["engine_states"][e]
            for k in ENGINE_SEG_KEYS:
                if k in seg:
                    st[k] = copy.deepcopy(seg[k])

    def _project_episode_engine_locked(self, ep: Dict[str, Any], eng: Optional[str] = None) -> None:
        e = self._normalize_video_engine(eng)
        ep_id = ep["id"]
        exp_map = ep.setdefault("engine_exports", {})
        clean_map = ep.setdefault("engine_workspace_cleaned", {})
        clean_at_map = ep.setdefault("engine_cleaned_at", {})
        for k_eng in VIDEO_ENGINES:
            exp_map.setdefault(k_eng, copy.deepcopy(ep["export"]) if (k_eng == "llmoo" and ep.get("export")) else self._default_ep_export_state())
            clean_map.setdefault(k_eng, bool(ep.get("workspace_cleaned", False)) if k_eng == "llmoo" else False)
            clean_at_map.setdefault(k_eng, str(ep.get("cleaned_at", "")) if k_eng == "llmoo" else "")
        ep["export"] = copy.deepcopy(exp_map[e])
        ep["workspace_cleaned"] = bool(clean_map[e])
        ep["cleaned_at"] = str(clean_at_map[e])
        for seg in ep["segments"]:
            self._ensure_segment_engine_states(seg, ep_id)
            st = seg["engine_states"][e]
            for k in ENGINE_SEG_KEYS:
                seg[k] = copy.deepcopy(st[k])

    def _update_seg_engine_fields_locked(
        self,
        seg: Dict[str, Any],
        ep_id: str,
        eng: str,
        updates: Dict[str, Any],
    ) -> None:
        e = self._normalize_video_engine(eng)
        self._ensure_segment_engine_states(seg, ep_id)
        st = seg["engine_states"][e]
        for k, v in updates.items():
            st[k] = copy.deepcopy(v)
        if e == self._active_video_engine_locked():
            for k, v in updates.items():
                seg[k] = copy.deepcopy(v)

    def _compute_engine_summaries_locked(self, ep: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
        out: Dict[str, Dict[str, Any]] = {}
        ep_id = ep["id"]
        total = len(ep["segments"])
        for eng in VIDEO_ENGINES:
            ready = 0
            cleaned = 0
            for seg in ep["segments"]:
                self._ensure_segment_engine_states(seg, ep_id)
                st = seg["engine_states"][eng]
                if st.get("status") == "ready":
                    ready += 1
                if st.get("slice_deleted"):
                    cleaned += 1
            exp_mp4 = self._ep_export_mp4(ep_id, eng)
            exp_ready = exp_mp4.is_file() and exp_mp4.stat().st_size > 1024
            out[eng] = {
                "engine": eng,
                "label": VIDEO_ENGINE_META[eng]["label"],
                "segments_ready": ready,
                "segments_cleaned": cleaned,
                "segments_total": total,
                "export_ready": exp_ready,
                "workspace_cleaned": cleaned > 0,
            }
        return out

    def _normalize_ref_image(self, entry: Any, idx: int) -> Dict[str, Any]:
        if isinstance(entry, str):
            rel = entry.strip()
            return {
                "id": f"ref_{idx + 1}_{file_sha256_short(self.studio_root / rel) or idx}",
                "rel_path": rel,
                "filename": Path(rel).name,
                "is_primary": idx == 0,
                "source": "upload",
                "created_at": now_iso(),
            }
        item = copy.deepcopy(entry) if isinstance(entry, dict) else {}
        rel = str(item.get("rel_path") or item.get("path") or "").strip()
        item.setdefault("id", f"ref_{idx + 1}")
        item["rel_path"] = rel
        item.setdefault("filename", Path(rel).name if rel else f"ref_{idx + 1}.png")
        item["is_primary"] = bool(item.get("is_primary", idx == 0))
        item.setdefault("source", "upload")
        item.setdefault("created_at", now_iso())
        return item

    def _normalize_stage(self, raw_st: Dict[str, Any], cid: str, idx: int) -> Dict[str, Any]:
        st = copy.deepcopy(raw_st)
        sid = str(st.get("stage_id") or f"{cid}_stage_{idx + 1}").strip()
        st["stage_id"] = sid
        st["label"] = str(st.get("label") or f"Stage {idx + 1}").strip()
        ep_id = st.get("episode_id")
        st["episode_id"] = "*" if ep_id in (None, "") else str(ep_id).strip()
        st["start_sec"] = max(0.0, float(st.get("start_sec") if st.get("start_sec") not in (None, "") else 0.0))
        raw_end = st.get("end_sec")
        st["end_sec"] = None if raw_end in (None, "") else max(st["start_sec"], float(raw_end))
        st["visual_prompt"] = str(st.get("visual_prompt") or "").strip()
        vp_en = str(st.get("visual_prompt_en") or "").strip()
        zh_sha = prompt_sha1(st["visual_prompt"])
        if vp_en and not contains_cjk(vp_en):
            st["visual_prompt_en"] = vp_en
            st.setdefault("translated_from_sha1", zh_sha)
            st.setdefault("translation_dirty", st["translated_from_sha1"] != zh_sha)
        else:
            st["visual_prompt_en"] = vp_en
            st.setdefault("translated_from_sha1", "")
            st["translation_dirty"] = bool(st["visual_prompt"])
        st["translation_status"] = "dirty" if st.get("translation_dirty") else "ready"
        refs = [self._normalize_ref_image(r, i) for i, r in enumerate(st.get("ref_images") or []) if extract_ref_image_rel(r)]
        if refs and not any(r.get("is_primary") for r in refs):
            refs[0]["is_primary"] = True
        st["ref_images"] = refs
        return st

    def _normalize_character(self, raw_ch: Dict[str, Any]) -> Dict[str, Any]:
        ch = copy.deepcopy(raw_ch)
        cid = str(ch["id"]).strip()
        ch["id"] = cid
        ch.setdefault("name", cid)
        ch.setdefault("role", "角色")
        ch.setdefault("color", "#f59e0b")
        ch.setdefault("visual_anchor", "")
        ch.setdefault("preset_id", "")
        ch.setdefault("voice_prompt", "")
        ch.setdefault("temperature", 0.35)
        ch.setdefault("seed", 1100)
        ch.setdefault("voice_source", "preset")
        ch.setdefault("profile_rel", f"voices/{cid}/profile.json")
        ch.setdefault("ref_wav_rel", "")
        ch.setdefault("preview_wav_rel", f"voices/{cid}/preview.wav")
        ch.setdefault("profile_locked", False)
        ch.setdefault("updated_at", "")

        raw_stages = ch.get("stages")
        if not raw_stages:
            raw_stages = [
                {
                    "stage_id": f"{cid}_a1",
                    "label": "Stage A1 · 默认造型",
                    "episode_id": "*",
                    "start_sec": 0.0,
                    "end_sec": None,
                    "visual_prompt": ch.get("role") or ch.get("name") or "",
                    "visual_prompt_en": strip_cjk(ch.get("visual_anchor") or ""),
                    "ref_images": [],
                }
            ]
        ch["stages"] = [self._normalize_stage(s, cid, i) for i, s in enumerate(raw_stages)]
        if not ch.get("visual_anchor") and ch["stages"]:
            ch["visual_anchor"] = ch["stages"][0].get("visual_prompt_en", "")
        return ch

    def _normalize_segment(self, raw_seg: Dict[str, Any], ep_id: str, idx_fallback: int) -> Dict[str, Any]:
        item = copy.deepcopy(raw_seg)
        idx = int(item.get("idx") or idx_fallback)
        seg_id = str(item.get("id") or f"seg_{idx:02d}")
        fps = int(item.get("fps") or self.preset.get("video_defaults", {}).get("fps", 10) or 10)
        frames = int(item.get("frames") or 33)
        est_dur = round(frames / float(max(1, fps)), 4)

        vp_zh = str(item.get("visual_prompt") or item.get("scene_zh") or "").strip()
        vp_en = str(item.get("visual_prompt_en") or item.get("prompt") or "").strip()
        zh_sha = prompt_sha1(vp_zh)

        item["idx"] = idx
        item["id"] = seg_id
        item["fps"] = fps
        item["frames"] = frames
        item.setdefault("steps", int(self.preset.get("video_defaults", {}).get("steps", 20)))
        item.setdefault("seed", 7900 + idx)
        item.setdefault("title", f"镜头 {idx:02d}")
        item["scene_zh"] = vp_zh
        item["visual_prompt"] = vp_zh
        item["visual_prompt_en"] = vp_en
        item["prompt"] = vp_en
        if vp_en and not contains_cjk(vp_en):
            item.setdefault("translated_from_sha1", zh_sha)
            item.setdefault("translation_dirty", item["translated_from_sha1"] != zh_sha)
        else:
            item.setdefault("translated_from_sha1", "")
            item["translation_dirty"] = bool(vp_zh)
        item["translation_status"] = "dirty" if item.get("translation_dirty") else "ready"
        item.setdefault("scene_group", "qingyun_peak" if (ep_id == "ep_01" and idx == 1) else ("su_hall" if ep_id == "ep_01" else f"{ep_id}_scene_1"))
        item.setdefault("continuity_mode", "ref_only" if idx == 1 else "keep_ends")
        item.setdefault("characters", [])
        item.setdefault("chunk_prompts", [])
        item.setdefault("status", "pending")
        item.setdefault("duration_sec", est_dur)
        item.setdefault("actual_duration_sec", None)
        item["video_rel"] = f"segments/{ep_id}/{seg_id}.mp4"
        item["head_lat_rel"] = f"segments/{ep_id}/{seg_id}.head.lat"
        item["tail_lat_rel"] = f"segments/{ep_id}/{seg_id}.tail.lat"
        item["head_thumb_rel"] = f"segments/{ep_id}/{seg_id}_head.png"
        item["tail_thumb_rel"] = f"segments/{ep_id}/{seg_id}_tail.png"
        item["thumb_rel"] = f"segments/{ep_id}/{seg_id}.thumb.jpg"
        item.setdefault("merged_start_sec", None)
        item.setdefault("merged_end_sec", None)
        item.setdefault("merged_duration_sec", None)
        item.setdefault("merged_export_mp4_rel", "")
        item.setdefault("slice_deleted", False)
        item.setdefault("last_ref_images", [])
        item.setdefault("last_resolved_stages", [])
        item.setdefault("last_continuity_applied", {})
        item.setdefault("continuity_from_prev", {})
        item.setdefault("frame_boundary_from_prev", {})
        item.setdefault("video_metrics", {})
        item.setdefault("generation_ms", 0.0)
        item.setdefault("engine_sha", "")
        item.setdefault("last_mode", "sequential")
        item.setdefault("updated_at", "")
        item.setdefault("error", "")
        self._ensure_segment_engine_states(item, ep_id)
        return item

    def _normalize_dialogue(self, raw_dl: Dict[str, Any], ep_id: str) -> Dict[str, Any]:
        dl = copy.deepcopy(raw_dl)
        lid = str(dl["id"])
        dl["id"] = lid
        dl["seg_idx"] = int(dl.get("seg_idx") or 1)
        dl.setdefault("seg_id", f"seg_{dl['seg_idx']:02d}")
        dl.setdefault("offset_sec", 0.2)
        dl.setdefault("character_id", "linxuan")
        dl.setdefault("emotion", "")
        dl.setdefault("temperature", 0.35)
        dl.setdefault("seed", 2000)
        dl.setdefault("text", "")
        dl.setdefault("status", "pending")
        dl["wav_rel"] = f"audio/{ep_id}/{lid}.wav"
        dl.setdefault("duration_sec", max(1.1, round(len(dl["text"]) / 6.2, 2)))
        dl.setdefault("actual_duration_sec", None)
        dl.setdefault("timing_locked", False)
        dl.setdefault("audio_metrics", {})
        dl.setdefault("generation_ms", 0.0)
        dl.setdefault("engine_sha", "")
        dl.setdefault("updated_at", "")
        dl.setdefault("error", "")
        return dl

    def _normalize_episode(self, raw_ep: Dict[str, Any], fallback_num: int) -> Dict[str, Any]:
        ep = copy.deepcopy(raw_ep)
        ep_id = str(ep.get("id") or f"ep_{fallback_num:02d}").strip()
        ep["id"] = ep_id
        ep["number"] = int(ep.get("number") or fallback_num)
        ep["title"] = str(ep.get("title") or f"第{ep['number']}集").strip()
        ep.setdefault("subtitle", "")
        ep["segments"] = [
            self._normalize_segment(s, ep_id, i + 1)
            for i, s in enumerate(ep.get("segments") or [])
        ]
        ep["dialogues"] = [
            self._normalize_dialogue(d, ep_id)
            for d in (ep.get("dialogues") or [])
        ]
        exp = ep.setdefault(
            "export",
            {"status": "idle", "mp4_rel": "", "srt_rel": "", "updated_at": "", "size_bytes": 0, "duration_sec": 0.0},
        )
        exp.setdefault("status", "idle")
        exp.setdefault("mp4_rel", "")
        exp.setdefault("srt_rel", "")
        exp.setdefault("updated_at", "")
        exp.setdefault("size_bytes", 0)
        ep.setdefault("total_duration_sec", 0.0)
        ep.setdefault("summary", {})
        ep.setdefault("workspace_cleaned", False)
        ep.setdefault("cleaned_at", "")
        ep.setdefault("engine_exports", {})
        ep.setdefault("engine_workspace_cleaned", {})
        ep.setdefault("engine_cleaned_at", {})
        for eng in VIDEO_ENGINES:
            ep["engine_exports"].setdefault(
                eng,
                copy.deepcopy(ep["export"]) if eng == "llmoo" else self._default_ep_export_state(),
            )
            ep["engine_workspace_cleaned"].setdefault(
                eng,
                bool(ep.get("workspace_cleaned", False)) if eng == "llmoo" else False,
            )
            ep["engine_cleaned_at"].setdefault(
                eng,
                str(ep.get("cleaned_at", "")) if eng == "llmoo" else "",
            )
        ep.setdefault("created_at", now_iso())
        ep.setdefault("updated_at", now_iso())
        return ep

    def _migrate_v1_disk_assets_to_ep01(self) -> None:
        """Move legacy v1 flat segments/seg_* and audio/line_* files into segments/ep_01 and audio/ep_01."""
        ep_seg_dir = self._ep_segments_dir("ep_01")
        for p in list(self.segments_dir.iterdir()):
            if p.is_file() and p.name.startswith("seg_"):
                dst = ep_seg_dir / p.name
                if not dst.exists():
                    shutil.move(str(p), str(dst))
        ep_aud_dir = self._ep_audio_dir("ep_01")
        for p in list(self.audio_dir.iterdir()):
            if p.is_file() and p.suffix.lower() == ".wav":
                dst = ep_aud_dir / p.name
                if not dst.exists():
                    shutil.move(str(p), str(dst))
        legacy_mp4 = self.exports_dir / "dragon_king_18shots.mp4"
        ep1_mp4 = self._ep_export_mp4("ep_01")
        if legacy_mp4.is_file() and not ep1_mp4.exists():
            shutil.move(str(legacy_mp4), str(ep1_mp4))
        legacy_srt = self.exports_dir / "dragon_king_18shots.srt"
        ep1_srt = self._ep_export_srt("ep_01")
        if legacy_srt.is_file() and not ep1_srt.exists():
            shutil.move(str(legacy_srt), str(ep1_srt))

    def _build_preset_episodes(self) -> List[Dict[str, Any]]:
        preset_eps = self.preset.get("episodes")
        episodes: List[Dict[str, Any]] = []
        if isinstance(preset_eps, list) and preset_eps:
            for i, raw_ep in enumerate(preset_eps):
                ep_data = copy.deepcopy(raw_ep)
                if ep_data.pop("use_root_storyboard", False):
                    ep_data["segments"] = copy.deepcopy(self.preset.get("segments") or [])
                    ep_data["dialogues"] = copy.deepcopy(self.preset.get("dialogues") or [])
                episodes.append(self._normalize_episode(ep_data, i + 1))
        else:
            episodes.append(
                self._normalize_episode(
                    {
                        "id": "ep_01",
                        "number": 1,
                        "title": f"第1集：{self.preset.get('title', '短剧')}",
                        "subtitle": self.preset.get("subtitle", ""),
                        "segments": copy.deepcopy(self.preset.get("segments") or []),
                        "dialogues": copy.deepcopy(self.preset.get("dialogues") or []),
                    },
                    1,
                )
            )
        return episodes

    def _load_or_init_state(self) -> None:
        if self.state_file.is_file():
            try:
                loaded = json.loads(self.state_file.read_text(encoding="utf-8"))
                if isinstance(loaded, dict) and loaded.get("project_id") == self.preset.get("project_id"):
                    # Automatic v1 -> v2 schema migration
                    if not isinstance(loaded.get("episodes"), list) or not loaded.get("episodes"):
                        self._migrate_v1_disk_assets_to_ep01()
                        ep1_exp = copy.deepcopy(loaded.get("export") or {"status": "idle"})
                        if ep1_exp.get("mp4_rel") == "exports/dragon_king_18shots.mp4":
                            ep1_exp["mp4_rel"] = "exports/ep_01.mp4"
                        if ep1_exp.get("srt_rel") == "exports/dragon_king_18shots.srt":
                            ep1_exp["srt_rel"] = "exports/ep_01.srt"
                        ep1 = self._normalize_episode(
                            {
                                "id": "ep_01",
                                "number": 1,
                                "title": f"第1集：{loaded.get('title', self.preset.get('title', ''))}",
                                "subtitle": loaded.get("subtitle", ""),
                                "segments": loaded.get("segments") or [],
                                "dialogues": loaded.get("dialogues") or [],
                                "export": ep1_exp,
                            },
                            1,
                        )
                        loaded["episodes"] = [ep1]
                        loaded["active_episode_id"] = "ep_01"
                        loaded["schema_version"] = 2
                    else:
                        loaded["episodes"] = [
                            self._normalize_episode(ep, i + 1)
                            for i, ep in enumerate(loaded["episodes"])
                        ]
                        loaded["schema_version"] = 2

                    # Normalize characters & enrich preset multi-stages if missing
                    preset_char_map = {c["id"]: c for c in self.preset.get("characters") or []}
                    norm_chars: List[Dict[str, Any]] = []
                    for c in loaded.get("characters") or []:
                        if not c.get("stages") and c.get("id") in preset_char_map and preset_char_map[c["id"]].get("stages"):
                            c = copy.deepcopy(c)
                            c["stages"] = copy.deepcopy(preset_char_map[c["id"]]["stages"])
                        norm_chars.append(self._normalize_character(c))
                    loaded["characters"] = norm_chars

                    loaded.setdefault("engine_reload_history", [])
                    loaded.setdefault("gacha_cards", [])
                    loaded.setdefault("events", [])
                    loaded.setdefault("tasks", [])
                    loaded.setdefault("job", {"status": "idle", "progress": 0.0})
                    loaded.setdefault("voice_presets", copy.deepcopy(self.preset["voice_presets"]))
                    ts = loaded.setdefault("timeline_settings", copy.deepcopy(DEFAULT_TIMELINE_SETTINGS))
                    for k, v in DEFAULT_TIMELINE_SETTINGS.items():
                        ts.setdefault(k, v)
                    ep_ids = {ep["id"] for ep in loaded["episodes"]}
                    if loaded.get("active_episode_id") not in ep_ids:
                        loaded["active_episode_id"] = loaded["episodes"][0]["id"]
                    active_eng = str(loaded.get("active_video_engine") or "llmoo").strip().lower()
                    if active_eng not in VIDEO_ENGINES:
                        active_eng = "llmoo"
                    loaded["active_video_engine"] = active_eng

                    self.state = loaded
                    self._init_tasks_after_load_locked()
                    for ep in self.state["episodes"]:
                        self._project_episode_engine_locked(ep, active_eng)
                    self._sync_active_episode_mirrors_locked()
                    return
            except Exception:
                pass

        characters = [self._normalize_character(c) for c in self.preset["characters"]]
        episodes = self._build_preset_episodes()
        pref_eng_raw = str(self.preset.get("video_defaults", {}).get("preferred_video_engine") or "llmoo").strip().lower()
        init_eng = pref_eng_raw if pref_eng_raw in VIDEO_ENGINES else "llmoo"

        self.state = {
            "schema_version": 2,
            "project_id": self.preset["project_id"],
            "title": self.preset["title"],
            "subtitle": self.preset["subtitle"],
            "global_style_prompt": self.preset["global_style_prompt"],
            "negative_prompt": self.preset["negative_prompt"],
            "video_defaults": copy.deepcopy(self.preset["video_defaults"]),
            "timeline_settings": copy.deepcopy(DEFAULT_TIMELINE_SETTINGS),
            "voice_presets": copy.deepcopy(self.preset["voice_presets"]),
            "characters": characters,
            "active_episode_id": episodes[0]["id"],
            "active_video_engine": init_eng,
            "episodes": episodes,
            "gacha_cards": [],
            "engine": {},
            "engine_reload_history": [],
            "tasks": [],
            "job": {"status": "idle", "type": "", "progress": 0.0, "detail": "待命中"},
            "pending_resume_job": None,
            "events": [],
            "updated_at": now_iso(),
        }
        self._init_tasks_after_load_locked()
        for ep in self.state["episodes"]:
            self._project_episode_engine_locked(ep, init_eng)
            self._recompute_timeline(ep["id"])
        self._sync_active_episode_mirrors_locked()

    def _get_episode_locked(self, ep_id: Optional[str] = None) -> Dict[str, Any]:
        target = ep_id or self.state.get("active_episode_id")
        for ep in self.state.get("episodes") or []:
            if ep["id"] == target:
                return ep
        if ep_id is not None:
            raise KeyError(f"Unknown episode id: {ep_id}")
        if self.state.get("episodes"):
            self.state["active_episode_id"] = self.state["episodes"][0]["id"]
            return self.state["episodes"][0]
        raise KeyError("No episodes available")

    def _compute_disk_stats_locked(self, ep_id: str, video_engine: Optional[str] = None) -> Dict[str, Any]:
        ep = self._get_episode_locked(ep_id)
        eng = self._normalize_video_engine(video_engine)
        seg_dir = (self.segments_dir / ep_id) if eng == "llmoo" else (self.segments_dir / ep_id / eng)
        aud_dir = self.audio_dir / ep_id
        loose_files = 0
        loose_bytes = 0
        if seg_dir.is_dir():
            for p in seg_dir.iterdir():
                try:
                    if p.is_file():
                        st = p.stat()
                        loose_files += 1
                        loose_bytes += st.st_size
                except OSError:
                    continue
        audio_bytes = 0
        if aud_dir.is_dir():
            for p in aud_dir.iterdir():
                try:
                    if p.is_file():
                        audio_bytes += p.stat().st_size
                except OSError:
                    continue
        exp_mp4 = self._ep_export_mp4(ep_id, eng)
        export_bytes = exp_mp4.stat().st_size if exp_mp4.is_file() else 0
        cleaned_slices = 0
        restorable_slices = 0
        for s in ep["segments"]:
            self._ensure_segment_engine_states(s, ep_id)
            sst = s["engine_states"][eng]
            if sst.get("slice_deleted"):
                cleaned_slices += 1
                if sst.get("merged_start_sec") is not None and sst.get("merged_end_sec") is not None:
                    restorable_slices += 1
        return {
            "episode_id": ep_id,
            "video_engine": eng,
            "loose_files": loose_files,
            "loose_bytes": loose_bytes,
            "audio_bytes": audio_bytes,
            "export_bytes": export_bytes,
            "total_bytes": loose_bytes + audio_bytes + export_bytes,
            "cleaned_slices": cleaned_slices,
            "restorable_slices": restorable_slices,
            "total_slices": len(ep["segments"]),
            "export_ready": exp_mp4.is_file() and exp_mp4.stat().st_size > 1024,
            "can_clean": (exp_mp4.is_file() and exp_mp4.stat().st_size > 1024 and loose_files > 0),
            "can_restore": (exp_mp4.is_file() and exp_mp4.stat().st_size > 1024 and restorable_slices > 0),
        }

    def _sync_active_episode_mirrors_locked(self) -> None:
        """Keep top-level `segments`, `dialogues`, `export`, `total_duration_sec`, `summary`
        pointing to the active episode & active video engine for seamless backward compatibility."""
        ep = self._get_episode_locked()
        eng = self._active_video_engine_locked()
        self.state["active_episode_id"] = ep["id"]
        self.state["active_video_engine"] = eng
        ep["engine_summaries"] = self._compute_engine_summaries_locked(ep)
        comfy_ok = bool(self.comfyui_python and self.comfyui_dir and Path(self.comfyui_worker_script).is_file())
        llmoo_ok = bool(self.capabilities.get("exists") and self.capabilities.get("has_video"))
        h3_m = self.minimax_h3_models or {}
        h3_ok = bool(
            self.minimax_h3_python
            and self.comfyui_dir
            and Path(self.minimax_h3_worker_script).is_file()
            and h3_m.get("dit")
            and h3_m.get("text_encoder")
            and h3_m.get("video_vae")
            and h3_m.get("audio_vae")
        )
        self.state["video_engines"] = [
            {
                "id": "llmoo",
                "name": VIDEO_ENGINE_META["llmoo"]["name"],
                "label": VIDEO_ENGINE_META["llmoo"]["label"],
                "available": llmoo_ok,
                "active": eng == "llmoo",
                **ep["engine_summaries"]["llmoo"],
            },
            {
                "id": "comfyui",
                "name": VIDEO_ENGINE_META["comfyui"]["name"],
                "label": VIDEO_ENGINE_META["comfyui"]["label"],
                "available": comfy_ok,
                "active": eng == "comfyui",
                **ep["engine_summaries"]["comfyui"],
            },
            {
                "id": "minimax_h3",
                "name": VIDEO_ENGINE_META["minimax_h3"]["name"],
                "label": VIDEO_ENGINE_META["minimax_h3"]["label"],
                "available": h3_ok,
                "active": eng == "minimax_h3",
                **ep["engine_summaries"]["minimax_h3"],
            },
        ]
        self.state["segments"] = ep["segments"]
        self.state["dialogues"] = ep["dialogues"]
        self.state["export"] = ep["export"]
        self.state["total_duration_sec"] = ep["total_duration_sec"]
        self.state["summary"] = ep["summary"]
        self.state["workspace_disk"] = self._compute_disk_stats_locked(ep["id"], eng)

    def _save_state(self) -> None:
        with self._lock:
            self._sync_active_episode_mirrors_locked()
            self.state["updated_at"] = now_iso()
            atomic_write_json(self.state_file, self.state)

    def _append_event(self, kind: str, message: str) -> None:
        with self._lock:
            ev = self.state.setdefault("events", [])
            ev.append({"time": now_iso(), "kind": kind, "message": message})
            if len(ev) > 160:
                del ev[:-160]

    def _is_distilled_video_model(self) -> bool:
        dit_name = Path(self.models.get("video_dit") or "").name.lower()
        return ("distilled" in dit_name) or ("0.9.5" in dit_name)

    def _recompute_timeline(self, ep_id: Optional[str] = None) -> None:
        """Compute exact cumulative global start/end timestamps for an episode's shots and dialogues."""
        with self._lock:
            ep = self._get_episode_locked(ep_id)
            ts = self.state.setdefault("timeline_settings", copy.deepcopy(DEFAULT_TIMELINE_SETTINGS))
            for k, v in DEFAULT_TIMELINE_SETTINGS.items():
                ts.setdefault(k, v)
            lead_in = max(0.0, float(ts.get("lead_in_sec", 0.18)))
            gap_sec = max(0.0, float(ts.get("gap_sec", 0.22)))
            tail_sec = max(0.0, float(ts.get("tail_sec", 0.22)))
            auto_fit = bool(ts.get("auto_fit_shots", True))
            custom_active = bool(ts.get("custom_layout_active", False)) or any(
                bool(d.get("timing_locked")) for d in ep["dialogues"]
            )
            default_fps = float(self.state.get("video_defaults", {}).get("fps", 10) or 10)

            segs_ordered = sorted(ep["segments"], key=lambda s: int(s["idx"]))
            lines_by_seg: Dict[int, List[Dict[str, Any]]] = {}
            for dl in ep["dialogues"]:
                dl.setdefault("timing_locked", False)
                lines_by_seg.setdefault(int(dl["seg_idx"]), []).append(dl)

            t = 0.0
            for seg_pos, seg in enumerate(segs_ordered):
                seg_idx = int(seg["idx"])
                fps = float(seg.get("fps") or default_fps)
                raw_vid_dur = float(
                    seg.get("actual_duration_sec")
                    or seg.get("duration_sec")
                    or (seg["frames"] / fps)
                )
                seg_lines = lines_by_seg.get(seg_idx, [])

                if not custom_active:
                    local_cursor = lead_in
                    max_local_end = 0.0
                    for dl in seg_lines:
                        line_dur = float(dl.get("actual_duration_sec") or dl.get("duration_sec") or 1.6)
                        local_start = local_cursor
                        local_end = local_start + line_dur
                        dl["effective_offset_sec"] = round(local_start, 4)
                        dl["global_start"] = round(t + dl["effective_offset_sec"], 4)
                        dl["global_end"] = round(dl["global_start"] + line_dur, 4)
                        max_local_end = max(max_local_end, local_end)
                        local_cursor = local_end + gap_sec
                    audio_req_dur = (max_local_end + tail_sec) if seg_lines else raw_vid_dur
                else:
                    local_cursor = lead_in
                    max_local_end = 0.0
                    for dl in seg_lines:
                        line_dur = float(dl.get("actual_duration_sec") or dl.get("duration_sec") or 1.6)
                        if dl.get("global_start") is not None:
                            gs = max(0.0, float(dl["global_start"]))
                            local_start = gs - t
                        else:
                            local_start = local_cursor
                            gs = t + local_start
                        local_end = local_start + line_dur
                        dl["effective_offset_sec"] = round(local_start, 4)
                        dl["global_start"] = round(gs, 4)
                        dl["global_end"] = round(dl["global_start"] + line_dur, 4)
                        max_local_end = max(max_local_end, local_end)
                        local_cursor = max(local_cursor, local_end + gap_sec)
                    audio_req_dur = (max_local_end + tail_sec) if (seg_lines and max_local_end > 0.0) else raw_vid_dur

                if auto_fit:
                    effective_seg_dur = max(raw_vid_dur, audio_req_dur)
                    if custom_active and seg_lines and seg_pos + 1 < len(segs_ordered):
                        next_lines = lines_by_seg.get(int(segs_ordered[seg_pos + 1]["idx"]), [])
                        if next_lines and next_lines[0].get("global_start") is not None:
                            next_gs = float(next_lines[0]["global_start"])
                            min_needed_end = max(t + raw_vid_dur, t + max_local_end)
                            if min_needed_end <= next_gs < t + effective_seg_dur:
                                effective_seg_dur = max(raw_vid_dur, next_gs - t)
                else:
                    prev_eff = seg.get("effective_duration_sec")
                    effective_seg_dur = max(raw_vid_dur, float(prev_eff)) if prev_eff else raw_vid_dur

                target_frames = compute_target_frames_1p8k(audio_req_dur, fps)
                rendered_frames = int((seg.get("video_metrics") or {}).get("frames") or seg["frames"])

                seg["raw_video_duration_sec"] = round(raw_vid_dur, 4)
                seg["audio_required_duration_sec"] = round(audio_req_dur, 4)
                seg["effective_duration_sec"] = round(effective_seg_dur, 4)
                seg["video_playback_rate"] = round(
                    max(0.25, min(1.0, raw_vid_dur / max(0.1, effective_seg_dur))), 4
                )
                seg["target_frames_1p8k"] = target_frames
                seg["needs_video_refit"] = bool(
                    seg.get("status") == "ready" and not seg.get("slice_deleted") and abs(rendered_frames - target_frames) >= 8
                )
                seg["global_start"] = round(t, 4)
                seg["global_end"] = round(t + effective_seg_dur, 4)
                t += effective_seg_dur

            max_dl_end = max((float(d.get("global_end", 0.0)) for d in ep["dialogues"]), default=0.0)
            ep["total_duration_sec"] = round(max(t, max_dl_end), 4)

            sorted_dls = sorted(
                ep["dialogues"],
                key=lambda d: (float(d.get("global_start", 0.0)), int(d.get("seg_idx", 0))),
            )
            overlap_pairs = 0
            for i in range(len(sorted_dls) - 1):
                if float(sorted_dls[i].get("global_end", 0.0)) > float(sorted_dls[i + 1].get("global_start", 0.0)) + 1e-4:
                    overlap_pairs += 1

            ready_segs = sum(1 for s in ep["segments"] if s.get("status") == "ready")
            cleaned_segs = sum(1 for s in ep["segments"] if s.get("slice_deleted"))
            ready_lines = sum(1 for d in ep["dialogues"] if d.get("status") == "ready")
            ep["summary"] = {
                "episode_id": ep["id"],
                "segments_ready": ready_segs,
                "segments_cleaned": cleaned_segs,
                "segments_total": len(ep["segments"]),
                "dialogues_ready": ready_lines,
                "dialogues_total": len(ep["dialogues"]),
                "total_duration_sec": ep["total_duration_sec"],
                "overlapping_dialogue_pairs": overlap_pairs,
                "locked_dialogues": sum(1 for d in ep["dialogues"] if d.get("timing_locked")),
            }
            ep["workspace_cleaned"] = cleaned_segs > 0
            cur_eng = self._active_video_engine_locked()
            self._commit_episode_engine_locked(ep, cur_eng)
            ep["engine_summaries"] = self._compute_engine_summaries_locked(ep)
            ep["workspace_disk"] = self._compute_disk_stats_locked(ep["id"], cur_eng)

            if ep["id"] == self.state.get("active_episode_id"):
                self._sync_active_episode_mirrors_locked()

    def _reconcile_disk_assets(self) -> None:
        """Sync persisted media files on disk with state metadata across all episodes & video engines."""
        with self._lock:
            active_eng = self._active_video_engine_locked()
            for ep in self.state["episodes"]:
                ep_id = ep["id"]
                for eng in VIDEO_ENGINES:
                    exp_mp4 = self._ep_export_mp4(ep_id, eng)
                    exp_srt = self._ep_export_srt(ep_id, eng)
                    exp_mp4_rel = self._ep_export_mp4_rel(ep_id, eng)
                    exp_srt_rel = self._ep_export_srt_rel(ep_id, eng)
                    has_export = exp_mp4.is_file() and exp_mp4.stat().st_size > 1024
                    ep.setdefault("engine_exports", {}).setdefault(eng, self._default_ep_export_state())
                    if has_export:
                        ep["engine_exports"][eng] = {
                            **ep["engine_exports"][eng],
                            "status": "ready",
                            "episode_id": ep_id,
                            "video_engine": eng,
                            "mp4_rel": exp_mp4_rel,
                            "srt_rel": exp_srt_rel if exp_srt.is_file() else "",
                            "size_bytes": exp_mp4.stat().st_size,
                            "updated_at": ep["engine_exports"][eng].get("updated_at") or now_iso(),
                        }

                    prev_st: Optional[Dict[str, Any]] = None
                    cleaned_cnt = 0
                    for seg in ep["segments"]:
                        self._ensure_segment_engine_states(seg, ep_id)
                        st = seg["engine_states"][eng]
                        vp = self.studio_root / st["video_rel"]
                        if vp.is_file() and vp.stat().st_size > 1024:
                            st["slice_deleted"] = False
                            if st.get("status") != "ready" or not st.get("video_metrics"):
                                vm = analyze_video_math(vp)
                                if vm.get("valid"):
                                    st["status"] = "ready"
                                    st["actual_duration_sec"] = vm.get("duration_sec")
                                    st["video_metrics"] = vm
                                    ht = self.studio_root / st["head_thumb_rel"]
                                    tt = self.studio_root / st["tail_thumb_rel"]
                                    if not (ht.is_file() and tt.is_file()):
                                        extract_boundary_thumbnails(vp, ht, tt)
                            if prev_st and prev_st.get("status") == "ready" and st.get("status") == "ready":
                                t_lat = self.studio_root / prev_st["tail_lat_rel"]
                                h_lat = self.studio_root / st["head_lat_rel"]
                                if t_lat.is_file() and h_lat.is_file() and not st.get("continuity_from_prev", {}).get("available"):
                                    st["continuity_from_prev"] = compute_latent_continuity(t_lat, h_lat)
                        else:
                            if (
                                st.get("slice_deleted")
                                and has_export
                                and st.get("merged_start_sec") is not None
                                and st.get("merged_end_sec") is not None
                            ):
                                st["status"] = "ready"
                                st["slice_deleted"] = True
                                cleaned_cnt += 1
                            elif st.get("status") == "ready":
                                st["status"] = "pending"
                                st["actual_duration_sec"] = None
                        prev_st = st
                    ep.setdefault("engine_workspace_cleaned", {})[eng] = cleaned_cnt > 0

                self._project_episode_engine_locked(ep, active_eng)

                for dl in ep["dialogues"]:
                    wp = self.studio_root / dl["wav_rel"]
                    if wp.is_file() and wp.stat().st_size > 128:
                        if dl.get("status") != "ready" or not dl.get("audio_metrics"):
                            am = analyze_wav_math(wp)
                            if am.get("valid"):
                                dl["status"] = "ready"
                                dl["actual_duration_sec"] = am.get("duration_sec")
                                dl["audio_metrics"] = am
                    else:
                        if dl.get("status") == "ready":
                            dl["status"] = "pending"
                            dl["actual_duration_sec"] = None

                self._recompute_timeline(ep_id)

            for ch in self.state["characters"]:
                pp = self.studio_root / ch["profile_rel"]
                ch["profile_locked"] = pp.is_file() and pp.stat().st_size > 10
            self._sync_active_episode_mirrors_locked()

    # ------------------------------------------------------------------
    # Engine Probing & Hot-Reload
    # ------------------------------------------------------------------
    def probe_engine(self) -> Dict[str, Any]:
        """Probe llmoo binary capabilities (`video`, continuity, `--ref-image`, `tts`) and discover models."""
        self.models = auto_detect_models(self.models_dir)
        self.minimax_h3_models = auto_detect_minimax_h3_models(self.models_dir)
        bin_path = Path(self.llmoo_bin)
        exists = bin_path.is_file() and os.access(bin_path, os.X_OK)
        video_help = ""
        tts_help = ""
        main_help = ""
        version_line = ""

        if exists:
            for args, target in (
                (["--help"], "main"),
                (["video", "--help"], "video"),
                (["tts", "--help"], "tts"),
            ):
                try:
                    p = subprocess.run([str(bin_path), *args], capture_output=True, text=True, timeout=8)
                    out = (p.stdout or "") + "\n" + (p.stderr or "")
                    if target == "main":
                        main_help = out
                    elif target == "video":
                        video_help = out
                    else:
                        tts_help = out
                except Exception:
                    pass
            try:
                p = subprocess.run([str(bin_path), "--version"], capture_output=True, text=True, timeout=5)
                out_v = ((p.stdout or "") + " " + (p.stderr or "")).strip()
                version_line = out_v.splitlines()[0] if out_v else ""
            except Exception:
                pass

        has_video = ("--model" in video_help or "-m," in video_help or "-m " in video_help) and ("--frames" in video_help)
        has_continuity_latents = (
            "--save-head-latent" in video_help
            and "--save-tail-latent" in video_help
            and "--init-first-latent" in video_help
        )
        has_last_latent = "--init-last-latent" in video_help
        has_boundary_strength = "--boundary-strength" in video_help
        has_init_first_frame = "--init-first-frame" in video_help
        has_init_last_frame = "--init-last-frame" in video_help
        has_ref_image = "--ref-image" in video_help
        has_ref_strength = "--ref-strength" in video_help
        has_max_prompt_tokens = "--max-prompt-tokens" in video_help
        has_rolling_latents = "--init-latents" in video_help and "--extend-latents" in video_help

        has_tts = (
            ("tts" in main_help.lower() or "--vocoder" in tts_help or "--text" in tts_help)
            and ("--vocoder" in tts_help or "--text" in tts_help or "--out" in tts_help)
        )
        tts_flags = {
            "has_vocoder": "--vocoder" in tts_help,
            "has_voice": "--voice " in tts_help or "--voice\t" in tts_help,
            "has_speaker_profile": "--speaker-profile" in tts_help,
            "has_save_speaker_profile": "--save-speaker-profile" in tts_help,
            "has_ref_wav": "--ref-wav" in tts_help,
            "has_voice_prompt": "--voice-prompt" in tts_help,
            "has_temp": "--temp" in tts_help,
            "has_seed": "--seed" in tts_help,
            "has_backend": "--backend" in tts_help,
            "out_flag": "--out" if "--out" in tts_help else ("--output" if "--output" in tts_help else "-o"),
            "model_flag": "--model" if "--model" in tts_help else "-m",
        }

        sha = file_sha256_short(bin_path) if exists else ""
        mtime = datetime.fromtimestamp(bin_path.stat().st_mtime).astimezone().strftime("%Y-%m-%d %H:%M:%S %Z") if exists else ""

        caps = {
            "llmoo_bin": str(bin_path),
            "exists": exists,
            "sha256": sha,
            "mtime": mtime,
            "version": version_line,
            "backend": self.backend,
            "models_dir": str(self.models_dir),
            "models": self.models,
            "models_ready": {
                "video": bool(self.models["video_dit"]),
                "video_full": bool(self.models["video_dit"] and self.models["video_vae"] and self.models["text_encoder"]),
                "tts": bool(self.models["tts_model"] and self.models["tts_vocoder"]),
            },
            "has_video": has_video,
            "has_continuity_latents": has_continuity_latents,
            "has_last_latent": has_last_latent,
            "has_boundary_strength": has_boundary_strength,
            "has_init_first_frame": has_init_first_frame,
            "has_init_last_frame": has_init_last_frame,
            "has_ref_image": has_ref_image,
            "has_ref_strength": has_ref_strength,
            "has_max_prompt_tokens": has_max_prompt_tokens,
            "has_rolling_latents": has_rolling_latents,
            "has_tts": has_tts,
            "tts_flags": tts_flags,
            "ffmpeg_available": bool(shutil.which("ffmpeg") and shutil.which("ffprobe")),
            "comfyui_available": bool(self.comfyui_python and self.comfyui_dir and Path(self.comfyui_worker_script).is_file()),
            "comfyui_python": self.comfyui_python,
            "comfyui_dir": self.comfyui_dir,
            "minimax_h3_available": bool(
                self.minimax_h3_python
                and self.comfyui_dir
                and Path(self.minimax_h3_worker_script).is_file()
                and self.minimax_h3_models.get("dit")
                and self.minimax_h3_models.get("text_encoder")
                and self.minimax_h3_models.get("video_vae")
                and self.minimax_h3_models.get("audio_vae")
            ),
            "minimax_h3_python": self.minimax_h3_python,
            "minimax_h3_models": self.minimax_h3_models,
            "probed_at": now_iso(),
        }
        with self._lock:
            self.capabilities = caps
            self.state["engine"] = caps
            if self.models.get("video_dit") and not self._is_distilled_video_model():
                vdef = self.state.get("video_defaults", {})
                if vdef.get("distilled") is True and int(vdef.get("steps", 20)) <= 8 and float(vdef.get("cfg", 3.0)) <= 1.05:
                    vdef["steps"] = 20
                    vdef["cfg"] = 3.0
                    vdef["scheduler"] = "euler"
                    vdef["teacache"] = 0.0
                    vdef["distilled"] = False
                    for ep in self.state.get("episodes", []):
                        for seg in ep.get("segments", []):
                            if int(seg.get("steps", 20)) == 8:
                                seg["steps"] = 20
        return caps

    def reload_engine(
        self,
        new_llmoo_bin: str = "",
        reason: str = "manual_reload",
        benchmark_delta: str = "",
        resume: bool = True,
    ) -> Dict[str, Any]:
        target_bin = os.path.expanduser(new_llmoo_bin.strip()) if new_llmoo_bin else self.llmoo_bin
        if not target_bin:
            return {"ok": False, "error": "empty_llmoo_bin"}
        p = Path(target_bin)
        if not (p.is_file() and os.access(p, os.X_OK)):
            return {"ok": False, "error": f"binary_not_executable: {target_bin}"}

        old_bin = self.llmoo_bin
        old_sha = self.capabilities.get("sha256", "")

        interrupted_job: Optional[Dict[str, Any]] = None
        was_running = False
        with self._lock:
            if self._current_job is not None:
                interrupted_job = copy.deepcopy(self._current_job)
                interrupted_job["auto_resume"] = True
                was_running = True
                self.state["pending_resume_job"] = interrupted_job

        if was_running:
            self._reload_interrupt_event.set()
            self._terminate_active_process()
            deadline = time.time() + 6.0
            while time.time() < deadline:
                with self._lock:
                    if self._current_job is None:
                        break
                time.sleep(0.1)

        self.llmoo_bin = str(p.resolve())
        caps = self.probe_engine()
        new_sha = caps.get("sha256", "")

        record = {
            "time": now_iso(),
            "old_bin": old_bin,
            "old_sha": old_sha,
            "new_bin": self.llmoo_bin,
            "new_sha": new_sha,
            "reason": reason,
            "benchmark_delta": benchmark_delta,
            "interrupted_active_job": was_running,
            "resumed_job_type": interrupted_job.get("type") if (was_running and resume and interrupted_job) else "",
            "has_continuity_latents": caps["has_continuity_latents"],
            "has_ref_image": caps["has_ref_image"],
            "has_tts": caps["has_tts"],
        }
        with self._lock:
            hist = self.state.setdefault("engine_reload_history", [])
            hist.append(record)
            if len(hist) > 50:
                del hist[:-50]
            self._reload_interrupt_event.clear()
            self._cancel_event.clear()

        self._append_event(
            "reload",
            f"引擎热更新完成: {old_sha or 'none'} -> {new_sha} ({reason})"
            + (f" · {benchmark_delta}" if benchmark_delta else "")
            + (" · 自动续跑中断任务" if (was_running and resume and interrupted_job) else ""),
        )
        self._save_state()

        if was_running and resume and interrupted_job:
            with self._lock:
                old_t = self._find_task_locked(str(interrupted_job.get("job_id") or ""))
                if old_t and old_t.get("status") in ("running", "reloading"):
                    old_t["status"] = "cancelled"
                    old_t["detail"] = "引擎热更新中断，已自动续跑"
                    old_t["finished_seq"] = self._next_task_seq_locked()
                    old_t["finished_at"] = now_iso()
                    old_t["updated_at"] = now_iso()
            self.enqueue_job(interrupted_job)

        return {"ok": True, "reload": record, "engine": caps}

    def _terminate_active_process(self) -> None:
        with self._proc_lock:
            proc = self._active_proc
        if proc is None:
            return
        try:
            proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2.0)
        except Exception:
            pass

    def cancel_active_job(self) -> Dict[str, Any]:
        self._cancel_event.set()
        with self._lock:
            self.state["pending_resume_job"] = None
            cancelled_queued = list(self._queued_jobs)
            self._queued_jobs.clear()
            for qj in cancelled_queued:
                t = self._find_task_locked(str(qj.get("job_id") or ""))
                if t and t.get("status") == "queued":
                    t["status"] = "cancelled"
                    t["detail"] = "已中止"
                    t["finished_seq"] = self._next_task_seq_locked()
                    t["finished_at"] = now_iso()
                    t["updated_at"] = now_iso()
            if self._current_job is not None:
                ct = self._find_task_locked(str(self._current_job.get("job_id") or ""))
                if ct and ct.get("status") in ("running", "queued"):
                    ct["detail"] = "正在中止..."
                    ct["updated_at"] = now_iso()
        self._terminate_active_process()
        self._append_event("job", "用户请求中止当前生成任务。")
        self._save_state()
        return {"ok": True}

    # ------------------------------------------------------------------
    # GPU / RAM Live Telemetry & Thermal / Memory Cooldown Guard
    # ------------------------------------------------------------------
    @staticmethod
    def _read_system_ram_gb() -> Tuple[Optional[float], Optional[float]]:
        """Read (available_gb, total_gb) on Linux from /proc/meminfo."""
        meminfo = Path("/proc/meminfo")
        if not meminfo.is_file():
            return None, None
        total_kb = None
        avail_kb = None
        try:
            for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("MemTotal:"):
                    total_kb = int(line.split()[1])
                elif line.startswith("MemAvailable:"):
                    avail_kb = int(line.split()[1])
                if total_kb is not None and avail_kb is not None:
                    break
        except Exception:
            return None, None
        avail_gb = round(avail_kb / (1024.0 * 1024.0), 2) if avail_kb is not None else None
        total_gb = round(total_kb / (1024.0 * 1024.0), 2) if total_kb is not None else None
        return avail_gb, total_gb

    @staticmethod
    def _read_amdgpu_hwmon_fast() -> Dict[str, Any]:
        """Fast <1ms Linux sysfs telemetry for AMD GPUs (edge/junction/mem temp, power, vram%)."""
        out: Dict[str, Any] = {}
        drm_root = Path("/sys/class/drm")
        if not drm_root.is_dir():
            return out
        try:
            for card_dir in sorted(drm_root.glob("card[0-9]*")):
                dev_dir = card_dir / "device"
                hw_root = dev_dir / "hwmon"
                if not hw_root.is_dir():
                    continue
                for hw in sorted(hw_root.glob("hwmon*")):
                    name_p = hw / "name"
                    if not name_p.is_file() or name_p.read_text(encoding="utf-8", errors="ignore").strip() != "amdgpu":
                        continue
                    def _rf(p: Path) -> Optional[float]:
                        try:
                            return float(p.read_text(encoding="utf-8").strip())
                        except Exception:
                            return None
                    t_edge = _rf(hw / "temp1_input")
                    t_junc = _rf(hw / "temp2_input")
                    t_mem = _rf(hw / "temp3_input")
                    p_avg = _rf(hw / "power1_average")
                    p_cap = _rf(hw / "power1_cap")
                    if t_edge is not None:
                        out["temp_c"] = round(t_edge / 1000.0, 1)
                        out["temp_edge_c"] = round(t_edge / 1000.0, 1)
                    if t_junc is not None:
                        out["temp_junction_c"] = round(t_junc / 1000.0, 1)
                    if t_mem is not None:
                        out["temp_memory_c"] = round(t_mem / 1000.0, 1)
                    if p_avg is not None:
                        out["power_w"] = round(p_avg / 1e6, 1)
                    if p_cap is not None:
                        out["power_cap_w"] = round(p_cap / 1e6, 1)
                    busy = _rf(dev_dir / "gpu_busy_percent")
                    if busy is not None:
                        out["gpu_busy_pct"] = int(round(busy))
                    v_used = _rf(dev_dir / "mem_info_vram_used")
                    v_tot = _rf(dev_dir / "mem_info_vram_total")
                    if v_used is not None and v_tot and v_tot > 0:
                        out["vram_used_pct"] = round(100.0 * v_used / v_tot, 1)
                        out["vram_used_gb"] = round(v_used / (1024.0 ** 3), 2)
                        out["vram_total_gb"] = round(v_tot / (1024.0 ** 3), 2)
                    out["gpu_name"] = "AMD RX 7900 XTX"
                    return out
        except Exception:
            pass
        return out

    def get_gpu_telemetry(self, force_fresh: bool = False) -> Dict[str, Any]:
        now = time.time()
        ts, cached = self._gpu_cache
        if not force_fresh and now - ts < 2.0 and cached:
            return cached
        avail_gb, total_gb = self._read_system_ram_gb()
        info: Dict[str, Any] = {
            "host": platform.node(),
            "platform": platform.platform(),
            "backend": self.backend,
            "gpu_name": "",
            "gpu_busy_pct": None,
            "vram_used_pct": None,
            "vram_used_gb": None,
            "vram_total_gb": None,
            "temp_c": None,
            "temp_edge_c": None,
            "temp_junction_c": None,
            "temp_memory_c": None,
            "power_w": None,
            "power_cap_w": None,
            "ram_avail_gb": avail_gb,
            "ram_total_gb": total_gb,
        }
        hw = self._read_amdgpu_hwmon_fast()
        if hw:
            info.update(hw)
        elif shutil.which("rocm-smi"):
            try:
                p = subprocess.run(
                    ["rocm-smi", "--showuse", "--showmemuse", "--showtemp", "--showpower", "--showproductname", "--json"],
                    capture_output=True,
                    text=True,
                    timeout=3,
                )
                if p.returncode == 0 and p.stdout.strip().startswith("{"):
                    data = json.loads(p.stdout)
                    card = next(iter(data.values()), {}) if isinstance(data, dict) else {}
                    info["gpu_name"] = card.get("Card Series") or card.get("Card model") or "AMD RX 7900 XTX"
                    for k, v in card.items():
                        kl = k.lower()
                        try:
                            fv = float(v)
                        except Exception:
                            fv = None
                        if "gpu use" in kl:
                            info["gpu_busy_pct"] = fv if fv is not None else v
                        elif "memory allocated" in kl or "vram" in kl:
                            info["vram_used_pct"] = fv if fv is not None else v
                        elif "temperature (sensor edge)" in kl:
                            info["temp_c"] = fv if fv is not None else v
                            info["temp_edge_c"] = fv if fv is not None else v
                        elif "temperature (sensor junction)" in kl:
                            info["temp_junction_c"] = fv if fv is not None else v
                        elif "temperature (sensor memory)" in kl:
                            info["temp_memory_c"] = fv if fv is not None else v
                        elif "average graphics package power" in kl:
                            info["power_w"] = fv if fv is not None else v
            except Exception:
                pass
        elif platform.system() == "Darwin":
            info["gpu_name"] = "Apple Silicon Unified GPU (MLX)"
        self._gpu_cache = (now, info)
        return info

    def _thermal_and_memory_guard(self, label: str = "", is_mock: bool = False) -> None:
        """Protect GPU & system stability between heavy video/image tasks:
        1) Enforce brief inter-job cooldown (default 5s on real GPU) so VRMs/KFD flush cleanly.
        2) Check real-time GPU edge/junction/memory temperature, VRAM%, and available system RAM;
           if over safety thresholds, pause automatically until cooled down / memory freed.
        """
        if is_mock:
            return
        cooldown_sec = float(os.environ.get("DRAGON_GPU_COOLDOWN_SEC", "5.0" if self.backend in ("rocm", "cuda") else "0.0"))
        if cooldown_sec > 0 and self._last_gpu_job_end_ts > 0:
            rem = cooldown_sec - (time.time() - self._last_gpu_job_end_ts)
            if rem > 0.2:
                end_t = time.time() + rem
                while time.time() < end_t:
                    if self._cancel_event.is_set() or self._reload_interrupt_event.is_set():
                        return
                    time.sleep(min(0.5, max(0.05, end_t - time.time())))

        max_edge = float(os.environ.get("DRAGON_MAX_EDGE_TEMP", "78.0"))
        max_junc = float(os.environ.get("DRAGON_MAX_JUNCTION_TEMP", "88.0"))
        max_mem = float(os.environ.get("DRAGON_MAX_MEM_TEMP", "92.0"))
        resume_edge = float(os.environ.get("DRAGON_RESUME_EDGE_TEMP", "72.0"))
        resume_junc = float(os.environ.get("DRAGON_RESUME_JUNCTION_TEMP", "78.0"))
        resume_mem = float(os.environ.get("DRAGON_RESUME_MEM_TEMP", "84.0"))
        min_ram_gb = float(os.environ.get("DRAGON_MIN_RAM_GB", "4.0"))
        max_vram_pct = float(os.environ.get("DRAGON_MAX_VRAM_PCT", "85.0"))
        max_wait_sec = float(os.environ.get("DRAGON_THERMAL_MAX_WAIT_SEC", "180.0"))

        def _check(tel: Dict[str, Any], resuming: bool) -> List[str]:
            reasons: List[str] = []
            te = tel.get("temp_edge_c")
            tj = tel.get("temp_junction_c")
            tm = tel.get("temp_memory_c")
            vp = tel.get("vram_used_pct")
            ra = tel.get("ram_avail_gb")
            if isinstance(te, (int, float)) and te >= (resume_edge if resuming else max_edge):
                reasons.append(f"核心{te:.0f}°C")
            if isinstance(tj, (int, float)) and tj >= (resume_junc if resuming else max_junc):
                reasons.append(f"结温{tj:.0f}°C")
            if isinstance(tm, (int, float)) and tm >= (resume_mem if resuming else max_mem):
                reasons.append(f"显存{tm:.0f}°C")
            if isinstance(vp, (int, float)) and vp >= (max_vram_pct - 5.0 if resuming else max_vram_pct):
                reasons.append(f"VRAM {vp:.0f}%")
            if isinstance(ra, (int, float)) and ra < min_ram_gb:
                reasons.append(f"可用内存{ra:.1f}GB")
            return reasons

        tel = self.get_gpu_telemetry(force_fresh=True)
        hot_reasons = _check(tel, resuming=False)
        if not hot_reasons:
            return

        wait_start = time.time()
        self._append_event(
            "thermal",
            f"🌡️ 触发温度/显存保护暂停 ({label}): {', '.join(hot_reasons)}，等待降温/释放后继续...",
        )
        while time.time() - wait_start < max_wait_sec:
            if self._cancel_event.is_set() or self._reload_interrupt_event.is_set():
                return
            waited = int(time.time() - wait_start)
            self._set_job_progress(
                "running",
                float(self.state.get("job", {}).get("progress") or 0.0),
                f"🌡️ 温度/显存保护暂停中 ({', '.join(hot_reasons)} · 已冷却 {waited}s)",
            )
            time.sleep(3.0)
            tel = self.get_gpu_telemetry(force_fresh=True)
            hot_reasons = _check(tel, resuming=True)
            if not hot_reasons:
                self._append_event("thermal", f"❄️ 温度/显存恢复安全范围 ({label}, 冷却 {int(time.time() - wait_start)}s)，继续生成。")
                return
        self._append_event("thermal", f"⚠️ 冷却等待达到上限 ({int(max_wait_sec)}s)，继续执行 {label}。")

    # ------------------------------------------------------------------
    # Public Read Views & Swarm Live Status
    # ------------------------------------------------------------------
    def get_project_view(self) -> Dict[str, Any]:
        with self._lock:
            self._recompute_timeline()
            self._sync_active_episode_mirrors_locked()
            snap = copy.deepcopy(self.state)
            tasks, counts = self._get_sorted_tasks_locked()
            snap["tasks"] = tasks
            snap["task_counts"] = counts
            return snap

    def get_characters_view(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "characters": copy.deepcopy(self.state["characters"]),
                "voice_presets": copy.deepcopy(self.state["voice_presets"]),
                "gacha_cards": copy.deepcopy(self.state.get("gacha_cards", [])),
                "episodes": [
                    {"id": ep["id"], "number": ep["number"], "title": ep["title"], "total_duration_sec": ep["total_duration_sec"]}
                    for ep in self.state["episodes"]
                ],
                "active_episode_id": self.state["active_episode_id"],
            }

    def list_resources(self, folder: str = "", kind: str = "", query: str = "") -> Dict[str, Any]:
        """List all media & workspace resource files for the left-sidebar Resource Browser."""
        root_order = ("comparisons", "exports", "segments", "audio", "characters", "voices")
        ext_kind = {
            ".mp4": "video", ".webm": "video", ".mov": "video", ".mkv": "video", ".avi": "video", ".gif": "video",
            ".wav": "audio", ".mp3": "audio", ".m4a": "audio", ".ogg": "audio", ".flac": "audio",
            ".png": "image", ".jpg": "image", ".jpeg": "image", ".webp": "image",
            ".srt": "subtitle", ".vtt": "subtitle",
        }
        want_folder = (folder or "").strip().lower()
        want_kind = (kind or "").strip().lower()
        want_q = (query or "").strip().lower()

        folders_summary: List[Dict[str, Any]] = []
        counts_by_kind: Dict[str, int] = {"video": 0, "audio": 0, "image": 0, "subtitle": 0, "other": 0, "total": 0}
        items: List[Dict[str, Any]] = []

        for root_name in root_order:
            rdir = self.studio_root / root_name
            f_count = 0
            f_bytes = 0
            f_videos = 0
            if rdir.is_dir():
                for p in rdir.rglob("*"):
                    if not p.is_file():
                        continue
                    if p.name.startswith(".") or p.name.startswith("._"):
                        continue
                    try:
                        st = p.stat()
                    except OSError:
                        continue
                    rel = p.relative_to(self.studio_root).as_posix()
                    ext = p.suffix.lower()
                    k = ext_kind.get(ext, "other")
                    f_count += 1
                    f_bytes += st.st_size
                    if k == "video":
                        f_videos += 1
                    counts_by_kind[k] = counts_by_kind.get(k, 0) + 1
                    counts_by_kind["total"] += 1

                    if want_folder and want_folder != "all" and root_name != want_folder:
                        continue
                    if want_kind and want_kind != "all" and k != want_kind:
                        continue
                    if want_q and want_q not in rel.lower() and want_q not in p.name.lower():
                        continue

                    subdir = p.parent.relative_to(rdir).as_posix()
                    if subdir == ".":
                        subdir = ""
                    items.append(
                        {
                            "rel_path": rel,
                            "name": p.name,
                            "folder": root_name,
                            "subdir": subdir,
                            "kind": k,
                            "ext": ext,
                            "size_bytes": st.st_size,
                            "mtime": round(st.st_mtime, 3),
                            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime)),
                            "url": f"/api/media/{rel}",
                            "download_url": f"/api/media/{rel}?download=1",
                        }
                    )
            folders_summary.append(
                {
                    "id": root_name,
                    "count": f_count,
                    "video_count": f_videos,
                    "size_bytes": f_bytes,
                }
            )

        folder_prio = {name: i for i, name in enumerate(root_order)}
        items.sort(key=lambda it: (0 if it["folder"] in ("comparisons", "exports") and it["kind"] == "video" else 1, -it["mtime"], folder_prio.get(it["folder"], 99), it["rel_path"]))
        return {
            "ok": True,
            "folders": folders_summary,
            "counts_by_kind": counts_by_kind,
            "total": len(items),
            "items": items,
        }

    def get_swarm_status(self) -> Dict[str, Any]:
        if self.swarm_status_file.is_file():
            try:
                return json.loads(self.swarm_status_file.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {
            "updated_at": now_iso(),
            "studio_status": "online",
            "message": "Dragon King Studio 已在线运行。",
            "fleet_summary": {},
            "latest_audit": {},
            "benchmarks": {},
            "history": [],
        }

    def update_swarm_status(self, payload: Dict[str, Any], merge: bool = False) -> Dict[str, Any]:
        with self._lock:
            if merge:
                cur = self.get_swarm_status()
                hist = list(cur.get("history") or [])
                if isinstance(payload.get("history_append"), dict):
                    hist.append(payload.pop("history_append"))
                for k, v in payload.items():
                    if k == "history" and isinstance(v, list):
                        hist = v
                    elif isinstance(v, dict) and isinstance(cur.get(k), dict):
                        cur[k].update(v)
                    else:
                        cur[k] = v
                cur["history"] = hist[-60:]
                cur["updated_at"] = payload.get("updated_at") or now_iso()
                data = cur
            else:
                data = dict(payload)
                data.setdefault("updated_at", now_iso())
            atomic_write_json(self.swarm_status_file, data)
            return data

    def get_live_status(self) -> Dict[str, Any]:
        with self._lock:
            self._recompute_timeline()
            self._sync_active_episode_mirrors_locked()
            tasks, task_counts = self._get_sorted_tasks_locked()
            return {
                "updated_at": now_iso(),
                "active_episode_id": self.state["active_episode_id"],
                "active_video_engine": self.state.get("active_video_engine", "llmoo"),
                "summary": copy.deepcopy(self.state.get("summary", {})),
                "workspace_disk": copy.deepcopy(self.state.get("workspace_disk", {})),
                "translator": self._get_translator_status_locked(),
                "job": copy.deepcopy(self.state.get("job", {})),
                "tasks": tasks,
                "task_counts": task_counts,
                "engine": copy.deepcopy(self.state.get("engine", {})),
                "engine_reload_history": copy.deepcopy(self.state.get("engine_reload_history", [])[-15:]),
                "export": copy.deepcopy(self.state.get("export", {})),
                "events": copy.deepcopy(self.state.get("events", [])[-25:]),
                "gpu": self.get_gpu_telemetry(),
                "swarm": self.get_swarm_status(),
            }

    # ------------------------------------------------------------------
    # Multi-Episode CRUD
    # ------------------------------------------------------------------
    def list_episodes(self) -> Dict[str, Any]:
        with self._lock:
            items = []
            for ep in self.state["episodes"]:
                self._recompute_timeline(ep["id"])
                items.append(
                    {
                        "id": ep["id"],
                        "number": ep["number"],
                        "title": ep["title"],
                        "subtitle": ep.get("subtitle", ""),
                        "segments_count": len(ep["segments"]),
                        "dialogues_count": len(ep["dialogues"]),
                        "total_duration_sec": ep["total_duration_sec"],
                        "summary": copy.deepcopy(ep["summary"]),
                        "export": copy.deepcopy(ep["export"]),
                        "workspace_cleaned": bool(ep.get("workspace_cleaned")),
                        "workspace_disk": self._compute_disk_stats_locked(ep["id"]),
                        "created_at": ep.get("created_at", ""),
                        "updated_at": ep.get("updated_at", ""),
                    }
                )
            self._sync_active_episode_mirrors_locked()
            return {
                "ok": True,
                "active_episode_id": self.state["active_episode_id"],
                "episodes": items,
            }

    def create_episode(self, body: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            existing_ids = {ep["id"] for ep in self.state["episodes"]}
            next_num = max((int(ep.get("number") or 0) for ep in self.state["episodes"]), default=0) + 1
            raw_id = str(body.get("id") or "").strip()
            if raw_id:
                ep_id = re.sub(r"[^a-zA-Z0-9_-]", "_", raw_id)
                if ep_id in existing_ids:
                    raise ValueError(f"Episode already exists: {ep_id}")
            else:
                cand = next_num
                while f"ep_{cand:02d}" in existing_ids:
                    cand += 1
                ep_id = f"ep_{cand:02d}"
                next_num = cand

            title = str(body.get("title") or f"第{next_num}集：新剧集").strip()
            subtitle = str(body.get("subtitle") or "新剧集分镜草稿").strip()
            raw_segments = body.get("segments")
            raw_dialogues = body.get("dialogues")

            if raw_segments is None and body.get("copy_from_episode_id"):
                src = self._get_episode_locked(str(body["copy_from_episode_id"]))
                raw_segments = []
                for s in src["segments"]:
                    ns = copy.deepcopy(s)
                    ns["status"] = "pending"
                    ns["actual_duration_sec"] = None
                    ns["merged_start_sec"] = None
                    ns["merged_end_sec"] = None
                    ns["slice_deleted"] = False
                    ns["video_metrics"] = {}
                    ns["continuity_from_prev"] = {}
                    raw_segments.append(ns)
                raw_dialogues = []
                for d in src["dialogues"]:
                    nd = copy.deepcopy(d)
                    nd["status"] = "pending"
                    nd["actual_duration_sec"] = None
                    nd["audio_metrics"] = {}
                    raw_dialogues.append(nd)

            if not raw_segments:
                shot_count = max(1, min(30, int(body.get("shot_count") or 2)))
                default_chars = [c["id"] for c in self.state["characters"][:2]] or ["linxuan"]
                raw_segments = []
                raw_dialogues = raw_dialogues or []
                for i in range(1, shot_count + 1):
                    raw_segments.append(
                        {
                            "idx": i,
                            "id": f"seg_{i:02d}",
                            "scene_group": f"{ep_id}_scene_1",
                            "continuity_mode": "ref_only" if i == 1 else "keep_ends",
                            "title": f"镜头 {i:02d}",
                            "visual_prompt": f"第{next_num}集镜头{i}：灯火辉煌的大厅中，林轩沉稳步入。",
                            "visual_prompt_en": f"Cinematic medium shot in Episode {next_num} Shot {i}, 26-year-old East Asian Dragon King Lin Xuan walks calmly across a grand golden chandelier-lit marble hall, 35mm anamorphic film lighting",
                            "characters": list(default_chars),
                            "frames": 33,
                            "fps": 10,
                            "steps": int(self.state["video_defaults"].get("steps", 20)),
                            "seed": 8000 + next_num * 100 + i,
                        }
                    )
                    if not body.get("dialogues"):
                        raw_dialogues.append(
                            {
                                "id": f"line_{i:02d}_01",
                                "seg_idx": i,
                                "seg_id": f"seg_{i:02d}",
                                "offset_sec": 0.2,
                                "character_id": default_chars[0],
                                "emotion": "calm",
                                "temperature": 0.35,
                                "seed": 3000 + next_num * 100 + i,
                                "text": f"第{next_num}集镜头{i}开场对白。",
                            }
                        )

            ep = self._normalize_episode(
                {
                    "id": ep_id,
                    "number": next_num,
                    "title": title,
                    "subtitle": subtitle,
                    "segments": raw_segments,
                    "dialogues": raw_dialogues or [],
                },
                next_num,
            )
            self.state["episodes"].append(ep)
            self._recompute_timeline(ep_id)
            if body.get("select", True):
                self.state["active_episode_id"] = ep_id
            self._sync_active_episode_mirrors_locked()

        self._append_event("episode", f"新建剧集 {ep_id}：{title} ({len(ep['segments'])} 镜)")
        self._save_state()
        return {"ok": True, "episode": copy.deepcopy(ep), "project": self.get_project_view()}

    def update_episode(self, ep_id: str, body: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            ep = self._get_episode_locked(ep_id)
            if "title" in body and str(body["title"]).strip():
                ep["title"] = str(body["title"]).strip()
            if "subtitle" in body and body["subtitle"] is not None:
                ep["subtitle"] = str(body["subtitle"]).strip()
            if "number" in body and body["number"] is not None:
                ep["number"] = max(1, int(body["number"]))
            ep["updated_at"] = now_iso()
            self._sync_active_episode_mirrors_locked()
            ep_snap = copy.deepcopy(ep)
        self._append_event("episode", f"更新剧集 {ep_id}：{ep_snap['title']}")
        self._save_state()
        return {"ok": True, "episode": ep_snap, "project": self.get_project_view()}

    def delete_episode(self, ep_id: str) -> Dict[str, Any]:
        with self._lock:
            if len(self.state["episodes"]) <= 1:
                raise ValueError("至少需要保留 1 集，无法删除最后一集")
            ep = self._get_episode_locked(ep_id)
            self.state["episodes"] = [e for e in self.state["episodes"] if e["id"] != ep_id]
            if self.state["active_episode_id"] == ep_id:
                self.state["active_episode_id"] = self.state["episodes"][0]["id"]
            # Clean episode disk directories across all engines
            shutil.rmtree(self.segments_dir / ep_id, ignore_errors=True)
            shutil.rmtree(self.audio_dir / ep_id, ignore_errors=True)
            for eng in VIDEO_ENGINES:
                self._ep_export_mp4(ep_id, eng).unlink(missing_ok=True)
                self._ep_export_srt(ep_id, eng).unlink(missing_ok=True)
            self._sync_active_episode_mirrors_locked()

        self._append_event("episode", f"已删除剧集 {ep_id} ({ep['title']})")
        self._save_state()
        return {"ok": True, "deleted_episode_id": ep_id, "active_episode_id": self.state["active_episode_id"], "project": self.get_project_view()}

    def select_episode(self, ep_id: str) -> Dict[str, Any]:
        with self._lock:
            ep = self._get_episode_locked(ep_id)
            self.state["active_episode_id"] = ep["id"]
            self._project_episode_engine_locked(ep, self._active_video_engine_locked())
            self._recompute_timeline(ep["id"])
            self._sync_active_episode_mirrors_locked()
        self._save_state()
        return {"ok": True, "active_episode_id": ep_id, "project": self.get_project_view()}

    def select_video_engine(self, video_engine: str) -> Dict[str, Any]:
        target_eng = self._normalize_video_engine(video_engine)
        with self._lock:
            old_eng = self._active_video_engine_locked()
            for ep in self.state["episodes"]:
                self._commit_episode_engine_locked(ep, old_eng)
            self.state["active_video_engine"] = target_eng
            for ep in self.state["episodes"]:
                self._project_episode_engine_locked(ep, target_eng)
                self._recompute_timeline(ep["id"])
            self._sync_active_episode_mirrors_locked()
        self._append_event("engine", f"切换视频引擎: {VIDEO_ENGINE_META[target_eng]['label']}")
        self._save_state()
        return {
            "ok": True,
            "active_video_engine": target_eng,
            "project": self.get_project_view(),
        }

    def add_segment(self, ep_id: str, body: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            ep = self._get_episode_locked(ep_id)
            next_idx = max((int(s["idx"]) for s in ep["segments"]), default=0) + 1
            prev_group = ep["segments"][-1].get("scene_group", f"{ep_id}_scene_1") if ep["segments"] else f"{ep_id}_scene_1"
            raw = {
                "idx": next_idx,
                "id": f"seg_{next_idx:02d}",
                "title": str(body.get("title") or f"新镜头 {next_idx:02d}").strip(),
                "scene_group": str(body.get("scene_group") or prev_group).strip(),
                "continuity_mode": str(body.get("continuity_mode") or ("ref_only" if next_idx == 1 else "keep_ends")),
                "visual_prompt": str(body.get("visual_prompt") or body.get("scene_zh") or "").strip(),
                "visual_prompt_en": str(body.get("visual_prompt_en") or body.get("prompt") or "").strip(),
                "characters": list(body.get("characters") or ([self.state["characters"][0]["id"]] if self.state["characters"] else [])),
                "frames": int(body.get("frames") or 33),
                "fps": int(body.get("fps") or self.state["video_defaults"].get("fps", 10)),
                "steps": int(body.get("steps") or self.state["video_defaults"].get("steps", 20)),
                "seed": int(body.get("seed") or (7900 + next_idx)),
            }
            seg = self._normalize_segment(raw, ep_id, next_idx)
            ep["segments"].append(seg)
            self._recompute_timeline(ep_id)
        self._save_state()
        return {"ok": True, "segment": copy.deepcopy(seg), "project": self.get_project_view()}

    def add_dialogue(self, ep_id: str, body: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            ep = self._get_episode_locked(ep_id)
            seg_idx = int(body.get("seg_idx") or (ep["segments"][0]["idx"] if ep["segments"] else 1))
            existing = {d["id"] for d in ep["dialogues"]}
            seq = sum(1 for d in ep["dialogues"] if int(d["seg_idx"]) == seg_idx) + 1
            lid = f"line_{seg_idx:02d}_{seq:02d}"
            while lid in existing:
                seq += 1
                lid = f"line_{seg_idx:02d}_{seq:02d}"
            cid = str(body.get("character_id") or (self.state["characters"][0]["id"] if self.state["characters"] else "linxuan"))
            dl = self._normalize_dialogue(
                {
                    "id": lid,
                    "seg_idx": seg_idx,
                    "seg_id": f"seg_{seg_idx:02d}",
                    "offset_sec": float(body.get("offset_sec") or 0.2),
                    "character_id": cid,
                    "emotion": str(body.get("emotion") or "neutral"),
                    "temperature": float(body.get("temperature") or 0.35),
                    "seed": int(body.get("seed") or (2000 + len(ep["dialogues"]) + 1)),
                    "text": str(body.get("text") or "新台词内容。").strip(),
                },
                ep_id,
            )
            ep["dialogues"].append(dl)
            self._recompute_timeline(ep_id)
        self._save_state()
        return {"ok": True, "dialogue": copy.deepcopy(dl), "project": self.get_project_view()}

    # ------------------------------------------------------------------
    # Character CRUD, Multi-Stage Config, Multi-Ref Image Upload & AI Portrait
    # ------------------------------------------------------------------
    def create_character(self, body: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            name = str(body.get("name") or "").strip()
            if not name:
                raise ValueError("角色名称不能为空")
            existing = {c["id"] for c in self.state["characters"]}
            raw_id = str(body.get("id") or "").strip()
            if raw_id:
                cid = re.sub(r"[^a-zA-Z0-9_-]", "_", raw_id).lower()
            else:
                slug = re.sub(r"[^a-zA-Z0-9]+", "_", name.lower()).strip("_")
                cid = slug or f"char_{len(existing) + 1}"
            base_cid = cid
            n = 2
            while cid in existing:
                cid = f"{base_cid}_{n}"
                n += 1

            preset_id = str(body.get("preset_id") or (self.state["voice_presets"][0]["id"] if self.state["voice_presets"] else ""))
            pr = next((p for p in self.state["voice_presets"] if p["id"] == preset_id), None)
            vp_zh = str(body.get("visual_prompt") or f"{name}，现代都市影视角色").strip()
            vp_en = str(body.get("visual_prompt_en") or "").strip()
            if not vp_en:
                vp_en = translate_zh_to_en_prompt(vp_zh)["text_en"]

            stages = body.get("stages") or [
                {
                    "stage_id": f"{cid}_a1",
                    "label": "Stage A1 · 初始造型",
                    "episode_id": "*",
                    "start_sec": 0.0,
                    "end_sec": None,
                    "visual_prompt": vp_zh,
                    "visual_prompt_en": vp_en,
                    "ref_images": [],
                }
            ]
            ch = self._normalize_character(
                {
                    "id": cid,
                    "name": name,
                    "role": str(body.get("role") or "新增角色").strip(),
                    "color": str(body.get("color") or "#38bdf8").strip(),
                    "visual_anchor": vp_en,
                    "preset_id": preset_id,
                    "voice_prompt": str(body.get("voice_prompt") or (pr["voice_prompt"] if pr else "")),
                    "temperature": float(body.get("temperature") or (pr["default_temp"] if pr else 0.35)),
                    "seed": int(body.get("seed") or (pr["default_seed"] if pr else 1900)),
                    "voice_source": f"preset:{preset_id}" if preset_id else "custom_prompt",
                    "stages": stages,
                }
            )
            self.state["characters"].append(ch)
        self._append_event("character", f"新增角色: {ch['name']} ({ch['id']})")
        self._save_state()
        return {"ok": True, "character": copy.deepcopy(ch), "characters": copy.deepcopy(self.state["characters"])}

    def update_character(self, cid: str, body: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            ch = self._get_character_locked(cid)
            for key in ("name", "role", "color", "visual_anchor"):
                if key in body and body[key] is not None:
                    ch[key] = str(body[key]).strip()
            if "stages" in body and isinstance(body["stages"], list):
                ch["stages"] = [self._normalize_stage(s, cid, i) for i, s in enumerate(body["stages"])]
            ch["updated_at"] = now_iso()
            snap = copy.deepcopy(ch)
        self._save_state()
        return {"ok": True, "character": snap}

    def delete_character(self, cid: str) -> Dict[str, Any]:
        with self._lock:
            if len(self.state["characters"]) <= 1:
                raise ValueError("至少需要保留 1 个角色")
            ch = self._get_character_locked(cid)
            self.state["characters"] = [c for c in self.state["characters"] if c["id"] != cid]
            for ep in self.state["episodes"]:
                for seg in ep["segments"]:
                    if cid in (seg.get("characters") or []):
                        seg["characters"] = [c for c in seg["characters"] if c != cid]
            shutil.rmtree(self.characters_dir / cid, ignore_errors=True)
            shutil.rmtree(self.voices_dir / cid, ignore_errors=True)
        self._append_event("character", f"删除角色: {ch['name']} ({cid})")
        self._save_state()
        return {"ok": True, "deleted_character_id": cid, "characters": copy.deepcopy(self.state["characters"])}

    def _get_stage_locked(self, cid: str, sid: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        ch = self._get_character_locked(cid)
        for st in ch.get("stages") or []:
            if st["stage_id"] == sid:
                return ch, st
        raise KeyError(f"Unknown stage id '{sid}' for character '{cid}'")

    def add_character_stage(self, cid: str, body: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            ch = self._get_character_locked(cid)
            stages = ch.setdefault("stages", [])
            existing_sids = {s["stage_id"] for s in stages}
            raw_sid = str(body.get("stage_id") or "").strip()
            if raw_sid:
                sid = re.sub(r"[^a-zA-Z0-9_-]", "_", raw_sid)
            else:
                idx = len(stages) + 1
                sid = f"{cid}_stage_{idx}"
                while sid in existing_sids:
                    idx += 1
                    sid = f"{cid}_stage_{idx}"
            if sid in existing_sids:
                raise ValueError(f"Stage already exists: {sid}")

            vp_zh = str(body.get("visual_prompt") or "").strip()
            vp_en = str(body.get("visual_prompt_en") or "").strip()

            st = self._normalize_stage(
                {
                    "stage_id": sid,
                    "label": str(body.get("label") or f"Stage {len(stages) + 1}").strip(),
                    "episode_id": body.get("episode_id") if body.get("episode_id") not in (None, "") else "*",
                    "start_sec": body.get("start_sec", 0.0),
                    "end_sec": body.get("end_sec"),
                    "visual_prompt": vp_zh,
                    "visual_prompt_en": vp_en,
                    "ref_images": body.get("ref_images") or [],
                },
                cid,
                len(stages),
            )
            stages.append(st)
            ch["updated_at"] = now_iso()
            ch_snap = copy.deepcopy(ch)
            st_snap = copy.deepcopy(st)
        self._append_event("character", f"角色 [{cid}] 新增外观阶段: {st_snap['label']} ({st_snap['episode_id']} {st_snap['start_sec']}s..{st_snap['end_sec']})")
        self._save_state()
        if st_snap.get("translation_dirty"):
            self._translator_wake.set()
        return {"ok": True, "stage": st_snap, "character": ch_snap}

    def update_character_stage(self, cid: str, sid: str, body: Dict[str, Any]) -> Dict[str, Any]:
        needs_wake = False
        with self._lock:
            ch, st = self._get_stage_locked(cid, sid)
            if "label" in body and body["label"] is not None:
                st["label"] = str(body["label"]).strip()
            if "episode_id" in body:
                v = body["episode_id"]
                st["episode_id"] = "*" if v in (None, "") else str(v).strip()
            if "start_sec" in body and body["start_sec"] not in (None, ""):
                st["start_sec"] = max(0.0, float(body["start_sec"]))
            if "end_sec" in body:
                v = body["end_sec"]
                st["end_sec"] = None if v in (None, "") else max(st["start_sec"], float(v))

            zh_changed = False
            if "visual_prompt" in body and body["visual_prompt"] is not None:
                new_zh = str(body["visual_prompt"]).strip()
                if new_zh != st.get("visual_prompt", ""):
                    zh_changed = True
                st["visual_prompt"] = new_zh

            explicit_en_provided = False
            if "visual_prompt_en" in body and body["visual_prompt_en"] is not None:
                new_en = str(body["visual_prompt_en"]).strip()
                if new_en != st.get("visual_prompt_en", "") and new_en and not contains_cjk(new_en):
                    st["visual_prompt_en"] = new_en
                    st["translated_from_sha1"] = prompt_sha1(st.get("visual_prompt", ""))
                    st["translation_dirty"] = False
                    st["translation_status"] = "ready"
                    explicit_en_provided = True

            if zh_changed and not explicit_en_provided:
                new_sha = prompt_sha1(st.get("visual_prompt", ""))
                if new_sha != st.get("translated_from_sha1", "") or not st.get("visual_prompt_en") or contains_cjk(st.get("visual_prompt_en", "")):
                    st["translation_dirty"] = True
                    st["translation_status"] = "dirty"
                    needs_wake = True
                else:
                    st["translation_dirty"] = False
                    st["translation_status"] = "ready"

            if "ref_images" in body and isinstance(body["ref_images"], list):
                st["ref_images"] = [self._normalize_ref_image(r, i) for i, r in enumerate(body["ref_images"]) if extract_ref_image_rel(r)]
            ch["updated_at"] = now_iso()
            ch_snap = copy.deepcopy(ch)
            st_snap = copy.deepcopy(st)
        self._save_state()
        if needs_wake:
            self._translator_wake.set()
        return {"ok": True, "stage": st_snap, "character": ch_snap}

    def delete_character_stage(self, cid: str, sid: str) -> Dict[str, Any]:
        with self._lock:
            ch, _ = self._get_stage_locked(cid, sid)
            if len(ch["stages"]) <= 1:
                raise ValueError("每个角色至少保留 1 个外观阶段")
            ch["stages"] = [s for s in ch["stages"] if s["stage_id"] != sid]
            shutil.rmtree(self.characters_dir / cid / sid, ignore_errors=True)
            ch["updated_at"] = now_iso()
            ch_snap = copy.deepcopy(ch)
        self._save_state()
        return {"ok": True, "deleted_stage_id": sid, "character": ch_snap}

    def add_stage_ref_images(
        self,
        cid: str,
        sid: str,
        uploaded_files: List[Tuple[str, bytes]],
    ) -> Dict[str, Any]:
        """Upload one or multiple reference images for a character stage."""
        if not uploaded_files:
            raise ValueError("未收到任何参考图文件")
        with self._lock:
            ch, st = self._get_stage_locked(cid, sid)
            stage_dir = self.characters_dir / cid / sid
            stage_dir.mkdir(parents=True, exist_ok=True)
            added: List[Dict[str, Any]] = []
            for idx, (orig_name, raw_bytes) in enumerate(uploaded_files):
                if not raw_bytes:
                    continue
                ext = Path(orig_name or "ref.png").suffix.lower()
                if ext not in (".png", ".jpg", ".jpeg", ".webp", ".ppm", ".bmp"):
                    ext = ".png"
                ref_id = f"ref_{int(time.time() * 1000)}_{len(st['ref_images']) + idx + 1}"
                fname = f"{ref_id}{ext}"
                out_path = stage_dir / fname
                out_path.write_bytes(raw_bytes)
                rel = f"characters/{cid}/{sid}/{fname}"
                is_prim = len(st["ref_images"]) == 0 and len(added) == 0
                item = {
                    "id": ref_id,
                    "rel_path": rel,
                    "filename": orig_name or fname,
                    "is_primary": is_prim,
                    "source": "upload",
                    "size_bytes": len(raw_bytes),
                    "created_at": now_iso(),
                }
                st["ref_images"].append(item)
                added.append(item)
            ch["updated_at"] = now_iso()
            ch_snap = copy.deepcopy(ch)
            st_snap = copy.deepcopy(st)
        self._append_event("character", f"角色 [{cid}] 阶段 [{sid}] 上传 {len(added)} 张参考图")
        self._save_state()
        return {"ok": True, "added": added, "stage": st_snap, "character": ch_snap}

    def set_stage_primary_ref_image(self, cid: str, sid: str, ref_id: str) -> Dict[str, Any]:
        with self._lock:
            ch, st = self._get_stage_locked(cid, sid)
            found = None
            for r in st["ref_images"]:
                if r["id"] == ref_id:
                    found = r
                    r["is_primary"] = True
                else:
                    r["is_primary"] = False
            if found is None:
                raise KeyError(f"Unknown ref_image id: {ref_id}")
            # Move primary to index 0 so primary always takes top priority
            st["ref_images"] = [found] + [r for r in st["ref_images"] if r["id"] != ref_id]
            ch["updated_at"] = now_iso()
            ch_snap = copy.deepcopy(ch)
            st_snap = copy.deepcopy(st)
        self._save_state()
        return {"ok": True, "stage": st_snap, "character": ch_snap}

    def delete_stage_ref_image(self, cid: str, sid: str, ref_id: str) -> Dict[str, Any]:
        with self._lock:
            ch, st = self._get_stage_locked(cid, sid)
            target = next((r for r in st["ref_images"] if r["id"] == ref_id), None)
            if target is None:
                raise KeyError(f"Unknown ref_image id: {ref_id}")
            rel = extract_ref_image_rel(target)
            if rel:
                (self.studio_root / rel).unlink(missing_ok=True)
            st["ref_images"] = [r for r in st["ref_images"] if r["id"] != ref_id]
            if st["ref_images"] and not any(r.get("is_primary") for r in st["ref_images"]):
                st["ref_images"][0]["is_primary"] = True
            ch["updated_at"] = now_iso()
            ch_snap = copy.deepcopy(ch)
            st_snap = copy.deepcopy(st)
        self._save_state()
        return {"ok": True, "deleted_ref_id": ref_id, "stage": st_snap, "character": ch_snap}

    def generate_stage_ref_image(
        self,
        cid: str,
        sid: str,
        body: Dict[str, Any],
        _from_worker_task_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """1-click local AI character portrait generation (T2I mode, tracked as [图] task).

        When `body.get("async")` is truthy (and not already executing inside the worker),
        enqueues a `generate_ref_image` job into the priority task queue and returns immediately.
        Otherwise executes synchronously while still tracking the task in `state["tasks"]`.
        """
        if bool(body.get("async")) and _from_worker_task_id is None:
            job_body = copy.deepcopy(body)
            job_body.pop("async", None)
            v_eng = self._normalize_video_engine(body.get("video_engine") or body.get("engine") or "llmoo")
            res = self.enqueue_job(
                {
                    "type": "generate_ref_image",
                    "character_id": cid,
                    "stage_id": sid,
                    "video_engine": v_eng,
                    "body": job_body,
                }
            )
            res["queued"] = True
            return res

        eng = self._normalize_video_engine(body.get("video_engine") or body.get("engine") or "llmoo")
        caps = self.probe_engine()
        is_mock_llmoo = "mock" in str(caps.get("version") or "").lower() or os.environ.get("DRAGON_COMFY_ALLOW_MOCK") == "1"
        use_real_comfy = (
            eng == "comfyui"
            and bool(self.comfyui_python and self.comfyui_dir and Path(self.comfyui_worker_script).is_file())
            and not is_mock_llmoo
        )

        sync_task_id: Optional[str] = None
        if _from_worker_task_id is None:
            with self._lock:
                sync_job = {
                    "job_id": self._next_job_id_locked(),
                    "type": "generate_ref_image",
                    "character_id": cid,
                    "stage_id": sid,
                    "video_engine": eng,
                    "created_at": now_iso(),
                }
                task_rec = self._create_task_record_locked(sync_job, initial_status="running")
                task_rec["started_at"] = now_iso()
                task_rec["detail"] = f"正在生成角色参考图 [{cid}/{sid}]"
                sync_task_id = task_rec["id"]
            self._save_state()

        try:
            if not use_real_comfy:
                if not caps["exists"] or not caps["has_video"]:
                    raise RuntimeError(f"llmoo video 引擎不可用 ({caps['llmoo_bin']})")
                if not self.models["video_dit"]:
                    raise RuntimeError(f"未在 {self.models_dir} 找到 LTX-Video 模型权重")
            else:
                if not (self.models["video_dit"] and self.models["text_encoder"] and self.models["video_vae"]):
                    raise RuntimeError(f"未在 {self.models_dir} 找到完整 LTX-Video / T5 / VAE 权重")

            with self._lock:
                ch, st = self._get_stage_locked(cid, sid)
                zh_src = str(body.get("prompt") or st.get("visual_prompt") or ch.get("name", "")).strip()
                needs_tr = self._is_item_translation_dirty(st) or (bool(body.get("prompt")) and not body.get("prompt_en"))
                base_en = str(body.get("prompt_en") or st.get("visual_prompt_en") or "").strip()
                anchor = ch.get("visual_anchor", "")
            if needs_tr or not base_en or contains_cjk(base_en):
                tr_res = self._translate_prompt_with_engine(zh_src, [anchor])
                base_en = tr_res["text_en"]
                with self._lock:
                    ch, st = self._get_stage_locked(cid, sid)
                    if zh_src == st.get("visual_prompt", ""):
                        st["visual_prompt_en"] = base_en
                        st["translated_from_sha1"] = prompt_sha1(zh_src)
                        st["translation_dirty"] = False
                        st["translation_status"] = "ready"
            with self._lock:
                ch, st = self._get_stage_locked(cid, sid)
                portrait_prompt = strip_cjk(
                    f"Cinematic film still character portrait inside a warm golden chandelier-lit grand mansion hall, "
                    f"sharp medium close-up facing camera, {base_en}, "
                    f"{self.state.get('global_style_prompt', '')}"
                )
                neg_prompt = self.state.get("negative_prompt", "")
                vdef = self.state["video_defaults"]
                width = int(body.get("width") or vdef.get("width", 512))
                height = int(body.get("height") or vdef.get("height", 320))
                is_distilled = self._is_distilled_video_model()
                steps = int(body.get("steps") or (8 if is_distilled else 20))
                seed = int(body["seed"]) if body.get("seed") is not None else (int(time.time() * 1000) % 1000000)

            stage_dir = self.characters_dir / cid / sid
            stage_dir.mkdir(parents=True, exist_ok=True)
            ref_id = f"ai_ref_{seed}_{int(time.time())}"
            out_png = stage_dir / f"{ref_id}.png"
            tmp_out = stage_dir / f"{ref_id}.tmp.png"
            tmp_out.unlink(missing_ok=True)

            if use_real_comfy:
                tmp_vid = stage_dir / f"{ref_id}.tmp.mp4"
                tmp_vid.unlink(missing_ok=True)
                cmd = [
                    self.comfyui_python,
                    self.comfyui_worker_script,
                    "--comfy-dir",
                    self.comfyui_dir,
                    "--dit",
                    self.models["video_dit"],
                    "--t5",
                    self.models["text_encoder"],
                    "--vae",
                    self.models["video_vae"],
                    "--prompt",
                    portrait_prompt,
                    "--negative-prompt",
                    neg_prompt,
                    "--width",
                    str(width),
                    "--height",
                    str(height),
                    "--frames",
                    "1",
                    "--fps",
                    "10",
                    "--steps",
                    str(steps),
                    "--cfg",
                    str(float(vdef.get("cfg", 3.0))),
                    "--seed",
                    str(seed),
                    "-o",
                    str(tmp_vid),
                ]
                tmp_out = tmp_vid
            else:
                cmd = [
                    self.llmoo_bin,
                    "video",
                    "-m",
                    self.models["video_dit"],
                    "--arch",
                    "ltx_video",
                    "-p",
                    portrait_prompt,
                    "--size",
                    f"{width}x{height}",
                    "--frames",
                    "1",
                    "--steps",
                    str(steps),
                    "--seed",
                    str(seed),
                    "-o",
                    str(tmp_out),
                ]
                if is_distilled:
                    cmd += ["--distilled", "--scheduler", "ltx_distilled", "--cfg", "1.0"]
                else:
                    cmd += ["--scheduler", "euler", "--cfg", str(float(vdef.get("cfg", 3.0)))]
                if self.backend and self.backend != "auto":
                    cmd += ["--backend", self.backend]
                if neg_prompt:
                    cmd += ["--negative-prompt", neg_prompt]
                if self.models["text_encoder"]:
                    cmd += ["--t5", self.models["text_encoder"]]
                if self.models["video_vae"]:
                    cmd += ["--vae", self.models["video_vae"]]
                if caps.get("has_max_prompt_tokens"):
                    cmd += ["--max-prompt-tokens", "4096"]

            t0 = time.time()
            rc, log_tail = self._run_subprocess(cmd, timeout_sec=600)
            elapsed_ms = (time.time() - t0) * 1000.0
            if rc != 0 or not tmp_out.is_file() or tmp_out.stat().st_size < 64:
                tmp_out.unlink(missing_ok=True)
                err = (log_tail.strip().splitlines()[-1] if log_tail.strip() else f"rc={rc}")[:240]
                raise RuntimeError(f"本地 AI 肖像生成失败: {err}")

            # Verify PNG magic; if engine wrote MP4 container, extract frame 0 via ffmpeg
            magic = tmp_out.read_bytes()[:8]
            if magic.startswith(b"\x89PNG"):
                os.replace(tmp_out, out_png)
            elif shutil.which("ffmpeg"):
                ff = subprocess.run(
                    ["ffmpeg", "-y", "-v", "error", "-i", str(tmp_out), "-frames:v", "1", str(out_png)],
                    capture_output=True,
                    timeout=30,
                )
                tmp_out.unlink(missing_ok=True)
                if ff.returncode != 0 or not out_png.is_file():
                    raise RuntimeError("AI 肖像帧提取失败")
            else:
                os.replace(tmp_out, out_png)

            with self._lock:
                ch, st = self._get_stage_locked(cid, sid)
                rel = f"characters/{cid}/{sid}/{out_png.name}"
                is_prim = len(st["ref_images"]) == 0 or bool(body.get("set_primary", False))
                if is_prim:
                    for r in st["ref_images"]:
                        r["is_primary"] = False
                item = {
                    "id": ref_id,
                    "rel_path": rel,
                    "filename": out_png.name,
                    "is_primary": is_prim,
                    "source": "ai_generated",
                    "video_engine": eng,
                    "seed": seed,
                    "generation_ms": round(elapsed_ms, 1),
                    "size_bytes": out_png.stat().st_size,
                    "created_at": now_iso(),
                }
                if is_prim:
                    st["ref_images"].insert(0, item)
                else:
                    st["ref_images"].append(item)
                ch["updated_at"] = now_iso()
                ch_snap = copy.deepcopy(ch)
                st_snap = copy.deepcopy(st)
                if sync_task_id:
                    t = self._find_task_locked(sync_task_id)
                    if t:
                        t["status"] = "completed"
                        t["progress"] = 1.0
                        t["detail"] = f"肖像已生成 ({elapsed_ms/1000:.2f}s)"
                        t["finished_seq"] = self._next_task_seq_locked()
                        t["finished_at"] = now_iso()
                        t["updated_at"] = now_iso()
                    self._prune_finished_tasks_locked()

            self._append_event("character", f"AI 生成角色参考图 [{cid}/{sid}/{eng}] ({elapsed_ms/1000:.2f}s, seed={seed})")
            self._save_state()
            return {"ok": True, "ref_image": item, "stage": st_snap, "character": ch_snap, "task_id": sync_task_id or _from_worker_task_id}
        except Exception as exc:
            if sync_task_id:
                with self._lock:
                    t = self._find_task_locked(sync_task_id)
                    if t:
                        t["status"] = "failed"
                        t["error"] = str(exc)[:300]
                        t["detail"] = f"失败: {exc}"[:300]
                        t["finished_seq"] = self._next_task_seq_locked()
                        t["finished_at"] = now_iso()
                        t["updated_at"] = now_iso()
                    self._prune_finished_tasks_locked()
                self._save_state()
            raise

    # ------------------------------------------------------------------
    # Priority Task Queue & Jump-Queue Management
    # ------------------------------------------------------------------
    def _next_task_seq_locked(self) -> int:
        self._task_seq += 1
        return self._task_seq

    def _next_job_id_locked(self) -> str:
        self._task_id_counter += 1
        return f"task_{int(time.time() * 1000)}_{self._task_id_counter}"

    def _init_tasks_after_load_locked(self) -> None:
        tasks = self.state.setdefault("tasks", [])
        if not isinstance(tasks, list):
            tasks = []
            self.state["tasks"] = tasks
        max_seq = 0
        for i, t in enumerate(tasks, 1):
            if not isinstance(t, dict):
                continue
            t.setdefault("id", t.get("job_id") or f"task_legacy_{i}")
            t.setdefault("job_id", t["id"])
            t.setdefault("media_kind", "video")
            t.setdefault("media_label", "视" if t["media_kind"] == "video" else ("图" if t["media_kind"] == "image" else "音"))
            eng = str(t.get("engine") or "llmoo")
            t["engine"] = eng
            t.setdefault("engine_code", "H" if eng == "minimax_h3" else ("P" if eng == "comfyui" else "L"))
            t.setdefault("jump_count", 0)
            t.setdefault("created_seq", i)
            t.setdefault("jumped_seq", 0)
            t.setdefault("jump_top_seq", 0)
            t.setdefault("finished_seq", i if t.get("status") not in ("running", "queued", "reloading") else 0)
            max_seq = max(
                max_seq,
                int(t.get("created_seq") or 0),
                int(t.get("jumped_seq") or 0),
                int(t.get("jump_top_seq") or 0),
                int(t.get("finished_seq") or 0),
            )
        self._task_seq = max_seq
        # Mark any lingering running/queued tasks from a previous server process as cancelled
        for t in tasks:
            if t.get("status") in ("running", "queued", "reloading"):
                t["status"] = "cancelled"
                t["detail"] = "服务重启中断"
                t["finished_seq"] = self._next_task_seq_locked()
                t["finished_at"] = now_iso()
                t["updated_at"] = now_iso()
        self._prune_finished_tasks_locked()

    @staticmethod
    def _task_queue_priority_key(task: Dict[str, Any]) -> Tuple[int, int, int]:
        """Priority order among queued tasks (lower tuple runs & displays earlier):
        1) jump_count >= 2: front of jump queue (most recently double-jumped first)
        2) jump_count == 1: jump queue (FIFO by jumped_seq)
        3) jump_count == 0: normal queue (earliest to latest by created_seq)
        """
        jc = int(task.get("jump_count") or 0)
        if jc >= 2:
            return (0, -int(task.get("jump_top_seq") or 0), int(task.get("created_seq") or 0))
        if jc == 1:
            return (1, int(task.get("jumped_seq") or 0), int(task.get("created_seq") or 0))
        return (2, int(task.get("created_seq") or 0), 0)

    @classmethod
    def _task_display_sort_key(cls, task: Dict[str, Any]) -> Tuple[int, int, int, int]:
        """Full display order:
        0) running ("第一个是处理中的")
        1) queued: jump queue (x2 front -> x1 FIFO) -> normal queue (earliest -> latest)
        2) completed / failed / cancelled ("已完成的在最底部", newest finished first)
        """
        st = str(task.get("status") or "")
        if st in ("running", "reloading"):
            return (0, 0, int(task.get("created_seq") or 0), 0)
        if st == "queued":
            p0, p1, p2 = cls._task_queue_priority_key(task)
            return (1, p0, p1, p2)
        return (2, -int(task.get("finished_seq") or 0), -int(task.get("created_seq") or 0), 0)

    def _find_task_locked(self, task_id: str) -> Optional[Dict[str, Any]]:
        if not task_id:
            return None
        for t in self.state.get("tasks") or []:
            if t.get("id") == task_id or t.get("job_id") == task_id:
                return t
        return None

    def _prune_finished_tasks_locked(self, max_finished: int = 200) -> None:
        tasks = self.state.setdefault("tasks", [])
        active = [t for t in tasks if t.get("status") in ("running", "queued", "reloading")]
        finished = [t for t in tasks if t.get("status") not in ("running", "queued", "reloading")]
        if len(finished) > max_finished:
            finished.sort(key=lambda t: (-int(t.get("finished_seq") or 0), -int(t.get("created_seq") or 0)))
            finished = finished[:max_finished]
        self.state["tasks"] = active + finished

    def _infer_task_meta_locked(self, job: Dict[str, Any]) -> Dict[str, Any]:
        jtype = str(job.get("type") or "")
        ep_id = str(job.get("episode_id") or self.state.get("active_episode_id") or "ep_01")
        if jtype == "generate_ref_image":
            media_kind = "image"
            media_label = "图"
            eng = self._normalize_video_engine(job.get("video_engine") or "llmoo")
            cid = str(job.get("character_id") or "")
            sid = str(job.get("stage_id") or "")
            cname = cid
            try:
                ch = self._get_character_locked(cid)
                cname = ch.get("name", cid).split("·")[0].strip()
            except KeyError:
                pass
            title = f"角色参考图 · {cname} ({sid})" if sid else f"角色参考图 · {cname}"
        elif jtype == "regen_segment":
            media_kind = "video"
            media_label = "视"
            eng = self._normalize_video_engine(job.get("video_engine"))
            s_idx = int(job.get("seg_idx") or 1)
            seg_title = f"S{s_idx:02d}"
            try:
                seg = self._get_segment_locked(s_idx, ep_id)
                seg_title = f"S{s_idx:02d} · {seg.get('title', '')}"
            except KeyError:
                pass
            mode_tag = "级联" if job.get("mode") == "cascade_from_here" else "重拍"
            title = f"[{ep_id}] {mode_tag} {seg_title}"
        elif jtype == "generate_all":
            if job.get("audio_only"):
                media_kind = "audio"
                media_label = "音"
                eng = "llmoo"
                title = f"[{ep_id}] 批量合成全部配音"
            else:
                media_kind = "video"
                media_label = "视"
                eng = self._normalize_video_engine(job.get("video_engine"))
                n_segs = 0
                try:
                    n_segs = len(self._get_episode_locked(ep_id).get("segments") or [])
                except KeyError:
                    pass
                if job.get("video_only") or job.get("force_videos"):
                    title = f"[{ep_id}] 重新生成本集视频 ({n_segs}镜)"
                else:
                    title = f"[{ep_id}] 一键生成本集 ({n_segs}镜)"
        elif jtype == "export_movie":
            media_kind = "video"
            media_label = "视"
            eng = self._normalize_video_engine(job.get("video_engine"))
            title = f"[{ep_id}] 合并导出 MP4"
        elif jtype == "regen_dialogue":
            media_kind = "audio"
            media_label = "音"
            eng = "llmoo"
            lid = str(job.get("line_id") or "")
            title = f"[{ep_id}] 合成配音 {lid}"
        elif jtype == "regen_character_lines":
            media_kind = "audio"
            media_label = "音"
            eng = "llmoo"
            cid = str(job.get("character_id") or "")
            title = f"批量更新角色配音 [{cid}]"
        else:
            media_kind = "video"
            media_label = "视"
            eng = self._normalize_video_engine(job.get("video_engine"))
            title = f"[{ep_id}] {jtype}"

        engine_code = "H" if eng == "minimax_h3" else ("P" if eng == "comfyui" else "L")
        return {
            "media_kind": media_kind,
            "media_label": media_label,
            "engine": eng,
            "engine_code": engine_code,
            "title": str(job.get("title") or title),
            "episode_id": ep_id,
        }

    def _create_task_record_locked(self, job: Dict[str, Any], initial_status: str = "queued") -> Dict[str, Any]:
        meta = self._infer_task_meta_locked(job)
        seq = self._next_task_seq_locked()
        ts = now_iso()
        rec: Dict[str, Any] = {
            "id": str(job["job_id"]),
            "job_id": str(job["job_id"]),
            "type": str(job.get("type") or ""),
            "media_kind": meta["media_kind"],
            "media_label": meta["media_label"],
            "engine": meta["engine"],
            "engine_code": meta["engine_code"],
            "status": initial_status,
            "title": meta["title"],
            "detail": "等待队列中..." if initial_status == "queued" else "正在执行...",
            "error": "",
            "episode_id": meta["episode_id"],
            "seg_idx": job.get("seg_idx"),
            "character_id": job.get("character_id") or "",
            "stage_id": job.get("stage_id") or "",
            "progress": 0.0,
            "jump_count": 0,
            "created_seq": seq,
            "jumped_seq": 0,
            "jump_top_seq": 0,
            "finished_seq": 0,
            "created_at": job.get("created_at") or ts,
            "started_at": ts if initial_status == "running" else "",
            "finished_at": "",
            "updated_at": ts,
        }
        self.state.setdefault("tasks", []).append(rec)
        return rec

    def _get_sorted_tasks_locked(
        self,
        status: str = "",
        media_kind: str = "",
        engine_code: str = "",
    ) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
        raw_tasks = [t for t in (self.state.get("tasks") or []) if isinstance(t, dict)]
        sorted_all = sorted(raw_tasks, key=self._task_display_sort_key)

        counts = {
            "all": len(sorted_all),
            "running": 0,
            "queued": 0,
            "jumped": 0,
            "completed": 0,
            "failed": 0,
            "failed_only": 0,
            "cancelled": 0,
        }
        queued_order: List[str] = []
        for t in sorted_all:
            st = str(t.get("status") or "")
            if st in ("running", "reloading"):
                counts["running"] += 1
            elif st == "queued":
                counts["queued"] += 1
                if int(t.get("jump_count") or 0) > 0:
                    counts["jumped"] += 1
                queued_order.append(str(t.get("id") or ""))
            elif st == "completed":
                counts["completed"] += 1
            elif st == "failed":
                counts["failed"] += 1
                counts["failed_only"] += 1
            elif st == "cancelled":
                counts["failed"] += 1
                counts["cancelled"] += 1

        want_st = (status or "").strip().lower()
        want_mk = (media_kind or "").strip().lower()
        want_ec = (engine_code or "").strip().upper()
        pos_map = {tid: idx + 1 for idx, tid in enumerate(queued_order)}
        first_queued_id = queued_order[0] if queued_order else ""

        out: List[Dict[str, Any]] = []
        for t in sorted_all:
            st = str(t.get("status") or "")
            if want_st and want_st != "all":
                if want_st == "running" and st not in ("running", "reloading"):
                    continue
                elif want_st == "queued" and st != "queued":
                    continue
                elif want_st == "completed" and st != "completed":
                    continue
                elif want_st == "failed" and st not in ("failed", "cancelled"):
                    continue
                elif want_st not in ("running", "queued", "completed", "failed") and st != want_st:
                    continue
            if want_mk and want_mk != "all" and str(t.get("media_kind") or "").lower() != want_mk:
                continue
            if want_ec and want_ec != "ALL" and str(t.get("engine_code") or "").upper() != want_ec:
                continue
            tc = copy.deepcopy(t)
            tid = str(tc.get("id") or "")
            tc["queue_position"] = pos_map.get(tid, 0)
            tc["is_jump_front"] = bool(st == "queued" and tid == first_queued_id and int(tc.get("jump_count") or 0) > 0)
            out.append(tc)
        return out, counts

    def list_tasks(self, status: str = "", media_kind: str = "", engine_code: str = "") -> Dict[str, Any]:
        with self._lock:
            tasks, counts = self._get_sorted_tasks_locked(status=status, media_kind=media_kind, engine_code=engine_code)
            return {"ok": True, "tasks": tasks, "counts": counts}

    def jump_task_queue(self, task_id: str, action: str = "jump") -> Dict[str, Any]:
        """Right-click jump-queue promotion for a queued task:
        - 1st jump (jump_count 0 -> 1): enters jump queue (behind existing jump tasks, ahead of normal queue)
        - 2nd jump (jump_count 1 -> 2): moves to the VERY FRONT of the jump queue!
        - action='unjump': returns task back to normal earliest-to-latest queue.
        """
        act = str(action or "jump").strip().lower()
        already_top = False
        with self._lock:
            task = self._find_task_locked(task_id)
            if task is None:
                raise KeyError(f"Unknown task id: {task_id}")
            if task.get("status") != "queued":
                raise RuntimeError("仅等待中的任务可插队")

            if act == "unjump":
                task["jump_count"] = 0
                task["jumped_seq"] = 0
                task["jump_top_seq"] = 0
                task["detail"] = "已退回普通等待队列"
                task["updated_at"] = now_iso()
            else:
                queued_tasks = [t for t in self.state.get("tasks", []) if t.get("status") == "queued"]
                queued_tasks.sort(key=self._task_queue_priority_key)
                cur_first_id = queued_tasks[0]["id"] if queued_tasks else ""
                jc = int(task.get("jump_count") or 0)
                if jc == 0:
                    task["jump_count"] = 1
                    task["jumped_seq"] = self._next_task_seq_locked()
                    task["detail"] = "已插队（进入插队队列）"
                    task["updated_at"] = now_iso()
                elif jc == 1:
                    task["jump_count"] = 2
                    task["jump_top_seq"] = self._next_task_seq_locked()
                    task["detail"] = "已二次插队（插队队列最前）"
                    task["updated_at"] = now_iso()
                else:
                    if task["id"] == cur_first_id:
                        already_top = True
                    else:
                        task["jump_count"] = 2
                        task["jump_top_seq"] = self._next_task_seq_locked()
                        task["detail"] = "已置顶到插队队列最前"
                        task["updated_at"] = now_iso()

            task_snap = copy.deepcopy(task)
            tasks, counts = self._get_sorted_tasks_locked()

        jc_label = "取消插队" if act == "unjump" else ("已在队首" if already_top else f"插队×{task_snap['jump_count']}")
        self._append_event("queue", f"任务 {task_snap['title']} {jc_label}")
        self._save_state()
        return {
            "ok": True,
            "already_top": already_top,
            "task": task_snap,
            "tasks": tasks,
            "counts": counts,
        }

    def cancel_task(self, task_id: str) -> Dict[str, Any]:
        """Cancel a single queued task without disturbing others, or stop the currently running task."""
        need_terminate = False
        with self._lock:
            task = self._find_task_locked(task_id)
            if task is None:
                raise KeyError(f"Unknown task id: {task_id}")
            st = str(task.get("status") or "")
            if st == "queued":
                self._queued_jobs = [j for j in self._queued_jobs if j.get("job_id") != task_id]
                task["status"] = "cancelled"
                task["detail"] = "已手动取消"
                task["finished_seq"] = self._next_task_seq_locked()
                task["finished_at"] = now_iso()
                task["updated_at"] = now_iso()
            elif st in ("running", "reloading"):
                if self._current_job and self._current_job.get("job_id") == task_id:
                    self._cancel_event.set()
                    task["detail"] = "正在中止..."
                    task["updated_at"] = now_iso()
                    need_terminate = True
            else:
                raise RuntimeError("该任务已结束，无法取消")
            tasks, counts = self._get_sorted_tasks_locked()
        if need_terminate:
            self._terminate_active_process()
        self._save_state()
        return {"ok": True, "tasks": tasks, "counts": counts}

    def clear_finished_tasks(self) -> Dict[str, Any]:
        with self._lock:
            self.state["tasks"] = [
                t for t in (self.state.get("tasks") or []) if t.get("status") in ("running", "queued", "reloading")
            ]
            tasks, counts = self._get_sorted_tasks_locked()
        self._save_state()
        return {"ok": True, "tasks": tasks, "counts": counts}

    def enqueue_job(self, job: Dict[str, Any]) -> Dict[str, Any]:
        job = copy.deepcopy(job)
        with self._lock:
            if not job.get("job_id") or self._find_task_locked(str(job["job_id"])) is not None:
                job["job_id"] = self._next_job_id_locked()
            job.setdefault("created_at", now_iso())
            job.setdefault("episode_id", self.state["active_episode_id"])
            if job.get("type") in ("generate_all", "regen_segment", "export_movie") and not job.get("audio_only"):
                job["video_engine"] = self._normalize_video_engine(job.get("video_engine"))
            elif job.get("type") == "generate_ref_image":
                job["video_engine"] = self._normalize_video_engine(job.get("video_engine") or "llmoo")
            if self._current_job is None:
                self._cancel_event.clear()
            task_rec = self._create_task_record_locked(job, initial_status="queued")
            self._queued_jobs.append(job)
            if self.state.get("job", {}).get("status") != "running":
                self.state["job"] = {
                    "status": "queued",
                    "job_id": job["job_id"],
                    "type": job["type"],
                    "episode_id": job["episode_id"],
                    "progress": 0.0,
                    "detail": f"任务已入队: {task_rec['title']}",
                    "updated_at": now_iso(),
                }
            task_snap = copy.deepcopy(task_rec)
            self._queue_cond.notify()
        self._save_state()
        return {
            "ok": True,
            "job_id": job["job_id"],
            "type": job["type"],
            "episode_id": job["episode_id"],
            "task": task_snap,
        }

    def _set_job_progress(self, status: str, progress: float, detail: str, extra: Optional[Dict[str, Any]] = None) -> None:
        with self._lock:
            j = self.state.setdefault("job", {})
            j["status"] = status
            j["progress"] = round(max(0.0, min(1.0, progress)), 4)
            j["detail"] = detail
            j["updated_at"] = now_iso()
            if extra:
                j.update(extra)
            cur_jid = str(j.get("job_id") or (self._current_job.get("job_id") if self._current_job else "") or "")
            if cur_jid:
                t = self._find_task_locked(cur_jid)
                if t:
                    t["status"] = status
                    t["progress"] = j["progress"]
                    t["detail"] = detail
                    t["updated_at"] = j["updated_at"]
                    if status == "failed":
                        t["error"] = detail
                    if status in ("completed", "failed", "cancelled") and not t.get("finished_seq"):
                        t["finished_seq"] = self._next_task_seq_locked()
                        t["finished_at"] = j["updated_at"]
        self._save_state()

    def _pop_next_priority_job_locked(self) -> Dict[str, Any]:
        """Select and remove the highest-priority queued job matching `_task_queue_priority_key`."""
        best_idx = 0
        best_key: Optional[Tuple[int, int, int]] = None
        for i, cand in enumerate(self._queued_jobs):
            t = self._find_task_locked(str(cand.get("job_id") or ""))
            key = self._task_queue_priority_key(t) if t else (2, i, 0)
            if best_key is None or key < best_key:
                best_key = key
                best_idx = i
        return self._queued_jobs.pop(best_idx)

    def _worker_loop(self) -> None:
        while True:
            with self._queue_cond:
                while not self._queued_jobs:
                    self._queue_cond.wait()
                job = self._pop_next_priority_job_locked()
                self._cancel_event.clear()
                self._current_job = job
                t = self._find_task_locked(str(job.get("job_id") or ""))
                title = t.get("title", job.get("type", "")) if t else job.get("type", "")
                ts_now = now_iso()
                if t:
                    t["status"] = "running"
                    t["progress"] = 0.0
                    t["detail"] = f"正在执行: {title}"
                    t["started_at"] = ts_now
                    t["updated_at"] = ts_now
                self.state["job"] = {
                    "status": "running",
                    "job_id": job.get("job_id", ""),
                    "type": job.get("type", ""),
                    "episode_id": job.get("episode_id", self.state["active_episode_id"]),
                    "progress": 0.0,
                    "detail": f"正在执行: {title}",
                    "started_at": ts_now,
                    "updated_at": ts_now,
                }
                if job.get("type") in ("generate_all", "regen_segment", "regen_character_lines"):
                    self.state["pending_resume_job"] = copy.deepcopy(job)
            self._save_state()

            interrupted_for_reload = False
            try:
                jtype = job.get("type")
                if jtype == "generate_all":
                    self._run_generate_all(job)
                elif jtype == "regen_segment":
                    self._run_regen_segment(job)
                elif jtype == "regen_dialogue":
                    self._run_regen_dialogue(job)
                elif jtype == "regen_character_lines":
                    self._run_regen_character_lines(job)
                elif jtype == "export_movie":
                    self._run_export_movie(job)
                elif jtype == "generate_ref_image":
                    body = copy.deepcopy(job.get("body") or {})
                    if job.get("video_engine"):
                        body["video_engine"] = job["video_engine"]
                    self.generate_stage_ref_image(
                        str(job["character_id"]),
                        str(job["stage_id"]),
                        body,
                        _from_worker_task_id=str(job.get("job_id") or ""),
                    )
                else:
                    raise RuntimeError(f"Unknown job type: {jtype}")

                if self._reload_interrupt_event.is_set():
                    interrupted_for_reload = True
                    self._set_job_progress("reloading", self.state["job"].get("progress", 0.0), "引擎热更新中断，即将无缝断点续跑...")
                elif self._cancel_event.is_set():
                    self._set_job_progress("cancelled", self.state["job"].get("progress", 0.0), "任务已取消")
                else:
                    self._set_job_progress("completed", 1.0, f"任务完成: {jtype}")
            except Exception as exc:
                if self._reload_interrupt_event.is_set():
                    interrupted_for_reload = True
                    self._set_job_progress("reloading", self.state["job"].get("progress", 0.0), "引擎热更新中断，即将无缝断点续跑...")
                elif self._cancel_event.is_set():
                    self._set_job_progress("cancelled", self.state["job"].get("progress", 0.0), "任务已取消")
                else:
                    self._append_event("error", f"任务失败 ({job.get('type')}): {exc}")
                    self._set_job_progress("failed", self.state["job"].get("progress", 0.0), f"失败: {exc}")
            finally:
                with self._lock:
                    self._current_job = None
                    if not interrupted_for_reload:
                        self.state["pending_resume_job"] = None
                    self._prune_finished_tasks_locked()
                    if self._queued_jobs and not interrupted_for_reload:
                        self.state["job"]["status"] = "queued"
                        self.state["job"]["detail"] = f"准备执行下一个等待任务 ({len(self._queued_jobs)} 待处理)..."
                        self.state["job"]["updated_at"] = now_iso()
                self._save_state()

    # ------------------------------------------------------------------
    # Low-Level Subprocess Runner
    # ------------------------------------------------------------------
    def _run_subprocess(
        self,
        cmd: List[str],
        on_line: Optional[Callable[[str], None]] = None,
        timeout_sec: int = 1800,
    ) -> Tuple[int, str]:
        env = os.environ.copy()
        if self.backend and self.backend != "auto":
            env["LLMOO_BACKEND"] = self.backend
        bin_dir = str(Path(self.llmoo_bin).parent)
        ld_key = "DYLD_LIBRARY_PATH" if platform.system() == "Darwin" else "LD_LIBRARY_PATH"
        existing_ld = env.get(ld_key, "")
        plugin_dirs = [bin_dir, str(Path(bin_dir) / "lib"), str(Path(bin_dir) / "bin")]
        env[ld_key] = ":".join(plugin_dirs + ([existing_ld] if existing_ld else []))

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
        )
        with self._proc_lock:
            self._active_proc = proc

        lines: List[str] = []
        t0 = time.time()
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                lines.append(line)
                if len(lines) > 400:
                    lines = lines[-300:]
                if on_line:
                    on_line(line.rstrip())
                if self._cancel_event.is_set() or self._reload_interrupt_event.is_set():
                    self._terminate_active_process()
                    break
                if time.time() - t0 > timeout_sec:
                    self._terminate_active_process()
                    lines.append(f"[timeout after {timeout_sec}s]")
                    break
            rc = proc.wait()
            return rc, "\n".join(lines)
        finally:
            if proc.stdout is not None:
                try:
                    proc.stdout.close()
                except Exception:
                    pass
            with self._proc_lock:
                if self._active_proc is proc:
                    self._active_proc = None

    # ------------------------------------------------------------------
    # Character Stage Prompt + Multi-Ref Image Collection & Boundary Helpers
    # ------------------------------------------------------------------
    def _collect_segment_character_conditioning_locked(
        self,
        ep_id: str,
        seg: Dict[str, Any],
        max_refs: int = 4,
    ) -> Tuple[List[str], List[Path], List[Dict[str, Any]]]:
        """Resolve all participating characters' active stage visual_prompt_en & up to 4 ref_image paths."""
        ts_sec = float(seg.get("global_start") or 0.0)
        char_map = {c["id"]: c for c in self.state["characters"]}
        anchors: List[str] = []
        resolved_meta: List[Dict[str, Any]] = []
        primary_paths: List[Path] = []
        extra_paths: List[Path] = []
        seen_paths: set[str] = set()

        for cid in seg.get("characters") or []:
            ch = char_map.get(cid)
            if not ch:
                continue
            st = resolve_character_stage(ch, ep_id, ts_sec)
            vp_en = str(st.get("visual_prompt_en") or ch.get("visual_anchor") or "").strip()
            if vp_en and contains_cjk(vp_en):
                vp_en = translate_zh_to_en_prompt(vp_en)["text_en"]
            if vp_en:
                anchors.append(vp_en)

            st_refs = list(st.get("ref_images") or [])
            # Put primary first
            st_refs.sort(key=lambda r: (0 if (isinstance(r, dict) and r.get("is_primary")) else 1))
            char_ref_rels: List[str] = []
            picked_primary = False
            for r in st_refs:
                rel = extract_ref_image_rel(r)
                if not rel:
                    continue
                abs_p = (self.studio_root / rel) if not os.path.isabs(rel) else Path(rel)
                if not abs_p.is_file():
                    continue
                key = str(abs_p.resolve())
                if key in seen_paths:
                    continue
                seen_paths.add(key)
                char_ref_rels.append(rel)
                if not picked_primary:
                    primary_paths.append(abs_p)
                    picked_primary = True
                else:
                    extra_paths.append(abs_p)

            resolved_meta.append(
                {
                    "character_id": cid,
                    "character_name": ch.get("name", cid),
                    "stage_id": st.get("stage_id", ""),
                    "stage_label": st.get("label", ""),
                    "episode_id": st.get("episode_id", "*"),
                    "ref_images": char_ref_rels,
                }
            )

        selected_paths = (primary_paths + extra_paths)[:max_refs]
        return anchors, selected_paths, resolved_meta

    def _build_full_prompt(
        self,
        seg: Dict[str, Any],
        char_anchors: Optional[List[str]] = None,
    ) -> str:
        """Build pure-English T5-v1.1-XXL prompt (guaranteed ZERO CJK characters)."""
        raw_en = str(seg.get("visual_prompt_en") or seg.get("prompt") or "").strip()
        raw_zh = str(seg.get("visual_prompt") or seg.get("scene_zh") or "").strip()

        if not raw_en or contains_cjk(raw_en):
            tr = translate_zh_to_en_prompt(raw_zh or raw_en, char_anchors)
            base = tr["text_en"]
        else:
            base = raw_en

        parts = [base]
        low_base = base.lower()
        for anc in (char_anchors or []):
            clean_anc = strip_cjk(anc)
            # Add character stage visual anchor if its core signature isn't already present
            if clean_anc and clean_anc[:36].lower() not in low_base:
                parts.append(clean_anc)
        style = strip_cjk(self.state.get("global_style_prompt", "").strip())
        if style and style.lower() not in low_base:
            parts.append(style)
        return strip_cjk(", ".join(p for p in parts if p))

    def _extract_jpeg_thumb(self, video_path: Path, thumb_jpg: Path) -> bool:
        if not video_path.is_file() or not shutil.which("ffmpeg"):
            return False
        thumb_jpg.parent.mkdir(parents=True, exist_ok=True)
        r = subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", str(video_path), "-frames:v", "1", "-vf", "scale=256:-1", "-q:v", "4", str(thumb_jpg)],
            capture_output=True,
            timeout=15,
        )
        return r.returncode == 0 and thumb_jpg.is_file()

    def _ensure_neighbor_boundary_frame(
        self,
        ep_id: str,
        neighbor_seg: Dict[str, Any],
        which: str,
        video_engine: Optional[str] = None,
    ) -> Optional[Path]:
        """Auto-restore neighbor's boundary frame PNG from engine-scoped export MP4 if slice_deleted."""
        eng = self._normalize_video_engine(video_engine)
        self._ensure_segment_engine_states(neighbor_seg, ep_id)
        nst = neighbor_seg["engine_states"][eng]
        rel = nst["tail_thumb_rel"] if which == "tail" else nst["head_thumb_rel"]
        out_png = self.studio_root / rel
        if out_png.is_file() and out_png.stat().st_size > 64:
            return out_png

        # First check if loose mp4 still exists
        loose_mp4 = self.studio_root / nst["video_rel"]
        if loose_mp4.is_file() and loose_mp4.stat().st_size > 512:
            ht = self.studio_root / nst["head_thumb_rel"]
            tt = self.studio_root / nst["tail_thumb_rel"]
            extract_boundary_thumbnails(loose_mp4, ht, tt)
            return out_png if out_png.is_file() else None

        # Auto-restore boundary frame from engine-scoped merged MP4 using saved merged timestamps!
        exp_mp4 = self._ep_export_mp4(ep_id, eng)
        m_start = nst.get("merged_start_sec")
        m_end = nst.get("merged_end_sec")
        if not (exp_mp4.is_file() and m_start is not None and m_end is not None and shutil.which("ffmpeg")):
            return None

        ts = max(float(m_start), float(m_end) - 0.08) if which == "tail" else max(0.0, float(m_start))
        out_png.parent.mkdir(parents=True, exist_ok=True)
        ff = subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-ss",
                f"{ts:.4f}",
                "-i",
                str(exp_mp4),
                "-frames:v",
                "1",
                str(out_png),
            ],
            capture_output=True,
            timeout=20,
        )
        if ff.returncode == 0 and out_png.is_file() and out_png.stat().st_size > 64:
            self._append_event(
                "restore",
                f"[{eng}] 自动从 {self._ep_export_mp4_rel(ep_id, eng)} ({ts:.2f}s) 还原相邻镜头 {neighbor_seg['id']} {'尾' if which == 'tail' else '首'}帧用于连续重绘",
            )
            return out_png
        return None

    def _same_scene_group(self, seg_a: Optional[Dict[str, Any]], seg_b: Optional[Dict[str, Any]]) -> bool:
        if not seg_a or not seg_b:
            return False
        ga = str(seg_a.get("scene_group") or "").strip()
        gb = str(seg_b.get("scene_group") or "").strip()
        if not ga and not gb:
            return True
        return ga == gb

    # ------------------------------------------------------------------
    # Background Idle Async Translator + Pre-Render Ensure-Translated Gate
    # ------------------------------------------------------------------
    def _is_gpu_busy(self) -> bool:
        with self._lock:
            if self._current_job is not None or bool(self._queued_jobs):
                return True
        with self._proc_lock:
            if self._active_proc is not None:
                return True
        return False

    def _is_item_translation_dirty(self, item: Dict[str, Any]) -> bool:
        zh = str(item.get("visual_prompt") or "").strip()
        en = str(item.get("visual_prompt_en") or "").strip()
        if not zh:
            return False
        if item.get("translation_dirty"):
            return True
        if not en or contains_cjk(en):
            return True
        if item.get("translated_from_sha1") != prompt_sha1(zh):
            return True
        return False

    def _get_translator_status_locked(self) -> Dict[str, Any]:
        dirty_segs = 0
        dirty_stages = 0
        for ep in self.state.get("episodes") or []:
            for s in ep.get("segments") or []:
                if self._is_item_translation_dirty(s):
                    dirty_segs += 1
        for ch in self.state.get("characters") or []:
            for st in ch.get("stages") or []:
                if self._is_item_translation_dirty(st):
                    dirty_stages += 1
        return {
            "enabled": self.enable_idle_translator,
            "dirty_segments": dirty_segs,
            "dirty_stages": dirty_stages,
            "dirty_total": dirty_segs + dirty_stages,
            "active_item": self._translator_active_item or "",
            "gpu_busy_yielding": self._is_gpu_busy(),
            "translator_model": self.models.get("translator_model", ""),
        }

    def _translate_prompt_with_engine(
        self,
        zh_text: str,
        character_anchors: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        return translate_zh_to_en_prompt(
            zh_text,
            character_anchors=character_anchors,
            llmoo_bin=self.llmoo_bin,
            translator_model=self.models.get("translator_model", ""),
            backend=self.backend,
        )

    def _find_next_dirty_item_locked(self) -> Optional[Tuple[str, Tuple[Any, ...], str, str]]:
        """Find next dirty character stage or video segment to translate when GPU is idle."""
        active_ep_id = self.state.get("active_episode_id")
        eps_ordered = sorted(
            self.state.get("episodes") or [],
            key=lambda e: (0 if e["id"] == active_ep_id else 1, e["id"]),
        )
        for ch in self.state.get("characters") or []:
            for st in ch.get("stages") or []:
                if self._is_item_translation_dirty(st):
                    zh = str(st.get("visual_prompt") or "").strip()
                    return ("stage", (ch["id"], st["stage_id"]), zh, prompt_sha1(zh))
        for ep in eps_ordered:
            for seg in ep.get("segments") or []:
                if self._is_item_translation_dirty(seg):
                    zh = str(seg.get("visual_prompt") or "").strip()
                    return ("segment", (ep["id"], int(seg["idx"])), zh, prompt_sha1(zh))
        return None

    def _translate_one_dirty_item(self, allow_when_busy: bool = False) -> bool:
        """Translate a single dirty segment or character stage. Returns True if work was performed."""
        if not allow_when_busy and self._is_gpu_busy():
            return False

        with self._lock:
            found = self._find_next_dirty_item_locked()
            if not found:
                return False
            kind, key, orig_zh, orig_sha = found
            if kind == "stage":
                cid, sid = key
                _, st = self._get_stage_locked(cid, sid)
                st["translation_status"] = "translating"
                label = f"stage:{cid}/{sid}"
            else:
                ep_id, seg_idx = key
                seg = self._get_segment_locked(seg_idx, ep_id)
                seg["translation_status"] = "translating"
                label = f"segment:{ep_id}/seg_{seg_idx:02d}"
            self._translator_active_item = label

        try:
            res = self._translate_prompt_with_engine(orig_zh)
            en_text = res["text_en"]
            src_tag = res["source"]
            with self._lock:
                if kind == "stage":
                    try:
                        _, st = self._get_stage_locked(key[0], key[1])
                    except KeyError:
                        return False
                    if prompt_sha1(st.get("visual_prompt", "")) == orig_sha:
                        st["visual_prompt_en"] = en_text
                        st["translated_from_sha1"] = orig_sha
                        st["translation_dirty"] = False
                        st["translation_status"] = "ready"
                    else:
                        st["translation_dirty"] = True
                        st["translation_status"] = "dirty"
                else:
                    try:
                        seg = self._get_segment_locked(key[1], key[0])
                    except KeyError:
                        return False
                    if prompt_sha1(seg.get("visual_prompt", "")) == orig_sha:
                        seg["visual_prompt_en"] = en_text
                        seg["prompt"] = en_text
                        seg["translated_from_sha1"] = orig_sha
                        seg["translation_dirty"] = False
                        seg["translation_status"] = "ready"
                    else:
                        seg["translation_dirty"] = True
                        seg["translation_status"] = "dirty"
            self._append_event("translator", f"空闲后台翻译完成 {label} ({src_tag})")
            self._save_state()
            return True
        finally:
            self._translator_active_item = None

    def _idle_translator_loop(self) -> None:
        while not self._translator_stop.is_set():
            if self._is_gpu_busy():
                self._translator_wake.wait(timeout=self.idle_translator_poll_sec)
                self._translator_wake.clear()
                continue
            try:
                did_work = self._translate_one_dirty_item(allow_when_busy=False)
            except Exception:
                did_work = False
            if not did_work:
                self._translator_wake.wait(timeout=self.idle_translator_poll_sec)
                self._translator_wake.clear()

    def _ensure_segment_and_stages_translated(self, ep_id: str, seg_idx: int) -> None:
        """Pre-render synchronous gate: translate seg & participating active stages if still dirty."""
        to_translate_stages: List[Tuple[str, str, str, str]] = []
        seg_need: Optional[Tuple[str, str]] = None

        with self._lock:
            self._recompute_timeline(ep_id)
            seg = self._get_segment_locked(seg_idx, ep_id)
            ts_sec = float(seg.get("global_start") or 0.0)
            char_map = {c["id"]: c for c in self.state["characters"]}
            for cid in seg.get("characters") or []:
                ch = char_map.get(cid)
                if not ch:
                    continue
                st = resolve_character_stage(ch, ep_id, ts_sec)
                if self._is_item_translation_dirty(st):
                    zh = str(st.get("visual_prompt") or "").strip()
                    to_translate_stages.append((cid, st["stage_id"], zh, prompt_sha1(zh)))
            if self._is_item_translation_dirty(seg):
                zh = str(seg.get("visual_prompt") or seg.get("scene_zh") or "").strip()
                seg_need = (zh, prompt_sha1(zh))

        changed = False
        for cid, sid, zh, sha in to_translate_stages:
            res = self._translate_prompt_with_engine(zh)
            with self._lock:
                try:
                    _, st = self._get_stage_locked(cid, sid)
                    if prompt_sha1(st.get("visual_prompt", "")) == sha:
                        st["visual_prompt_en"] = res["text_en"]
                        st["translated_from_sha1"] = sha
                        st["translation_dirty"] = False
                        st["translation_status"] = "ready"
                        changed = True
                except KeyError:
                    pass

        if seg_need is not None:
            zh, sha = seg_need
            res = self._translate_prompt_with_engine(zh)
            with self._lock:
                seg = self._get_segment_locked(seg_idx, ep_id)
                if prompt_sha1(seg.get("visual_prompt", "")) == sha:
                    seg["visual_prompt_en"] = res["text_en"]
                    seg["prompt"] = res["text_en"]
                    seg["translated_from_sha1"] = sha
                    seg["translation_dirty"] = False
                    seg["translation_status"] = "ready"
                    changed = True

        if changed:
            self._append_event("translator", f"生成前同步翻译完成 [{ep_id}/seg_{seg_idx:02d}]（含出场角色当前阶段）")
            self._save_state()

    # ------------------------------------------------------------------
    # Video Segment Generation (Dual-Engine: llmoo & ComfyUI + Scene-Aware Continuity)
    # ------------------------------------------------------------------
    def _generate_one_segment(
        self,
        seg_idx: int,
        episode_id: Optional[str] = None,
        video_engine: Optional[str] = None,
        init_first_lat: Optional[Path] = None,
        init_last_lat: Optional[Path] = None,
        init_first_frame: Optional[Path] = None,
        init_last_frame: Optional[Path] = None,
        mode_label: str = "sequential",
        progress_base: float = 0.0,
        progress_span: float = 1.0,
    ) -> None:
        caps = self.probe_engine()
        eng = self._normalize_video_engine(video_engine)
        is_mock_llmoo = "mock" in str(caps.get("version") or "").lower() or os.environ.get("DRAGON_COMFY_ALLOW_MOCK") == "1"
        use_real_comfy = (
            eng == "comfyui"
            and bool(self.comfyui_python and self.comfyui_dir and Path(self.comfyui_worker_script).is_file())
            and not is_mock_llmoo
        )
        h3_m = self.minimax_h3_models or {}
        use_real_h3 = (
            eng == "minimax_h3"
            and bool(
                self.minimax_h3_python
                and self.comfyui_dir
                and Path(self.minimax_h3_worker_script).is_file()
                and h3_m.get("dit")
                and h3_m.get("text_encoder")
                and h3_m.get("video_vae")
                and h3_m.get("audio_vae")
            )
            and not is_mock_llmoo
        )
        if eng == "llmoo":
            if not caps["exists"] or not caps["has_video"]:
                raise RuntimeError(f"llmoo video 引擎不可用 ({caps['llmoo_bin']})，等待引擎编译并热更新。")
            if not self.models["video_dit"]:
                raise RuntimeError(f"未在 {self.models_dir} 找到 LTX-Video-2B 模型权重。")
        elif eng == "minimax_h3":
            if not use_real_h3 and not is_mock_llmoo:
                missing = [k for k in ("dit", "text_encoder", "video_vae", "audio_vae") if not h3_m.get(k)]
                raise RuntimeError(
                    f"MiniMax H3 满血版 BF16 引擎尚未就绪 (missing={missing}, comfy_dir={self.comfyui_dir})，请确认权重已下载至 /Users/suremoon/workspace/llmoo/models/minimax-h3/。"
                )
        else:
            if not use_real_comfy and not is_mock_llmoo:
                raise RuntimeError("PyTorch / ComfyUI 引擎不可用，请确认 DRAGON_COMFY_PYTHON 与 DRAGON_COMFY_DIR。")
            if use_real_comfy and not (self.models["video_dit"] and self.models["text_encoder"] and self.models["video_vae"]):
                raise RuntimeError(f"未在 {self.models_dir} 找到完整 LTX-Video-2B / T5 / VAE 权重。")

        target_ep = episode_id or self.state["active_episode_id"]
        self._thermal_and_memory_guard(label=f"{target_ep}/{eng}/seg_{seg_idx:02d}", is_mock=is_mock_llmoo)
        if self._cancel_event.is_set() or self._reload_interrupt_event.is_set():
            return
        self._ensure_segment_and_stages_translated(target_ep, seg_idx)

        is_distilled = self._is_distilled_video_model()
        with self._lock:
            ep = self._get_episode_locked(episode_id)
            ep_id = ep["id"]
            self._recompute_timeline(ep_id)
            seg = self._get_segment_locked(seg_idx, ep_id)
            self._update_seg_engine_fields_locked(seg, ep_id, eng, {"status": "generating", "error": ""})
            vdef = self.state["video_defaults"]
            width = int(seg.get("width") or vdef["width"])
            height = int(seg.get("height") or vdef["height"])
            frames = int(seg.get("frames") or 33)
            fps = int(seg.get("fps") or vdef["fps"])
            rolling_enabled = bool(seg.get("rolling_enabled", vdef.get("rolling_enabled", fps >= 20)))
            roll_init = int(seg.get("rolling_init_latents") or vdef.get("rolling_init_latents") or 5)
            roll_pref = int(seg.get("rolling_prefix_latents") or vdef.get("rolling_prefix_latents") or 4)
            roll_ext = int(seg.get("rolling_extend_latents") or vdef.get("rolling_extend_latents") or 4)
            pref_aug = float(seg.get("prefix_noise_aug") if seg.get("prefix_noise_aug") is not None else vdef.get("prefix_noise_aug", 0.05))
            tail_k = int(seg.get("tail_latent_frames") or vdef.get("tail_latent_frames") or (roll_pref if rolling_enabled else 1))
            if use_real_h3:
                gen_frames = min(max(5, frames), 362)
            elif rolling_enabled and (use_real_comfy or caps.get("has_rolling_latents")):
                gen_frames = min(max(25, frames), 169)
            else:
                gen_frames = min(frames, 49) if frames > 49 else frames
            seg_steps = int(seg.get("steps") or vdef.get("steps") or (8 if (is_distilled or use_real_h3) else 30))
            seed = int(seg.get("seed") or (7900 + seg_idx))
            if use_real_h3:
                steps = max(4, seg_steps)
                cfg = 1.0
                scheduler = str(vdef.get("scheduler") or "simple")
                teacache = 0.0
            elif is_distilled:
                steps = seg_steps
                cfg = 1.0
                scheduler = "ltx_distilled"
                teacache = float(vdef.get("teacache", 0.15))
            else:
                steps = max(20, seg_steps)
                raw_cfg = float(vdef.get("cfg", 3.5))
                cfg = raw_cfg if raw_cfg >= 1.5 else 3.5
                raw_sched = str(vdef.get("scheduler") or "euler")
                scheduler = "euler" if "distilled" in raw_sched.lower() else raw_sched
                raw_tc = float(vdef.get("teacache", 0.0))
                teacache = 0.0 if (vdef.get("distilled") is True and raw_tc >= 0.14) else raw_tc
            b_strength = float(seg.get("boundary_strength") or vdef.get("boundary_strength", 0.92))
            seg_ref_strength = seg.get("ref_strength")
            char_anchors, ref_paths, resolved_meta = self._collect_segment_character_conditioning_locked(ep_id, seg, max_refs=4)
            raw_vp_en = str(seg.get("visual_prompt_en") or seg.get("prompt") or "").strip()
            if use_real_h3 and "integrated_multimodal_description:" in raw_vp_en:
                prompt = raw_vp_en
            else:
                prompt = self._build_full_prompt(seg, char_anchors)
            raw_chunks = seg.get("chunk_prompts") or []
            chunk_prompts_resolved: List[str] = []
            style_sfx = strip_cjk(self.state.get("global_style_prompt", "").strip())
            for ch_item in raw_chunks:
                txt = str(ch_item.get("prompt") if isinstance(ch_item, dict) else ch_item).strip()
                if not txt:
                    continue
                if contains_cjk(txt):
                    txt = translate_zh_to_en_prompt(txt, char_anchors)["text_en"]
                full_ch = strip_cjk(f"{txt}, {style_sfx}" if (style_sfx and style_sfx.lower() not in txt.lower()) else txt)
                if full_ch:
                    chunk_prompts_resolved.append(full_ch)
            neg_prompt = self.state.get("negative_prompt", "")
            seg_id = seg["id"]
            seg_title = seg["title"]
            prev_seg = self._find_segment_locked(seg_idx - 1, ep_id) if seg_idx > 1 else None
            next_seg = self._find_segment_locked(seg_idx + 1, ep_id)
            same_prev_scene = self._same_scene_group(prev_seg, seg)
            same_next_scene = self._same_scene_group(seg, next_seg)
            seg_cont = str(seg.get("continuity_mode") or "keep_ends")
            n_segs_ep = len(ep["segments"])
        self._save_state()

        # Scene-Aware Continuity Gate:
        # NEVER paste previous shot's latent/frame across a hard scene cut (different scene_group) or ref_only mode!
        if mode_label == "ref_only" or seg_cont == "ref_only" or not same_prev_scene:
            init_first_lat = None
            init_first_frame = None
        if mode_label == "ref_only" or not same_next_scene or (next_seg and next_seg.get("continuity_mode") == "ref_only"):
            init_last_lat = None
            init_last_frame = None

        seg_dir = self._ep_segments_dir(ep_id, eng)
        out_mp4 = seg_dir / f"{seg_id}.mp4"
        tmp_mp4 = seg_dir / f"{seg_id}.tmp.mp4"
        head_lat = seg_dir / f"{seg_id}.head.lat"
        tail_lat = seg_dir / f"{seg_id}.tail.lat"
        tmp_head_lat = seg_dir / f"{seg_id}.head.tmp.lat"
        tmp_tail_lat = seg_dir / f"{seg_id}.tail.tmp.lat"
        for p in (tmp_mp4, tmp_head_lat, tmp_tail_lat):
            if p.exists():
                p.unlink()

        used_ref_paths: List[str] = []
        used_first_lat = False
        used_last_lat = False
        used_first_frame = False
        used_last_frame = False

        chunks_json_path: Optional[Path] = None
        if chunk_prompts_resolved:
            chunks_json_path = seg_dir / f"{seg_id}.chunks.json"
            chunks_json_path.write_text(json.dumps(chunk_prompts_resolved, ensure_ascii=False, indent=2), encoding="utf-8")

        h3_stats_json_path = seg_dir / f"{seg_id}.stats.json"
        if use_real_h3:
            cmd = [
                self.minimax_h3_python,
                self.minimax_h3_worker_script,
                "--comfy-dir",
                self.comfyui_dir,
                "--dit",
                h3_m["dit"],
                "--text-encoder",
                h3_m["text_encoder"],
                "--video-vae",
                h3_m["video_vae"],
                "--audio-vae",
                h3_m["audio_vae"],
                "--prompt",
                prompt,
                "--width",
                str(width),
                "--height",
                str(height),
                "--frames",
                str(gen_frames),
                "--fps",
                str(fps),
                "--steps",
                str(steps),
                "--seed",
                str(seed),
                "--save-head-frame",
                str(seg_dir / f"{seg_id}_head.png"),
                "--save-tail-frame",
                str(seg_dir / f"{seg_id}_tail.png"),
                "--stats-json",
                str(h3_stats_json_path),
                "-o",
                str(tmp_mp4),
            ]
            if h3_m.get("turbo_lora") and steps <= 12:
                cmd += ["--turbo-lora", h3_m["turbo_lora"]]
            else:
                cmd += ["--no-turbo-lora"]
            if init_first_frame and init_first_frame.is_file():
                cmd += ["--init-first-frame", str(init_first_frame)]
                used_first_frame = True
            if init_last_frame and init_last_frame.is_file():
                cmd += ["--init-last-frame", str(init_last_frame)]
                used_last_frame = True
        elif use_real_comfy:
            cmd = [
                self.comfyui_python,
                self.comfyui_worker_script,
                "--comfy-dir",
                self.comfyui_dir,
                "--dit",
                self.models["video_dit"],
                "--t5",
                self.models["text_encoder"],
                "--vae",
                self.models["video_vae"],
                "--prompt",
                prompt,
                "--negative-prompt",
                neg_prompt,
                "--width",
                str(width),
                "--height",
                str(height),
                "--frames",
                str(gen_frames),
                "--fps",
                str(fps),
                "--steps",
                str(steps),
                "--cfg",
                str(cfg),
                "--seed",
                str(seed),
                "--save-tail-latent",
                str(tmp_tail_lat),
                "--tail-latent-frames",
                str(tail_k),
                "-o",
                str(tmp_mp4),
            ]
            if rolling_enabled:
                cmd += [
                    "--init-latents",
                    str(roll_init),
                    "--prefix-latents",
                    str(roll_pref),
                    "--extend-latents",
                    str(roll_ext),
                    "--prefix-noise-aug",
                    f"{pref_aug:.3f}",
                ]
            if chunks_json_path and chunks_json_path.is_file():
                cmd += ["--chunk-prompts-json", str(chunks_json_path)]
            if init_first_lat and init_first_lat.is_file():
                cmd += ["--init-prefix-latent", str(init_first_lat)]
                used_first_lat = True
            elif init_first_frame and init_first_frame.is_file():
                cmd += ["--init-first-frame", str(init_first_frame), "--boundary-strength", str(b_strength)]
                used_first_frame = True
        else:
            cmd = [
                self.llmoo_bin,
                "video",
                "-m",
                self.models["video_dit"],
                "--arch",
                "ltx_video",
                "-p",
                prompt,
                "--size",
                f"{width}x{height}",
                "--frames",
                str(gen_frames),
                "--fps",
                str(fps),
                "--steps",
                str(steps),
            ]
            if is_distilled:
                cmd += ["--distilled", "--scheduler", "ltx_distilled", "--cfg", "1.0"]
            else:
                cmd += ["--scheduler", scheduler, "--cfg", str(cfg)]
            cmd += [
                "--teacache",
                str(teacache),
                "--seed",
                str(seed),
                "-v",
                "-o",
                str(tmp_mp4),
            ]
            if eng != "llmoo":
                cmd += ["--engine-tag", eng]
            if self.backend and self.backend != "auto":
                cmd += ["--backend", self.backend]
            if neg_prompt:
                cmd += ["--negative-prompt", neg_prompt]
            if self.models["text_encoder"]:
                cmd += ["--t5", self.models["text_encoder"]]
            if self.models["video_vae"]:
                cmd += ["--vae", self.models["video_vae"]]
            if caps.get("has_max_prompt_tokens"):
                cmd += ["--max-prompt-tokens", "4096"]
            if rolling_enabled and caps.get("has_rolling_latents"):
                cmd += [
                    "--init-latents",
                    str(roll_init),
                    "--prefix-latents",
                    str(roll_pref),
                    "--extend-latents",
                    str(roll_ext),
                    "--prefix-noise-aug",
                    f"{pref_aug:.3f}",
                    "--tail-latent-frames",
                    str(tail_k),
                ]
                if chunks_json_path and chunks_json_path.is_file():
                    cmd += ["--chunk-prompts-json", str(chunks_json_path)]

            # Pass character/stage multi-reference image guides (up to 4) with gentle soft ref-strength
            if ref_paths and caps.get("has_ref_image"):
                has_boundary_pin = bool((init_first_lat and init_first_lat.is_file()) or (init_first_frame and init_first_frame.is_file()))
                max_refs = 2 if has_boundary_pin else 4
                for rp in ref_paths[:max_refs]:
                    cmd += ["--ref-image", str(rp)]
                    try:
                        used_ref_paths.append(str(rp.relative_to(self.studio_root)))
                    except ValueError:
                        used_ref_paths.append(str(rp))
                if caps.get("has_ref_strength") and used_ref_paths:
                    default_rs = 0.14 if has_boundary_pin else 0.18
                    ref_strength = float(seg_ref_strength if seg_ref_strength is not None else default_rs)
                    cmd += ["--ref-strength", f"{max(0.05, min(1.0, ref_strength)):.2f}"]

            if caps["has_continuity_latents"]:
                cmd += ["--save-head-latent", str(tmp_head_lat), "--save-tail-latent", str(tmp_tail_lat)]
                if init_first_lat and init_first_lat.is_file():
                    cmd += ["--init-first-latent", str(init_first_lat)]
                    used_first_lat = True
                elif init_first_frame and init_first_frame.is_file() and caps.get("has_init_first_frame"):
                    cmd += ["--init-first-frame", str(init_first_frame)]
                    used_first_frame = True
                if init_last_lat and init_last_lat.is_file() and caps.get("has_last_latent"):
                    cmd += ["--init-last-latent", str(init_last_lat)]
                    used_last_lat = True
                elif init_last_frame and init_last_frame.is_file() and caps.get("has_init_last_frame"):
                    cmd += ["--init-last-frame", str(init_last_frame)]
                    used_last_frame = True
                if caps.get("has_boundary_strength") and (used_first_lat or used_last_lat or used_first_frame or used_last_frame):
                    cmd += ["--boundary-strength", str(b_strength)]

        step_re = re.compile(r"\[step\s+(\d+)\s*/\s*(\d+)\]")

        def _on_line(line: str) -> None:
            m = step_re.search(line)
            if m:
                cur_s, tot_s = int(m.group(1)), max(1, int(m.group(2)))
                frac = progress_base + progress_span * (cur_s / float(tot_s))
                self._set_job_progress(
                    "running",
                    frac,
                    f"[{ep_id}/{eng}] 视频 {seg_id} ({seg_title}) · Step {cur_s}/{tot_s}",
                    {"active_segment": seg_idx, "active_step": cur_s, "total_steps": tot_s, "video_engine": eng},
                )

        t0 = time.time()
        rc, log_tail = self._run_subprocess(cmd, on_line=_on_line, timeout_sec=(7200 if use_real_h3 else 1800))
        elapsed_ms = (time.time() - t0) * 1000.0
        if not is_mock_llmoo:
            self._last_gpu_job_end_ts = time.time()

        if self._reload_interrupt_event.is_set() or self._cancel_event.is_set():
            for p in (tmp_mp4, tmp_head_lat, tmp_tail_lat):
                if p.exists():
                    p.unlink()
            with self._lock:
                seg = self._get_segment_locked(seg_idx, ep_id)
                est = seg["engine_states"][eng]
                self._update_seg_engine_fields_locked(
                    seg, ep_id, eng, {"status": "ready" if (out_mp4.is_file() or est.get("slice_deleted")) else "pending"}
                )
            self._save_state()
            return

        if rc != 0 or not tmp_mp4.is_file() or tmp_mp4.stat().st_size < 512:
            for p in (tmp_mp4, tmp_head_lat, tmp_tail_lat):
                if p.exists():
                    p.unlink()
            err_msg = (log_tail.strip().splitlines()[-1] if log_tail.strip() else f"exit code {rc}")[:240]
            with self._lock:
                seg = self._get_segment_locked(seg_idx, ep_id)
                self._update_seg_engine_fields_locked(seg, ep_id, eng, {"status": "failed", "error": err_msg})
            self._save_state()
            raise RuntimeError(f"{eng} video 失败 ({ep_id}/{seg_id}, rc={rc}): {err_msg}")

        fast_mp4 = seg_dir / f"{seg_id}.h264.tmp.mp4"
        if use_real_h3:
            # minimax_h3_video_worker already writes H.264 + 32kHz stereo AAC with +faststart; keep native stereo audio!
            os.replace(tmp_mp4, out_mp4)
        elif shutil.which("ffmpeg"):
            ff = subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-v",
                    "error",
                    "-i",
                    str(tmp_mp4),
                    "-c:v",
                    "libx264",
                    "-preset",
                    "fast",
                    "-crf",
                    "20",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    "-an",
                    str(fast_mp4),
                ],
                capture_output=True,
                timeout=60,
            )
            if ff.returncode == 0 and fast_mp4.is_file() and fast_mp4.stat().st_size > 512:
                os.replace(fast_mp4, out_mp4)
                tmp_mp4.unlink(missing_ok=True)
            else:
                fast_mp4.unlink(missing_ok=True)
                os.replace(tmp_mp4, out_mp4)
        else:
            os.replace(tmp_mp4, out_mp4)

        if tmp_head_lat.is_file():
            os.replace(tmp_head_lat, head_lat)
        if tmp_tail_lat.is_file():
            os.replace(tmp_tail_lat, tail_lat)

        vm = analyze_video_math(out_mp4)
        ht = seg_dir / f"{seg_id}_head.png"
        tt = seg_dir / f"{seg_id}_tail.png"
        thumb_jpg = seg_dir / f"{seg_id}.thumb.jpg"
        extract_boundary_thumbnails(out_mp4, ht, tt)
        self._extract_jpeg_thumb(out_mp4, thumb_jpg)

        cont_prev: Dict[str, Any] = {}
        frame_prev: Dict[str, Any] = {}
        if seg_idx > 1:
            prev_id = f"seg_{seg_idx - 1:02d}"
            prev_tail_lat = seg_dir / f"{prev_id}.tail.lat"
            prev_mp4 = seg_dir / f"{prev_id}.mp4"
            if prev_tail_lat.is_file() and head_lat.is_file():
                cont_prev = compute_latent_continuity(prev_tail_lat, head_lat)
            if prev_mp4.is_file():
                frame_prev = compute_boundary_frame_l1(prev_mp4, out_mp4)

        cont_next: Optional[Dict[str, Any]] = None
        frame_next: Optional[Dict[str, Any]] = None
        if seg_idx < n_segs_ep:
            next_id = f"seg_{seg_idx + 1:02d}"
            next_head_lat = seg_dir / f"{next_id}.head.lat"
            next_mp4 = seg_dir / f"{next_id}.mp4"
            if tail_lat.is_file() and next_head_lat.is_file():
                cont_next = compute_latent_continuity(tail_lat, next_head_lat)
            if next_mp4.is_file():
                frame_next = compute_boundary_frame_l1(out_mp4, next_mp4)

        h3_runtime_stats: Dict[str, Any] = {}
        if use_real_h3 and h3_stats_json_path.is_file():
            try:
                h3_runtime_stats = json.loads(h3_stats_json_path.read_text(encoding="utf-8"))
            except Exception:
                h3_runtime_stats = {}

        with self._lock:
            seg = self._get_segment_locked(seg_idx, ep_id)
            self._update_seg_engine_fields_locked(
                seg,
                ep_id,
                eng,
                {
                    "status": "ready",
                    "slice_deleted": False,
                    "actual_duration_sec": vm.get("duration_sec") or seg["duration_sec"],
                    "video_metrics": vm,
                    "h3_runtime_stats": h3_runtime_stats,
                    "continuity_from_prev": cont_prev,
                    "frame_boundary_from_prev": frame_prev,
                    "last_ref_images": used_ref_paths,
                    "last_resolved_stages": resolved_meta,
                    "last_continuity_applied": {
                        "video_engine": eng,
                        "same_prev_scene": same_prev_scene,
                        "same_next_scene": same_next_scene,
                        "used_first_latent": used_first_lat,
                        "used_last_latent": used_last_lat,
                        "used_first_frame": used_first_frame,
                        "used_last_frame": used_last_frame,
                        "ref_image_count": len(used_ref_paths),
                    },
                    "generation_ms": round(elapsed_ms, 1),
                    "engine_sha": caps.get("sha256", "") if eng == "llmoo" else eng,
                    "last_mode": mode_label,
                    "updated_at": now_iso(),
                    "error": "",
                },
            )
            if cont_next is not None or frame_next is not None:
                nseg = self._find_segment_locked(seg_idx + 1, ep_id)
                if nseg:
                    npatch: Dict[str, Any] = {}
                    if cont_next is not None:
                        npatch["continuity_from_prev"] = cont_next
                    if frame_next is not None:
                        npatch["frame_boundary_from_prev"] = frame_next
                    self._update_seg_engine_fields_locked(nseg, ep_id, eng, npatch)
            self._recompute_timeline(ep_id)

        l2_str = f" L2={cont_prev['l2_distance']}" if cont_prev.get("available") else ""
        ref_str = f" refs={len(used_ref_paths)}" if used_ref_paths else ""
        self._append_event(
            "video",
            f"[{ep_id}/{eng}] 完成镜头 {seg_id} ({elapsed_ms/1000:.2f}s, std={vm.get('pixel_std_avg')}, motion={vm.get('temporal_motion_l1')}{l2_str}{ref_str})",
        )
        self._save_state()

    # ------------------------------------------------------------------
    # TTS Synthesis (Consistent Character SpeakerProfile Across Episodes)
    # ------------------------------------------------------------------
    def _run_llmoo_tts_raw(
        self,
        text: str,
        out_wav: Path,
        temperature: float,
        seed: int,
        speaker_profile: Optional[Path] = None,
        save_speaker_profile: Optional[Path] = None,
        ref_wav: Optional[Path] = None,
        voice_prompt: str = "",
        voice_preset: str = "",
    ) -> Tuple[float, Dict[str, Any]]:
        caps = self.probe_engine()
        if not caps["exists"] or not caps["has_tts"]:
            raise RuntimeError(f"llmoo tts 引擎尚未就绪 ({caps['llmoo_bin']})。")
        if not (self.models["tts_model"] and self.models["tts_vocoder"]):
            raise RuntimeError(
                f"未在 {self.models_dir} 找到 OuteTTS-0.3-500M 或 WavTokenizer-Large-75-F16.gguf 权重。"
            )

        out_wav.parent.mkdir(parents=True, exist_ok=True)
        tf = caps["tts_flags"]
        max_expected_dur = max(5.5, len(text) * 0.42 + 1.5)
        best_tmp: Optional[Path] = None
        best_am: Optional[Dict[str, Any]] = None
        best_score = -1e9
        total_elapsed_ms = 0.0
        last_err = ""

        for attempt in range(3):
            cur_seed = seed + attempt * 137
            cur_temp = max(0.22, temperature - attempt * 0.05)
            cand_wav = out_wav.with_suffix(f".cand{attempt}.tmp.wav")
            cand_wav.unlink(missing_ok=True)

            cmd = [
                self.llmoo_bin,
                "tts",
                tf["model_flag"],
                self.models["tts_model"],
                "--vocoder",
                self.models["tts_vocoder"],
                "--text",
                text,
                tf["out_flag"],
                str(cand_wav),
            ]
            if tf["has_temp"]:
                cmd += ["--temp", f"{cur_temp:.3f}"]
            if tf["has_seed"]:
                cmd += ["--seed", str(cur_seed)]
            if tf["has_backend"] and self.backend and self.backend != "auto":
                cmd += ["--backend", self.backend]

            if speaker_profile and speaker_profile.is_file() and tf["has_speaker_profile"]:
                cmd += ["--speaker-profile", str(speaker_profile)]
            elif ref_wav and ref_wav.is_file() and tf["has_ref_wav"]:
                cmd += ["--ref-wav", str(ref_wav)]
            elif voice_preset and tf.get("has_voice"):
                cmd += ["--voice", voice_preset]
            elif voice_prompt and tf["has_voice_prompt"]:
                cmd += ["--voice-prompt", voice_prompt]

            if save_speaker_profile and tf["has_save_speaker_profile"] and attempt == 0:
                save_speaker_profile.parent.mkdir(parents=True, exist_ok=True)
                cmd += ["--save-speaker-profile", str(save_speaker_profile)]

            t0 = time.time()
            rc, log_tail = self._run_subprocess(cmd, timeout_sec=300)
            total_elapsed_ms += (time.time() - t0) * 1000.0

            if self._reload_interrupt_event.is_set() or self._cancel_event.is_set():
                cand_wav.unlink(missing_ok=True)
                if best_tmp:
                    best_tmp.unlink(missing_ok=True)
                return total_elapsed_ms, {"interrupted": True}

            if rc != 0 or not cand_wav.is_file() or cand_wav.stat().st_size < 128:
                cand_wav.unlink(missing_ok=True)
                last_err = (log_tail.strip().splitlines()[-1] if log_tail.strip() else f"exit code {rc}")[:240]
                continue

            am = analyze_wav_math(cand_wav)
            if not am.get("valid"):
                cand_wav.unlink(missing_ok=True)
                last_err = str(am.get("error", "invalid_wav"))
                continue

            act = float(am.get("active_ratio", 0.0))
            dur = float(am.get("duration_sec", 0.0))
            good_speech = am.get("non_silent") and act >= 0.35 and dur <= max_expected_dur
            score = act * 2.0 - max(0.0, dur - max_expected_dur) * 0.25 + (1.0 if am.get("non_silent") else -5.0)
            if score > best_score:
                if best_tmp and best_tmp.exists():
                    best_tmp.unlink(missing_ok=True)
                best_tmp = cand_wav
                best_am = am
                best_score = score
            else:
                cand_wav.unlink(missing_ok=True)

            if good_speech:
                break

        if best_tmp is None or best_am is None:
            raise RuntimeError(f"llmoo tts 失败: {last_err}")

        os.replace(best_tmp, out_wav)
        return total_elapsed_ms, best_am

    def _resolve_llmoo_voice_preset(self, ch: Dict[str, Any]) -> str:
        vsrc = str(ch.get("voice_source") or "preset")
        if vsrc != "preset" and not vsrc.startswith("preset:"):
            return ""
        pid = ch.get("preset_id") or ""
        for pr in self.state.get("voice_presets", []):
            if pr.get("id") == pid and pr.get("llmoo_voice"):
                return str(pr["llmoo_voice"])
        builtin = {"linxuan", "shifu", "wangmeifeng", "suqingxue", "suzhennan", "zhaomingcheng", "yanqingcheng", "crowd"}
        return ch["id"] if ch.get("id") in builtin else ""

    def _ensure_character_profile(self, cid: str) -> Path:
        with self._lock:
            ch = self._get_character_locked(cid)
            profile_path = self.studio_root / ch["profile_rel"]
            preview_path = self.studio_root / ch["preview_wav_rel"]
            ref_wav = (self.studio_root / ch["ref_wav_rel"]) if ch.get("ref_wav_rel") else None
            vprompt = ch.get("voice_prompt", "")
            vpreset = self._resolve_llmoo_voice_preset(ch)
            temp = float(ch.get("temperature", 0.35))
            seed = int(ch.get("seed", 1000))
            name = ch["name"]

        if profile_path.is_file() and profile_path.stat().st_size > 10:
            return profile_path

        sample_text = f"你好，我是{name.split('·')[0]}。"
        self._run_llmoo_tts_raw(
            text=sample_text,
            out_wav=preview_path,
            temperature=temp,
            seed=seed,
            save_speaker_profile=profile_path,
            ref_wav=ref_wav if (ref_wav and ref_wav.is_file()) else None,
            voice_prompt="" if vpreset else vprompt,
            voice_preset=vpreset,
        )
        with self._lock:
            ch = self._get_character_locked(cid)
            ch["profile_locked"] = profile_path.is_file()
            ch["updated_at"] = now_iso()
        self._save_state()
        return profile_path

    def _generate_one_dialogue(self, line_id: str, episode_id: Optional[str] = None) -> None:
        with self._lock:
            ep = self._get_episode_locked(episode_id)
            ep_id = ep["id"]
            self._recompute_timeline(ep_id)
            dl = self._get_dialogue_locked(line_id, ep_id)
            ch = self._get_character_locked(dl["character_id"])
            old_dur = float(dl.get("actual_duration_sec") or dl.get("duration_sec") or 1.6)
            dl["status"] = "generating"
            dl["error"] = ""
            text = dl["text"]
            temp = float(dl.get("temperature") or ch.get("temperature", 0.68))
            seed = int(dl.get("seed") or 2000)
            out_wav = self.studio_root / dl["wav_rel"]
            cid = dl["character_id"]
            vprompt = ch.get("voice_prompt", "")
        self._save_state()

        profile_path = self._ensure_character_profile(cid)
        if self._reload_interrupt_event.is_set() or self._cancel_event.is_set():
            with self._lock:
                dl = self._get_dialogue_locked(line_id, ep_id)
                dl["status"] = "ready" if out_wav.is_file() else "pending"
            self._save_state()
            return

        elapsed_ms, am = self._run_llmoo_tts_raw(
            text=text,
            out_wav=out_wav,
            temperature=temp,
            seed=seed,
            speaker_profile=profile_path if profile_path.is_file() else None,
            voice_prompt=vprompt,
        )
        if am.get("interrupted"):
            with self._lock:
                dl = self._get_dialogue_locked(line_id, ep_id)
                dl["status"] = "ready" if out_wav.is_file() else "pending"
            self._save_state()
            return

        with self._lock:
            ep = self._get_episode_locked(ep_id)
            dl = self._get_dialogue_locked(line_id, ep_id)
            new_dur = float(am.get("duration_sec") or old_dur)
            delta_d = new_dur - old_dur
            dl["status"] = "ready"
            dl["actual_duration_sec"] = new_dur
            dl["audio_metrics"] = am
            dl["generation_ms"] = round(elapsed_ms, 1)
            dl["engine_sha"] = self.capabilities.get("sha256", "")
            dl["updated_at"] = now_iso()
            dl["error"] = ""

            ts = self.state.get("timeline_settings") or {}
            auto_ripple = bool(ts.get("auto_ripple_on_regen", True))
            custom_active = bool(ts.get("custom_layout_active", False)) or any(
                bool(d.get("timing_locked")) for d in ep["dialogues"]
            )
            if auto_ripple and custom_active and abs(delta_d) > 1e-4:
                ordered = self._ordered_dialogues_locked(ep_id)
                try:
                    pos = next(i for i, item in enumerate(ordered) if item["id"] == line_id)
                except StopIteration:
                    pos = len(ordered)
                for later in ordered[pos + 1 :]:
                    later_gs = max(0.0, float(later.get("global_start", 0.0)) + delta_d)
                    later_dur = float(later.get("actual_duration_sec") or later.get("duration_sec") or 1.6)
                    later["global_start"] = round(later_gs, 4)
                    later["global_end"] = round(later_gs + later_dur, 4)
            self._recompute_timeline(ep_id)

        self._append_event(
            "audio",
            f"[{ep_id}] 配音完成 {line_id} [{cid}] ({am.get('duration_sec')}s, RMS={am.get('rms_dbfs')} dBFS, {elapsed_ms/1000:.2f}s)",
        )
        self._save_state()

    # ------------------------------------------------------------------
    # High-Level Job Executors (Audio-First 2-Stage Pipeline)
    # ------------------------------------------------------------------
    def _refit_segment_frames_from_audio_locked(
        self,
        seg_indices: Optional[List[int]] = None,
        ep_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        ep = self._get_episode_locked(ep_id)
        self._recompute_timeline(ep["id"])
        default_fps = float(self.state.get("video_defaults", {}).get("fps", 10) or 10)
        idx_set = set(int(i) for i in seg_indices) if seg_indices is not None else None
        updated: List[Dict[str, Any]] = []
        for seg in ep["segments"]:
            if idx_set is not None and int(seg["idx"]) not in idx_set:
                continue
            fps = float(seg.get("fps") or default_fps)
            req_dur = float(seg.get("audio_required_duration_sec") or seg.get("effective_duration_sec") or 3.3)
            target_f = compute_target_frames_1p8k(req_dur, fps)
            seg["frames"] = target_f
            seg["duration_sec"] = round(target_f / fps, 4)
            seg["target_frames_1p8k"] = target_f
            updated.append({"seg_idx": seg["idx"], "frames": target_f, "audio_req_sec": round(req_dur, 3)})
        self._recompute_timeline(ep["id"])
        return updated

    def _run_generate_all(self, job: Dict[str, Any]) -> None:
        ep_id = job.get("episode_id") or self.state["active_episode_id"]
        eng = self._normalize_video_engine(job.get("video_engine"))
        force = bool(job.get("force", False))
        force_videos = bool(job.get("force_videos", False)) or force
        force_audio = bool(job.get("force_audio", False)) or force
        video_only = bool(job.get("video_only", False))
        audio_only = bool(job.get("audio_only", False))
        ts = self.state.get("timeline_settings") or {}
        auto_frames = bool(
            job.get(
                "refit_frames_from_audio",
                job.get("auto_frames_from_audio", ts.get("auto_frames_from_audio", True)),
            )
        )

        with self._lock:
            ep = self._get_episode_locked(ep_id)
            segs_list = list(ep["segments"])
            lines_list = list(ep["dialogues"])

        n_segs = len(segs_list)
        n_lines = len(lines_list)
        total_units = (0 if video_only else n_lines) + (0 if audio_only else n_segs)
        done_units = 0

        # Stage 1: Audio-First!
        if not video_only:
            for dl in lines_list:
                if self._cancel_event.is_set() or self._reload_interrupt_event.is_set():
                    return
                line_id = dl["id"]
                with self._lock:
                    cur_dl = self._get_dialogue_locked(line_id, ep_id)
                    already = (cur_dl.get("status") == "ready") and (self.studio_root / cur_dl["wav_rel"]).is_file()
                if already and not force_audio:
                    done_units += 1
                    self._set_job_progress("running", done_units / max(1, total_units), f"[Stage 1] 跳过已就绪配音 {line_id}")
                    continue
                self._set_job_progress(
                    "running",
                    done_units / max(1, total_units),
                    f"[Stage 1 配音先行] 合成 {ep_id}/{line_id} [{dl['character_id']}]",
                    {"active_line": line_id, "stage": "audio"},
                )
                self._generate_one_dialogue(line_id, ep_id)
                done_units += 1
                self._set_job_progress("running", done_units / max(1, total_units), f"[Stage 1] 配音 {line_id} 完成")

        # Stage 2: Scene-Aware Video Generation (scoped strictly to target video_engine!)
        if not audio_only:
            with self._lock:
                self._recompute_timeline(ep_id)
                if auto_frames:
                    self._refit_segment_frames_from_audio_locked(ep_id=ep_id)
            self._save_state()
            if auto_frames:
                self._append_event("timeline", f"[{ep_id}/{eng}] 配音先行布局完成：已依据实测 WAV 时长更新原生 1+8k 帧数。")

            seg_dir = self._ep_segments_dir(ep_id, eng)
            for idx in range(1, n_segs + 1):
                if self._cancel_event.is_set() or self._reload_interrupt_event.is_set():
                    return
                with self._lock:
                    seg = self._get_segment_locked(idx, ep_id)
                    self._ensure_segment_engine_states(seg, ep_id)
                    est = seg["engine_states"][eng]
                    already = (est.get("status") == "ready") and (self.studio_root / est["video_rel"]).is_file()
                    prev_seg = self._find_segment_locked(idx - 1, ep_id) if idx > 1 else None
                    same_scene = self._same_scene_group(prev_seg, seg)
                if already and not force_videos:
                    done_units += 1
                    self._set_job_progress("running", done_units / max(1, total_units), f"[Stage 2/{eng}] 跳过已就绪镜头 seg_{idx:02d}")
                    continue

                prev_tail_lat = (seg_dir / f"seg_{idx - 1:02d}.tail.lat") if (idx > 1 and same_scene) else None
                prev_tail_png = None
                if idx > 1 and same_scene and not (prev_tail_lat and prev_tail_lat.is_file()):
                    prev_tail_png = self._ensure_neighbor_boundary_frame(ep_id, prev_seg, "tail", video_engine=eng) if prev_seg else None

                self._generate_one_segment(
                    seg_idx=idx,
                    episode_id=ep_id,
                    video_engine=eng,
                    init_first_lat=prev_tail_lat if (prev_tail_lat and prev_tail_lat.is_file()) else None,
                    init_first_frame=prev_tail_png,
                    mode_label="sequential_chain" if same_scene else "ref_only",
                    progress_base=done_units / max(1, total_units),
                    progress_span=1.0 / max(1, total_units),
                )
                done_units += 1
                self._set_job_progress("running", done_units / max(1, total_units), f"[Stage 2/{eng}] 镜头 seg_{idx:02d} 完成")

    def _run_regen_segment(self, job: Dict[str, Any]) -> None:
        ep_id = job.get("episode_id") or self.state["active_episode_id"]
        eng = self._normalize_video_engine(job.get("video_engine"))
        seg_idx = int(job["seg_idx"])
        mode = job.get("mode", "keep_ends")
        refit_frames = bool(job.get("refit_frames_from_audio", False))

        with self._lock:
            ep = self._get_episode_locked(ep_id)
            n_segs = len(ep["segments"])
        seg_dir = self._ep_segments_dir(ep_id, eng)

        if mode == "cascade_from_here":
            with self._lock:
                for k in range(seg_idx + 1, n_segs + 1):
                    s = self._get_segment_locked(k, ep_id)
                    self._ensure_segment_engine_states(s, ep_id)
                    est = s["engine_states"][eng]
                    for rel_key in ("video_rel", "head_lat_rel", "tail_lat_rel", "head_thumb_rel", "tail_thumb_rel", "thumb_rel"):
                        if est.get(rel_key):
                            (self.studio_root / est[rel_key]).unlink(missing_ok=True)
                    self._update_seg_engine_fields_locked(
                        s,
                        ep_id,
                        eng,
                        {
                            "status": "pending",
                            "slice_deleted": False,
                            "actual_duration_sec": None,
                            "continuity_from_prev": {},
                            "frame_boundary_from_prev": {},
                            "video_metrics": {},
                            "error": "",
                        },
                    )
                if refit_frames:
                    self._refit_segment_frames_from_audio_locked(list(range(seg_idx, n_segs + 1)), ep_id=ep_id)
                else:
                    self._recompute_timeline(ep_id)
            self._append_event("video", f"[{ep_id}/{eng}] 级联重拍: 已清除 seg_{seg_idx+1:02d}..seg_{n_segs:02d}，从 seg_{seg_idx:02d} 起顺序链式重生成。")
            self._save_state()

            total = n_segs - seg_idx + 1
            for offset, k in enumerate(range(seg_idx, n_segs + 1)):
                if self._cancel_event.is_set() or self._reload_interrupt_event.is_set():
                    return
                with self._lock:
                    cur_s = self._get_segment_locked(k, ep_id)
                    prev_s = self._find_segment_locked(k - 1, ep_id) if k > 1 else None
                    same_prev = self._same_scene_group(prev_s, cur_s)
                prev_tail_lat = (seg_dir / f"seg_{k - 1:02d}.tail.lat") if (k > 1 and same_prev) else None
                prev_tail_png = None
                if k > 1 and same_prev and not (prev_tail_lat and prev_tail_lat.is_file()) and prev_s:
                    prev_tail_png = self._ensure_neighbor_boundary_frame(ep_id, prev_s, "tail", video_engine=eng)
                self._generate_one_segment(
                    seg_idx=k,
                    episode_id=ep_id,
                    video_engine=eng,
                    init_first_lat=prev_tail_lat if (prev_tail_lat and prev_tail_lat.is_file()) else None,
                    init_first_frame=prev_tail_png,
                    mode_label="cascade_from_here" if same_prev else "ref_only",
                    progress_base=offset / float(total),
                    progress_span=1.0 / float(total),
                )
        elif mode == "ref_only":
            if refit_frames:
                with self._lock:
                    self._refit_segment_frames_from_audio_locked([seg_idx], ep_id=ep_id)
                self._save_state()
            self._generate_one_segment(
                seg_idx=seg_idx,
                episode_id=ep_id,
                video_engine=eng,
                mode_label="ref_only",
                progress_base=0.0,
                progress_span=1.0,
            )
        else:
            # keep_ends: bidirectional boundary lock ONLY across matching scene_group & same video_engine!
            with self._lock:
                if refit_frames:
                    self._refit_segment_frames_from_audio_locked([seg_idx], ep_id=ep_id)
                cur_s = self._get_segment_locked(seg_idx, ep_id)
                prev_s = self._find_segment_locked(seg_idx - 1, ep_id) if seg_idx > 1 else None
                next_s = self._find_segment_locked(seg_idx + 1, ep_id) if seg_idx < n_segs else None
                same_prev = self._same_scene_group(prev_s, cur_s)
                same_next = self._same_scene_group(cur_s, next_s)
            self._save_state()

            prev_tail_lat = (seg_dir / f"seg_{seg_idx - 1:02d}.tail.lat") if (prev_s and same_prev) else None
            next_head_lat = (seg_dir / f"seg_{seg_idx + 1:02d}.head.lat") if (next_s and same_next) else None
            prev_tail_png = None
            next_head_png = None
            if prev_s and same_prev and not (prev_tail_lat and prev_tail_lat.is_file()):
                prev_tail_png = self._ensure_neighbor_boundary_frame(ep_id, prev_s, "tail", video_engine=eng)
            if next_s and same_next and not (next_head_lat and next_head_lat.is_file()):
                next_head_png = self._ensure_neighbor_boundary_frame(ep_id, next_s, "head", video_engine=eng)

            self._generate_one_segment(
                seg_idx=seg_idx,
                episode_id=ep_id,
                video_engine=eng,
                init_first_lat=prev_tail_lat if (prev_tail_lat and prev_tail_lat.is_file()) else None,
                init_last_lat=next_head_lat if (next_head_lat and next_head_lat.is_file()) else None,
                init_first_frame=prev_tail_png,
                init_last_frame=next_head_png,
                mode_label="keep_ends",
                progress_base=0.0,
                progress_span=1.0,
            )

    def _run_regen_dialogue(self, job: Dict[str, Any]) -> None:
        self._generate_one_dialogue(job["line_id"], job.get("episode_id"))

    def _run_regen_character_lines(self, job: Dict[str, Any]) -> None:
        cid = job["character_id"]
        all_eps = bool(job.get("all_episodes", False))
        ep_id = job.get("episode_id") or self.state["active_episode_id"]
        targets: List[Tuple[str, str]] = []
        with self._lock:
            eps = self.state["episodes"] if all_eps else [self._get_episode_locked(ep_id)]
            for ep in eps:
                for d in ep["dialogues"]:
                    if d["character_id"] == cid:
                        targets.append((ep["id"], d["id"]))
        for i, (eid, lid) in enumerate(targets):
            if self._cancel_event.is_set() or self._reload_interrupt_event.is_set():
                return
            self._set_job_progress("running", i / max(1, len(targets)), f"批量更新角色 [{cid}] 台词 {i+1}/{len(targets)} ({eid}/{lid})")
            self._generate_one_dialogue(lid, eid)

    # ------------------------------------------------------------------
    # Lookup Helpers & Direct API Mutations
    # ------------------------------------------------------------------
    def _find_segment_locked(self, seg_idx: int, ep_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
        ep = self._get_episode_locked(ep_id)
        for s in ep["segments"]:
            if int(s["idx"]) == int(seg_idx):
                return s
        return None

    def _get_segment_locked(self, seg_idx: int, ep_id: Optional[str] = None) -> Dict[str, Any]:
        s = self._find_segment_locked(seg_idx, ep_id)
        if s is None:
            raise KeyError(f"Unknown segment idx: {seg_idx}")
        return s

    def _get_character_locked(self, cid: str) -> Dict[str, Any]:
        for c in self.state["characters"]:
            if c["id"] == cid:
                return c
        raise KeyError(f"Unknown character id: {cid}")

    def _get_dialogue_locked(self, line_id: str, ep_id: Optional[str] = None) -> Dict[str, Any]:
        ep = self._get_episode_locked(ep_id)
        for d in ep["dialogues"]:
            if d["id"] == line_id:
                return d
        raise KeyError(f"Unknown dialogue id: {line_id}")

    def _ordered_dialogues_locked(self, ep_id: Optional[str] = None) -> List[Dict[str, Any]]:
        ep = self._get_episode_locked(ep_id)
        return [
            dl
            for _, dl in sorted(
                enumerate(ep["dialogues"]),
                key=lambda pair: (float(pair[1].get("global_start", 0.0)), pair[0]),
            )
        ]

    def update_segment_fields(self, seg_idx: int, body: Dict[str, Any], ep_id: Optional[str] = None) -> Dict[str, Any]:
        """Update video segment fields (Chinese-first 0ms save + translation_dirty tracking)."""
        needs_wake = False
        with self._lock:
            ep = self._get_episode_locked(ep_id)
            seg = self._get_segment_locked(seg_idx, ep["id"])
            if "title" in body and str(body["title"]).strip():
                seg["title"] = str(body["title"]).strip()
            if "scene_group" in body and body["scene_group"] is not None:
                seg["scene_group"] = str(body["scene_group"]).strip()
            if "continuity_mode" in body and body["continuity_mode"] in ("keep_ends", "ref_only", "cascade_from_here", "auto"):
                seg["continuity_mode"] = str(body["continuity_mode"])
            if "characters" in body and isinstance(body["characters"], list):
                seg["characters"] = [str(c) for c in body["characters"]]

            zh_changed = False
            if "visual_prompt" in body and body["visual_prompt"] is not None:
                vp_zh = str(body["visual_prompt"]).strip()
                if vp_zh != seg.get("visual_prompt", ""):
                    zh_changed = True
                seg["visual_prompt"] = vp_zh
                seg["scene_zh"] = vp_zh
            elif "scene_zh" in body and body["scene_zh"] is not None:
                vp_zh = str(body["scene_zh"]).strip()
                if vp_zh != seg.get("visual_prompt", ""):
                    zh_changed = True
                seg["visual_prompt"] = vp_zh
                seg["scene_zh"] = vp_zh

            raw_en = None
            if "visual_prompt_en" in body and body["visual_prompt_en"] is not None:
                raw_en = str(body["visual_prompt_en"]).strip()
            elif "prompt" in body and body["prompt"] is not None:
                raw_en = str(body["prompt"]).strip()

            explicit_en_updated = False
            if raw_en is not None and raw_en != seg.get("visual_prompt_en", ""):
                if raw_en and not contains_cjk(raw_en):
                    seg["visual_prompt_en"] = raw_en
                    seg["prompt"] = raw_en
                    seg["translated_from_sha1"] = prompt_sha1(seg.get("visual_prompt", ""))
                    seg["translation_dirty"] = False
                    seg["translation_status"] = "ready"
                    explicit_en_updated = True
                elif raw_en and contains_cjk(raw_en):
                    seg["visual_prompt"] = raw_en
                    seg["scene_zh"] = raw_en
                    zh_changed = True

            if zh_changed and not explicit_en_updated:
                new_sha = prompt_sha1(seg.get("visual_prompt", ""))
                if new_sha != seg.get("translated_from_sha1", "") or not seg.get("visual_prompt_en") or contains_cjk(seg.get("visual_prompt_en", "")):
                    seg["translation_dirty"] = True
                    seg["translation_status"] = "dirty"
                    needs_wake = True
                else:
                    seg["translation_dirty"] = False
                    seg["translation_status"] = "ready"

            if "seed" in body and body["seed"] is not None:
                seg["seed"] = int(body["seed"])
            if "steps" in body and body["steps"] is not None:
                seg["steps"] = max(1, min(50, int(body["steps"])))
            if "frames" in body and body["frames"] is not None:
                seg["frames"] = max(9, min(121, int(body["frames"])))
                fps = float(seg.get("fps") or self.state["video_defaults"].get("fps", 10) or 10)
                seg["duration_sec"] = round(seg["frames"] / fps, 4)
            if "boundary_strength" in body and body["boundary_strength"] is not None:
                seg["boundary_strength"] = max(0.0, min(1.0, float(body["boundary_strength"])))
            self._recompute_timeline(ep["id"])
            snap = copy.deepcopy(seg)
        self._save_state()
        if needs_wake:
            self._translator_wake.set()
        return {"ok": True, "segment": snap, "project": self.get_project_view()}

    def request_segment_regenerate(self, seg_idx: int, body: Dict[str, Any], ep_id: Optional[str] = None) -> Dict[str, Any]:
        mode = str(body.get("mode") or "keep_ends")
        if mode not in ("keep_ends", "cascade_from_here", "ref_only"):
            raise ValueError("mode must be 'keep_ends', 'ref_only', or 'cascade_from_here'")
        refit_frames = bool(body.get("refit_frames_from_audio", False))
        target_ep = ep_id or body.get("episode_id") or self.state["active_episode_id"]
        target_eng = self._normalize_video_engine(body.get("video_engine") or body.get("engine"))
        self.update_segment_fields(seg_idx, body, ep_id=target_ep)
        with self._lock:
            if refit_frames:
                self._refit_segment_frames_from_audio_locked([seg_idx], ep_id=target_ep)
        self._save_state()
        return self.enqueue_job(
            {
                "type": "regen_segment",
                "episode_id": target_ep,
                "video_engine": target_eng,
                "seg_idx": seg_idx,
                "mode": mode,
                "refit_frames_from_audio": refit_frames,
            }
        )

    def update_timeline_settings(self, body: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            ts = self.state.setdefault("timeline_settings", copy.deepcopy(DEFAULT_TIMELINE_SETTINGS))
            for key in ("prevent_overlap", "auto_fit_shots", "auto_frames_from_audio", "auto_ripple_on_regen"):
                if key in body and body[key] is not None:
                    ts[key] = bool(body[key])
            for key in ("lead_in_sec", "gap_sec", "tail_sec"):
                if key in body and body[key] is not None:
                    ts[key] = max(0.0, float(body[key]))
            self._recompute_timeline()
        self._save_state()
        proj = self.get_project_view()
        return {
            "ok": True,
            "timeline_settings": proj["timeline_settings"],
            "summary": proj["summary"],
            "total_duration_sec": proj["total_duration_sec"],
            "project": proj,
        }

    def set_dialogue_timing(self, line_id: str, body: Dict[str, Any], ep_id: Optional[str] = None) -> Dict[str, Any]:
        mode = str(body.get("mode") or "single")
        if mode not in ("single", "ripple_shot", "ripple_all"):
            raise ValueError("mode must be 'single', 'ripple_shot', or 'ripple_all'")
        prevent_overlap = bool(body.get("prevent_overlap", True))
        auto_fit_shots = bool(body.get("auto_fit_shots", True))

        with self._lock:
            ep = self._get_episode_locked(ep_id)
            eid = ep["id"]
            self._recompute_timeline(eid)
            dl = self._get_dialogue_locked(line_id, eid)
            seg = self._get_segment_locked(int(dl["seg_idx"]), eid)
            old_start = float(dl.get("global_start", 0.0))
            line_dur = float(dl.get("actual_duration_sec") or dl.get("duration_sec") or 1.6)
            seg_start = float(seg.get("global_start", 0.0))

            if body.get("delta_sec") is not None:
                req_delta = float(body["delta_sec"])
                req_start = old_start + req_delta
            elif body.get("global_start") is not None:
                req_start = float(body["global_start"])
                req_delta = req_start - old_start
            elif body.get("offset_sec") is not None:
                req_start = seg_start + float(body["offset_sec"])
                req_delta = req_start - old_start
            else:
                raise ValueError("Must provide 'global_start', 'offset_sec', or 'delta_sec'")

            ordered = self._ordered_dialogues_locked(eid)
            pos = next(i for i, item in enumerate(ordered) if item["id"] == line_id)
            prev_dl = ordered[pos - 1] if pos > 0 else None
            next_dl = ordered[pos + 1] if pos + 1 < len(ordered) else None

            shifted_ids: List[str] = []
            if mode == "single":
                min_start = 0.0
                max_start: Optional[float] = None
                if prevent_overlap:
                    if prev_dl is not None:
                        min_start = max(0.0, float(prev_dl.get("global_end", 0.0)) + 0.02)
                    if next_dl is not None:
                        max_start = float(next_dl.get("global_start", 0.0)) - line_dur - 0.02
                        if max_start < min_start:
                            max_start = max(min_start, old_start)
                new_start = max(min_start, req_start)
                if max_start is not None:
                    new_start = min(new_start, max_start)
                eff_delta = new_start - old_start
                dl["global_start"] = round(new_start, 4)
                dl["global_end"] = round(new_start + line_dur, 4)
                dl["timing_locked"] = True
                shifted_ids.append(dl["id"])

            elif mode == "ripple_shot":
                target_seg_idx = int(dl["seg_idx"])
                block = [item for item in ordered[pos:] if int(item["seg_idx"]) == target_seg_idx]
                block_ids = {item["id"] for item in block}
                next_after_block = next((item for item in ordered[pos + 1 :] if item["id"] not in block_ids), None)

                min_delta = -old_start
                max_delta: Optional[float] = None
                if prevent_overlap:
                    if prev_dl is not None:
                        min_delta = max(min_delta, (float(prev_dl.get("global_end", 0.0)) + 0.02) - old_start)
                    if next_after_block is not None:
                        last_end = max(float(item.get("global_end", 0.0)) for item in block)
                        max_delta = (float(next_after_block.get("global_start", 0.0)) - 0.02) - last_end
                        if max_delta < min_delta:
                            max_delta = max(min_delta, 0.0)
                eff_delta = max(min_delta, req_delta)
                if max_delta is not None:
                    eff_delta = min(eff_delta, max_delta)
                for item in block:
                    item_dur = float(item.get("actual_duration_sec") or item.get("duration_sec") or 1.6)
                    ns = max(0.0, float(item.get("global_start", 0.0)) + eff_delta)
                    item["global_start"] = round(ns, 4)
                    item["global_end"] = round(ns + item_dur, 4)
                    item["timing_locked"] = True
                    shifted_ids.append(item["id"])

            else:  # ripple_all
                block = ordered[pos:]
                min_delta = -old_start
                if prevent_overlap and prev_dl is not None:
                    min_delta = max(min_delta, (float(prev_dl.get("global_end", 0.0)) + 0.02) - old_start)
                eff_delta = max(min_delta, req_delta)
                for item in block:
                    item_dur = float(item.get("actual_duration_sec") or item.get("duration_sec") or 1.6)
                    ns = max(0.0, float(item.get("global_start", 0.0)) + eff_delta)
                    item["global_start"] = round(ns, 4)
                    item["global_end"] = round(ns + item_dur, 4)
                    item["timing_locked"] = True
                    shifted_ids.append(item["id"])

            ts = self.state.setdefault("timeline_settings", copy.deepcopy(DEFAULT_TIMELINE_SETTINGS))
            ts["prevent_overlap"] = prevent_overlap
            ts["auto_fit_shots"] = auto_fit_shots
            ts["custom_layout_active"] = True
            self._recompute_timeline(eid)
            dl_snapshot = copy.deepcopy(self._get_dialogue_locked(line_id, eid))

        self._append_event("timeline", f"调整台词时序 {line_id} ({mode}, Δ={eff_delta:+.3f}s, 影响 {len(shifted_ids)} 句, 防重叠={prevent_overlap})")
        self._save_state()
        proj = self.get_project_view()
        return {
            "ok": True,
            "line_id": line_id,
            "mode": mode,
            "effective_delta_sec": round(eff_delta, 4),
            "clamped": abs(eff_delta - req_delta) > 1e-4,
            "shifted_count": len(shifted_ids),
            "shifted_ids": shifted_ids,
            "dialogue": dl_snapshot,
            "segments": proj["segments"],
            "dialogues": proj["dialogues"],
            "summary": proj["summary"],
            "total_duration_sec": proj["total_duration_sec"],
            "project": proj,
        }

    def ripple_shift_timeline(self, body: Dict[str, Any], ep_id: Optional[str] = None) -> Dict[str, Any]:
        if body.get("delta_sec") is None:
            raise ValueError("delta_sec is required")
        req_delta = float(body["delta_sec"])
        from_line_id = body.get("from_line_id")
        from_time_sec = body.get("from_time_sec")
        auto_fit_shots = bool(body.get("auto_fit_shots", True))

        with self._lock:
            ep = self._get_episode_locked(ep_id)
            eid = ep["id"]
            self._recompute_timeline(eid)
            ts = self.state.setdefault("timeline_settings", copy.deepcopy(DEFAULT_TIMELINE_SETTINGS))
            prevent_overlap = bool(body.get("prevent_overlap", ts.get("prevent_overlap", True)))
            ordered = self._ordered_dialogues_locked(eid)

            if from_line_id:
                self._get_dialogue_locked(str(from_line_id), eid)
                start_pos = next(i for i, item in enumerate(ordered) if item["id"] == str(from_line_id))
            elif from_time_sec is not None:
                anchor_t = float(from_time_sec)
                start_pos = next(
                    (i for i, item in enumerate(ordered) if float(item.get("global_start", 0.0)) >= anchor_t - 1e-4),
                    len(ordered),
                )
            else:
                start_pos = 0

            block = ordered[start_pos:]
            if not block:
                proj = self.get_project_view()
                return {
                    "ok": True,
                    "effective_delta_sec": 0.0,
                    "clamped": False,
                    "shifted_count": 0,
                    "shifted_ids": [],
                    "segments": proj["segments"],
                    "dialogues": proj["dialogues"],
                    "summary": proj["summary"],
                    "total_duration_sec": proj["total_duration_sec"],
                    "project": proj,
                }

            first_start = float(block[0].get("global_start", 0.0))
            min_delta = -first_start
            if prevent_overlap and start_pos > 0:
                prev_end = float(ordered[start_pos - 1].get("global_end", 0.0))
                min_delta = max(min_delta, (prev_end + 0.02) - first_start)
            eff_delta = max(min_delta, req_delta)

            shifted_ids: List[str] = []
            for item in block:
                item_dur = float(item.get("actual_duration_sec") or item.get("duration_sec") or 1.6)
                ns = max(0.0, float(item.get("global_start", 0.0)) + eff_delta)
                item["global_start"] = round(ns, 4)
                item["global_end"] = round(ns + item_dur, 4)
                item["timing_locked"] = True
                shifted_ids.append(item["id"])

            ts["auto_fit_shots"] = auto_fit_shots
            ts["prevent_overlap"] = prevent_overlap
            ts["custom_layout_active"] = True
            self._recompute_timeline(eid)

        self._append_event("timeline", f"批量涟漪整体偏移: Δ={eff_delta:+.3f}s (共 {len(shifted_ids)} 句台词)")
        self._save_state()
        proj = self.get_project_view()
        return {
            "ok": True,
            "effective_delta_sec": round(eff_delta, 4),
            "clamped": abs(eff_delta - req_delta) > 1e-4,
            "shifted_count": len(shifted_ids),
            "shifted_ids": shifted_ids,
            "segments": proj["segments"],
            "dialogues": proj["dialogues"],
            "summary": proj["summary"],
            "total_duration_sec": proj["total_duration_sec"],
            "project": proj,
        }

    def auto_pack_timeline(self, body: Dict[str, Any], ep_id: Optional[str] = None) -> Dict[str, Any]:
        lead_in_sec = max(0.0, float(body.get("lead_in_sec", 0.18)))
        gap_sec = max(0.0, float(body.get("gap_sec", 0.22)))
        tail_sec = max(0.0, float(body.get("tail_sec", 0.22)))
        sync_video_frames = bool(body.get("sync_video_frames", True))

        with self._lock:
            ep = self._get_episode_locked(ep_id)
            eid = ep["id"]
            ts = self.state.setdefault("timeline_settings", copy.deepcopy(DEFAULT_TIMELINE_SETTINGS))
            ts["lead_in_sec"] = lead_in_sec
            ts["gap_sec"] = gap_sec
            ts["tail_sec"] = tail_sec
            ts["prevent_overlap"] = True
            ts["auto_fit_shots"] = True
            ts["custom_layout_active"] = False
            for dl in ep["dialogues"]:
                dl["timing_locked"] = False
            self._recompute_timeline(eid)
            for dl in ep["dialogues"]:
                dl["offset_sec"] = dl["effective_offset_sec"]
            if sync_video_frames:
                self._refit_segment_frames_from_audio_locked(ep_id=eid)
            else:
                self._recompute_timeline(eid)

        self._append_event("timeline", f"[{eid}] 一键按配音顺排完成 (0 重叠)")
        self._save_state()
        proj = self.get_project_view()
        return {
            "ok": True,
            "overlapping_dialogue_pairs": proj["summary"].get("overlapping_dialogue_pairs", 0),
            "total_duration_sec": proj["total_duration_sec"],
            "segments": proj["segments"],
            "dialogues": proj["dialogues"],
            "summary": proj["summary"],
            "timeline_settings": proj["timeline_settings"],
            "project": proj,
        }

    def request_dialogue_regenerate(self, line_id: str, body: Dict[str, Any], ep_id: Optional[str] = None) -> Dict[str, Any]:
        target_ep = ep_id or body.get("episode_id") or self.state["active_episode_id"]
        with self._lock:
            dl = self._get_dialogue_locked(line_id, target_ep)
            if "character_id" in body and body["character_id"]:
                self._get_character_locked(str(body["character_id"]))
                dl["character_id"] = str(body["character_id"])
            if "text" in body and str(body["text"]).strip():
                dl["text"] = str(body["text"]).strip()
            if "temperature" in body and body["temperature"] is not None:
                dl["temperature"] = max(0.05, min(2.0, float(body["temperature"])))
            if "seed" in body and body["seed"] is not None:
                dl["seed"] = int(body["seed"])
            if "offset_sec" in body and body["offset_sec"] is not None:
                dl["offset_sec"] = max(0.0, float(body["offset_sec"]))
            if "emotion" in body and body["emotion"] is not None:
                dl["emotion"] = str(body["emotion"]).strip()
            self._recompute_timeline(target_ep)
        self._save_state()
        return self.enqueue_job({"type": "regen_dialogue", "episode_id": target_ep, "line_id": line_id})

    def run_voice_gacha(self, body: Dict[str, Any]) -> Dict[str, Any]:
        prompt = str(body.get("prompt") or "深沉磁性冷峻青年男声，低音浑厚").strip()
        temperature = max(0.1, min(1.8, float(body.get("temperature", 0.85))))
        seed = int(body["seed"]) if body.get("seed") is not None else int(time.time() * 1000) % 1000000
        preview_text = str(body.get("preview_text") or "三年之期已到，这江城的天，该变了。").strip()
        card_id = f"gacha_{seed}_{int(time.time())}"

        gacha_dir = self.voices_dir / "gacha"
        gacha_dir.mkdir(parents=True, exist_ok=True)
        profile_path = gacha_dir / f"{card_id}.profile.json"
        wav_path = gacha_dir / f"{card_id}.wav"

        elapsed_ms, am = self._run_llmoo_tts_raw(
            text=preview_text,
            out_wav=wav_path,
            temperature=temperature,
            seed=seed,
            save_speaker_profile=profile_path,
            voice_prompt=prompt,
        )

        card = {
            "id": card_id,
            "prompt": prompt,
            "temperature": temperature,
            "seed": seed,
            "preview_text": preview_text,
            "profile_rel": f"voices/gacha/{card_id}.profile.json",
            "wav_rel": f"voices/gacha/{card_id}.wav",
            "audio_metrics": am,
            "generation_ms": round(elapsed_ms, 1),
            "created_at": now_iso(),
        }
        with self._lock:
            cards = self.state.setdefault("gacha_cards", [])
            cards.insert(0, card)
            if len(cards) > 30:
                del cards[30:]
        self._append_event("voice", f"音色抽卡完成 {card_id} (temp={temperature}, seed={seed}, {am.get('duration_sec')}s)")
        self._save_state()
        return {"ok": True, "card": card}

    def update_character_voice(self, cid: str, body: Dict[str, Any], raw_wav_bytes: Optional[bytes] = None) -> Dict[str, Any]:
        with self._lock:
            ch = self._get_character_locked(cid)
            char_dir = self.voices_dir / cid
            char_dir.mkdir(parents=True, exist_ok=True)
            profile_path = self.studio_root / ch["profile_rel"]
            preview_path = self.studio_root / ch["preview_wav_rel"]

        source_mode = "preset"
        ref_wav_path: Optional[Path] = None
        new_vprompt = ch.get("voice_prompt", "")
        new_temp = float(body.get("temperature") or ch.get("temperature", 0.35))
        new_seed = int(body.get("seed") or ch.get("seed", 1100))

        wav_bytes = raw_wav_bytes
        if wav_bytes is None and body.get("ref_wav_b64"):
            wav_bytes = base64.b64decode(body["ref_wav_b64"])

        if wav_bytes:
            source_mode = "uploaded_wav"
            ref_wav_path = char_dir / "ref_custom.wav"
            ref_wav_path.write_bytes(wav_bytes)
            if shutil.which("ffmpeg"):
                norm_wav = char_dir / "ref_custom_norm.wav"
                ff = subprocess.run(
                    ["ffmpeg", "-y", "-v", "error", "-i", str(ref_wav_path), "-ac", "1", "-ar", "24000", "-sample_fmt", "s16", str(norm_wav)],
                    capture_output=True,
                    timeout=30,
                )
                if ff.returncode == 0 and norm_wav.is_file() and norm_wav.stat().st_size > 128:
                    os.replace(norm_wav, ref_wav_path)
            if body.get("voice_prompt"):
                new_vprompt = str(body["voice_prompt"]).strip()
            if self.probe_engine()["has_tts"] and self.models["tts_model"] and self.models["tts_vocoder"]:
                self._run_llmoo_tts_raw(
                    text=f"我是{ch['name'].split('·')[0]}，音色已提取锁定。",
                    out_wav=preview_path,
                    temperature=new_temp,
                    seed=new_seed,
                    save_speaker_profile=profile_path,
                    ref_wav=ref_wav_path,
                    voice_prompt=new_vprompt,
                )
        elif body.get("gacha_id"):
            gid = str(body["gacha_id"])
            card = next((c for c in self.state.get("gacha_cards", []) if c["id"] == gid), None)
            if not card:
                raise KeyError(f"Unknown gacha card: {gid}")
            source_mode = f"gacha:{gid}"
            src_prof = self.studio_root / card["profile_rel"]
            src_wav = self.studio_root / card["wav_rel"]
            if src_prof.is_file():
                shutil.copy2(src_prof, profile_path)
            if src_wav.is_file():
                shutil.copy2(src_wav, preview_path)
            new_vprompt = card["prompt"]
            new_temp = float(body.get("temperature") or card["temperature"])
            new_seed = int(card["seed"])
        else:
            preset_id = body.get("preset_id")
            vpreset = ""
            if preset_id:
                pr = next((p for p in self.state["voice_presets"] if p["id"] == preset_id), None)
                if not pr:
                    raise KeyError(f"Unknown voice preset: {preset_id}")
                new_vprompt = pr["voice_prompt"]
                new_temp = float(body.get("temperature") or pr["default_temp"])
                new_seed = int(body.get("seed") or pr["default_seed"])
                vpreset = str(pr.get("llmoo_voice") or "")
                source_mode = f"preset:{preset_id}"
            elif body.get("voice_prompt"):
                new_vprompt = str(body["voice_prompt"]).strip()
                source_mode = "custom_prompt"

            profile_path.unlink(missing_ok=True)
            if self.probe_engine()["has_tts"] and self.models["tts_model"] and self.models["tts_vocoder"]:
                self._run_llmoo_tts_raw(
                    text=f"你好，我是{ch['name'].split('·')[0]}。",
                    out_wav=preview_path,
                    temperature=new_temp,
                    seed=new_seed,
                    save_speaker_profile=profile_path,
                    voice_prompt="" if vpreset else new_vprompt,
                    voice_preset=vpreset,
                )

        with self._lock:
            ch = self._get_character_locked(cid)
            if body.get("preset_id"):
                ch["preset_id"] = body["preset_id"]
            ch["voice_prompt"] = new_vprompt
            ch["temperature"] = new_temp
            ch["seed"] = new_seed
            ch["voice_source"] = source_mode
            ch["ref_wav_rel"] = f"voices/{cid}/ref_custom.wav" if ref_wav_path else ch.get("ref_wav_rel", "")
            ch["profile_locked"] = profile_path.is_file()
            ch["updated_at"] = now_iso()

        self._append_event("voice", f"角色 [{cid}] 音色已锁定 ({source_mode})")
        self._save_state()

        regen_job = None
        if body.get("regenerate_lines"):
            regen_job = self.enqueue_job(
                {
                    "type": "regen_character_lines",
                    "character_id": cid,
                    "all_episodes": bool(body.get("all_episodes", True)),
                }
            )
        return {"ok": True, "character": copy.deepcopy(self._get_character_locked(cid)), "regen_job": regen_job}

    # ------------------------------------------------------------------
    # Multi-Episode Export + Workspace Temp Cleanup + Timestamp Restoration (Per-Engine)
    # ------------------------------------------------------------------
    def _export_episode_sync(
        self,
        ep_id: str,
        report_progress: bool = False,
        video_engine: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Merge an episode for `video_engine` into engine-scoped MP4 + SRT and persist exact timestamps."""
        if not shutil.which("ffmpeg"):
            raise RuntimeError("ffmpeg 未安装，无法导出合成成片。")

        eng = self._normalize_video_engine(video_engine)
        exp_mp4 = self._ep_export_mp4(ep_id, eng)
        exp_srt = self._ep_export_srt(ep_id, eng)
        exp_mp4_rel = self._ep_export_mp4_rel(ep_id, eng)
        exp_srt_rel = self._ep_export_srt_rel(ep_id, eng)
        tmp_restore_files: List[Path] = []

        with self._lock:
            ep = self._get_episode_locked(ep_id)
            self._recompute_timeline(ep_id)
            segs_ordered = sorted(ep["segments"], key=lambda s: int(s["idx"]))
            ready_segs: List[Dict[str, Any]] = []
            for s in segs_ordered:
                self._ensure_segment_engine_states(s, ep_id)
                st = s["engine_states"][eng]
                vp = self.studio_root / st["video_rel"]
                sc = copy.deepcopy(s)
                for k in ENGINE_SEG_KEYS:
                    sc[k] = copy.deepcopy(st[k])
                if st.get("status") == "ready" and vp.is_file() and vp.stat().st_size > 512:
                    ready_segs.append(sc)
                elif (
                    st.get("slice_deleted")
                    and exp_mp4.is_file()
                    and st.get("merged_start_sec") is not None
                    and st.get("merged_end_sec") is not None
                ):
                    sc["_from_prev_export"] = True
                    ready_segs.append(sc)

            if not ready_segs:
                raise RuntimeError(f"剧集 {ep_id} 在引擎 [{eng}] 下暂无已生成的视频镜头，请先生成视频。")
            all_segs_ready = len(ready_segs) == len(segs_ordered)
            ready_lines = [
                copy.deepcopy(d)
                for d in ep["dialogues"]
                if d.get("status") == "ready" and (self.studio_root / d["wav_rel"]).is_file()
            ]
            char_map = {c["id"]: c["name"].split("·")[0] for c in self.state["characters"]}
            all_lines = copy.deepcopy(ep["dialogues"])
            overlap_pairs = int(ep.get("summary", {}).get("overlapping_dialogue_pairs", 0))

        export_seg_starts: Dict[int, float] = {}
        export_t = 0.0
        for s in ready_segs:
            export_seg_starts[int(s["idx"])] = export_t
            eff_d = float(
                s.get("merged_duration_sec")
                if s.get("_from_prev_export") and s.get("merged_duration_sec")
                else (s.get("effective_duration_sec") or s.get("actual_duration_sec") or s.get("duration_sec") or 3.3)
            )
            export_t += eff_d
        export_total_dur = export_t

        export_lines: List[Tuple[Dict[str, Any], float]] = []
        for dl in ready_lines:
            s_idx = int(dl["seg_idx"])
            if s_idx not in export_seg_starts:
                continue
            if all_segs_ready:
                dl_start = max(0.0, float(dl.get("global_start", 0.0)))
            else:
                dl_start = max(
                    0.0,
                    export_seg_starts[s_idx] + float(dl.get("effective_offset_sec", dl.get("offset_sec", 0.0))),
                )
            export_lines.append((dl, dl_start))
        export_lines.sort(key=lambda pair: pair[1])

        max_export_audio_end = max(
            (st + float(dl.get("actual_duration_sec") or dl.get("duration_sec") or 1.6) for dl, st in export_lines),
            default=0.0,
        )
        final_target_dur = max(export_total_dur, max_export_audio_end)

        if report_progress:
            self._set_job_progress(
                "running",
                0.15,
                f"[{ep_id}/{eng}] 正在合并 {len(ready_segs)} 段视频 ({export_total_dur:.2f}s) 与 {len(export_lines)} 句角色对白...",
            )

        # 1) Write SRT subtitles
        srt_lines_sorted = sorted(all_lines, key=lambda d: float(d.get("global_start", 0.0)))
        srt_blocks: List[str] = []
        for idx, dl in enumerate(srt_lines_sorted, 1):
            t0 = float(dl.get("global_start", 0.0))
            t1 = max(t0 + 0.4, float(dl.get("global_end", t0 + 1.5)))
            speaker = char_map.get(dl["character_id"], dl["character_id"])
            srt_blocks.append(f"{idx}\n{format_srt_time(t0)} --> {format_srt_time(t1)}\n{speaker}：{dl['text']}\n")
        exp_srt.write_text("\n".join(srt_blocks), encoding="utf-8")

        # 2) Build exact-timestamp concat filter and record exact merged [start, end] per segment!
        video_only_mp4 = self.exports_dir / f"{ep_id}_{eng}_video_only.tmp.mp4"
        cmd_v: List[str] = ["ffmpeg", "-y", "-v", "error"]
        v_filters: List[str] = []
        v_labels: List[str] = []
        merged_bounds: Dict[int, Tuple[float, float, float]] = {}

        dims = [
            (int((s.get("video_metrics") or {}).get("width") or 0), int((s.get("video_metrics") or {}).get("height") or 0))
            for s in ready_segs
        ]
        non_zero_dims = [d for d in dims if d[0] > 0 and d[1] > 0]
        need_scale = len(set(non_zero_dims)) > 1
        target_w, target_h = non_zero_dims[0] if non_zero_dims else (512, 320)

        try:
            cursor = 0.0
            for i, s in enumerate(ready_segs):
                if s.get("_from_prev_export"):
                    tmp_clip = self.exports_dir / f"{ep_id}_{eng}_{s['id']}.remerge.tmp.mp4"
                    tmp_restore_files.append(tmp_clip)
                    ms, me = float(s["merged_start_sec"]), float(s["merged_end_sec"])
                    ff_s = subprocess.run(
                        [
                            "ffmpeg", "-y", "-v", "error",
                            "-ss", f"{ms:.4f}", "-to", f"{me:.4f}",
                            "-i", str(exp_mp4), "-an",
                            "-c:v", "libx264", "-preset", "fast", "-crf", "19", "-pix_fmt", "yuv420p",
                            str(tmp_clip),
                        ],
                        capture_output=True,
                        timeout=60,
                    )
                    if ff_s.returncode != 0 or not tmp_clip.is_file():
                        raise RuntimeError(f"重合并时提取已清理切片 {s['id']} 失败")
                    vp = tmp_clip
                    raw_vid_dur = max(0.05, me - ms)
                    effective_dur = raw_vid_dur
                else:
                    vp = (self.studio_root / s["video_rel"]).resolve()
                    fps_s = float(s.get("fps") or 10.0)
                    raw_vid_dur = max(
                        0.05,
                        float(s.get("raw_video_duration_sec") or s.get("actual_duration_sec") or s.get("duration_sec") or (s["frames"] / fps_s)),
                    )
                    effective_dur = max(raw_vid_dur, float(s.get("effective_duration_sec") or raw_vid_dur))

                if i == len(ready_segs) - 1 and final_target_dur > export_total_dur + 0.02:
                    effective_dur += final_target_dur - export_total_dur

                m_start = round(cursor, 4)
                m_end = round(cursor + effective_dur, 4)
                merged_bounds[int(s["idx"])] = (m_start, m_end, round(effective_dur, 4))
                cursor += effective_dur

                cmd_v += ["-i", str(vp)]
                stretch = max(0.25, effective_dur / raw_vid_dur)
                pad_extra = max(0.25, effective_dur - raw_vid_dur * stretch + 0.25)
                chain = [
                    f"setpts={stretch:.6f}*PTS",
                    "fps=24",
                    f"tpad=stop_mode=clone:stop_duration={pad_extra:.4f}",
                    f"trim=duration={effective_dur:.6f}",
                    "setpts=PTS-STARTPTS",
                ]
                if need_scale:
                    chain.append(
                        f"scale={target_w}:{target_h}:force_original_aspect_ratio=decrease,"
                        f"pad={target_w}:{target_h}:(ow-iw)/2:(oh-ih)/2"
                    )
                chain.append("setsar=1")
                lbl = f"[v{i}]"
                v_filters.append(f"[{i}:v]{','.join(chain)}{lbl}")
                v_labels.append(lbl)

            if len(ready_segs) == 1:
                v_map = v_labels[0]
            else:
                v_filters.append(f"{''.join(v_labels)}concat=n={len(ready_segs)}:v=1:a=0[vout]")
                v_map = "[vout]"

            cmd_v += [
                "-filter_complex",
                ";".join(v_filters),
                "-map",
                v_map,
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "19",
                "-pix_fmt",
                "yuv420p",
                "-an",
                str(video_only_mp4),
            ]
            rc, err = self._run_subprocess(cmd_v, timeout_sec=600)
            if rc != 0 or not video_only_mp4.is_file():
                raise RuntimeError(f"ffmpeg 视频合并失败: {err[-300:]}")

            if report_progress:
                self._set_job_progress("running", 0.60, f"[{ep_id}/{eng}] 正在按精确时间轴混音全部角色对白...")

            tmp_final_mp4 = self.exports_dir / f"{ep_id}_{eng}.tmp.mp4"
            if export_lines:
                cmd_mix: List[str] = ["ffmpeg", "-y", "-v", "error", "-i", str(video_only_mp4)]
                cmd_mix += ["-f", "lavfi", "-t", f"{final_target_dur + 0.25:.4f}", "-i", "anullsrc=r=24000:cl=stereo"]
                filter_parts: List[str] = []
                mix_labels: List[str] = ["[1:a]"]
                for i, (dl, dl_start) in enumerate(export_lines):
                    in_idx = i + 2
                    cmd_mix += ["-i", str((self.studio_root / dl["wav_rel"]).resolve())]
                    delay_ms = max(0, int(round(dl_start * 1000.0)))
                    lbl = f"[a{i}]"
                    filter_parts.append(
                        f"[{in_idx}:a]aresample=24000,pan=stereo|c0=c0|c1=c0,adelay={delay_ms}|{delay_ms}{lbl}"
                    )
                    mix_labels.append(lbl)
                n_mix = len(mix_labels)
                filter_parts.append(
                    f"{''.join(mix_labels)}amix=inputs={n_mix}:duration=first:dropout_transition=0:normalize=0,alimiter=limit=0.95:level=0[aout]"
                )
                cmd_mix += [
                    "-filter_complex",
                    ";".join(filter_parts),
                    "-map",
                    "0:v:0",
                    "-map",
                    "[aout]",
                    "-c:v",
                    "copy",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "192k",
                    "-movflags",
                    "+faststart",
                    "-shortest",
                    str(tmp_final_mp4),
                ]
                rc, err = self._run_subprocess(cmd_mix, timeout_sec=300)
                if rc != 0 or not tmp_final_mp4.is_file():
                    raise RuntimeError(f"ffmpeg 音画混流失败: {err[-300:]}")
            else:
                cmd_copy = [
                    "ffmpeg", "-y", "-v", "error",
                    "-i", str(video_only_mp4),
                    "-c:v", "copy", "-movflags", "+faststart",
                    str(tmp_final_mp4),
                ]
                rc, err = self._run_subprocess(cmd_copy, timeout_sec=120)
                if rc != 0 or not tmp_final_mp4.is_file():
                    raise RuntimeError(f"ffmpeg 封装失败: {err[-300:]}")

            os.replace(tmp_final_mp4, exp_mp4)
            video_only_mp4.unlink(missing_ok=True)
        finally:
            for tf in tmp_restore_files:
                tf.unlink(missing_ok=True)

        vm = analyze_video_math(exp_mp4)
        export_info = {
            "status": "ready",
            "episode_id": ep_id,
            "video_engine": eng,
            "mp4_rel": exp_mp4_rel,
            "srt_rel": exp_srt_rel,
            "size_bytes": exp_mp4.stat().st_size,
            "duration_sec": vm.get("duration_sec", round(final_target_dur, 4)),
            "expected_duration_sec": round(final_target_dur, 4),
            "segments_included": len(ready_segs),
            "dialogues_included": len(export_lines),
            "overlapping_dialogue_pairs": overlap_pairs,
            "updated_at": now_iso(),
        }

        with self._lock:
            ep = self._get_episode_locked(ep_id)
            ep.setdefault("engine_exports", {})[eng] = copy.deepcopy(export_info)
            if eng == self._active_video_engine_locked():
                ep["export"] = copy.deepcopy(export_info)
            # Persist exact merged_start_sec, merged_end_sec, duration_sec on every included segment for this engine!
            for s_idx, (m_start, m_end, m_dur) in merged_bounds.items():
                seg = self._get_segment_locked(s_idx, ep_id)
                self._update_seg_engine_fields_locked(
                    seg,
                    ep_id,
                    eng,
                    {
                        "merged_start_sec": m_start,
                        "merged_end_sec": m_end,
                        "merged_duration_sec": m_dur,
                        "merged_export_mp4_rel": exp_mp4_rel,
                    },
                )
                if eng == self._active_video_engine_locked():
                    seg["duration_sec"] = m_dur
                    seg["frames"] = int(seg.get("frames") or 33)
            self._recompute_timeline(ep_id)

        self._append_event(
            "export",
            f"[{ep_id}/{eng}] 剧集 MP4 合并成功: {exp_mp4_rel} ({exp_mp4.stat().st_size / (1024*1024):.2f} MiB, "
            f"{export_info['duration_sec']:.2f}s, {len(ready_segs)} 镜 + {len(export_lines)} 句配音)",
        )
        self._save_state()
        return export_info

    def _run_export_movie(self, job: Dict[str, Any]) -> None:
        ep_id = job.get("episode_id") or self.state["active_episode_id"]
        eng = self._normalize_video_engine(job.get("video_engine"))
        self._export_episode_sync(ep_id, report_progress=True, video_engine=eng)

    def clean_episode_temp(
        self,
        ep_id: str,
        auto_merge: bool = False,
        video_engine: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Delete loose temp files in engine-scoped segments dir while retaining merged MP4 & timestamps."""
        eng = self._normalize_video_engine(video_engine)
        exp_mp4_rel = self._ep_export_mp4_rel(ep_id, eng)
        with self._lock:
            ep = self._get_episode_locked(ep_id)
            exp_mp4 = self._ep_export_mp4(ep_id, eng)
            has_timestamps = False
            for s in ep["segments"]:
                self._ensure_segment_engine_states(s, ep_id)
                st = s["engine_states"][eng]
                if st.get("merged_start_sec") is not None and st.get("merged_end_sec") is not None:
                    has_timestamps = True
                    break
            needs_merge = not (exp_mp4.is_file() and exp_mp4.stat().st_size > 1024 and has_timestamps)

        if needs_merge:
            if auto_merge:
                self._export_episode_sync(ep_id, report_progress=False, video_engine=eng)
            else:
                raise RuntimeError(f"请先合并导出 {exp_mp4_rel} 并保存时间戳后再清理临时切片（或传 auto_merge=true）")

        seg_dir = self._ep_segments_dir(ep_id, eng)
        rel_pfx = self._ep_segments_rel_prefix(ep_id, eng)
        deleted_files: List[str] = []
        freed_bytes = 0
        if seg_dir.is_dir():
            for p in sorted(seg_dir.iterdir()):
                if not p.is_file():
                    continue
                name = p.name
                is_temp_slice = (
                    (name.startswith("seg_") and name.endswith(".mp4"))
                    or name.endswith(".head.lat")
                    or name.endswith(".tail.lat")
                    or ".tmp." in name
                    or name.endswith(".thumb.jpg")
                    or name.endswith("_head.png")
                    or name.endswith("_tail.png")
                )
                if is_temp_slice:
                    sz = p.stat().st_size
                    p.unlink(missing_ok=True)
                    freed_bytes += sz
                    deleted_files.append(f"{rel_pfx}/{name}")

        cleaned_seg_ids: List[str] = []
        with self._lock:
            ep = self._get_episode_locked(ep_id)
            for seg in ep["segments"]:
                self._ensure_segment_engine_states(seg, ep_id)
                st = seg["engine_states"][eng]
                if st.get("merged_start_sec") is not None and st.get("merged_end_sec") is not None:
                    self._update_seg_engine_fields_locked(seg, ep_id, eng, {"slice_deleted": True, "status": "ready"})
                    cleaned_seg_ids.append(seg["id"])
            ep.setdefault("engine_workspace_cleaned", {})[eng] = len(cleaned_seg_ids) > 0
            ep.setdefault("engine_cleaned_at", {})[eng] = now_iso()
            if eng == self._active_video_engine_locked():
                ep["workspace_cleaned"] = len(cleaned_seg_ids) > 0
                ep["cleaned_at"] = ep["engine_cleaned_at"][eng]
            self._recompute_timeline(ep_id)
            disk = self._compute_disk_stats_locked(ep_id, eng)

        self._append_event(
            "cleanup",
            f"[{ep_id}/{eng}] 已清理工作区临时切片: 删除 {len(deleted_files)} 个文件，释放 {freed_bytes / (1024*1024):.2f} MiB（已保留合并成片与精确时间戳）",
        )
        self._save_state()
        return {
            "ok": True,
            "episode_id": ep_id,
            "video_engine": eng,
            "deleted_files": len(deleted_files),
            "deleted_paths": deleted_files,
            "freed_bytes": freed_bytes,
            "cleaned_segments": cleaned_seg_ids,
            "workspace_disk": disk,
            "project": self.get_project_view(),
        }

    def restore_episode_clips(
        self,
        ep_id: str,
        seg_id: Optional[str] = None,
        seg_idx: Optional[int] = None,
        video_engine: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Slice deleted segments back out of engine-scoped merged MP4 via saved timestamps."""
        if not shutil.which("ffmpeg"):
            raise RuntimeError("ffmpeg 未安装，无法按时间点还原切片。")
        eng = self._normalize_video_engine(video_engine)
        exp_mp4 = self._ep_export_mp4(ep_id, eng)
        exp_mp4_rel = self._ep_export_mp4_rel(ep_id, eng)
        if not exp_mp4.is_file() or exp_mp4.stat().st_size < 1024:
            raise RuntimeError(f"合并成片 {exp_mp4_rel} 不存在，无法还原切片。")

        with self._lock:
            ep = self._get_episode_locked(ep_id)
            targets: List[Dict[str, Any]] = []
            for s in ep["segments"]:
                if seg_id is not None and s["id"] != seg_id:
                    continue
                if seg_idx is not None and int(s["idx"]) != int(seg_idx):
                    continue
                self._ensure_segment_engine_states(s, ep_id)
                st = s["engine_states"][eng]
                if st.get("merged_start_sec") is None or st.get("merged_end_sec") is None:
                    if seg_id is not None or seg_idx is not None:
                        raise ValueError(f"镜头 {s['id']} 在引擎 [{eng}] 下没有保存的合并时间戳，无法还原")
                    continue
                vp = self.studio_root / st["video_rel"]
                if seg_id is not None or seg_idx is not None or st.get("slice_deleted") or not vp.is_file():
                    sc = copy.deepcopy(s)
                    for k in ENGINE_SEG_KEYS:
                        sc[k] = copy.deepcopy(st[k])
                    targets.append(sc)

        if not targets:
            return {
                "ok": True,
                "episode_id": ep_id,
                "video_engine": eng,
                "restored_count": 0,
                "restored_segments": [],
                "project": self.get_project_view(),
            }

        seg_dir = self._ep_segments_dir(ep_id, eng)
        rel_pfx = self._ep_segments_rel_prefix(ep_id, eng)
        restored_info: List[Dict[str, Any]] = []

        for s in targets:
            sid = s["id"]
            m_start = max(0.0, float(s["merged_start_sec"]))
            m_end = max(m_start + 0.1, float(s["merged_end_sec"]))
            out_mp4 = seg_dir / f"{sid}.mp4"
            tmp_mp4 = seg_dir / f"{sid}.restore.tmp.mp4"
            tmp_mp4.unlink(missing_ok=True)

            cmd = [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-ss",
                f"{m_start:.4f}",
                "-to",
                f"{m_end:.4f}",
                "-i",
                str(exp_mp4),
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "19",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(tmp_mp4),
            ]
            rc, err = self._run_subprocess(cmd, timeout_sec=120)
            if rc != 0 or not tmp_mp4.is_file() or tmp_mp4.stat().st_size < 512:
                tmp_mp4.unlink(missing_ok=True)
                raise RuntimeError(f"还原切片 {ep_id}/{eng}/{sid} 失败: {err[-240:]}")
            os.replace(tmp_mp4, out_mp4)

            ht = seg_dir / f"{sid}_head.png"
            tt = seg_dir / f"{sid}_tail.png"
            thumb_jpg = seg_dir / f"{sid}.thumb.jpg"
            extract_boundary_thumbnails(out_mp4, ht, tt)
            self._extract_jpeg_thumb(out_mp4, thumb_jpg)
            vm = analyze_video_math(out_mp4)

            with self._lock:
                cur_seg = self._get_segment_locked(int(s["idx"]), ep_id)
                self._update_seg_engine_fields_locked(
                    cur_seg,
                    ep_id,
                    eng,
                    {
                        "slice_deleted": False,
                        "status": "ready",
                        "actual_duration_sec": vm.get("duration_sec") or round(m_end - m_start, 4),
                        "video_metrics": vm,
                        "updated_at": now_iso(),
                    },
                )

            restored_info.append(
                {
                    "seg_id": sid,
                    "seg_idx": int(s["idx"]),
                    "video_engine": eng,
                    "merged_start_sec": m_start,
                    "merged_end_sec": m_end,
                    "restored_duration_sec": vm.get("duration_sec"),
                    "video_rel": f"{rel_pfx}/{sid}.mp4",
                }
            )

        with self._lock:
            ep = self._get_episode_locked(ep_id)
            any_cleaned = any(s["engine_states"][eng].get("slice_deleted") for s in ep["segments"])
            ep.setdefault("engine_workspace_cleaned", {})[eng] = any_cleaned
            if eng == self._active_video_engine_locked():
                ep["workspace_cleaned"] = any_cleaned
            self._recompute_timeline(ep_id)

        self._append_event("restore", f"[{ep_id}/{eng}] 已按时间点从合并成片还原 {len(restored_info)} 个切片。")
        self._save_state()
        return {
            "ok": True,
            "episode_id": ep_id,
            "video_engine": eng,
            "restored_count": len(restored_info),
            "restored_segments": restored_info,
            "project": self.get_project_view(),
        }
