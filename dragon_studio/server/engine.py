"""Core state manager, llmoo video/TTS subprocess driver, hot-reload engine, and ffmpeg exporter.

100% llmoo inference backend:
- Video generation exclusively invokes `llmoo video` (LTX-Video-2B + LTX-VAE + UMT5-XXL on ROCm/MLX/CUDA/CPU)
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
import signal
import subprocess
import threading
import time
from datetime import datetime, timezone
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
    """Discover real llmoo video + TTS weights in models_dir."""
    found: Dict[str, str] = {
        "video_dit": "",
        "video_vae": "",
        "text_encoder": "",
        "tts_model": "",
        "tts_vocoder": "",
    }
    if not models_dir.is_dir():
        return found

    files = sorted(models_dir.iterdir(), key=lambda p: p.name.lower())
    # Exact preferred names first, then glob patterns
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
    }
    for key, names in preferred.items():
        for name in names:
            cand = models_dir / name
            if cand.is_file() and cand.stat().st_size > 1024:
                found[key] = str(cand)
                break

    # Fallback pattern matching if filename capitalization or quant differs
    for p in files:
        if not p.is_file() or p.stat().st_size < 1024:
            continue
        low = p.name.lower()
        if not found["video_dit"] and "ltx" in low and "vae" not in low and low.endswith((".gguf", ".safetensors")):
            found["video_dit"] = str(p)
        elif not found["video_vae"] and "ltx" in low and "vae" in low and low.endswith((".safetensors", ".gguf")):
            found["video_vae"] = str(p)
        elif not found["text_encoder"] and ("umt5" in low or "t5-xxl" in low or "t5_xxl" in low) and low.endswith((".gguf", ".safetensors")):
            found["text_encoder"] = str(p)
        elif not found["tts_model"] and ("outetts" in low or "oute-tts" in low) and low.endswith(".gguf"):
            found["tts_model"] = str(p)
        elif not found["tts_vocoder"] and "wavtokenizer" in low and low.endswith(".gguf"):
            found["tts_vocoder"] = str(p)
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
    """Compute native LTX-Video 3D Causal VAE frame count of the form 1 + 8k (clamped to [25, 121])."""
    eff_fps = max(1.0, float(fps or 10.0))
    req_dur = max(3.3, float(target_dur or 3.3))
    k = math.ceil((req_dur * eff_fps - 1.0) / 8.0)
    return min(121, max(25, 1 + 8 * int(k)))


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


class DragonStudioEngine:
    """Thread-safe controller for Dragon King 18-shot drama state, llmoo inference, and engine hot-reload."""

    def __init__(
        self,
        studio_root: Path,
        preset_path: Path,
        llmoo_bin: str = "",
        models_dir: str = "",
        backend: str = "",
    ) -> None:
        self.studio_root = studio_root.resolve()
        self.preset_path = preset_path.resolve()
        self.models_dir = Path(os.path.expanduser(models_dir or "~/models/llmoo_bench")).resolve()
        self.backend = backend or auto_detect_backend()
        self.llmoo_bin = auto_detect_llmoo_bin(llmoo_bin, self.studio_root)

        self.runtime_dir = self.studio_root / "runtime"
        self.segments_dir = self.studio_root / "segments"
        self.audio_dir = self.studio_root / "audio"
        self.voices_dir = self.studio_root / "voices"
        self.exports_dir = self.studio_root / "exports"
        self.engine_dir = self.studio_root / "engine"
        for d in (
            self.runtime_dir,
            self.segments_dir,
            self.audio_dir,
            self.voices_dir,
            self.exports_dir,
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
        self._job_queue: "queue.Queue[Dict[str, Any]]" = queue.Queue()
        self._current_job: Optional[Dict[str, Any]] = None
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

        # If a previous server run was interrupted mid-job (e.g. during reload/restart), resume cleanly
        pending_resume = self.state.get("pending_resume_job")
        if isinstance(pending_resume, dict) and pending_resume.get("auto_resume"):
            self._append_event("engine", f"检测到上次未完成任务 ({pending_resume.get('type')})，自动断点续跑。")
            self.enqueue_job(pending_resume)

    # ------------------------------------------------------------------
    # State Persistence & Disk Asset Reconciliation
    # ------------------------------------------------------------------
    def _load_or_init_state(self) -> None:
        if self.state_file.is_file():
            try:
                loaded = json.loads(self.state_file.read_text(encoding="utf-8"))
                if isinstance(loaded, dict) and loaded.get("project_id") == self.preset.get("project_id"):
                    self.state = loaded
                    # Ensure any new top-level keys exist
                    self.state.setdefault("engine_reload_history", [])
                    self.state.setdefault("gacha_cards", [])
                    self.state.setdefault("events", [])
                    self.state.setdefault("export", {"status": "idle"})
                    self.state.setdefault("job", {"status": "idle", "progress": 0.0})
                    self.state.setdefault("voice_presets", copy.deepcopy(self.preset["voice_presets"]))
                    ts = self.state.setdefault("timeline_settings", copy.deepcopy(DEFAULT_TIMELINE_SETTINGS))
                    for k, v in DEFAULT_TIMELINE_SETTINGS.items():
                        ts.setdefault(k, v)
                    for dl in self.state.get("dialogues", []):
                        dl.setdefault("timing_locked", False)
                    return
            except Exception:
                pass

        segments = []
        for s in self.preset["segments"]:
            item = copy.deepcopy(s)
            est_dur = round(item["frames"] / float(item["fps"]), 4)
            item.update(
                {
                    "status": "pending",
                    "duration_sec": est_dur,
                    "actual_duration_sec": None,
                    "video_rel": f"segments/{item['id']}.mp4",
                    "head_lat_rel": f"segments/{item['id']}.head.lat",
                    "tail_lat_rel": f"segments/{item['id']}.tail.lat",
                    "head_thumb_rel": f"segments/{item['id']}_head.png",
                    "tail_thumb_rel": f"segments/{item['id']}_tail.png",
                    "continuity_from_prev": {},
                    "frame_boundary_from_prev": {},
                    "video_metrics": {},
                    "generation_ms": 0.0,
                    "engine_sha": "",
                    "last_mode": "sequential",
                    "updated_at": "",
                    "error": "",
                }
            )
            segments.append(item)

        characters = []
        for c in self.preset["characters"]:
            ch = copy.deepcopy(c)
            ch.update(
                {
                    "profile_rel": f"voices/{ch['id']}/profile.json",
                    "ref_wav_rel": "",
                    "preview_wav_rel": f"voices/{ch['id']}/preview.wav",
                    "profile_locked": False,
                    "updated_at": "",
                }
            )
            characters.append(ch)

        dialogues = []
        for d in self.preset["dialogues"]:
            dl = copy.deepcopy(d)
            dl.update(
                {
                    "status": "pending",
                    "wav_rel": f"audio/{dl['id']}.wav",
                    "duration_sec": max(1.1, round(len(dl["text"]) / 6.2, 2)),
                    "actual_duration_sec": None,
                    "timing_locked": False,
                    "audio_metrics": {},
                    "generation_ms": 0.0,
                    "engine_sha": "",
                    "updated_at": "",
                    "error": "",
                }
            )
            dialogues.append(dl)

        self.state = {
            "project_id": self.preset["project_id"],
            "title": self.preset["title"],
            "subtitle": self.preset["subtitle"],
            "global_style_prompt": self.preset["global_style_prompt"],
            "negative_prompt": self.preset["negative_prompt"],
            "video_defaults": copy.deepcopy(self.preset["video_defaults"]),
            "timeline_settings": copy.deepcopy(DEFAULT_TIMELINE_SETTINGS),
            "voice_presets": copy.deepcopy(self.preset["voice_presets"]),
            "characters": characters,
            "segments": segments,
            "dialogues": dialogues,
            "gacha_cards": [],
            "engine": {},
            "engine_reload_history": [],
            "job": {"status": "idle", "type": "", "progress": 0.0, "detail": "待命中"},
            "pending_resume_job": None,
            "export": {"status": "idle", "mp4_rel": "", "srt_rel": "", "updated_at": "", "size_bytes": 0},
            "events": [],
            "updated_at": now_iso(),
        }
        self._recompute_timeline()

    def _save_state(self) -> None:
        with self._lock:
            self.state["updated_at"] = now_iso()
            atomic_write_json(self.state_file, self.state)

    def _append_event(self, kind: str, message: str) -> None:
        with self._lock:
            ev = self.state.setdefault("events", [])
            ev.append({"time": now_iso(), "kind": kind, "message": message})
            if len(ev) > 120:
                del ev[:-120]

    def _is_distilled_video_model(self) -> bool:
        """Detect whether the active video DiT checkpoint is a distilled / v0.9.5 checkpoint."""
        dit_name = Path(self.models.get("video_dit") or "").name.lower()
        return ("distilled" in dit_name) or ("0.9.5" in dit_name)

    def _recompute_timeline(self) -> None:
        """Compute exact cumulative global start/end timestamps for all 18 shots and dialogue lines.

        Supports:
        - Audio-First zero-overlap sequential auto-layout (`custom_layout_active == False`),
          computing elastic `effective_duration_sec`, `video_playback_rate`, and `target_frames_1p8k`.
        - Persistent manual timing (`custom_layout_active == True` or `timing_locked == True`),
          preserving custom `global_start` across reloads, TTS regens, and ffmpeg exports until Auto-Pack.
        """
        with self._lock:
            ts = self.state.setdefault("timeline_settings", copy.deepcopy(DEFAULT_TIMELINE_SETTINGS))
            for k, v in DEFAULT_TIMELINE_SETTINGS.items():
                ts.setdefault(k, v)
            lead_in = max(0.0, float(ts.get("lead_in_sec", 0.18)))
            gap_sec = max(0.0, float(ts.get("gap_sec", 0.22)))
            tail_sec = max(0.0, float(ts.get("tail_sec", 0.22)))
            auto_fit = bool(ts.get("auto_fit_shots", True))
            custom_active = bool(ts.get("custom_layout_active", False)) or any(
                bool(d.get("timing_locked")) for d in self.state["dialogues"]
            )
            default_fps = float(self.state.get("video_defaults", {}).get("fps", 10) or 10)

            segs_ordered = sorted(self.state["segments"], key=lambda s: int(s["idx"]))
            lines_by_seg: Dict[int, List[Dict[str, Any]]] = {}
            for dl in self.state["dialogues"]:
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
                    seg.get("status") == "ready" and abs(rendered_frames - target_frames) >= 8
                )
                seg["global_start"] = round(t, 4)
                seg["global_end"] = round(t + effective_seg_dur, 4)
                t += effective_seg_dur

            max_dl_end = max((float(d.get("global_end", 0.0)) for d in self.state["dialogues"]), default=0.0)
            self.state["total_duration_sec"] = round(max(t, max_dl_end), 4)

            sorted_dls = sorted(
                self.state["dialogues"],
                key=lambda d: (float(d.get("global_start", 0.0)), int(d.get("seg_idx", 0))),
            )
            overlap_pairs = 0
            for i in range(len(sorted_dls) - 1):
                if float(sorted_dls[i].get("global_end", 0.0)) > float(sorted_dls[i + 1].get("global_start", 0.0)) + 1e-4:
                    overlap_pairs += 1

            ready_segs = sum(1 for s in self.state["segments"] if s.get("status") == "ready")
            ready_lines = sum(1 for d in self.state["dialogues"] if d.get("status") == "ready")
            self.state["summary"] = {
                "segments_ready": ready_segs,
                "segments_total": len(self.state["segments"]),
                "dialogues_ready": ready_lines,
                "dialogues_total": len(self.state["dialogues"]),
                "total_duration_sec": self.state["total_duration_sec"],
                "overlapping_dialogue_pairs": overlap_pairs,
                "locked_dialogues": sum(1 for d in self.state["dialogues"] if d.get("timing_locked")),
            }

    def _reconcile_disk_assets(self) -> None:
        """Sync persisted media files on disk with state metadata (idempotent on restart)."""
        with self._lock:
            prev_seg: Optional[Dict[str, Any]] = None
            for seg in self.state["segments"]:
                vp = self.studio_root / seg["video_rel"]
                if vp.is_file() and vp.stat().st_size > 1024:
                    if seg.get("status") != "ready" or not seg.get("video_metrics"):
                        vm = analyze_video_math(vp)
                        if vm.get("valid"):
                            seg["status"] = "ready"
                            seg["actual_duration_sec"] = vm.get("duration_sec")
                            seg["video_metrics"] = vm
                            ht = self.studio_root / seg["head_thumb_rel"]
                            tt = self.studio_root / seg["tail_thumb_rel"]
                            if not (ht.is_file() and tt.is_file()):
                                extract_boundary_thumbnails(vp, ht, tt)
                    if prev_seg and prev_seg.get("status") == "ready" and seg.get("status") == "ready":
                        t_lat = self.studio_root / prev_seg["tail_lat_rel"]
                        h_lat = self.studio_root / seg["head_lat_rel"]
                        if t_lat.is_file() and h_lat.is_file() and not seg.get("continuity_from_prev", {}).get("available"):
                            seg["continuity_from_prev"] = compute_latent_continuity(t_lat, h_lat)
                else:
                    if seg.get("status") == "ready":
                        seg["status"] = "pending"
                        seg["actual_duration_sec"] = None
                prev_seg = seg

            for dl in self.state["dialogues"]:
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

            for ch in self.state["characters"]:
                pp = self.studio_root / ch["profile_rel"]
                ch["profile_locked"] = pp.is_file() and pp.stat().st_size > 10

            exp_mp4 = self.exports_dir / "dragon_king_18shots.mp4"
            exp_srt = self.exports_dir / "dragon_king_18shots.srt"
            if exp_mp4.is_file() and exp_mp4.stat().st_size > 1024:
                self.state["export"] = {
                    "status": "ready",
                    "mp4_rel": "exports/dragon_king_18shots.mp4",
                    "srt_rel": "exports/dragon_king_18shots.srt" if exp_srt.is_file() else "",
                    "size_bytes": exp_mp4.stat().st_size,
                    "updated_at": self.state.get("export", {}).get("updated_at") or now_iso(),
                }
            self._recompute_timeline()

    # ------------------------------------------------------------------
    # Engine Probing & Hot-Reload
    # ------------------------------------------------------------------
    def probe_engine(self) -> Dict[str, Any]:
        """Probe llmoo binary capabilities (`video`, continuity flags, `tts` flags) and discover models."""
        self.models = auto_detect_models(self.models_dir)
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
                version_line = ((p.stdout or "") + " " + (p.stderr or "")).strip().splitlines()[0] if ((p.stdout or "") + (p.stderr or "")).strip() else ""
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
            "has_tts": has_tts,
            "tts_flags": tts_flags,
            "ffmpeg_available": bool(shutil.which("ffmpeg") and shutil.which("ffprobe")),
            "probed_at": now_iso(),
        }
        with self._lock:
            self.capabilities = caps
            self.state["engine"] = caps
            # Auto-migrate stale distilled defaults from older state.json when running base non-distilled v0.9
            if self.models.get("video_dit") and not self._is_distilled_video_model():
                vdef = self.state.get("video_defaults", {})
                if vdef.get("distilled") is True and int(vdef.get("steps", 20)) <= 8 and float(vdef.get("cfg", 3.0)) <= 1.05:
                    vdef["steps"] = 20
                    vdef["cfg"] = 3.0
                    vdef["scheduler"] = "euler"
                    vdef["teacache"] = 0.05
                    vdef["distilled"] = False
                    for seg in self.state.get("segments", []):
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
        """Hot-swap llmoo binary, cleanly interrupt active inference, re-probe capabilities, and auto-resume."""
        target_bin = os.path.expanduser(new_llmoo_bin.strip()) if new_llmoo_bin else self.llmoo_bin
        if not target_bin:
            return {"ok": False, "error": "empty_llmoo_bin"}
        p = Path(target_bin)
        if not (p.is_file() and os.access(p, os.X_OK)):
            return {"ok": False, "error": f"binary_not_executable: {target_bin}"}

        old_bin = self.llmoo_bin
        old_sha = self.capabilities.get("sha256", "")

        # Save interrupted job spec so we can resume cleanly after binary swap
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
            # Wait briefly for worker to unwind current subprocess cleanly
            deadline = time.time() + 6.0
            while time.time() < deadline:
                with self._lock:
                    if self._current_job is None:
                        break
                time.sleep(0.1)

        # Swap binary & re-probe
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
            while not self._job_queue.empty():
                try:
                    self._job_queue.get_nowait()
                except queue.Empty:
                    break
        self._terminate_active_process()
        self._append_event("job", "用户请求中止当前生成任务。")
        self._save_state()
        return {"ok": True}

    # ------------------------------------------------------------------
    # GPU / Live Telemetry
    # ------------------------------------------------------------------
    def get_gpu_telemetry(self) -> Dict[str, Any]:
        now = time.time()
        ts, cached = self._gpu_cache
        if now - ts < 2.5 and cached:
            return cached
        info: Dict[str, Any] = {
            "host": platform.node(),
            "platform": platform.platform(),
            "backend": self.backend,
            "gpu_name": "",
            "gpu_busy_pct": None,
            "vram_used_pct": None,
            "temp_c": None,
        }
        if shutil.which("rocm-smi"):
            try:
                p = subprocess.run(
                    ["rocm-smi", "--showuse", "--showmemuse", "--showtemp", "--showproductname", "--json"],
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
                        if "gpu use" in kl:
                            info["gpu_busy_pct"] = v
                        elif "memory allocated" in kl or "vram" in kl:
                            info["vram_used_pct"] = v
                        elif "temperature (sensor edge)" in kl or "edge" in kl:
                            info["temp_c"] = v
            except Exception:
                pass
        elif platform.system() == "Darwin":
            info["gpu_name"] = "Apple Silicon Unified GPU (MLX)"
        self._gpu_cache = (now, info)
        return info

    # ------------------------------------------------------------------
    # Public Read Views & Swarm Live Status
    # ------------------------------------------------------------------
    def get_project_view(self) -> Dict[str, Any]:
        with self._lock:
            self._recompute_timeline()
            return copy.deepcopy(self.state)

    def get_characters_view(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "characters": copy.deepcopy(self.state["characters"]),
                "voice_presets": copy.deepcopy(self.state["voice_presets"]),
                "gacha_cards": copy.deepcopy(self.state.get("gacha_cards", [])),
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
            return {
                "updated_at": now_iso(),
                "summary": copy.deepcopy(self.state.get("summary", {})),
                "job": copy.deepcopy(self.state.get("job", {})),
                "engine": copy.deepcopy(self.state.get("engine", {})),
                "engine_reload_history": copy.deepcopy(self.state.get("engine_reload_history", [])[-15:]),
                "export": copy.deepcopy(self.state.get("export", {})),
                "events": copy.deepcopy(self.state.get("events", [])[-25:]),
                "gpu": self.get_gpu_telemetry(),
                "swarm": self.get_swarm_status(),
            }

    # ------------------------------------------------------------------
    # Job Queue Management
    # ------------------------------------------------------------------
    def enqueue_job(self, job: Dict[str, Any]) -> Dict[str, Any]:
        job = copy.deepcopy(job)
        job.setdefault("job_id", f"job_{int(time.time() * 1000)}")
        job.setdefault("created_at", now_iso())
        with self._lock:
            self._cancel_event.clear()
            self._job_queue.put(job)
            if self.state.get("job", {}).get("status") != "running":
                self.state["job"] = {
                    "status": "queued",
                    "job_id": job["job_id"],
                    "type": job["type"],
                    "progress": 0.0,
                    "detail": f"任务已入队: {job['type']}",
                    "updated_at": now_iso(),
                }
        self._save_state()
        return {"ok": True, "job_id": job["job_id"], "type": job["type"]}

    def _set_job_progress(self, status: str, progress: float, detail: str, extra: Optional[Dict[str, Any]] = None) -> None:
        with self._lock:
            j = self.state.setdefault("job", {})
            j["status"] = status
            j["progress"] = round(max(0.0, min(1.0, progress)), 4)
            j["detail"] = detail
            j["updated_at"] = now_iso()
            if extra:
                j.update(extra)
        self._save_state()

    def _worker_loop(self) -> None:
        while True:
            job = self._job_queue.get()
            with self._lock:
                self._current_job = job
                self.state["job"] = {
                    "status": "running",
                    "job_id": job.get("job_id", ""),
                    "type": job.get("type", ""),
                    "progress": 0.0,
                    "detail": f"正在执行: {job.get('type', '')}",
                    "started_at": now_iso(),
                    "updated_at": now_iso(),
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
                self._save_state()
                self._job_queue.task_done()

    # ------------------------------------------------------------------
    # Low-Level Subprocess Runners (100% llmoo!)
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
        # Ensure dynamic backend plugins next to llmoo binary are discoverable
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

    def _build_full_prompt(self, seg: Dict[str, Any]) -> str:
        base = seg["prompt"].strip()
        style = self.state.get("global_style_prompt", "").strip()
        if style and style.lower() not in base.lower():
            return f"{base}, {style}"
        return base

    def _generate_one_segment(
        self,
        seg_idx: int,
        init_first_lat: Optional[Path] = None,
        init_last_lat: Optional[Path] = None,
        init_first_frame: Optional[Path] = None,
        init_last_frame: Optional[Path] = None,
        mode_label: str = "sequential",
        progress_base: float = 0.0,
        progress_span: float = 1.0,
    ) -> None:
        caps = self.probe_engine()
        if not caps["exists"] or not caps["has_video"]:
            raise RuntimeError(f"llmoo video 引擎不可用 ({caps['llmoo_bin']})，等待引擎编译并热更新。")
        if not self.models["video_dit"]:
            raise RuntimeError(f"未在 {self.models_dir} 找到 LTX-Video-2B 模型权重。")

        is_distilled = self._is_distilled_video_model()
        with self._lock:
            seg = self._get_segment_locked(seg_idx)
            seg["status"] = "generating"
            seg["error"] = ""
            vdef = self.state["video_defaults"]
            width = int(seg.get("width") or vdef["width"])
            height = int(seg.get("height") or vdef["height"])
            frames = int(seg.get("frames") or 33)
            fps = int(seg.get("fps") or vdef["fps"])
            seg_steps = int(seg.get("steps") or vdef.get("steps") or (8 if is_distilled else 20))
            seed = int(seg.get("seed") or (7900 + seg_idx))
            if is_distilled:
                steps = seg_steps
                cfg = 1.0
                scheduler = "ltx_distilled"
                teacache = float(vdef.get("teacache", 0.15))
            else:
                steps = max(20, seg_steps)
                raw_cfg = float(vdef.get("cfg", 3.0))
                cfg = raw_cfg if raw_cfg >= 1.5 else 3.0
                raw_sched = str(vdef.get("scheduler") or "euler")
                scheduler = "euler" if "distilled" in raw_sched.lower() else raw_sched
                raw_tc = float(vdef.get("teacache", 0.05))
                teacache = 0.05 if (vdef.get("distilled") is True and raw_tc >= 0.14) else raw_tc
            b_strength = float(seg.get("boundary_strength") or vdef.get("boundary_strength", 0.92))
            prompt = self._build_full_prompt(seg)
            neg_prompt = self.state.get("negative_prompt", "")
            seg_id = seg["id"]
        self._save_state()

        out_mp4 = self.segments_dir / f"{seg_id}.mp4"
        tmp_mp4 = self.segments_dir / f"{seg_id}.tmp.mp4"
        head_lat = self.segments_dir / f"{seg_id}.head.lat"
        tail_lat = self.segments_dir / f"{seg_id}.tail.lat"
        tmp_head_lat = self.segments_dir / f"{seg_id}.head.tmp.lat"
        tmp_tail_lat = self.segments_dir / f"{seg_id}.tail.tmp.lat"
        for p in (tmp_mp4, tmp_head_lat, tmp_tail_lat):
            if p.exists():
                p.unlink()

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
            str(frames),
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
        if self.backend and self.backend != "auto":
            cmd += ["--backend", self.backend]
        if neg_prompt:
            cmd += ["--negative-prompt", neg_prompt]
        if self.models["text_encoder"]:
            cmd += ["--t5", self.models["text_encoder"]]
        if self.models["video_vae"]:
            cmd += ["--vae", self.models["video_vae"]]

        if caps["has_continuity_latents"]:
            cmd += ["--save-head-latent", str(tmp_head_lat), "--save-tail-latent", str(tmp_tail_lat)]
            if init_first_lat and init_first_lat.is_file():
                cmd += ["--init-first-latent", str(init_first_lat)]
            elif init_first_frame and init_first_frame.is_file() and caps.get("has_init_first_frame"):
                cmd += ["--init-first-frame", str(init_first_frame)]
            if init_last_lat and init_last_lat.is_file() and caps.get("has_last_latent"):
                cmd += ["--init-last-latent", str(init_last_lat)]
            elif init_last_frame and init_last_frame.is_file() and caps.get("has_init_last_frame"):
                cmd += ["--init-last-frame", str(init_last_frame)]
            if caps.get("has_boundary_strength") and (init_first_lat or init_last_lat or init_first_frame or init_last_frame):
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
                    f"视频 {seg_id} ({seg['title']}) · Step {cur_s}/{tot_s}",
                    {"active_segment": seg_idx, "active_step": cur_s, "total_steps": tot_s},
                )

        t0 = time.time()
        rc, log_tail = self._run_subprocess(cmd, on_line=_on_line, timeout_sec=1800)
        elapsed_ms = (time.time() - t0) * 1000.0

        if self._reload_interrupt_event.is_set() or self._cancel_event.is_set():
            for p in (tmp_mp4, tmp_head_lat, tmp_tail_lat):
                if p.exists():
                    p.unlink()
            with self._lock:
                seg = self._get_segment_locked(seg_idx)
                seg["status"] = "ready" if out_mp4.is_file() else "pending"
            self._save_state()
            return

        if rc != 0 or not tmp_mp4.is_file() or tmp_mp4.stat().st_size < 512:
            for p in (tmp_mp4, tmp_head_lat, tmp_tail_lat):
                if p.exists():
                    p.unlink()
            err_msg = (log_tail.strip().splitlines()[-1] if log_tail.strip() else f"exit code {rc}")[:240]
            with self._lock:
                seg = self._get_segment_locked(seg_idx)
                seg["status"] = "failed"
                seg["error"] = err_msg
            self._save_state()
            raise RuntimeError(f"llmoo video 失败 ({seg_id}, rc={rc}): {err_msg}")

        # Re-encode to browser-universal H.264 yuv420p +faststart if needed so <video> Range seek is instant!
        fast_mp4 = self.segments_dir / f"{seg_id}.h264.tmp.mp4"
        if shutil.which("ffmpeg"):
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

        # Mathematical verification (zero vision!) + browser timeline thumbnails
        vm = analyze_video_math(out_mp4)
        ht = self.studio_root / f"segments/{seg_id}_head.png"
        tt = self.studio_root / f"segments/{seg_id}_tail.png"
        extract_boundary_thumbnails(out_mp4, ht, tt)

        cont_prev: Dict[str, Any] = {}
        frame_prev: Dict[str, Any] = {}
        if seg_idx > 1:
            prev_id = f"seg_{seg_idx - 1:02d}"
            prev_tail_lat = self.segments_dir / f"{prev_id}.tail.lat"
            prev_mp4 = self.segments_dir / f"{prev_id}.mp4"
            if prev_tail_lat.is_file() and head_lat.is_file():
                cont_prev = compute_latent_continuity(prev_tail_lat, head_lat)
            if prev_mp4.is_file():
                frame_prev = compute_boundary_frame_l1(prev_mp4, out_mp4)

        # If next segment already exists (e.g. keep_ends), recompute its continuity from this segment's new tail!
        cont_next: Optional[Dict[str, Any]] = None
        frame_next: Optional[Dict[str, Any]] = None
        if seg_idx < len(self.state["segments"]):
            next_id = f"seg_{seg_idx + 1:02d}"
            next_head_lat = self.segments_dir / f"{next_id}.head.lat"
            next_mp4 = self.segments_dir / f"{next_id}.mp4"
            if tail_lat.is_file() and next_head_lat.is_file():
                cont_next = compute_latent_continuity(tail_lat, next_head_lat)
            if next_mp4.is_file():
                frame_next = compute_boundary_frame_l1(out_mp4, next_mp4)

        with self._lock:
            seg = self._get_segment_locked(seg_idx)
            seg["status"] = "ready"
            seg["actual_duration_sec"] = vm.get("duration_sec") or seg["duration_sec"]
            seg["video_metrics"] = vm
            seg["continuity_from_prev"] = cont_prev
            seg["frame_boundary_from_prev"] = frame_prev
            seg["generation_ms"] = round(elapsed_ms, 1)
            seg["engine_sha"] = caps.get("sha256", "")
            seg["last_mode"] = mode_label
            seg["updated_at"] = now_iso()
            seg["error"] = ""
            if cont_next is not None or frame_next is not None:
                nseg = self._get_segment_locked(seg_idx + 1)
                if cont_next is not None:
                    nseg["continuity_from_prev"] = cont_next
                if frame_next is not None:
                    nseg["frame_boundary_from_prev"] = frame_next
            self._recompute_timeline()

        l2_str = f" L2={cont_prev['l2_distance']}" if cont_prev.get("available") else ""
        self._append_event(
            "video",
            f"完成镜头 {seg_id} ({elapsed_ms/1000:.2f}s, std={vm.get('pixel_std_avg')}, motion={vm.get('temporal_motion_l1')}{l2_str})",
        )
        self._save_state()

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
            raise RuntimeError(f"llmoo tts 引擎尚未就绪 ({caps['llmoo_bin']})，等待 @continuity-tts-engine 合入并热更新。")
        if not (self.models["tts_model"] and self.models["tts_vocoder"]):
            raise RuntimeError(
                f"未在 {self.models_dir} 找到 OuteTTS-0.3-500M 或 WavTokenizer-Large-75-F16.gguf 权重。"
            )

        out_wav.parent.mkdir(parents=True, exist_ok=True)
        tmp_wav = out_wav.with_suffix(".tmp.wav")
        tmp_wav.unlink(missing_ok=True)

        tf = caps["tts_flags"]
        # Auto-retry up to 3 attempts if neural TTS hits an EOS-miss/low-activity stall (active_ratio < 0.35 or excessive length)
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
        """Map character/preset to built-in llmoo tts --voice name when using a built-in preset."""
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

        # Extract & lock persistent SpeakerProfile via llmoo tts once so all lines for this character share exact voice!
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

    def _generate_one_dialogue(self, line_id: str) -> None:
        with self._lock:
            self._recompute_timeline()
            dl = self._get_dialogue_locked(line_id)
            ch = self._get_character_locked(dl["character_id"])
            old_dur = float(dl.get("actual_duration_sec") or dl.get("duration_sec") or 1.6)
            old_start = float(dl.get("global_start") or 0.0)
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
                dl = self._get_dialogue_locked(line_id)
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
                dl = self._get_dialogue_locked(line_id)
                dl["status"] = "ready" if out_wav.is_file() else "pending"
            self._save_state()
            return

        with self._lock:
            dl = self._get_dialogue_locked(line_id)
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
                bool(d.get("timing_locked")) for d in self.state["dialogues"]
            )
            if auto_ripple and custom_active and abs(delta_d) > 1e-4:
                # Ripple-shift all subsequent dialogues by Δd so regenerated line never collides!
                ordered = self._ordered_dialogues_locked()
                try:
                    pos = next(i for i, item in enumerate(ordered) if item["id"] == line_id)
                except StopIteration:
                    pos = len(ordered)
                for later in ordered[pos + 1 :]:
                    later_gs = max(0.0, float(later.get("global_start", 0.0)) + delta_d)
                    later_dur = float(later.get("actual_duration_sec") or later.get("duration_sec") or 1.6)
                    later["global_start"] = round(later_gs, 4)
                    later["global_end"] = round(later_gs + later_dur, 4)
            self._recompute_timeline()

        self._append_event(
            "audio",
            f"配音完成 {line_id} [{cid}] ({am.get('duration_sec')}s, RMS={am.get('rms_dbfs')} dBFS, {elapsed_ms/1000:.2f}s)",
        )
        self._save_state()

    # ------------------------------------------------------------------
    # High-Level Job Executors (Audio-First 2-Stage Pipeline!)
    # ------------------------------------------------------------------
    def _refit_segment_frames_from_audio_locked(self, seg_indices: Optional[List[int]] = None) -> List[Dict[str, Any]]:
        """Update seg['frames'] to native LTX-Video 1+8k frame count derived from actual audio durations."""
        self._recompute_timeline()
        default_fps = float(self.state.get("video_defaults", {}).get("fps", 10) or 10)
        idx_set = set(int(i) for i in seg_indices) if seg_indices is not None else None
        updated: List[Dict[str, Any]] = []
        for seg in self.state["segments"]:
            if idx_set is not None and int(seg["idx"]) not in idx_set:
                continue
            fps = float(seg.get("fps") or default_fps)
            req_dur = float(seg.get("audio_required_duration_sec") or seg.get("effective_duration_sec") or 3.3)
            target_f = compute_target_frames_1p8k(req_dur, fps)
            seg["frames"] = target_f
            seg["duration_sec"] = round(target_f / fps, 4)
            seg["target_frames_1p8k"] = target_f
            updated.append({"seg_idx": seg["idx"], "frames": target_f, "audio_req_sec": round(req_dur, 3)})
        self._recompute_timeline()
        return updated

    def _run_generate_all(self, job: Dict[str, Any]) -> None:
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

        n_segs = len(self.state["segments"])
        n_lines = len(self.state["dialogues"])
        total_units = (0 if video_only else n_lines) + (0 if audio_only else n_segs)
        done_units = 0

        # Stage 1 (Audio-First!): ALWAYS synthesize/ensure all dialogue WAVs FIRST (unless video_only=True)
        if not video_only:
            for dl in list(self.state["dialogues"]):
                if self._cancel_event.is_set() or self._reload_interrupt_event.is_set():
                    return
                line_id = dl["id"]
                with self._lock:
                    cur_dl = self._get_dialogue_locked(line_id)
                    already = (cur_dl.get("status") == "ready") and (self.studio_root / cur_dl["wav_rel"]).is_file()
                if already and not force_audio:
                    done_units += 1
                    self._set_job_progress(
                        "running",
                        done_units / max(1, total_units),
                        f"[Stage 1 配音先行] 跳过已就绪配音 {line_id}",
                    )
                    continue
                self._set_job_progress(
                    "running",
                    done_units / max(1, total_units),
                    f"[Stage 1 配音先行] 合成角色配音 {line_id} [{dl['character_id']}]",
                    {"active_line": line_id, "stage": "audio"},
                )
                self._generate_one_dialogue(line_id)
                done_units += 1
                self._set_job_progress(
                    "running",
                    done_units / max(1, total_units),
                    f"[Stage 1 配音先行] 配音 {line_id} 完成",
                )

        # Stage 1.5: Compute Audio-First auto-layout & native 1+8k frame counts BEFORE generating videos!
        if not audio_only:
            with self._lock:
                self._recompute_timeline()
                if auto_frames:
                    self._refit_segment_frames_from_audio_locked()
            self._save_state()
            if auto_frames:
                self._append_event("timeline", "配音先行布局完成：已依据实测 WAV 时长自动更新 18 镜原生 1+8k 帧数。")

            # Stage 2: Sequential continuous video generation
            for idx in range(1, n_segs + 1):
                if self._cancel_event.is_set() or self._reload_interrupt_event.is_set():
                    return
                with self._lock:
                    seg = self._get_segment_locked(idx)
                    already = (seg.get("status") == "ready") and (self.studio_root / seg["video_rel"]).is_file()
                if already and not force_videos:
                    done_units += 1
                    self._set_job_progress(
                        "running",
                        done_units / max(1, total_units),
                        f"[Stage 2 以音定画] 跳过已就绪镜头 seg_{idx:02d}",
                    )
                    continue

                prev_tail_lat = (self.segments_dir / f"seg_{idx - 1:02d}.tail.lat") if idx > 1 else None
                prev_tail_png = (self.segments_dir / f"seg_{idx - 1:02d}_tail.png") if idx > 1 else None
                self._generate_one_segment(
                    seg_idx=idx,
                    init_first_lat=prev_tail_lat if (prev_tail_lat and prev_tail_lat.is_file()) else None,
                    init_first_frame=prev_tail_png if (prev_tail_png and prev_tail_png.is_file()) else None,
                    mode_label="sequential_chain",
                    progress_base=done_units / max(1, total_units),
                    progress_span=1.0 / max(1, total_units),
                )
                done_units += 1
                self._set_job_progress(
                    "running",
                    done_units / max(1, total_units),
                    f"[Stage 2 以音定画] 镜头 seg_{idx:02d} 完成",
                )

    def _run_regen_segment(self, job: Dict[str, Any]) -> None:
        seg_idx = int(job["seg_idx"])
        mode = job.get("mode", "keep_ends")
        refit_frames = bool(job.get("refit_frames_from_audio", False))
        n_segs = len(self.state["segments"])

        if mode == "cascade_from_here":
            # Delete seg_{idx+1..18} files & reset state, then sequentially chain idx..18!
            with self._lock:
                for k in range(seg_idx + 1, n_segs + 1):
                    s = self._get_segment_locked(k)
                    for rel_key in ("video_rel", "head_lat_rel", "tail_lat_rel", "head_thumb_rel", "tail_thumb_rel"):
                        p = self.studio_root / s[rel_key]
                        p.unlink(missing_ok=True)
                    s["status"] = "pending"
                    s["actual_duration_sec"] = None
                    s["continuity_from_prev"] = {}
                    s["frame_boundary_from_prev"] = {}
                    s["video_metrics"] = {}
                    s["error"] = ""
                if refit_frames:
                    self._refit_segment_frames_from_audio_locked(list(range(seg_idx, n_segs + 1)))
                else:
                    self._recompute_timeline()
            self._append_event("video", f"级联重拍: 已清除 seg_{seg_idx+1:02d}..seg_{n_segs:02d}，从 seg_{seg_idx:02d} 起顺序链式重生成。")
            self._save_state()

            total = n_segs - seg_idx + 1
            for offset, k in enumerate(range(seg_idx, n_segs + 1)):
                if self._cancel_event.is_set() or self._reload_interrupt_event.is_set():
                    return
                prev_tail_lat = (self.segments_dir / f"seg_{k - 1:02d}.tail.lat") if k > 1 else None
                prev_tail_png = (self.segments_dir / f"seg_{k - 1:02d}_tail.png") if k > 1 else None
                self._generate_one_segment(
                    seg_idx=k,
                    init_first_lat=prev_tail_lat if (prev_tail_lat and prev_tail_lat.is_file()) else None,
                    init_first_frame=prev_tail_png if (prev_tail_png and prev_tail_png.is_file()) else None,
                    mode_label="cascade_from_here",
                    progress_base=offset / float(total),
                    progress_span=1.0 / float(total),
                )
        else:
            if refit_frames:
                with self._lock:
                    self._refit_segment_frames_from_audio_locked([seg_idx])
                self._save_state()
            # keep_ends: bidirectional boundary latent lock!
            prev_tail_lat = (self.segments_dir / f"seg_{seg_idx - 1:02d}.tail.lat") if seg_idx > 1 else None
            next_head_lat = (self.segments_dir / f"seg_{seg_idx + 1:02d}.head.lat") if seg_idx < n_segs else None
            prev_tail_png = (self.segments_dir / f"seg_{seg_idx - 1:02d}_tail.png") if seg_idx > 1 else None
            next_head_png = (self.segments_dir / f"seg_{seg_idx + 1:02d}_head.png") if seg_idx < n_segs else None
            self._generate_one_segment(
                seg_idx=seg_idx,
                init_first_lat=prev_tail_lat if (prev_tail_lat and prev_tail_lat.is_file()) else None,
                init_last_lat=next_head_lat if (next_head_lat and next_head_lat.is_file()) else None,
                init_first_frame=prev_tail_png if (prev_tail_png and prev_tail_png.is_file()) else None,
                init_last_frame=next_head_png if (next_head_png and next_head_png.is_file()) else None,
                mode_label="keep_ends",
                progress_base=0.0,
                progress_span=1.0,
            )

    def _run_regen_dialogue(self, job: Dict[str, Any]) -> None:
        self._generate_one_dialogue(job["line_id"])

    def _run_regen_character_lines(self, job: Dict[str, Any]) -> None:
        cid = job["character_id"]
        lines = [d["id"] for d in self.state["dialogues"] if d["character_id"] == cid]
        for i, lid in enumerate(lines):
            if self._cancel_event.is_set() or self._reload_interrupt_event.is_set():
                return
            self._set_job_progress("running", i / max(1, len(lines)), f"批量更新角色 [{cid}] 台词 {i+1}/{len(lines)} ({lid})")
            self._generate_one_dialogue(lid)

    # ------------------------------------------------------------------
    # Direct API Mutations (Segment Edit, Character Voice, Gacha, Dialogue)
    # ------------------------------------------------------------------
    def _get_segment_locked(self, seg_idx: int) -> Dict[str, Any]:
        for s in self.state["segments"]:
            if int(s["idx"]) == int(seg_idx):
                return s
        raise KeyError(f"Unknown segment idx: {seg_idx}")

    def _get_character_locked(self, cid: str) -> Dict[str, Any]:
        for c in self.state["characters"]:
            if c["id"] == cid:
                return c
        raise KeyError(f"Unknown character id: {cid}")

    def _get_dialogue_locked(self, line_id: str) -> Dict[str, Any]:
        for d in self.state["dialogues"]:
            if d["id"] == line_id:
                return d
        raise KeyError(f"Unknown dialogue id: {line_id}")

    def _ordered_dialogues_locked(self) -> List[Dict[str, Any]]:
        """Return dialogues sorted chronologically by (global_start, original_index)."""
        return [
            dl
            for _, dl in sorted(
                enumerate(self.state["dialogues"]),
                key=lambda pair: (float(pair[1].get("global_start", 0.0)), pair[0]),
            )
        ]

    def request_segment_regenerate(self, seg_idx: int, body: Dict[str, Any]) -> Dict[str, Any]:
        mode = body.get("mode", "keep_ends")
        if mode not in ("keep_ends", "cascade_from_here"):
            raise ValueError("mode must be 'keep_ends' or 'cascade_from_here'")
        refit_frames = bool(body.get("refit_frames_from_audio", False))
        with self._lock:
            seg = self._get_segment_locked(seg_idx)
            if "prompt" in body and str(body["prompt"]).strip():
                seg["prompt"] = str(body["prompt"]).strip()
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
            if refit_frames:
                self._refit_segment_frames_from_audio_locked([seg_idx])
        self._save_state()
        return self.enqueue_job(
            {
                "type": "regen_segment",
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

    def set_dialogue_timing(self, line_id: str, body: Dict[str, Any]) -> Dict[str, Any]:
        """Adjust a dialogue clip's timing in `single`, `ripple_shot`, or `ripple_all` mode."""
        mode = str(body.get("mode") or "single")
        if mode not in ("single", "ripple_shot", "ripple_all"):
            raise ValueError("mode must be 'single', 'ripple_shot', or 'ripple_all'")
        prevent_overlap = bool(body.get("prevent_overlap", True))
        auto_fit_shots = bool(body.get("auto_fit_shots", True))

        with self._lock:
            self._recompute_timeline()
            dl = self._get_dialogue_locked(line_id)
            seg = self._get_segment_locked(int(dl["seg_idx"]))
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

            ordered = self._ordered_dialogues_locked()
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
                            # Already tight/overlapping before edit; allow staying in place or moving within legal room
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
                # Target + all later lines in the SAME shot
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
            self._recompute_timeline()
            dl_snapshot = copy.deepcopy(self._get_dialogue_locked(line_id))

        self._append_event(
            "timeline",
            f"调整台词时序 {line_id} ({mode}, Δ={eff_delta:+.3f}s, 影响 {len(shifted_ids)} 句, 防重叠={prevent_overlap})",
        )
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

    def ripple_shift_timeline(self, body: Dict[str, Any]) -> Dict[str, Any]:
        """Bulk-shift all dialogues at/after `from_line_id` or `from_time_sec` by `delta_sec` (+/-)."""
        if body.get("delta_sec") is None:
            raise ValueError("delta_sec is required")
        req_delta = float(body["delta_sec"])
        from_line_id = body.get("from_line_id")
        from_time_sec = body.get("from_time_sec")
        auto_fit_shots = bool(body.get("auto_fit_shots", True))

        with self._lock:
            self._recompute_timeline()
            ts = self.state.setdefault("timeline_settings", copy.deepcopy(DEFAULT_TIMELINE_SETTINGS))
            prevent_overlap = bool(body.get("prevent_overlap", ts.get("prevent_overlap", True)))
            ordered = self._ordered_dialogues_locked()

            if from_line_id:
                self._get_dialogue_locked(str(from_line_id))  # raises KeyError if unknown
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
            self._recompute_timeline()

        self._append_event(
            "timeline",
            f"批量涟漪整体偏移: Δ={eff_delta:+.3f}s (共 {len(shifted_ids)} 句台词)",
        )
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

    def auto_pack_timeline(self, body: Dict[str, Any]) -> Dict[str, Any]:
        """Clear all timing_locked flags, pack all dialogues Audio-First with 0 overlap, and optionally sync seg['frames']."""
        lead_in_sec = max(0.0, float(body.get("lead_in_sec", 0.18)))
        gap_sec = max(0.0, float(body.get("gap_sec", 0.22)))
        tail_sec = max(0.0, float(body.get("tail_sec", 0.22)))
        sync_video_frames = bool(body.get("sync_video_frames", True))

        with self._lock:
            ts = self.state.setdefault("timeline_settings", copy.deepcopy(DEFAULT_TIMELINE_SETTINGS))
            ts["lead_in_sec"] = lead_in_sec
            ts["gap_sec"] = gap_sec
            ts["tail_sec"] = tail_sec
            ts["prevent_overlap"] = True
            ts["auto_fit_shots"] = True
            ts["custom_layout_active"] = False
            for dl in self.state["dialogues"]:
                dl["timing_locked"] = False
            self._recompute_timeline()
            # Sync each dialogue's offset_sec to packed effective_offset_sec
            for dl in self.state["dialogues"]:
                dl["offset_sec"] = dl["effective_offset_sec"]
            if sync_video_frames:
                self._refit_segment_frames_from_audio_locked()
            else:
                self._recompute_timeline()

        self._append_event(
            "timeline",
            f"一键按配音顺排完成 (lead={lead_in_sec}s, gap={gap_sec}s, tail={tail_sec}s, sync_frames={sync_video_frames}, 0 重叠)",
        )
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

    def request_dialogue_regenerate(self, line_id: str, body: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            dl = self._get_dialogue_locked(line_id)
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
            self._recompute_timeline()
        self._save_state()
        return self.enqueue_job({"type": "regen_dialogue", "line_id": line_id})

    def run_voice_gacha(self, body: Dict[str, Any]) -> Dict[str, Any]:
        """Draw a candidate voice timbre card from prompt + temperature + random seed via llmoo tts."""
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
        """Switch preset, apply a gacha timbre card, or extract timbre from uploaded WAV -> lock SpeakerProfile."""
        with self._lock:
            ch = self._get_character_locked(cid)
            char_dir = self.voices_dir / cid
            char_dir.mkdir(parents=True, exist_ok=True)
            profile_path = self.studio_root / ch["profile_rel"]
            preview_path = self.studio_root / ch["preview_wav_rel"]

        source_mode = "preset"
        ref_wav_path: Optional[Path] = None
        new_vprompt = ch.get("voice_prompt", "")
        new_temp = float(body.get("temperature") or ch.get("temperature", 0.68))
        new_seed = int(body.get("seed") or ch.get("seed", 1100))

        # 1) Custom WAV upload (multipart or base64 JSON)
        wav_bytes = raw_wav_bytes
        if wav_bytes is None and body.get("ref_wav_b64"):
            wav_bytes = base64.b64decode(body["ref_wav_b64"])

        if wav_bytes:
            source_mode = "uploaded_wav"
            ref_wav_path = char_dir / "ref_custom.wav"
            ref_wav_path.write_bytes(wav_bytes)
            # If user uploaded mp3/m4a/webm or non-24kHz wav, normalize to clean 24kHz mono PCM16 WAV via ffmpeg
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
            # Extract persistent SpeakerProfile via llmoo tts if available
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

        # 2) Lock a Voice Gacha card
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

        # 3) Switch preset or custom voice prompt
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

            # Remove stale profile so next synthesis extracts fresh profile matching new preset/prompt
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
            regen_job = self.enqueue_job({"type": "regen_character_lines", "character_id": cid})

        return {"ok": True, "character": copy.deepcopy(self._get_character_locked(cid)), "regen_job": regen_job}

    # ------------------------------------------------------------------
    # One-Click FFmpeg Full-Movie Stitch & SRT Export
    # ------------------------------------------------------------------
    def _run_export_movie(self, job: Dict[str, Any]) -> None:
        if not shutil.which("ffmpeg"):
            raise RuntimeError("ffmpeg 未安装，无法导出合成成片。")

        with self._lock:
            self._recompute_timeline()
            segs_ordered = sorted(self.state["segments"], key=lambda s: int(s["idx"]))
            ready_segs = [
                copy.deepcopy(s)
                for s in segs_ordered
                if s.get("status") == "ready" and (self.studio_root / s["video_rel"]).is_file()
            ]
            if not ready_segs:
                raise RuntimeError("暂无已生成的视频镜头，请先运行全剧生成。")
            all_segs_ready = len(ready_segs) == len(segs_ordered)
            ready_lines = [
                copy.deepcopy(d)
                for d in self.state["dialogues"]
                if d.get("status") == "ready" and (self.studio_root / d["wav_rel"]).is_file()
            ]
            char_map = {c["id"]: c["name"].split("·")[0] for c in self.state["characters"]}
            all_lines = copy.deepcopy(self.state["dialogues"])
            overlap_pairs = int(self.state.get("summary", {}).get("overlapping_dialogue_pairs", 0))

        # Compute exact per-segment export timeline offsets (identical to global_start when all 18 shots are ready)
        export_seg_starts: Dict[int, float] = {}
        export_t = 0.0
        for s in ready_segs:
            export_seg_starts[int(s["idx"])] = export_t
            eff_d = float(s.get("effective_duration_sec") or s.get("actual_duration_sec") or s.get("duration_sec") or 3.3)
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
                    export_seg_starts[s_idx]
                    + float(dl.get("effective_offset_sec", dl.get("offset_sec", 0.0))),
                )
            export_lines.append((dl, dl_start))
        export_lines.sort(key=lambda pair: pair[1])

        max_export_audio_end = max(
            (
                st + float(dl.get("actual_duration_sec") or dl.get("duration_sec") or 1.6)
                for dl, st in export_lines
            ),
            default=0.0,
        )
        final_target_dur = max(export_total_dur, max_export_audio_end)

        self._set_job_progress(
            "running",
            0.15,
            f"正在弹性拉伸拼接 {len(ready_segs)} 段视频 ({export_total_dur:.2f}s) 与 {len(export_lines)} 句角色对白...",
        )

        # 1) Write SRT subtitles file (sorted chronologically)
        srt_path = self.exports_dir / "dragon_king_18shots.srt"
        srt_lines_sorted = sorted(all_lines, key=lambda d: float(d.get("global_start", 0.0)))
        srt_blocks: List[str] = []
        for idx, dl in enumerate(srt_lines_sorted, 1):
            t0 = float(dl.get("global_start", 0.0))
            t1 = max(t0 + 0.4, float(dl.get("global_end", t0 + 1.5)))
            speaker = char_map.get(dl["character_id"], dl["character_id"])
            srt_blocks.append(f"{idx}\n{format_srt_time(t0)} --> {format_srt_time(t1)}\n{speaker}：{dl['text']}\n")
        srt_path.write_text("\n".join(srt_blocks), encoding="utf-8")

        # 2) Smoothly time-stretch each ready shot to its exact effective_duration_sec (setpts + fps=24) & concat
        video_only_mp4 = self.exports_dir / "dragon_king_video_only.tmp.mp4"
        cmd_v: List[str] = ["ffmpeg", "-y", "-v", "error"]
        v_filters: List[str] = []
        v_labels: List[str] = []

        # Determine uniform output dimensions across all ready shots so concat never fails on mixed resolutions
        dims = [
            (int((s.get("video_metrics") or {}).get("width") or 0), int((s.get("video_metrics") or {}).get("height") or 0))
            for s in ready_segs
        ]
        non_zero_dims = [d for d in dims if d[0] > 0 and d[1] > 0]
        need_scale = len(set(non_zero_dims)) > 1
        target_w, target_h = non_zero_dims[0] if non_zero_dims else (512, 320)

        for i, s in enumerate(ready_segs):
            vp = (self.studio_root / s["video_rel"]).resolve()
            cmd_v += ["-i", str(vp)]
            fps_s = float(s.get("fps") or 10.0)
            raw_vid_dur = max(
                0.05,
                float(s.get("raw_video_duration_sec") or s.get("actual_duration_sec") or s.get("duration_sec") or (s["frames"] / fps_s)),
            )
            effective_dur = max(raw_vid_dur, float(s.get("effective_duration_sec") or raw_vid_dur))
            # If this is the final shot and an un-fitted manual audio line extends past video end, hold last frame cleanly
            if i == len(ready_segs) - 1 and final_target_dur > export_total_dur + 0.02:
                effective_dur += final_target_dur - export_total_dur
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
            raise RuntimeError(f"ffmpeg 弹性视频拼接失败: {err[-300:]}")

        self._set_job_progress("running", 0.60, "正在按精确时间轴全音量混音全部角色对白...")

        # 3) Mix all loose dialogue WAV tracks at exact global timestamps (adelay + amix normalize=0 + alimiter)
        final_mp4 = self.exports_dir / "dragon_king_18shots.mp4"
        tmp_final_mp4 = self.exports_dir / "dragon_king_18shots.tmp.mp4"

        if export_lines:
            cmd_mix: List[str] = ["ffmpeg", "-y", "-v", "error", "-i", str(video_only_mp4)]
            # Silent base bed matching exact final_target_dur so timeline length is exact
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
            # Video-only export if audio hasn't been generated yet
            cmd_copy = [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-i",
                str(video_only_mp4),
                "-c:v",
                "copy",
                "-movflags",
                "+faststart",
                str(tmp_final_mp4),
            ]
            rc, err = self._run_subprocess(cmd_copy, timeout_sec=120)
            if rc != 0 or not tmp_final_mp4.is_file():
                raise RuntimeError(f"ffmpeg 封装失败: {err[-300:]}")

        os.replace(tmp_final_mp4, final_mp4)
        video_only_mp4.unlink(missing_ok=True)
        vm = analyze_video_math(final_mp4)

        with self._lock:
            self.state["export"] = {
                "status": "ready",
                "mp4_rel": "exports/dragon_king_18shots.mp4",
                "srt_rel": "exports/dragon_king_18shots.srt",
                "size_bytes": final_mp4.stat().st_size,
                "duration_sec": vm.get("duration_sec", round(final_target_dur, 4)),
                "expected_duration_sec": round(final_target_dur, 4),
                "segments_included": len(ready_segs),
                "dialogues_included": len(export_lines),
                "overlapping_dialogue_pairs": overlap_pairs,
                "updated_at": now_iso(),
            }
        self._append_event(
            "export",
            f"成片导出成功: dragon_king_18shots.mp4 ({final_mp4.stat().st_size / (1024*1024):.2f} MiB, "
            f"{vm.get('duration_sec', final_target_dur):.2f}s, {len(ready_segs)} 镜 + {len(export_lines)} 句配音, 重叠={overlap_pairs})",
        )
        self._save_state()
