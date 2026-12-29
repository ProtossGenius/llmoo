#!/usr/bin/env python3
"""Comprehensive local unit & integration tests for Dragon King Studio.

Verifies without touching any C++ engine files or GPU:
1. install.sh syntax/help + bilingual presets (Ep 1 + Ep 2, scene_group, 0 CJK in visual_prompt_en, multi-stage characters)
2. Zero-overlap Audio-First timeline scheduling, elastic video_playback_rate, and 1+8k native frame sizing
3. Interactive NLE timing API (single, ripple_shot, ripple_all, bulk ripple_shift, auto_pack, timing_locked persistence)
4. Non-distilled ltx-video-2b-v0.9 vs distilled checkpoint CLI selection + --max-prompt-tokens 4096
5. Audio-First 2-Stage generate_all, regen_all_videos (preserves WAVs), and auto_ripple_on_regen
6. FFmpeg full-movie elastic stretch export (exact duration, 0 overlap, full normalize=0 volume, persisted merged timestamps)
7. Full E2E server (scene-aware continuity, HTTP 206 Range, keep_ends, cascade_from_here, Voice Gacha, WAV upload, hot-reload)
8. Multi-stage character resolution across episodes & intra-episode timestamps + multi-ref upload + AI portrait + --ref-image args
9. Multi-episode CRUD (GET/POST/PATCH/DELETE/select) + v1->v2 state migration + merge persisting [merged_start_sec, merged_end_sec]
10. Workspace temp cleanup + restart persistence + timestamp-based single/full clip restoration + neighbor boundary frame auto-restore
11. Chinese-first editing -> translation_dirty -> background IdleTranslator (translategemma-4b) -> pre-render sync translation gate
12. Consolidated 2-Tab UI verification (storyboard & voices tabs removed, 60/40 right-of-preview clip editor & Character Stage page)
"""

from __future__ import annotations

import json
import os
import re
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

STUDIO_DIR = Path(__file__).resolve().parents[1]
if str(STUDIO_DIR) not in sys.path:
    sys.path.insert(0, str(STUDIO_DIR))

from server.app import DragonStudioHTTPServer, StudioRequestHandler  # noqa: E402
from server.engine import (  # noqa: E402
    DragonStudioEngine,
    compute_target_frames_1p8k,
    contains_cjk,
    prompt_sha1,
    resolve_character_stage,
)
from server.metrics import analyze_video_math, analyze_wav_math  # noqa: E402


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def make_tiny_png(path: Path, color: str = "red") -> bytes:
    """Create a real 64x64 PNG via ffmpeg for reference image upload tests."""
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", f"color=c={color}:s=64x64:d=0.1",
            "-frames:v", "1", str(path),
        ],
        check=True,
    )
    return path.read_bytes()


def create_mock_llmoo_script(
    path: Path,
    version_tag: str,
    delay_sec: float = 0.0,
    log_file: Path | None = None,
    wav_dur_sec: float = 0.55,
    video_dur_sec: float = 0.6,
    wav_amp: int = 14000,
) -> None:
    """Create a mock llmoo executable strictly for unit-testing studio orchestration, --ref-image, T2I & hot-reload."""
    log_path_str = str(log_file) if log_file else ""
    script = f"""#!/usr/bin/env python3
import array, json, math, os, struct, subprocess, sys, time, wave
from pathlib import Path

args = sys.argv[1:]
if not args or args[0] == "--help":
    print("llmoo mock {version_tag} commands: video tts run")
    sys.exit(0)
if args[0] == "--version":
    print("llmoo {version_tag}")
    sys.exit(0)

sub = args[0]
if "--help" not in args and {log_path_str!r}:
    with open({log_path_str!r}, "a", encoding="utf-8") as lf:
        lf.write(json.dumps({{"cmd": sub, "argv": args, "ts": time.time()}}) + "\\n")

if sub == "video":
    if "--help" in args:
        print(
            "llmoo video -m <dit> --frames <N> --max-prompt-tokens <N> "
            "--ref-image <png> --save-head-latent <p> --save-tail-latent <p> "
            "--init-first-latent <p> --init-last-latent <p> "
            "--init-first-frame <png> --init-last-frame <png> --boundary-strength <f>"
        )
        sys.exit(0)
    def get_arg(flag, default=""):
        if flag in args:
            i = args.index(flag)
            return args[i + 1] if i + 1 < len(args) else default
        return default
    out_path = get_arg("-o", "out.mp4")
    seed = int(get_arg("--seed", "42"))
    frames = int(get_arg("--frames", "25"))
    save_head = get_arg("--save-head-latent")
    save_tail = get_arg("--save-tail-latent")
    init_first = get_arg("--init-first-latent")
    init_last = get_arg("--init-last-latent")
    if {delay_sec} > 0:
        for st in range(1, 5):
            print(f"  [step {{st}}/4] DIT_FULL 12.0 ms", file=sys.stderr, flush=True)
            time.sleep({delay_sec} / 4.0)
    hue = (seed * 37) % 360
    if frames == 1 or out_path.lower().endswith(".png"):
        subprocess.run([
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", f"testsrc2=size=128x80:rate=10:duration=0.2,hue=h={{hue}}",
            "-frames:v", "1", out_path
        ], check=True)
        print("PORTRAIT OK {version_tag}")
        sys.exit(0)

    subprocess.run([
        "ffmpeg", "-y", "-v", "error",
        "-f", "lavfi", "-i", f"testsrc2=size=128x80:rate=10:duration={video_dur_sec},hue=h={{hue}}",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out_path
    ], check=True)
    head = array.array("f", [math.sin((seed + i) * 0.17) for i in range(64)])
    tail = array.array("f", [math.cos((seed + i) * 0.23) for i in range(64)])
    if init_first and Path(init_first).is_file():
        head = array.array("f")
        head.frombytes(Path(init_first).read_bytes())
    if init_last and Path(init_last).is_file():
        tail = array.array("f")
        tail.frombytes(Path(init_last).read_bytes())
    if save_head:
        Path(save_head).write_bytes(head.tobytes())
    if save_tail:
        Path(save_tail).write_bytes(tail.tobytes())
    print("OK {version_tag}")
    sys.exit(0)

if sub == "tts":
    if "--help" in args:
        print("llmoo tts --model <m> --vocoder <v> --text <t> --out <o> --temp <f> --seed <s> --speaker-profile <p> --save-speaker-profile <p> --ref-wav <w> --voice-prompt <vp> --voice <vc> --backend <b>")
        sys.exit(0)
    def get_arg(flag, default=""):
        if flag in args:
            i = args.index(flag)
            return args[i + 1] if i + 1 < len(args) else default
        return default
    out_wav = get_arg("--out", "out.wav")
    seed = int(get_arg("--seed", "100"))
    temp = float(get_arg("--temp", "0.7"))
    text = get_arg("--text", "")
    save_prof = get_arg("--save-speaker-profile")
    vprompt = get_arg("--voice-prompt", "")
    ref_wav = get_arg("--ref-wav", "")
    sr = 24000
    dur = float(os.environ.get("MOCK_TTS_DUR", str({wav_dur_sec})))
    if "[LONG]" in text:
        dur = 1.95
    n = int(sr * dur)
    freq = 220.0 + (seed % 160)
    with wave.open(out_wav, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames_buf = bytearray()
        for i in range(n):
            v = int({wav_amp} * math.sin(2 * math.pi * freq * i / sr))
            frames_buf += struct.pack("<h", v)
        wf.writeframes(bytes(frames_buf))
    if save_prof:
        Path(save_prof).parent.mkdir(parents=True, exist_ok=True)
        Path(save_prof).write_text(json.dumps({{
            "version": "{version_tag}", "seed": seed, "temp": temp,
            "voice_prompt": vprompt, "ref_wav": ref_wav, "f0_hz": freq
        }}), encoding="utf-8")
    print("TTS OK {version_tag}")
    sys.exit(0)
"""
    path.write_text(script, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def http_json(url: str, method: str = "GET", payload=None, headers=None):
    hdrs = dict(headers or {})
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.status, dict(r.getheaders()), json.loads(r.read().decode("utf-8"))


def create_dummy_weights(models_dir: Path, dit_name: str = "ltx-video-2b-v0.9-F16.gguf") -> None:
    models_dir.mkdir(parents=True, exist_ok=True)
    for fn in (
        dit_name,
        "LTX-Video-VAE-BF16.safetensors",
        "t5-v1_1-xxl-encoder-Q4_K_M.gguf",
        "OuteTTS-0.3-500M-Q8_0.gguf",
        "WavTokenizer-Large-75-F16.gguf",
    ):
        (models_dir / fn).write_bytes(b"MOCK_WEIGHT" * 200)


def wait_job_idle(base: str, timeout: float = 30.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        _, _, proj = http_json(f"{base}/api/project")
        st = proj["job"].get("status")
        if st == "failed":
            raise AssertionError(f"Job failed: {proj['job']}")
        if st in ("completed", "idle", "cancelled"):
            return proj
        time.sleep(0.08)
    raise AssertionError("Timed out waiting for job completion")


class DragonStudioTests(unittest.TestCase):
    def setUp(self) -> None:
        # Disable live localhost:8080 calls during fast offline unit tests unless explicitly overridden
        self._old_tr_url = os.environ.get("LLMOO_TRANSLATE_URL")
        os.environ["LLMOO_TRANSLATE_URL"] = "disabled"

    def tearDown(self) -> None:
        if self._old_tr_url is None:
            os.environ.pop("LLMOO_TRANSLATE_URL", None)
        else:
            os.environ["LLMOO_TRANSLATE_URL"] = self._old_tr_url

    def test_01_install_script_and_preset_defaults(self) -> None:
        install_sh = STUDIO_DIR / "install.sh"
        self.assertTrue(install_sh.is_file())
        subprocess.run(["bash", "-n", str(install_sh)], check=True)
        help_proc = subprocess.run(["bash", str(install_sh), "-h"], capture_output=True, text=True, check=True)
        for flag in ("--dir", "--port", "--host", "--llmoo-bin", "--models-dir", "--reload-engine", "--daemon", "--stop", "--status"):
            self.assertIn(flag, help_proc.stdout)

        preset = json.loads((STUDIO_DIR / "presets" / "dragon_king_18shots.json").read_text(encoding="utf-8"))
        self.assertEqual(len(preset["characters"]), 8)
        self.assertEqual(len(preset["segments"]), 18)
        self.assertGreaterEqual(len(preset["dialogues"]), 36)

        vdef = preset["video_defaults"]
        self.assertEqual(vdef["width"], 768)
        self.assertEqual(vdef["height"], 512)
        self.assertEqual(vdef["fps"], 24)
        self.assertEqual(vdef["steps"], 30)
        self.assertAlmostEqual(vdef["cfg"], 3.5, places=3)
        self.assertAlmostEqual(vdef["teacache"], 0.0, places=3)
        self.assertFalse(vdef["distilled"])
        self.assertEqual(vdef["scheduler"], "euler")
        self.assertTrue(vdef.get("rolling_enabled"))
        self.assertEqual(vdef.get("rolling_init_latents"), 5)
        self.assertEqual(vdef.get("rolling_prefix_latents"), 4)
        self.assertEqual(vdef.get("rolling_extend_latents"), 4)

        # Verify bilingual shots (0 CJK in visual_prompt_en) & scene_group tags
        self.assertEqual(preset["segments"][0]["scene_group"], "qingyun_peak")
        for seg in preset["segments"][1:]:
            self.assertEqual(seg["scene_group"], "su_hall")
        for seg in preset["segments"]:
            self.assertTrue(seg.get("visual_prompt"))
            self.assertTrue(seg.get("visual_prompt_en"))
            self.assertFalse(contains_cjk(seg["visual_prompt_en"]), f"CJK found in {seg['id']} visual_prompt_en!")
        for dl in preset["dialogues"]:
            self.assertTrue(dl.get("text"))
            self.assertFalse(contains_cjk(dl["text"]), f"CJK found in {dl['id']} English dialogue!")

        # Verify multi-stage characters & Episode 2 pre-population
        char_map = {c["id"]: c for c in preset["characters"]}
        for cid in ("linxuan", "shifu", "wangmeifeng", "suqingxue", "suzhennan", "zhaomingcheng", "yanqingcheng", "crowd"):
            self.assertIn(cid, char_map)
            self.assertGreaterEqual(len(char_map[cid].get("stages", [])), 1)
            for st in char_map[cid]["stages"]:
                self.assertTrue(st.get("visual_prompt_en"))
                self.assertFalse(contains_cjk(st["visual_prompt_en"]))
        self.assertGreaterEqual(len(char_map["linxuan"]["stages"]), 3)
        self.assertGreaterEqual(len(char_map["suzhennan"]["stages"]), 3)

        self.assertGreaterEqual(len(preset.get("episodes", [])), 2)
        ep2 = preset["episodes"][1]
        self.assertEqual(ep2["id"], "ep_02")
        self.assertEqual(len(ep2["segments"]), 4)
        self.assertGreaterEqual(len(ep2["dialogues"]), 8)
        for seg in ep2["segments"]:
            self.assertTrue(seg.get("scene_group"))
            self.assertTrue(seg.get("visual_prompt"))
            self.assertTrue(seg.get("visual_prompt_en"))
            self.assertFalse(contains_cjk(seg["visual_prompt_en"]))

    def test_02_zero_overlap_auto_pack_elastic_rate_and_1p8k_frames(self) -> None:
        self.assertEqual(compute_target_frames_1p8k(2.0, 10.0), 33)
        self.assertEqual(compute_target_frames_1p8k(3.3, 10.0), 33)
        self.assertEqual(compute_target_frames_1p8k(4.0, 10.0), 41)
        self.assertEqual(compute_target_frames_1p8k(8.0, 10.0), 81)
        self.assertEqual(compute_target_frames_1p8k(20.0, 10.0), 121)
        for dur in (1.5, 3.3, 4.7, 6.2, 8.4, 11.9, 15.0):
            f = compute_target_frames_1p8k(dur, 10.0)
            self.assertEqual((f - 1) % 8, 0)
            self.assertTrue(25 <= f <= 121)

        with tempfile.TemporaryDirectory(prefix="dragon_studio_timeline_") as tmp:
            tmp_path = Path(tmp)
            models_dir = tmp_path / "models"
            create_dummy_weights(models_dir)
            mock_bin = tmp_path / "llmoo_mock"
            create_mock_llmoo_script(mock_bin, "v-timeline")

            engine = DragonStudioEngine(
                studio_root=tmp_path / "studio",
                preset_path=STUDIO_DIR / "presets" / "dragon_king_18shots.json",
                llmoo_bin=str(mock_bin),
                models_dir=str(models_dir),
                backend="cpu",
                enable_idle_translator=False,
            )

            with engine._lock:
                for seg in engine.state["segments"]:
                    seg["actual_duration_sec"] = 3.3
                for idx, dl in enumerate(engine.state["dialogues"]):
                    if dl["seg_idx"] == 10:
                        dl["actual_duration_sec"] = 2.8
                    elif dl["seg_idx"] == 1:
                        dl["actual_duration_sec"] = 7.5
                    else:
                        dl["actual_duration_sec"] = 2.5 + (idx % 5) * 0.45

            res = engine.auto_pack_timeline(
                {"lead_in_sec": 0.18, "gap_sec": 0.22, "tail_sec": 0.22, "sync_video_frames": True}
            )
            self.assertTrue(res["ok"])
            self.assertEqual(res["overlapping_dialogue_pairs"], 0)
            dls = sorted(res["dialogues"], key=lambda d: d["global_start"])
            for i in range(len(dls) - 1):
                self.assertLessEqual(dls[i]["global_end"], dls[i + 1]["global_start"])
                if dls[i]["seg_idx"] == dls[i + 1]["seg_idx"]:
                    self.assertAlmostEqual(dls[i + 1]["global_start"] - dls[i]["global_end"], 0.22, places=3)

            seg10 = next(s for s in res["segments"] if s["idx"] == 10)
            self.assertAlmostEqual(seg10["effective_duration_sec"], 9.24, places=3)
            self.assertAlmostEqual(seg10["video_playback_rate"], round(3.3 / 9.24, 4), places=4)
            self.assertEqual(seg10["frames"], compute_target_frames_1p8k(9.24, float(seg10["fps"])))

            seg01 = next(s for s in res["segments"] if s["idx"] == 1)
            self.assertAlmostEqual(seg01["video_playback_rate"], 0.25, places=4)
            self.assertEqual(seg01["target_frames_1p8k"], 169 if float(seg01["fps"]) >= 20.0 else 121)

    def test_03_dialogue_timing_single_ripple_shot_ripple_all_and_bulk_ripple(self) -> None:
        with tempfile.TemporaryDirectory(prefix="dragon_studio_timing_api_") as tmp:
            tmp_path = Path(tmp)
            work_dir = tmp_path / "studio"
            models_dir = tmp_path / "models"
            create_dummy_weights(models_dir)
            mock_bin = tmp_path / "llmoo_mock"
            create_mock_llmoo_script(mock_bin, "v-api")

            engine = DragonStudioEngine(
                studio_root=work_dir,
                preset_path=STUDIO_DIR / "presets" / "dragon_king_18shots.json",
                llmoo_bin=str(mock_bin),
                models_dir=str(models_dir),
                backend="cpu",
                enable_idle_translator=False,
            )
            with engine._lock:
                for seg in engine.state["segments"]:
                    seg["actual_duration_sec"] = 3.3
                for dl in engine.state["dialogues"]:
                    dl["actual_duration_sec"] = 2.0
            engine.auto_pack_timeline({"lead_in_sec": 0.18, "gap_sec": 0.22, "tail_sec": 0.22, "sync_video_frames": False})

            port = free_port()
            srv = DragonStudioHTTPServer(("127.0.0.1", port), StudioRequestHandler, engine=engine, web_dir=STUDIO_DIR / "web")
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            base = f"http://127.0.0.1:{port}"
            try:
                _, _, p0 = http_json(f"{base}/api/project")
                dl_map0 = {d["id"]: d for d in p0["dialogues"]}
                self.assertAlmostEqual(dl_map0["line_01_01"]["global_start"], 0.18, places=3)
                self.assertAlmostEqual(dl_map0["line_01_02"]["global_start"], 2.40, places=3)
                self.assertAlmostEqual(dl_map0["line_02_01"]["global_start"], 4.80, places=3)

                st, _, r1 = http_json(f"{base}/api/dialogues/line_01_01/timing", "POST", {"delta_sec": 0.10, "mode": "single", "prevent_overlap": True})
                self.assertEqual(st, 200)
                d1 = {d["id"]: d for d in r1["dialogues"]}
                self.assertAlmostEqual(d1["line_01_01"]["global_start"], 0.28, places=3)
                self.assertAlmostEqual(d1["line_01_02"]["global_start"], 2.40, places=3)

                st, _, r2 = http_json(f"{base}/api/dialogues/line_01_01/timing", "POST", {"delta_sec": 5.0, "mode": "single", "prevent_overlap": True})
                self.assertEqual(st, 200)
                self.assertTrue(r2["clamped"])
                self.assertAlmostEqual({d["id"]: d for d in r2["dialogues"]}["line_01_01"]["global_start"], 0.38, places=3)

                st, _, r3 = http_json(f"{base}/api/dialogues/line_01_01/timing", "POST", {"global_start": 1.20, "mode": "single", "prevent_overlap": False})
                self.assertEqual(st, 200)
                self.assertGreaterEqual(r3["summary"]["overlapping_dialogue_pairs"], 1)

                http_json(f"{base}/api/timeline/auto_pack", "POST", {"lead_in_sec": 0.18, "gap_sec": 0.22, "tail_sec": 0.22, "sync_video_frames": False})

                st, _, r4 = http_json(f"{base}/api/dialogues/line_01_01/timing", "POST", {"delta_sec": 0.20, "mode": "ripple_shot", "prevent_overlap": True})
                self.assertEqual(st, 200)
                d4 = {d["id"]: d for d in r4["dialogues"]}
                self.assertAlmostEqual(d4["line_01_02"]["global_start"], 2.60, places=3)
                self.assertAlmostEqual(d4["line_02_01"]["global_start"], 4.80, places=3)

                last_before = d4["line_18_02"]["global_start"]
                st, _, r5 = http_json(f"{base}/api/dialogues/line_02_01/timing", "POST", {"delta_sec": 1.50, "mode": "ripple_all", "prevent_overlap": True})
                self.assertEqual(st, 200)
                d5 = {d["id"]: d for d in r5["dialogues"]}
                self.assertAlmostEqual(d5["line_02_01"]["global_start"], 6.30, places=3)
                self.assertAlmostEqual(d5["line_18_02"]["global_start"], last_before + 1.50, places=3)

                st, _, r6 = http_json(f"{base}/api/dialogues/line_02_01/timing", "POST", {"delta_sec": -0.50, "mode": "ripple_all"})
                self.assertEqual(st, 200)
                d6 = {d["id"]: d for d in r6["dialogues"]}
                self.assertAlmostEqual(d6["line_02_01"]["global_start"], 5.80, places=3)

                st, _, r7 = http_json(f"{base}/api/timeline/ripple_shift", "POST", {"from_line_id": "line_03_01", "delta_sec": 0.75})
                self.assertEqual(st, 200)
                d7 = {d["id"]: d for d in r7["dialogues"]}
                self.assertAlmostEqual(d7["line_03_01"]["global_start"], d6["line_03_01"]["global_start"] + 0.75, places=3)
            finally:
                srv.shutdown()
                srv.server_close()

            reloaded = DragonStudioEngine(
                studio_root=work_dir,
                preset_path=STUDIO_DIR / "presets" / "dragon_king_18shots.json",
                llmoo_bin=str(mock_bin),
                models_dir=str(models_dir),
                backend="cpu",
                enable_idle_translator=False,
            )
            d_rel = {d["id"]: d for d in reloaded.get_project_view()["dialogues"]}
            self.assertTrue(d_rel["line_02_01"]["timing_locked"])
            self.assertAlmostEqual(d_rel["line_02_01"]["global_start"], 5.80, places=3)

    def test_04_non_distilled_vs_distilled_cli_invocation(self) -> None:
        with tempfile.TemporaryDirectory(prefix="dragon_studio_dit_cli_") as tmp:
            tmp_path = Path(tmp)

            log_a = tmp_path / "calls_base.jsonl"
            models_a = tmp_path / "models_base"
            create_dummy_weights(models_a, dit_name="ltx-video-2b-v0.9-F16.gguf")
            mock_a = tmp_path / "llmoo_base"
            create_mock_llmoo_script(mock_a, "v-base", log_file=log_a)

            eng_a = DragonStudioEngine(
                studio_root=tmp_path / "studio_a",
                preset_path=STUDIO_DIR / "presets" / "dragon_king_18shots.json",
                llmoo_bin=str(mock_a),
                models_dir=str(models_a),
                backend="cpu",
                enable_idle_translator=False,
            )
            with eng_a._lock:
                eng_a.state["video_defaults"].update({"steps": 8, "cfg": 1.0, "distilled": True, "scheduler": "ltx_distilled", "teacache": 0.15})
                eng_a.state["segments"][0]["steps"] = 8
            eng_a._generate_one_segment(1)

            calls_a = [json.loads(line) for line in log_a.read_text(encoding="utf-8").splitlines() if line.strip()]
            vid_a = next(c["argv"] for c in calls_a if c["cmd"] == "video")
            self.assertNotIn("--distilled", vid_a)
            self.assertEqual(vid_a[vid_a.index("--steps") + 1], "20")
            self.assertEqual(float(vid_a[vid_a.index("--cfg") + 1]), 3.0)
            self.assertEqual(vid_a[vid_a.index("--scheduler") + 1], "euler")
            # Dynamic prompt token ceiling (--max-prompt-tokens 4096, never hardcoded small --text-seq-len!)
            self.assertIn("--max-prompt-tokens", vid_a)
            self.assertEqual(vid_a[vid_a.index("--max-prompt-tokens") + 1], "4096")
            self.assertNotIn("--text-seq-len", vid_a)

            log_b = tmp_path / "calls_distilled.jsonl"
            models_b = tmp_path / "models_distilled"
            create_dummy_weights(models_b, dit_name="ltx-video-2b-v0.9.5-distilled-F16.gguf")
            mock_b = tmp_path / "llmoo_dist"
            create_mock_llmoo_script(mock_b, "v-dist", log_file=log_b)

            eng_b = DragonStudioEngine(
                studio_root=tmp_path / "studio_b",
                preset_path=STUDIO_DIR / "presets" / "dragon_king_18shots.json",
                llmoo_bin=str(mock_b),
                models_dir=str(models_b),
                backend="cpu",
                enable_idle_translator=False,
            )
            with eng_b._lock:
                eng_b.state["segments"][0]["steps"] = 8
            eng_b._generate_one_segment(1)

            calls_b = [json.loads(line) for line in log_b.read_text(encoding="utf-8").splitlines() if line.strip()]
            vid_b = next(c["argv"] for c in calls_b if c["cmd"] == "video")
            self.assertIn("--distilled", vid_b)
            self.assertEqual(vid_b[vid_b.index("--scheduler") + 1], "ltx_distilled")
            self.assertAlmostEqual(float(vid_b[vid_b.index("--cfg") + 1]), 1.0, places=3)

    def test_05_audio_first_two_stage_generate_all_regen_all_videos_and_auto_ripple(self) -> None:
        with tempfile.TemporaryDirectory(prefix="dragon_studio_audio_first_") as tmp:
            tmp_path = Path(tmp)
            full_preset = json.loads((STUDIO_DIR / "presets" / "dragon_king_18shots.json").read_text(encoding="utf-8"))
            mini_preset = dict(full_preset)
            mini_preset.pop("episodes", None)
            mini_preset["segments"] = full_preset["segments"][:2]
            mini_preset["dialogues"] = [d for d in full_preset["dialogues"] if d["seg_idx"] in (1, 2)]
            mini_preset_path = tmp_path / "mini_preset.json"
            mini_preset_path.write_text(json.dumps(mini_preset, ensure_ascii=False, indent=2), encoding="utf-8")

            log_file = tmp_path / "pipeline.jsonl"
            models_dir = tmp_path / "models"
            create_dummy_weights(models_dir)
            mock_bin = tmp_path / "llmoo_af"
            create_mock_llmoo_script(mock_bin, "v-af", log_file=log_file, wav_dur_sec=1.9, video_dur_sec=0.6)

            engine = DragonStudioEngine(
                studio_root=tmp_path / "studio",
                preset_path=mini_preset_path,
                llmoo_bin=str(mock_bin),
                models_dir=str(models_dir),
                backend="cpu",
                enable_idle_translator=False,
            )
            port = free_port()
            srv = DragonStudioHTTPServer(("127.0.0.1", port), StudioRequestHandler, engine=engine, web_dir=STUDIO_DIR / "web")
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            base = f"http://127.0.0.1:{port}"
            try:
                st, _, _ = http_json(f"{base}/api/generate_all", "POST", {"auto_frames_from_audio": True})
                self.assertEqual(st, 202)
                proj = wait_job_idle(base, timeout=30)

                calls = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines() if line.strip()]
                cmds = [c["cmd"] for c in calls]
                first_vid = cmds.index("video")
                last_tts = max(i for i, c in enumerate(cmds) if c == "tts")
                self.assertLess(last_tts, first_vid)

                expected_frames = compute_target_frames_1p8k(0.18 + 1.9 + 0.22 + 1.9 + 0.22, 10.0)
                self.assertEqual(expected_frames, 49)
                vid_calls = [c["argv"] for c in calls if c["cmd"] == "video"]
                for vc in vid_calls:
                    self.assertEqual(int(vc[vc.index("--frames") + 1]), expected_frames)

                wav_mtime_before = (engine.studio_root / proj["dialogues"][0]["wav_rel"]).stat().st_mtime_ns
                n_calls_before = len(calls)
                http_json(f"{base}/api/segments/regen_all_videos", "POST", {"refit_frames_from_audio": True})
                wait_job_idle(base, timeout=20)
                calls_after = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines() if line.strip()][n_calls_before:]
                self.assertEqual([c["cmd"] for c in calls_after], ["video", "video"])
                self.assertEqual((engine.studio_root / proj["dialogues"][0]["wav_rel"]).stat().st_mtime_ns, wav_mtime_before)

                http_json(f"{base}/api/dialogues/line_01_01/timing", "POST", {"delta_sec": 0.10, "mode": "single"})
                with engine._lock:
                    engine._get_dialogue_locked("line_01_01")["actual_duration_sec"] = 0.80
                    engine._recompute_timeline()
                _, _, p_pre2 = http_json(f"{base}/api/project")
                old_line2_start = {d["id"]: d for d in p_pre2["dialogues"]}["line_01_02"]["global_start"]

                http_json(f"{base}/api/dialogue/line_01_01/regenerate", "POST", {"text": "[LONG] 变长测试台词"})
                p_post = wait_job_idle(base, timeout=15)
                d_post = {d["id"]: d for d in p_post["dialogues"]}
                self.assertAlmostEqual(d_post["line_01_02"]["global_start"], old_line2_start + 1.15, places=2)
                self.assertEqual(p_post["summary"]["overlapping_dialogue_pairs"], 0)
            finally:
                srv.shutdown()
                srv.server_close()

    def test_06_ffmpeg_export_elastic_duration_zero_overlap_and_full_volume(self) -> None:
        with tempfile.TemporaryDirectory(prefix="dragon_studio_export_sync_") as tmp:
            tmp_path = Path(tmp)
            full_preset = json.loads((STUDIO_DIR / "presets" / "dragon_king_18shots.json").read_text(encoding="utf-8"))
            mini_preset = dict(full_preset)
            mini_preset.pop("episodes", None)
            mini_preset["segments"] = full_preset["segments"][:2]
            mini_preset["dialogues"] = [d for d in full_preset["dialogues"] if d["seg_idx"] in (1, 2)]
            mini_preset_path = tmp_path / "mini_export.json"
            mini_preset_path.write_text(json.dumps(mini_preset, ensure_ascii=False, indent=2), encoding="utf-8")

            models_dir = tmp_path / "models"
            create_dummy_weights(models_dir)
            mock_bin = tmp_path / "llmoo_exp"
            create_mock_llmoo_script(mock_bin, "v-exp", wav_dur_sec=0.90, video_dur_sec=0.60, wav_amp=16000)

            engine = DragonStudioEngine(
                studio_root=tmp_path / "studio",
                preset_path=mini_preset_path,
                llmoo_bin=str(mock_bin),
                models_dir=str(models_dir),
                backend="cpu",
                enable_idle_translator=False,
            )
            port = free_port()
            srv = DragonStudioHTTPServer(("127.0.0.1", port), StudioRequestHandler, engine=engine, web_dir=STUDIO_DIR / "web")
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            base = f"http://127.0.0.1:{port}"
            try:
                http_json(f"{base}/api/generate_all", "POST", {})
                proj = wait_job_idle(base, timeout=30)
                expected_dur = proj["total_duration_sec"]
                self.assertGreater(expected_dur, 4.4)

                http_json(f"{base}/api/export", "POST", {})
                proj_exp = wait_job_idle(base, timeout=30)
                self.assertEqual(proj_exp["export"]["status"], "ready")
                exp_mp4 = engine.exports_dir / "ep_01.mp4"
                self.assertTrue(exp_mp4.is_file())
                self.assertAlmostEqual(proj_exp["export"]["duration_sec"], expected_dur, delta=0.18)

                # Verify merged_start_sec & merged_end_sec persisted on every segment
                s0, s1 = proj_exp["segments"][0], proj_exp["segments"][1]
                self.assertAlmostEqual(s0["merged_start_sec"], 0.0, places=3)
                self.assertAlmostEqual(s0["merged_end_sec"], s1["merged_start_sec"], places=3)
                self.assertAlmostEqual(s1["merged_end_sec"], expected_dur, delta=0.05)

                src_wav_stats = analyze_wav_math(engine.studio_root / proj_exp["dialogues"][0]["wav_rel"])
                dls = proj_exp["dialogues"]
                s_active = tmp_path / "slice_active.wav"
                s_gap = tmp_path / "slice_gap.wav"
                subprocess.run(
                    ["ffmpeg", "-y", "-v", "error", "-i", str(exp_mp4), "-ss", f"{dls[0]['global_start'] + 0.15:.3f}", "-t", "0.55", "-ac", "1", "-ar", "24000", "-c:a", "pcm_s16le", str(s_active)],
                    check=True,
                )
                subprocess.run(
                    ["ffmpeg", "-y", "-v", "error", "-i", str(exp_mp4), "-ss", f"{dls[0]['global_end'] + 0.04:.3f}", "-t", "0.14", "-ac", "1", "-ar", "24000", "-c:a", "pcm_s16le", str(s_gap)],
                    check=True,
                )
                self.assertGreater(analyze_wav_math(s_active)["rms_dbfs"], src_wav_stats["rms_dbfs"] - 2.5)
                self.assertLess(analyze_wav_math(s_gap)["rms_dbfs"], -40.0)
            finally:
                srv.shutdown()
                srv.server_close()

    def test_07_e2e_server_continuity_voices_reload_and_range(self) -> None:
        with tempfile.TemporaryDirectory(prefix="dragon_studio_e2e_") as tmp:
            tmp_path = Path(tmp)
            work_dir = tmp_path / "studio_live"
            models_dir = tmp_path / "models"
            create_dummy_weights(models_dir)

            mock_v1 = tmp_path / "llmoo_v1"
            mock_v2 = tmp_path / "llmoo_v2"
            create_mock_llmoo_script(mock_v1, "v1.0-base", delay_sec=0.04)
            create_mock_llmoo_script(mock_v2, "v2.0-fast", delay_sec=0.0)

            engine = DragonStudioEngine(
                studio_root=work_dir,
                preset_path=STUDIO_DIR / "presets" / "dragon_king_18shots.json",
                llmoo_bin=str(mock_v1),
                models_dir=str(models_dir),
                backend="cpu",
                enable_idle_translator=False,
            )
            port = free_port()
            srv = DragonStudioHTTPServer(("127.0.0.1", port), StudioRequestHandler, engine=engine, web_dir=STUDIO_DIR / "web")
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            base = f"http://127.0.0.1:{port}"

            try:
                st, _, health = http_json(f"{base}/api/health")
                self.assertEqual(st, 200)
                self.assertTrue(
                    health["ok"]
                    and health["engine"]["has_video"]
                    and health["engine"]["has_continuity_latents"]
                    and health["engine"]["has_ref_image"]
                    and health["engine"]["has_tts"]
                )

                # Swarm status POST/GET
                http_json(f"{base}/api/swarm_status", "POST", {"latest_audit": {"audit_id": 99}, "history": [{"audit_id": 99, "summary": "ok"}]})
                _, _, sw = http_json(f"{base}/api/swarm_status")
                self.assertEqual(sw["latest_audit"]["audit_id"], 99)

                # Scene-aware sequential chaining: seg 1 (qingyun_peak) -> seg 2, 3, 4 (su_hall)
                for idx in (1, 2, 3, 4):
                    http_json(f"{base}/api/segment/{idx}/regenerate", "POST", {"mode": "keep_ends", "seed": 7900 + idx})
                deadline = time.time() + 30
                while time.time() < deadline:
                    _, _, proj = http_json(f"{base}/api/project")
                    if proj["job"].get("status") == "failed":
                        raise AssertionError(f"Job failed: {proj['job']}")
                    if all(proj["segments"][i]["status"] == "ready" for i in (0, 1, 2, 3)):
                        break
                    time.sleep(0.12)
                _, _, proj = http_json(f"{base}/api/project")
                # Cross-scene cut (qingyun_peak -> su_hall) must NOT pin seg_01.tail.lat onto seg_02!
                self.assertFalse(proj["segments"][1]["last_continuity_applied"]["used_first_latent"])
                # Same-scene shots (su_hall -> su_hall) DO pin latents with exact_pin_pass!
                self.assertTrue(proj["segments"][2]["last_continuity_applied"]["used_first_latent"])
                self.assertTrue(proj["segments"][2]["continuity_from_prev"]["exact_pin_pass"])
                self.assertTrue(proj["segments"][3]["continuity_from_prev"]["exact_pin_pass"])

                # HTTP 206 Range streaming (episode-scoped path + legacy fallback path)
                for media_p in ("segments/ep_01/seg_01.mp4", "segments/seg_01.mp4"):
                    range_req = urllib.request.Request(f"{base}/api/media/{media_p}", headers={"Range": "bytes=0-1023"})
                    with urllib.request.urlopen(range_req) as rr:
                        self.assertEqual(rr.status, 206)
                        self.assertEqual(len(rr.read()), 1024)
                        self.assertEqual(rr.headers.get("Accept-Ranges"), "bytes")

                # Bidirectional keep_ends on middle same-scene seg 3 (between seg 2 and seg 4 in su_hall!)
                http_json(f"{base}/api/segment/3/regenerate", "POST", {"mode": "keep_ends", "seed": 9999, "visual_prompt_en": "Updated middle hall shot"})
                deadline = time.time() + 15
                while time.time() < deadline:
                    _, _, proj = http_json(f"{base}/api/project")
                    if proj["segments"][2]["seed"] == 9999 and proj["job"].get("status") == "completed":
                        break
                    time.sleep(0.1)
                self.assertTrue(proj["segments"][2]["continuity_from_prev"]["exact_pin_pass"])
                self.assertTrue(proj["segments"][3]["continuity_from_prev"]["exact_pin_pass"])

                # Hot reload mock_v1 -> mock_v2
                st, _, rel = http_json(
                    f"{base}/api/engine/reload", "POST",
                    {"llmoo_bin": str(mock_v2), "reason": "unit_test_upgrade", "benchmark_delta": "2.0x faster", "resume": True},
                )
                self.assertEqual(st, 200)
                self.assertTrue(rel["ok"] and rel["reload"]["old_sha"] != rel["reload"]["new_sha"])

                # cascade_from_here starting at seg 17 (same scene su_hall -> seg 18)
                http_json(f"{base}/api/segment/17/regenerate", "POST", {"mode": "cascade_from_here", "seed": 8817})
                deadline = time.time() + 20
                while time.time() < deadline:
                    _, _, proj = http_json(f"{base}/api/project")
                    if proj["segments"][16]["status"] == "ready" and proj["segments"][17]["status"] == "ready" and proj["job"].get("status") == "completed":
                        break
                    time.sleep(0.1)
                self.assertTrue(proj["segments"][17]["continuity_from_prev"]["exact_pin_pass"])

                # Voice Gacha + Lock + Custom WAV Upload + Single Dialogue Regen + Export & Download
                st, _, gacha = http_json(f"{base}/api/voice/gacha", "POST", {"prompt": "霸气御姐", "temperature": 0.9, "seed": 555})
                self.assertEqual(st, 200)
                self.assertTrue(gacha["ok"] and gacha["card"]["audio_metrics"]["non_silent"])

                st, _, vc = http_json(f"{base}/api/characters/yanqingcheng/voice", "POST", {"gacha_id": gacha["card"]["id"], "regenerate_lines": False})
                self.assertEqual(st, 200)
                self.assertTrue(vc["ok"] and vc["character"]["profile_locked"])

                ref_wav_bytes = (work_dir / gacha["card"]["wav_rel"]).read_bytes()
                boundary = "----DragonStudioTestBoundary7900XTX"
                mp_body = (
                    f"--{boundary}\r\n"
                    f'Content-Disposition: form-data; name="regenerate_lines"\r\n\r\nfalse\r\n'
                    f"--{boundary}\r\n"
                    f'Content-Disposition: form-data; name="file"; filename="hero_voice.wav"\r\n'
                    f"Content-Type: audio/wav\r\n\r\n"
                ).encode("utf-8") + ref_wav_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")
                up_req = urllib.request.Request(
                    f"{base}/api/character/linxuan/voice",
                    data=mp_body,
                    headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
                    method="POST",
                )
                with urllib.request.urlopen(up_req, timeout=20) as ur:
                    up_res = json.loads(ur.read().decode("utf-8"))
                    self.assertEqual(ur.status, 200)
                    self.assertEqual(up_res["character"]["voice_source"], "uploaded_wav")

                http_json(f"{base}/api/dialogue/line_01_01/regenerate", "POST", {"text": "三年之期已到！测试台词！", "temperature": 0.85, "character_id": "linxuan"})
                proj = wait_job_idle(base, timeout=15)
                self.assertTrue(proj["dialogues"][0]["audio_metrics"]["non_silent"])
                self.assertEqual(proj["dialogues"][0]["character_id"], "linxuan")

                http_json(f"{base}/api/export", "POST", {})
                proj = wait_job_idle(base, timeout=20)
                self.assertEqual(proj["export"]["status"], "ready")
                exp_data = urllib.request.urlopen(f"{base}/api/export/download").read()
                self.assertEqual(len(exp_data), proj["export"]["size_bytes"])
                srt_data = urllib.request.urlopen(f"{base}/api/export/srt").read().decode("utf-8")
                self.assertIn("三年之期已到", srt_data)
            finally:
                srv.shutdown()
                srv.server_close()

    def test_08_multistage_characters_multiref_upload_ai_portrait_and_scene_aware_cli(self) -> None:
        # 1) Direct unit tests for resolve_character_stage precedence rules
        test_char = {
            "id": "hero",
            "stages": [
                {"stage_id": "wild_all", "episode_id": "*", "start_sec": 0.0, "end_sec": None, "label": "Wildcard Default"},
                {"stage_id": "ep1_early", "episode_id": "ep_01", "start_sec": 0.0, "end_sec": 88.0, "label": "Ep1 Early"},
                {"stage_id": "ep1_narrow", "episode_id": "ep_01", "start_sec": 20.0, "end_sec": 35.0, "label": "Ep1 Flashback Narrow"},
                {"stage_id": "ep1_late", "episode_id": "ep_01", "start_sec": 88.0, "end_sec": None, "label": "Ep1 Late"},
                {"stage_id": "ep2_main", "episode_id": "ep_02", "start_sec": 0.0, "end_sec": None, "label": "Ep2 Main"},
            ],
        }
        self.assertEqual(resolve_character_stage(test_char, "ep_01", 10.0)["stage_id"], "ep1_early")
        self.assertEqual(resolve_character_stage(test_char, "ep_01", 25.0)["stage_id"], "ep1_narrow")  # narrower/later wins!
        self.assertEqual(resolve_character_stage(test_char, "ep_01", 88.0)["stage_id"], "ep1_late")
        self.assertEqual(resolve_character_stage(test_char, "ep_02", 5.0)["stage_id"], "ep2_main")     # exact ep_02 beats "*"!
        self.assertEqual(resolve_character_stage(test_char, "ep_03", 5.0)["stage_id"], "wild_all")     # "*" wildcard fallback!

        # 2) Full HTTP test: multi-ref image upload + primary + delete + AI portrait + --ref-image passed to llmoo video
        with tempfile.TemporaryDirectory(prefix="dragon_studio_multiref_") as tmp:
            tmp_path = Path(tmp)
            models_dir = tmp_path / "models"
            create_dummy_weights(models_dir)
            log_file = tmp_path / "video_calls.jsonl"
            mock_bin = tmp_path / "llmoo_ref"
            create_mock_llmoo_script(mock_bin, "v-multiref", log_file=log_file)

            png1 = make_tiny_png(tmp_path / "ref1.png", "red")
            png2 = make_tiny_png(tmp_path / "ref2.png", "blue")
            png3 = make_tiny_png(tmp_path / "ref3.png", "green")

            engine = DragonStudioEngine(
                studio_root=tmp_path / "studio",
                preset_path=STUDIO_DIR / "presets" / "dragon_king_18shots.json",
                llmoo_bin=str(mock_bin),
                models_dir=str(models_dir),
                backend="cpu",
                enable_idle_translator=False,
            )
            port = free_port()
            srv = DragonStudioHTTPServer(("127.0.0.1", port), StudioRequestHandler, engine=engine, web_dir=STUDIO_DIR / "web")
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            base = f"http://127.0.0.1:{port}"
            try:
                # Character CRUD
                st, _, c_new = http_json(f"{base}/api/characters", "POST", {"name": "叶辰·配角", "role": "测试角色"})
                self.assertEqual(st, 201)
                new_cid = c_new["character"]["id"]
                st, _, _ = http_json(f"{base}/api/characters/{new_cid}/stages", "POST", {"label": "Stage 2", "episode_id": "ep_02", "start_sec": 5.0, "visual_prompt": "黑金铠甲"})
                self.assertEqual(st, 201)
                st, _, _ = http_json(f"{base}/api/characters/{new_cid}", "DELETE")
                self.assertEqual(st, 200)

                # Upload 3 reference images in ONE multipart request to linxuan/linxuan_a1!
                boundary = "----MultiRefImgBoundary123"
                parts = []
                for fn, raw in (("front.png", png1), ("side.png", png2), ("back.png", png3)):
                    parts.append(
                        f"--{boundary}\r\n"
                        f'Content-Disposition: form-data; name="files"; filename="{fn}"\r\n'
                        f"Content-Type: image/png\r\n\r\n".encode("utf-8") + raw + b"\r\n"
                    )
                mp_body = b"".join(parts) + f"--{boundary}--\r\n".encode("utf-8")
                req = urllib.request.Request(
                    f"{base}/api/characters/linxuan/stages/linxuan_a1/ref_images",
                    data=mp_body,
                    headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=20) as r:
                    up = json.loads(r.read().decode("utf-8"))
                    self.assertEqual(r.status, 201)
                    self.assertEqual(len(up["added"]), 3)
                    self.assertEqual(len(up["stage"]["ref_images"]), 3)

                # Set 2nd image as primary & delete 3rd image
                second_id = up["added"][1]["id"]
                third_id = up["added"][2]["id"]
                st, _, prim_res = http_json(f"{base}/api/characters/linxuan/stages/linxuan_a1/ref_images/{second_id}/primary", "POST", {})
                self.assertEqual(st, 200)
                self.assertEqual(prim_res["stage"]["ref_images"][0]["id"], second_id)
                self.assertTrue(prim_res["stage"]["ref_images"][0]["is_primary"])

                st, _, del_res = http_json(f"{base}/api/characters/linxuan/stages/linxuan_a1/ref_images/{third_id}", "DELETE")
                self.assertEqual(st, 200)
                self.assertEqual(len(del_res["stage"]["ref_images"]), 2)

                # 1-click AI portrait generation for suqingxue/suqingxue_a1!
                st, _, gen_res = http_json(f"{base}/api/characters/suqingxue/stages/suqingxue_a1/generate_ref", "POST", {"seed": 4242})
                self.assertEqual(st, 200)
                self.assertTrue(gen_res["ok"])
                self.assertEqual(gen_res["ref_image"]["source"], "ai_generated")
                self.assertTrue((engine.studio_root / gen_res["ref_image"]["rel_path"]).is_file())
                # Verify media endpoint serves characters/... PNG!
                img_bytes = urllib.request.urlopen(f"{base}/api/media/{gen_res['ref_image']['rel_path']}").read()
                self.assertTrue(img_bytes.startswith(b"\x89PNG"))

                # Generate seg_01 (qingyun_peak) then seg_02 (su_hall: characters=[linxuan, suqingxue])
                http_json(f"{base}/api/segment/1/regenerate", "POST", {"mode": "keep_ends", "seed": 7901})
                wait_job_idle(base, timeout=20)
                http_json(f"{base}/api/segment/2/regenerate", "POST", {"mode": "keep_ends", "seed": 7902})
                proj = wait_job_idle(base, timeout=20)

                calls = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines() if line.strip()]
                # Last video call is seg_02 (su_hall after qingyun_peak)
                seg2_argv = [c["argv"] for c in calls if c["cmd"] == "video"][-1]
                # Collect all --ref-image flags passed!
                ref_args = [seg2_argv[i + 1] for i, a in enumerate(seg2_argv) if a == "--ref-image"]
                self.assertEqual(len(ref_args), 3, f"Expected 2 linxuan + 1 suqingxue ref images, got {ref_args}")
                self.assertTrue(any("linxuan/linxuan_a1" in p for p in ref_args))
                self.assertTrue(any("suqingxue/suqingxue_a1" in p for p in ref_args))
                # Hard scene cut (qingyun_peak -> su_hall) must NOT pass --init-first-latent!
                self.assertNotIn("--init-first-latent", seg2_argv)
                # Prompt passed to -p must have ZERO CJK characters!
                sent_prompt = seg2_argv[seg2_argv.index("-p") + 1]
                self.assertFalse(contains_cjk(sent_prompt), f"CJK leaked into llmoo video -p: {sent_prompt}")
                self.assertEqual(len(proj["segments"][1]["last_ref_images"]), 3)
            finally:
                srv.shutdown()
                srv.server_close()

    def test_09_multi_episode_crud_v1_migration_and_merge_timestamps(self) -> None:
        with tempfile.TemporaryDirectory(prefix="dragon_studio_episodes_") as tmp:
            tmp_path = Path(tmp)
            models_dir = tmp_path / "models"
            create_dummy_weights(models_dir)
            mock_bin = tmp_path / "llmoo_ep"
            create_mock_llmoo_script(mock_bin, "v-ep", video_dur_sec=0.5, wav_dur_sec=0.4)

            # 1) Test automatic v1 single-episode state.json -> v2 multi-episode migration
            mig_dir = tmp_path / "studio_v1_mig"
            (mig_dir / "runtime").mkdir(parents=True, exist_ok=True)
            (mig_dir / "segments").mkdir(parents=True, exist_ok=True)
            preset = json.loads((STUDIO_DIR / "presets" / "dragon_king_18shots.json").read_text(encoding="utf-8"))
            v1_state = {
                "project_id": preset["project_id"],
                "title": preset["title"],
                "subtitle": preset["subtitle"],
                "global_style_prompt": preset["global_style_prompt"],
                "negative_prompt": preset["negative_prompt"],
                "video_defaults": preset["video_defaults"],
                "voice_presets": preset["voice_presets"],
                "characters": [{k: v for k, v in c.items() if k != "stages"} for c in preset["characters"]],
                "segments": preset["segments"][:2],
                "dialogues": [d for d in preset["dialogues"] if d["seg_idx"] in (1, 2)],
                "export": {"status": "idle"},
            }
            (mig_dir / "runtime" / "state.json").write_text(json.dumps(v1_state, ensure_ascii=False), encoding="utf-8")
            eng_mig = DragonStudioEngine(
                studio_root=mig_dir,
                preset_path=STUDIO_DIR / "presets" / "dragon_king_18shots.json",
                llmoo_bin=str(mock_bin),
                models_dir=str(models_dir),
                backend="cpu",
                enable_idle_translator=False,
            )
            self.assertEqual(eng_mig.state["schema_version"], 2)
            self.assertEqual(eng_mig.state["active_episode_id"], "ep_01")
            self.assertEqual(len(eng_mig.state["episodes"]), 1)
            self.assertEqual(len(eng_mig.state["episodes"][0]["segments"]), 2)
            # Characters auto-enriched with stages!
            self.assertGreaterEqual(len(eng_mig.state["characters"][0]["stages"]), 1)

            # 2) Multi-Episode CRUD + Export Episode 2 with persisted [merged_start_sec, merged_end_sec]
            engine = DragonStudioEngine(
                studio_root=tmp_path / "studio_multi",
                preset_path=STUDIO_DIR / "presets" / "dragon_king_18shots.json",
                llmoo_bin=str(mock_bin),
                models_dir=str(models_dir),
                backend="cpu",
                enable_idle_translator=False,
            )
            port = free_port()
            srv = DragonStudioHTTPServer(("127.0.0.1", port), StudioRequestHandler, engine=engine, web_dir=STUDIO_DIR / "web")
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            base = f"http://127.0.0.1:{port}"
            try:
                st, _, eps = http_json(f"{base}/api/episodes")
                self.assertEqual(st, 200)
                self.assertEqual(len(eps["episodes"]), 2)
                self.assertEqual(eps["active_episode_id"], "ep_01")

                # Create ep_03 -> rename -> delete
                st, _, created = http_json(f"{base}/api/episodes", "POST", {"title": "第3集：北境风云", "shot_count": 2, "select": True})
                self.assertEqual(st, 201)
                self.assertEqual(created["episode"]["id"], "ep_03")
                st, _, renamed = http_json(f"{base}/api/episodes/ep_03", "PATCH", {"title": "第3集：龙殿崛起"})
                self.assertEqual(st, 200)
                self.assertEqual(renamed["episode"]["title"], "第3集：龙殿崛起")
                st, _, deleted = http_json(f"{base}/api/episodes/ep_03", "DELETE")
                self.assertEqual(st, 200)
                self.assertEqual(deleted["deleted_episode_id"], "ep_03")

                # Select pre-populated Episode 2 (4 shots!)
                st, _, sel = http_json(f"{base}/api/episodes/ep_02/select", "POST", {})
                self.assertEqual(st, 200)
                self.assertEqual(sel["active_episode_id"], "ep_02")
                self.assertEqual(len(sel["project"]["segments"]), 4)

                # Generate & Merge Episode 2
                http_json(f"{base}/api/generate_all", "POST", {"episode_id": "ep_02", "video_only": True})
                wait_job_idle(base, timeout=30)

                st, _, exp_res = http_json(f"{base}/api/episodes/ep_02/export", "POST", {"sync": True})
                self.assertEqual(st, 200)
                self.assertTrue(exp_res["ok"])
                self.assertTrue((engine.exports_dir / "ep_02.mp4").is_file())
                self.assertTrue((engine.exports_dir / "ep_02.srt").is_file())

                ep2_segs = exp_res["project"]["segments"]
                prev_end = 0.0
                for seg in ep2_segs:
                    self.assertIsNotNone(seg["merged_start_sec"])
                    self.assertIsNotNone(seg["merged_end_sec"])
                    self.assertAlmostEqual(seg["merged_start_sec"], prev_end, places=3)
                    self.assertGreater(seg["merged_end_sec"], seg["merged_start_sec"])
                    self.assertGreater(seg["duration_sec"], 0.0)
                    self.assertGreater(seg["frames"], 0)
                    prev_end = seg["merged_end_sec"]
            finally:
                srv.shutdown()
                srv.server_close()

    def test_10_workspace_temp_cleanup_timestamp_restore_and_neighbor_boundary_autorestore(self) -> None:
        with tempfile.TemporaryDirectory(prefix="dragon_studio_clean_restore_") as tmp:
            tmp_path = Path(tmp)
            full_preset = json.loads((STUDIO_DIR / "presets" / "dragon_king_18shots.json").read_text(encoding="utf-8"))
            # 3 same-scene shots (su_hall: seg 2, 3, 4 renumbered 1, 2, 3) so neighbor continuity applies!
            mini_segs = []
            for new_i, orig in enumerate(full_preset["segments"][1:4], 1):
                s = dict(orig)
                s["idx"] = new_i
                s["id"] = f"seg_{new_i:02d}"
                s["scene_group"] = "su_hall"
                s["continuity_mode"] = "keep_ends"
                mini_segs.append(s)
            mini_preset = dict(full_preset)
            mini_preset.pop("episodes", None)
            mini_preset["segments"] = mini_segs
            mini_preset["dialogues"] = []
            mini_path = tmp_path / "mini_clean.json"
            mini_path.write_text(json.dumps(mini_preset, ensure_ascii=False, indent=2), encoding="utf-8")

            models_dir = tmp_path / "models"
            create_dummy_weights(models_dir)
            log_file = tmp_path / "clean_calls.jsonl"
            mock_bin = tmp_path / "llmoo_clean"
            create_mock_llmoo_script(mock_bin, "v-clean", log_file=log_file, video_dur_sec=0.8)

            studio_dir = tmp_path / "studio_clean"
            engine = DragonStudioEngine(
                studio_root=studio_dir,
                preset_path=mini_path,
                llmoo_bin=str(mock_bin),
                models_dir=str(models_dir),
                backend="cpu",
                enable_idle_translator=False,
            )
            port = free_port()
            srv = DragonStudioHTTPServer(("127.0.0.1", port), StudioRequestHandler, engine=engine, web_dir=STUDIO_DIR / "web")
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            base = f"http://127.0.0.1:{port}"
            try:
                http_json(f"{base}/api/generate_all", "POST", {"video_only": True})
                wait_job_idle(base, timeout=30)

                # Before export, clean_temp without auto_merge MUST refuse (409)!
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    http_json(f"{base}/api/episodes/ep_01/clean_temp", "POST", {"auto_merge": False})
                self.assertEqual(ctx.exception.code, 409)

                # Clean temp with auto_merge=True -> merges exports/ep_01.mp4 first, then deletes loose slices!
                st, _, clean_res = http_json(f"{base}/api/episodes/ep_01/clean_temp", "POST", {"auto_merge": True})
                self.assertEqual(st, 200)
                self.assertTrue(clean_res["ok"])
                self.assertGreaterEqual(clean_res["deleted_files"], 12)  # 3x (.mp4, .head.lat, .tail.lat, _head.png, _tail.png, .thumb.jpg)
                self.assertGreater(clean_res["freed_bytes"], 5000)
                self.assertTrue((engine.exports_dir / "ep_01.mp4").is_file())
                # Loose slices & latents MUST be gone!
                seg_dir = engine.segments_dir / "ep_01"
                self.assertEqual(list(seg_dir.glob("seg_*.mp4")), [])
                self.assertEqual(list(seg_dir.glob("*.lat")), [])
                self.assertEqual(list(seg_dir.glob("*.thumb.jpg")), [])
                # Segments keep merged_start_sec / merged_end_sec & slice_deleted=True!
                for seg in clean_res["project"]["segments"]:
                    self.assertTrue(seg["slice_deleted"])
                    self.assertEqual(seg["status"], "ready")
                    self.assertIsNotNone(seg["merged_start_sec"])
                    self.assertIsNotNone(seg["merged_end_sec"])

                # Verify single-clip timestamp-based restoration (seg_01 only!)
                st, _, r1 = http_json(f"{base}/api/episodes/ep_01/restore", "POST", {"seg_id": "seg_01"})
                self.assertEqual(st, 200)
                self.assertEqual(r1["restored_count"], 1)
                self.assertTrue((seg_dir / "seg_01.mp4").is_file())
                self.assertTrue((seg_dir / "seg_01.thumb.jpg").is_file())
                self.assertTrue((seg_dir / "seg_01_head.png").is_file())
                self.assertTrue((seg_dir / "seg_01_tail.png").is_file())
                vm1 = analyze_video_math(seg_dir / "seg_01.mp4")
                self.assertTrue(vm1["valid"] and vm1["non_blank"])
                exp_len1 = r1["project"]["segments"][0]["merged_end_sec"] - r1["project"]["segments"][0]["merged_start_sec"]
                self.assertAlmostEqual(vm1["duration_sec"], exp_len1, delta=0.25)
                self.assertFalse(r1["project"]["segments"][0]["slice_deleted"])
                self.assertTrue(r1["project"]["segments"][1]["slice_deleted"])
                self.assertTrue(r1["project"]["segments"][2]["slice_deleted"])

                # Regenerate seg_02 while neighbor seg_03 is STILL slice_deleted -> auto-restore seg_03_head.png!
                http_json(f"{base}/api/segment/2/regenerate", "POST", {"mode": "keep_ends", "seed": 8882})
                wait_job_idle(base, timeout=20)
                self.assertTrue((seg_dir / "seg_03_head.png").is_file())
                calls = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines() if line.strip()]
                last_vid_argv = [c["argv"] for c in calls if c["cmd"] == "video"][-1]
                self.assertIn("--init-last-frame", last_vid_argv)
                self.assertIn("seg_03_head.png", last_vid_argv[last_vid_argv.index("--init-last-frame") + 1])

                # Full-episode restore restores remaining seg_03!
                st, _, r_all = http_json(f"{base}/api/episodes/ep_01/restore", "POST", {})
                self.assertEqual(st, 200)
                self.assertEqual(r_all["restored_count"], 1)
                self.assertTrue((seg_dir / "seg_03.mp4").is_file())
                self.assertTrue(all(not s["slice_deleted"] for s in r_all["project"]["segments"]))

                # Clean again and test restart persistence of slice_deleted state
                http_json(f"{base}/api/episodes/ep_01/clean_temp", "POST", {})
            finally:
                srv.shutdown()
                srv.server_close()

            reloaded = DragonStudioEngine(
                studio_root=studio_dir,
                preset_path=mini_path,
                llmoo_bin=str(mock_bin),
                models_dir=str(models_dir),
                backend="cpu",
                enable_idle_translator=False,
            )
            for seg in reloaded.state["segments"]:
                self.assertTrue(seg["slice_deleted"])
                self.assertEqual(seg["status"], "ready")
                self.assertIsNotNone(seg["merged_start_sec"])

    def test_11_chinese_first_idle_async_translator_and_prerender_gate(self) -> None:
        # Spin up a tiny mock OpenAI-compatible llmoo_server (/v1/chat/completions) for translategemma-4b!
        received_requests: list[dict] = []

        class MockTranslateHandler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def do_POST(self):
                ln = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(ln).decode("utf-8"))
                received_requests.append(body)
                user_msg = body["messages"][-1]["content"]
                en_out = "Cinematic golden chandelier close-up of Dragon King Lin Xuan smiling confidently in dark silk coat"
                if "铠甲" in user_msg:
                    en_out = "East Asian hero wearing gleaming obsidian-gold dragon battle armor under dramatic rim lighting"
                resp = {"choices": [{"message": {"role": "assistant", "content": en_out}}]}
                raw = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        tr_port = free_port()
        tr_srv = HTTPServer(("127.0.0.1", tr_port), MockTranslateHandler)
        tr_thread = threading.Thread(target=tr_srv.serve_forever, daemon=True)
        tr_thread.start()

        old_url = os.environ.get("LLMOO_TRANSLATE_URL")
        os.environ["LLMOO_TRANSLATE_URL"] = f"http://127.0.0.1:{tr_port}/v1/chat/completions"

        try:
            with tempfile.TemporaryDirectory(prefix="dragon_studio_translator_") as tmp:
                tmp_path = Path(tmp)
                models_dir = tmp_path / "models"
                create_dummy_weights(models_dir)
                log_file = tmp_path / "tr_video.jsonl"
                mock_bin = tmp_path / "llmoo_tr"
                create_mock_llmoo_script(mock_bin, "v-tr", log_file=log_file)

                # Part A: Background IdleTranslator translates dirty Chinese segment + dirty character stage automatically!
                eng_idle = DragonStudioEngine(
                    studio_root=tmp_path / "studio_idle",
                    preset_path=STUDIO_DIR / "presets" / "dragon_king_18shots.json",
                    llmoo_bin=str(mock_bin),
                    models_dir=str(models_dir),
                    backend="cpu",
                    enable_idle_translator=True,
                    idle_translator_poll_sec=0.05,
                )
                try:
                    new_zh_seg = "全新中文测试镜头：林轩在金色吊灯下从容歪嘴一笑"
                    res_s = eng_idle.update_segment_fields(1, {"visual_prompt": new_zh_seg})
                    self.assertTrue(res_s["segment"]["translation_dirty"])
                    self.assertEqual(res_s["segment"]["visual_prompt"], new_zh_seg)

                    new_zh_stage = "全新角色外观：身披黑金龙纹铠甲的北境龙王"
                    res_st = eng_idle.update_character_stage("linxuan", "linxuan_a1", {"visual_prompt": new_zh_stage})
                    self.assertTrue(res_st["stage"]["translation_dirty"])

                    # Wait briefly for background IdleTranslator daemon to translate both!
                    deadline = time.time() + 5.0
                    while time.time() < deadline:
                        with eng_idle._lock:
                            s1 = eng_idle._get_segment_locked(1)
                            _, st1 = eng_idle._get_stage_locked("linxuan", "linxuan_a1")
                            if (not s1["translation_dirty"]) and (not st1["translation_dirty"]):
                                break
                        time.sleep(0.05)

                    with eng_idle._lock:
                        s1 = eng_idle._get_segment_locked(1)
                        _, st1 = eng_idle._get_stage_locked("linxuan", "linxuan_a1")
                    self.assertFalse(s1["translation_dirty"])
                    self.assertEqual(s1["translated_from_sha1"], prompt_sha1(new_zh_seg))
                    self.assertIn("Dragon King Lin Xuan", s1["visual_prompt_en"])
                    self.assertFalse(contains_cjk(s1["visual_prompt_en"]))

                    self.assertFalse(st1["translation_dirty"])
                    self.assertEqual(st1["translated_from_sha1"], prompt_sha1(new_zh_stage))
                    self.assertIn("battle armor", st1["visual_prompt_en"])
                    # Verify translategemma-4b model name was sent to llmoo_server!
                    self.assertTrue(any(r.get("model") == "translategemma-4b" for r in received_requests))
                finally:
                    eng_idle.stop_idle_translator()

                # Part B: Pre-render synchronous ensure-translated gate (with IdleTranslator OFF!)
                eng_gate = DragonStudioEngine(
                    studio_root=tmp_path / "studio_gate",
                    preset_path=STUDIO_DIR / "presets" / "dragon_king_18shots.json",
                    llmoo_bin=str(mock_bin),
                    models_dir=str(models_dir),
                    backend="cpu",
                    enable_idle_translator=False,
                )
                gate_zh = "未及空闲翻译的紧急中文镜头：龙王在吊灯大厅微笑"
                gate_stage_zh = "紧急更新的铠甲造型"
                eng_gate.update_segment_fields(1, {"visual_prompt": gate_zh})
                eng_gate.update_character_stage("linxuan", "linxuan_a1", {"visual_prompt": gate_stage_zh})
                self.assertTrue(eng_gate._get_segment_locked(1)["translation_dirty"])
                self.assertTrue(eng_gate._get_stage_locked("linxuan", "linxuan_a1")[1]["translation_dirty"])

                # Trigger render -> pre-render gate MUST translate BOTH before calling llmoo video!
                eng_gate._generate_one_segment(1)
                self.assertFalse(eng_gate._get_segment_locked(1)["translation_dirty"])
                self.assertEqual(eng_gate._get_segment_locked(1)["translated_from_sha1"], prompt_sha1(gate_zh))
                self.assertFalse(eng_gate._get_stage_locked("linxuan", "linxuan_a1")[1]["translation_dirty"])

                calls = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines() if line.strip()]
                vid_argv = [c["argv"] for c in calls if c["cmd"] == "video"][-1]
                sent_p = vid_argv[vid_argv.index("-p") + 1]
                self.assertFalse(contains_cjk(sent_p))
                self.assertIn("battle armor", sent_p)
                self.assertIn("--max-prompt-tokens", vid_argv)
                self.assertEqual(vid_argv[vid_argv.index("--max-prompt-tokens") + 1], "4096")
                self.assertNotIn("--text-seq-len", vid_argv)
        finally:
            if old_url is None:
                os.environ.pop("LLMOO_TRANSLATE_URL", None)
            else:
                os.environ["LLMOO_TRANSLATE_URL"] = old_url
            tr_srv.shutdown()
            tr_srv.server_close()

    def test_12_ui_consolidation_and_structure_check(self) -> None:
        html = (STUDIO_DIR / "web" / "index.html").read_text(encoding="utf-8")

        # 1) Storyboard & Voices separate tabs MUST be completely removed!
        for forbidden in ("🎞️ 分镜连贯编辑", "🎙️ 角色配音工坊", 'id="tab-storyboard"', 'id="tab-voices"'):
            self.assertNotIn(forbidden, html, f"Deprecated tab marker still present in index.html: {forbidden}")

        # 2) Top nav bar & mobile nav MUST have ONLY 2 tabs: "🎬 剧场剪辑台" and "👤 角色设定"!
        desktop_nav = re.search(r'<nav class="nav-tabs"[^>]*>(.*?)</nav>', html, re.S)
        self.assertIsNotNone(desktop_nav)
        desktop_btns = re.findall(r'<button class="nav-btn[^>]*>(.*?)</button>', desktop_nav.group(1))
        self.assertEqual(len(desktop_btns), 2, f"Expected exactly 2 desktop nav tabs, got {desktop_btns}")
        self.assertIn("🎬 剧场剪辑台", desktop_btns[0])
        self.assertIn("👤 角色设定", desktop_btns[1])

        mobile_nav = re.search(r'<nav class="mobile-nav"[^>]*>(.*?)</nav>', html, re.S)
        self.assertIsNotNone(mobile_nav)
        mobile_btns = re.findall(r'<button class="m-nav-btn[^>]*>(.*?)</button>', mobile_nav.group(1))
        self.assertEqual(len(mobile_btns), 2, f"Expected exactly 2 mobile nav tabs, got {mobile_btns}")

        # 3) Top Episode Bar (Engine Selector replacing Episode Dropdown) + 60/40 Context Editor + Seamless #t= Playback
        for required_marker in (
            "activeEpisodeBadge",
            "engineSelector",
            "switchVideoEngine",
            "+ 新建剧集",
            "重命名",
            "btnDeleteEp",
            "btnRegenEpisode",
            "regenCurrentEpisode",
            "合并当前剧集 MP4",
            "清理工作区临时切片",
            "按时间点还原切片",
            "下载剧集 MP4",
            "episodeDiskPill",
            "studio-split",
            "clipInspectorPanel",
            "inspectorVideoPane",
            "inspectorAudioPane",
            "vEdPromptZh",
            "vEdTransBadge",
            "待空闲翻译",
            "翻译版已就绪",
            "重新生成当前视频",
            "从此处重头生成后续",
            "仅还原此切片",
            "aEdSpeaker",
            "单句移动",
            "整体涟漪偏移 Ripple",
            "重新生成该句配音",
            "VirtualTimelinePlayer",
            "#t=",
            "setPointerCapture",
            'id="tab-characters"',
            "charSidebarList",
            "charStagesList",
            "随机抽卡抽音色",
            "一键本地 AI 生成角色参考图",
            "resolveCharacterStage",
            "studioLeftSidebar",
            "sbTabBtnEpisodes",
            "sbTabBtnFiles",
            "sidebarEpisodeList",
            "sidebarFileList",
            "resourceViewerVideo",
            "/api/resources",
        ):
            self.assertIn(required_marker, html, f"Missing required UI marker: {required_marker}")

    def test_13_left_sidebar_resource_browser_and_comparisons_range(self) -> None:
        with tempfile.TemporaryDirectory(prefix="dragon_studio_res_") as tmp:
            tmp_path = Path(tmp)
            models_dir = tmp_path / "models"
            create_dummy_weights(models_dir)
            mock_bin = tmp_path / "llmoo_mock"
            create_mock_llmoo_script(mock_bin, "v-res")

            studio_dir = tmp_path / "studio"
            engine = DragonStudioEngine(
                studio_root=studio_dir,
                preset_path=STUDIO_DIR / "presets" / "dragon_king_18shots.json",
                llmoo_bin=str(mock_bin),
                models_dir=str(models_dir),
                backend="cpu",
                enable_idle_translator=False,
            )

            # Seed a real comparison MP4 in comparisons/ and an image in characters/
            cmp_mp4 = engine.comparisons_dir / "llmoo_vs_comfyui_demo.mp4"
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error",
                    "-f", "lavfi", "-i", "testsrc2=size=128x80:rate=10:duration=0.4",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(cmp_mp4),
                ],
                check=True,
            )
            make_tiny_png(engine.characters_dir / "sample_ref.png", color="blue")

            port = free_port()
            srv = DragonStudioHTTPServer(("127.0.0.1", port), StudioRequestHandler, engine=engine, web_dir=STUDIO_DIR / "web")
            th = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
            th.start()
            base = f"http://127.0.0.1:{port}"
            try:
                st, _, data = http_json(f"{base}/api/resources")
                self.assertEqual(st, 200)
                self.assertTrue(data["ok"])
                rels = [it["rel_path"] for it in data["items"]]
                self.assertIn("comparisons/llmoo_vs_comfyui_demo.mp4", rels)
                self.assertIn("characters/sample_ref.png", rels)

                st_cmp, _, data_cmp = http_json(f"{base}/api/resources?folder=comparisons&kind=video")
                self.assertEqual(st_cmp, 200)
                self.assertEqual(len(data_cmp["items"]), 1)
                self.assertEqual(data_cmp["items"][0]["name"], "llmoo_vs_comfyui_demo.mp4")

                # Verify HTTP 206 Partial Content Range streaming for comparisons/*.mp4
                req = urllib.request.Request(
                    f"{base}/api/media/comparisons/llmoo_vs_comfyui_demo.mp4",
                    headers={"Range": "bytes=0-127"},
                )
                with urllib.request.urlopen(req, timeout=10) as resp:
                    self.assertEqual(resp.status, 206)
                    self.assertEqual(len(resp.read()), 128)
                    self.assertIn("bytes 0-127/", resp.headers.get("Content-Range", ""))

                # Verify ?download=1 sets attachment header
                req_dl = urllib.request.Request(
                    f"{base}/api/media/comparisons/llmoo_vs_comfyui_demo.mp4?download=1",
                    method="HEAD",
                )
                with urllib.request.urlopen(req_dl, timeout=10) as resp_dl:
                    self.assertEqual(resp_dl.status, 200)
                    self.assertIn("attachment", resp_dl.headers.get("Content-Disposition", ""))
            finally:
                srv.shutdown()
                srv.server_close()

    def test_14_dual_engine_selector_isolation_and_per_engine_actions(self) -> None:
        with tempfile.TemporaryDirectory(prefix="dragon_studio_dual_") as tmp:
            tmp_path = Path(tmp)
            models_dir = tmp_path / "models"
            create_dummy_weights(models_dir)
            mock_bin = tmp_path / "llmoo_mock"
            log_file = tmp_path / "invocations.jsonl"
            create_mock_llmoo_script(mock_bin, "v-dual-mock", log_file=log_file)

            preset_path = tmp_path / "preset_2shots.json"
            raw_preset = json.loads((STUDIO_DIR / "presets" / "dragon_king_18shots.json").read_text(encoding="utf-8"))
            raw_preset["segments"] = raw_preset["segments"][:2]
            raw_preset["dialogues"] = [
                d for d in raw_preset["dialogues"] if int(d["seg_idx"]) <= 2
            ][:2]
            raw_preset.pop("episodes", None)
            preset_path.write_text(json.dumps(raw_preset, ensure_ascii=False), encoding="utf-8")

            studio_dir = tmp_path / "studio"
            engine = DragonStudioEngine(
                studio_root=studio_dir,
                preset_path=preset_path,
                llmoo_bin=str(mock_bin),
                models_dir=str(models_dir),
                backend="cpu",
                enable_idle_translator=False,
            )

            port = free_port()
            srv = DragonStudioHTTPServer(("127.0.0.1", port), StudioRequestHandler, engine=engine, web_dir=STUDIO_DIR / "web")
            th = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
            th.start()
            base = f"http://127.0.0.1:{port}"
            try:
                # 1) Default engine is llmoo; generate all for llmoo
                st, _, p0 = http_json(f"{base}/api/project")
                self.assertEqual(st, 200)
                self.assertEqual(p0["active_video_engine"], "llmoo")
                st_g, _, _ = http_json(f"{base}/api/generate_all", "POST", {"episode_id": "ep_01", "video_engine": "llmoo"})
                self.assertEqual(st_g, 202)
                for _ in range(120):
                    _, _, p = http_json(f"{base}/api/project")
                    if p["job"]["status"] in ("completed", "failed"):
                        break
                    time.sleep(0.05)
                self.assertEqual(p["job"]["status"], "completed", p["job"])
                self.assertEqual(p["summary"]["segments_ready"], 2)
                self.assertEqual(p["segments"][0]["video_rel"], "segments/ep_01/seg_01.mp4")

                # Export llmoo MP4
                st_e1, _, e1 = http_json(f"{base}/api/episodes/ep_01/export", "POST", {"sync": True, "video_engine": "llmoo"})
                self.assertEqual(st_e1, 200)
                self.assertEqual(e1["export"]["mp4_rel"], "exports/ep_01.mp4")

                # 2) Switch to PyTorch / ComfyUI engine -> clips & export MUST be empty/pending (100% isolated!)
                st_sw, _, sw = http_json(f"{base}/api/engine/select", "POST", {"video_engine": "comfyui"})
                self.assertEqual(st_sw, 200)
                self.assertEqual(sw["active_video_engine"], "comfyui")
                pc = sw["project"]
                self.assertEqual(pc["active_video_engine"], "comfyui")
                self.assertEqual(pc["summary"]["segments_ready"], 0)
                self.assertEqual(pc["segments"][0]["status"], "pending")
                self.assertEqual(pc["segments"][0]["video_rel"], "segments/ep_01/comfyui/seg_01.mp4")
                self.assertNotEqual(pc["export"]["status"], "ready")

                # 3) Regenerate seg_01 ONLY on comfyui engine -> must populate comfyui dir without touching llmoo
                st_r, _, _ = http_json(f"{base}/api/segment/1/regenerate", "POST", {"mode": "ref_only", "video_engine": "comfyui"})
                self.assertEqual(st_r, 202)
                for _ in range(120):
                    _, _, pc2 = http_json(f"{base}/api/project")
                    if pc2["job"]["status"] in ("completed", "failed"):
                        break
                    time.sleep(0.05)
                self.assertEqual(pc2["job"]["status"], "completed", pc2["job"])
                self.assertEqual(pc2["summary"]["segments_ready"], 1)
                self.assertTrue((studio_dir / "segments/ep_01/comfyui/seg_01.mp4").is_file())
                self.assertFalse((studio_dir / "segments/ep_01/comfyui/seg_02.mp4").is_file())

                # Export & clean_temp & restore strictly on comfyui
                st_ec, _, ec = http_json(f"{base}/api/episodes/ep_01/export", "POST", {"sync": True, "video_engine": "comfyui"})
                self.assertEqual(st_ec, 200)
                self.assertEqual(ec["export"]["mp4_rel"], "exports/ep_01_comfyui.mp4")
                self.assertTrue((studio_dir / "exports/ep_01_comfyui.mp4").is_file())

                st_cl, _, cl = http_json(f"{base}/api/episodes/ep_01/clean_temp", "POST", {"video_engine": "comfyui"})
                self.assertEqual(st_cl, 200)
                self.assertFalse((studio_dir / "segments/ep_01/comfyui/seg_01.mp4").is_file())
                # llmoo's loose clips MUST STILL BE UNTOUCHED!
                self.assertTrue((studio_dir / "segments/ep_01/seg_01.mp4").is_file())
                self.assertTrue((studio_dir / "segments/ep_01/seg_02.mp4").is_file())

                st_rs, _, rs = http_json(f"{base}/api/episodes/ep_01/restore", "POST", {"video_engine": "comfyui"})
                self.assertEqual(st_rs, 200)
                self.assertEqual(rs["restored_count"], 1)
                self.assertTrue((studio_dir / "segments/ep_01/comfyui/seg_01.mp4").is_file())

                # 4) Switch back to llmoo -> all 2 segments & llmoo export still ready!
                st_bk, _, bk = http_json(f"{base}/api/engine/select", "POST", {"video_engine": "llmoo"})
                self.assertEqual(st_bk, 200)
                self.assertEqual(bk["project"]["summary"]["segments_ready"], 2)
                self.assertEqual(bk["project"]["export"]["mp4_rel"], "exports/ep_01.mp4")
            finally:
                srv.shutdown()
                srv.server_close()

    def test_15_task_queue_priority_double_jump_badges_and_filters(self) -> None:
        html = (STUDIO_DIR / "web" / "index.html").read_text(encoding="utf-8")
        for marker in (
            "sbTabBtnTasks",
            "sbPaneTasks",
            "sidebarTaskList",
            "sbTaskStatusFilters",
            "taskContextMenu",
            "openTaskContextMenu",
            "jumpTaskQueue",
            "/api/tasks",
        ):
            self.assertIn(marker, html, f"Missing task list UI marker: {marker}")

        with tempfile.TemporaryDirectory(prefix="dragon_studio_tasks_") as tmp:
            tmp_path = Path(tmp)
            models_dir = tmp_path / "models"
            create_dummy_weights(models_dir)
            log_file = tmp_path / "exec_order.jsonl"
            mock_bin = tmp_path / "llmoo_mock"
            create_mock_llmoo_script(mock_bin, "mock-task-v1", delay_sec=0.35, log_file=log_file)

            preset = json.loads((STUDIO_DIR / "presets" / "dragon_king_18shots.json").read_text(encoding="utf-8"))
            preset["segments"] = preset["segments"][:4]
            preset["dialogues"] = [d for d in preset["dialogues"] if d["seg_idx"] <= 4]
            preset["episodes"] = [preset["episodes"][0]]
            preset_path = tmp_path / "preset_tasks.json"
            preset_path.write_text(json.dumps(preset, ensure_ascii=False), encoding="utf-8")

            studio_dir = tmp_path / "studio"
            engine = DragonStudioEngine(
                studio_root=studio_dir,
                preset_path=preset_path,
                llmoo_bin=str(mock_bin),
                models_dir=str(models_dir),
                backend="cpu",
                enable_idle_translator=False,
            )
            port = free_port()
            srv = DragonStudioHTTPServer(("127.0.0.1", port), StudioRequestHandler, engine=engine, web_dir=STUDIO_DIR / "web")
            th = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
            th.start()
            base = f"http://127.0.0.1:{port}"
            try:
                # 1) Create one completed task (sync image gen) & one failed task (unknown job type) first
                st_ok, _, sync_img = http_json(
                    f"{base}/api/characters/linxuan/stages/linxuan_a1/generate_ref",
                    "POST",
                    {"seed": 101},
                )
                self.assertEqual(st_ok, 200)
                t_done_id = sync_img["task_id"]

                bad_res = engine.enqueue_job({"type": "intentionally_invalid_job"})
                t_fail_id = bad_res["job_id"]
                for _ in range(80):
                    _, _, tl = http_json(f"{base}/api/tasks")
                    t_fail = next((x for x in tl["tasks"] if x["id"] == t_fail_id), None)
                    if t_fail and t_fail["status"] == "failed":
                        break
                    time.sleep(0.05)

                # Clear exec log before priority-order run
                log_file.write_text("", encoding="utf-8")

                # 2) Enqueue T0 (running anchor) + T1..T4 while T0 is running!
                _, _, r0 = http_json(f"{base}/api/segment/1/regenerate", "POST", {"mode": "ref_only", "seed": 5000, "video_engine": "llmoo"})
                t0_id = r0["job_id"]
                # Wait briefly until T0 is running
                for _ in range(60):
                    _, _, tl0 = http_json(f"{base}/api/tasks?status=running")
                    if tl0["tasks"] and tl0["tasks"][0]["id"] == t0_id:
                        break
                    time.sleep(0.02)

                _, _, r1 = http_json(f"{base}/api/segment/2/regenerate", "POST", {"mode": "ref_only", "seed": 5001, "video_engine": "llmoo"})
                _, _, r2 = http_json(f"{base}/api/segment/3/regenerate", "POST", {"mode": "ref_only", "seed": 5002, "video_engine": "comfyui"})
                _, _, r3 = http_json(
                    f"{base}/api/characters/suqingxue/stages/suqingxue_a1/generate_ref",
                    "POST",
                    {"seed": 5003, "video_engine": "llmoo", "async": True},
                )
                _, _, r4 = http_json(
                    f"{base}/api/characters/yanqingcheng/stages/yanqingcheng_a1/generate_ref",
                    "POST",
                    {"seed": 5004, "video_engine": "comfyui", "async": True},
                )
                t1_id, t2_id, t3_id, t4_id = r1["job_id"], r2["job_id"], r3["job_id"], r4["job_id"]

                # Verify media badges (视/图) & engine codes (L/P) & initial order (running -> T1..T4 earliest->latest -> finished at bottom)
                _, _, tl_init = http_json(f"{base}/api/tasks")
                by_id = {x["id"]: x for x in tl_init["tasks"]}
                self.assertEqual((by_id[t1_id]["media_label"], by_id[t1_id]["engine_code"]), ("视", "L"))
                self.assertEqual((by_id[t2_id]["media_label"], by_id[t2_id]["engine_code"]), ("视", "P"))
                self.assertEqual((by_id[t3_id]["media_label"], by_id[t3_id]["engine_code"]), ("图", "L"))
                self.assertEqual((by_id[t4_id]["media_label"], by_id[t4_id]["engine_code"]), ("图", "P"))

                ids_init = [x["id"] for x in tl_init["tasks"]]
                self.assertEqual(ids_init[0], t0_id)  # running first
                self.assertEqual(ids_init[1:5], [t1_id, t2_id, t3_id, t4_id])  # normal queue earliest -> latest
                self.assertEqual(set(ids_init[5:]), {t_done_id, t_fail_id})  # finished at bottom

                # 3) Jump T3 once -> enters jump queue ahead of T1, T2, T4
                st_j1, _, j1 = http_json(f"{base}/api/tasks/{t3_id}/jump", "POST", {"action": "jump"})
                self.assertEqual(st_j1, 200)
                self.assertEqual(j1["task"]["jump_count"], 1)
                self.assertEqual([x["id"] for x in j1["tasks"][1:5]], [t3_id, t1_id, t2_id, t4_id])

                # 4) Jump T4 once -> enters jump queue behind T3
                st_j2, _, j2 = http_json(f"{base}/api/tasks/{t4_id}/jump", "POST", {"action": "jump"})
                self.assertEqual(st_j2, 200)
                self.assertEqual(j2["task"]["jump_count"], 1)
                self.assertEqual([x["id"] for x in j2["tasks"][1:5]], [t3_id, t4_id, t1_id, t2_id])

                # 5) Jump T4 a SECOND time -> jumps to VERY FRONT of jump queue ahead of T3!
                st_j3, _, j3 = http_json(f"{base}/api/tasks/{t4_id}/jump", "POST", {"action": "jump"})
                self.assertEqual(st_j3, 200)
                self.assertEqual(j3["task"]["jump_count"], 2)
                self.assertEqual([x["id"] for x in j3["tasks"][1:5]], [t4_id, t3_id, t1_id, t2_id])
                self.assertTrue(j3["tasks"][1]["is_jump_front"])

                # 6) Verify status filter API
                _, _, f_run = http_json(f"{base}/api/tasks?status=running")
                self.assertEqual([x["id"] for x in f_run["tasks"]], [t0_id])
                _, _, f_q = http_json(f"{base}/api/tasks?status=queued")
                self.assertEqual([x["id"] for x in f_q["tasks"]], [t4_id, t3_id, t1_id, t2_id])
                _, _, f_done = http_json(f"{base}/api/tasks?status=completed")
                self.assertIn(t_done_id, [x["id"] for x in f_done["tasks"]])
                _, _, f_fail = http_json(f"{base}/api/tasks?status=failed")
                self.assertIn(t_fail_id, [x["id"] for x in f_fail["tasks"]])

                # 7) Wait for all queued tasks to complete & verify ACTUAL GPU execution order was T0 -> T4 -> T3 -> T1 -> T2!
                deadline = time.time() + 25.0
                while time.time() < deadline:
                    _, _, tl_end = http_json(f"{base}/api/tasks")
                    if tl_end["counts"]["running"] == 0 and tl_end["counts"]["queued"] == 0:
                        break
                    time.sleep(0.08)
                self.assertEqual(tl_end["counts"]["running"], 0)
                self.assertEqual(tl_end["counts"]["queued"], 0)
                self.assertEqual(tl_end["counts"]["completed"], 6)
                self.assertEqual(tl_end["counts"]["failed"], 1)

                exec_seeds = []
                for line in log_file.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    if rec.get("cmd") == "video":
                        argv = rec.get("argv") or []
                        if "--seed" in argv:
                            exec_seeds.append(int(argv[argv.index("--seed") + 1]))
                self.assertEqual(exec_seeds, [5000, 5004, 5003, 5001, 5002])

                # 8) Clear finished tasks
                st_clr, _, clr = http_json(f"{base}/api/tasks/clear_finished", "POST", {})
                self.assertEqual(st_clr, 200)
                self.assertEqual(clr["counts"]["all"], 0)
            finally:
                srv.shutdown()
                srv.server_close()

    def test_16_taoist_haunted_mansion_minimax_h3_engine_and_review_page(self) -> None:
        taoist_preset = STUDIO_DIR / "presets" / "taoist_haunted_mansion.json"
        self.assertTrue(taoist_preset.is_file())
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            models_dir = tmp_path / "models"
            create_dummy_weights(models_dir)
            mock_bin = tmp_path / "llmoo_mock"
            create_mock_llmoo_script(mock_bin, "mock-h3-v1", delay_sec=0.05)
            studio_dir = tmp_path / "studio_h3"

            engine = DragonStudioEngine(
                studio_root=studio_dir,
                preset_path=taoist_preset,
                llmoo_bin=str(mock_bin),
                models_dir=str(models_dir),
                backend="mlx",
                enable_idle_translator=False,
            )
            srv = DragonStudioHTTPServer(("127.0.0.1", 0), StudioRequestHandler, engine=engine, web_dir=STUDIO_DIR / "web")
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
            t.start()
            base = f"http://127.0.0.1:{port}"
            try:
                st_p, _, proj = http_json(f"{base}/api/project")
                self.assertEqual(st_p, 200)
                self.assertEqual(proj["project_id"], "taoist_haunted_mansion")
                self.assertEqual(proj["active_video_engine"], "minimax_h3")
                self.assertEqual(len(proj["segments"]), 6)
                self.assertIn("minimax_h3", [e["id"] for e in proj["video_engines"]])
                self.assertEqual(proj["segments"][0]["video_rel"], "segments/ep_01/minimax_h3/seg_01.mp4")

                # Verify /review page serves cleanly
                with urllib.request.urlopen(f"{base}/review", timeout=5) as r_rev:
                    self.assertEqual(r_rev.status, 200)
                    html_rev = r_rev.read().decode("utf-8")
                    self.assertIn("茅山道长夜斩群尸", html_rev)
                    self.assertIn("MiniMax H3 满血版 BF16", html_rev)

                # Regenerate Segment 1 ONLY on minimax_h3 engine and verify [H] badge & isolated path
                st_r1, _, r1 = http_json(
                    f"{base}/api/segment/1/regenerate",
                    "POST",
                    {"mode": "ref_only", "seed": 8801, "video_engine": "minimax_h3"},
                )
                self.assertEqual(st_r1, 202)
                _, _, tl = http_json(f"{base}/api/tasks")
                by_id = {x["id"]: x for x in tl["tasks"]}
                self.assertEqual(by_id[r1["job_id"]]["engine_code"], "H")

                deadline = time.time() + 15.0
                while time.time() < deadline:
                    _, _, p_now = http_json(f"{base}/api/project")
                    if p_now["segments"][0]["status"] == "ready":
                        break
                    time.sleep(0.05)
                self.assertEqual(p_now["segments"][0]["status"], "ready")
                self.assertEqual(p_now["segments"][1]["status"], "pending")
                self.assertTrue((studio_dir / "segments/ep_01/minimax_h3/seg_01.mp4").is_file())
                self.assertFalse((studio_dir / "segments/ep_01/minimax_h3/seg_02.mp4").is_file())
            finally:
                srv.shutdown()
                srv.server_close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
