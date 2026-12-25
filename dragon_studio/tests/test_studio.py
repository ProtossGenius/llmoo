#!/usr/bin/env python3
"""Comprehensive local unit & integration tests for Dragon King Studio.

Verifies without touching any C++ engine files or GPU:
1. install.sh -h / --help and syntax check + base LTX-Video-2B-v0.9 preset defaults
2. Zero-overlap Audio-First timeline scheduling, elastic video_playback_rate, and 1+8k native frame sizing
3. Interactive NLE timing API: POST /api/dialogues/<id>/timing (single, ripple_shot, ripple_all,
   prevent_overlap true & false), POST /api/timeline/ripple_shift, POST /api/timeline/auto_pack,
   and timing_locked persistence across reloads
4. Non-distilled ltx-video-2b-v0.9 vs distilled checkpoint CLI argument selection
5. Audio-First 2-Stage generate_all (WAVs first -> 1+8k frame sizing -> videos),
   POST /api/segments/regen_all_videos (preserves WAVs), and auto_ripple_on_regen
6. FFmpeg full-movie elastic stretch export (exact duration, 0 overlap, full normalize=0 volume)
7. Full HTTP REST API + HTTP 206 Range + keep_ends + cascade_from_here + Voice Gacha +
   multipart WAV upload + atomic hot-reload
"""

from __future__ import annotations

import json
import math
import os
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path

STUDIO_DIR = Path(__file__).resolve().parents[1]
if str(STUDIO_DIR) not in sys.path:
    sys.path.insert(0, str(STUDIO_DIR))

from server.app import DragonStudioHTTPServer, StudioRequestHandler  # noqa: E402
from server.engine import DragonStudioEngine, compute_target_frames_1p8k  # noqa: E402
from server.metrics import analyze_wav_math  # noqa: E402


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def create_mock_llmoo_script(
    path: Path,
    version_tag: str,
    delay_sec: float = 0.0,
    log_file: Path | None = None,
    wav_dur_sec: float = 0.55,
    video_dur_sec: float = 0.6,
    wav_amp: int = 14000,
) -> None:
    """Create a tiny mock llmoo executable strictly for unit-testing studio orchestration & hot-reload."""
    log_path_str = str(log_file) if log_file else ""
    script = f"""#!/usr/bin/env python3
import array, json, math, os, struct, subprocess, sys, time, wave
from pathlib import Path

args = sys.argv[1:]
if not args or args[0] == "--help":
    print("llmoo mock {version_tag} commands: video tts")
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
        print("llmoo video -m <dit> --frames <N> --save-head-latent <p> --save-tail-latent <p> --init-first-latent <p> --init-last-latent <p> --boundary-strength <f>")
        sys.exit(0)
    def get_arg(flag, default=""):
        if flag in args:
            i = args.index(flag)
            return args[i + 1] if i + 1 < len(args) else default
        return default
    out_mp4 = get_arg("-o", "out.mp4")
    seed = int(get_arg("--seed", "42"))
    save_head = get_arg("--save-head-latent")
    save_tail = get_arg("--save-tail-latent")
    init_first = get_arg("--init-first-latent")
    init_last = get_arg("--init-last-latent")
    if {delay_sec} > 0:
        for st in range(1, 5):
            print(f"  [step {{st}}/4] DIT_FULL 12.0 ms", file=sys.stderr, flush=True)
            time.sleep({delay_sec} / 4.0)
    hue = (seed * 37) % 360
    subprocess.run([
        "ffmpeg", "-y", "-v", "error",
        "-f", "lavfi", "-i", f"testsrc2=size=128x80:rate=10:duration={video_dur_sec},hue=h={{hue}}",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out_mp4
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
    # Allow test lines prefixed with [LONG] to generate longer WAVs for auto-ripple testing
    dur = float(os.environ.get("MOCK_TTS_DUR", str({wav_dur_sec})))
    if "[LONG]" in text:
        dur = 1.95
    n = int(sr * dur)
    freq = 220.0 + (seed % 160)
    with wave.open(out_wav, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = bytearray()
        for i in range(n):
            v = int({wav_amp} * math.sin(2 * math.pi * freq * i / sr))
            frames += struct.pack("<h", v)
        wf.writeframes(bytes(frames))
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
        "umt5-xxl-encoder-Q4_K_M.gguf",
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
        self.assertEqual(vdef["steps"], 20)
        self.assertAlmostEqual(vdef["cfg"], 3.0, places=3)
        self.assertAlmostEqual(vdef["teacache"], 0.05, places=3)
        self.assertFalse(vdef["distilled"])
        self.assertEqual(vdef["scheduler"], "euler")

        char_ids = {c["id"] for c in preset["characters"]}
        for cid in ("linxuan", "shifu", "wangmeifeng", "suqingxue", "suzhennan", "zhaomingcheng", "yanqingcheng", "crowd"):
            self.assertIn(cid, char_ids)
        for dl in preset["dialogues"]:
            self.assertIn(dl["character_id"], char_ids)
            self.assertTrue(1 <= dl["seg_idx"] <= 18)
        self.assertGreater((STUDIO_DIR / "STORYBOARD.md").stat().st_size, 4000)

    def test_02_zero_overlap_auto_pack_elastic_rate_and_1p8k_frames(self) -> None:
        # Direct formula verification for 1+8k native LTX-Video 3D Causal VAE frame sizing
        self.assertEqual(compute_target_frames_1p8k(2.0, 10.0), 33)   # min 3.3s -> 33f
        self.assertEqual(compute_target_frames_1p8k(3.3, 10.0), 33)
        self.assertEqual(compute_target_frames_1p8k(4.0, 10.0), 41)
        self.assertEqual(compute_target_frames_1p8k(8.0, 10.0), 81)
        self.assertEqual(compute_target_frames_1p8k(20.0, 10.0), 121)  # clamped max 121f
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
            )

            # Simulate real 3.3s video clips + heavy 2.6-4.5s WAVs (including seg_10 with 3 lines totaling 8.4s!)
            with engine._lock:
                for seg in engine.state["segments"]:
                    seg["actual_duration_sec"] = 3.3
                for idx, dl in enumerate(engine.state["dialogues"]):
                    if dl["seg_idx"] == 10:
                        dl["actual_duration_sec"] = 2.8  # 3 lines = 8.4s inside 3.3s clip!
                    elif dl["seg_idx"] == 1:
                        dl["actual_duration_sec"] = 7.5  # 2 lines = 15.0s -> tests 0.25 playback_rate clamp!
                    else:
                        dl["actual_duration_sec"] = 2.5 + (idx % 5) * 0.45

            res = engine.auto_pack_timeline(
                {"lead_in_sec": 0.18, "gap_sec": 0.22, "tail_sec": 0.22, "sync_video_frames": True}
            )
            self.assertTrue(res["ok"])
            self.assertEqual(res["overlapping_dialogue_pairs"], 0)
            self.assertEqual(res["summary"]["overlapping_dialogue_pairs"], 0)

            # Verify strict zero-overlap invariant across ALL 36 adjacent pairs!
            dls = sorted(res["dialogues"], key=lambda d: d["global_start"])
            for i in range(len(dls) - 1):
                self.assertLessEqual(
                    dls[i]["global_end"],
                    dls[i + 1]["global_start"],
                    f"Overlap between {dls[i]['id']} ({dls[i]['global_end']}) and {dls[i+1]['id']} ({dls[i+1]['global_start']})",
                )
                if dls[i]["seg_idx"] == dls[i + 1]["seg_idx"]:
                    self.assertAlmostEqual(dls[i + 1]["global_start"] - dls[i]["global_end"], 0.22, places=3)

            # Verify seg_10 (3 lines of 2.8s each inside 3.3s raw clip):
            # local_ends: 0.18+2.8=2.98, 3.20+2.8=6.00, 6.22+2.8=9.02 -> audio_req = 9.02 + 0.22 = 9.24s
            seg10 = next(s for s in res["segments"] if s["idx"] == 10)
            self.assertAlmostEqual(seg10["raw_video_duration_sec"], 3.3, places=3)
            self.assertAlmostEqual(seg10["effective_duration_sec"], 9.24, places=3)
            self.assertAlmostEqual(seg10["video_playback_rate"], round(3.3 / 9.24, 4), places=4)
            self.assertEqual(seg10["target_frames_1p8k"], compute_target_frames_1p8k(9.24, 10.0))
            self.assertEqual(seg10["frames"], seg10["target_frames_1p8k"])
            self.assertEqual((seg10["frames"] - 1) % 8, 0)

            # Verify seg_01 (2 lines of 7.5s = 15.62s required inside 3.3s clip -> playback_rate clamped at 0.25!)
            seg01 = next(s for s in res["segments"] if s["idx"] == 1)
            self.assertAlmostEqual(seg01["video_playback_rate"], 0.25, places=4)
            self.assertEqual(seg01["target_frames_1p8k"], 121)  # capped at 121!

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
                # seg_01: line_01_01 [0.18, 2.18], line_01_02 [2.40, 4.40] -> seg_01 ends 4.62
                # seg_02: line_02_01 [4.80, 6.80], line_02_02 [7.02, 9.02] -> seg_02 ends 9.24
                self.assertAlmostEqual(dl_map0["line_01_01"]["global_start"], 0.18, places=3)
                self.assertAlmostEqual(dl_map0["line_01_02"]["global_start"], 2.40, places=3)
                self.assertAlmostEqual(dl_map0["line_02_01"]["global_start"], 4.80, places=3)

                # 1) Single mode with prevent_overlap=True: small legal move (+0.10s)
                st, _, r1 = http_json(
                    f"{base}/api/dialogues/line_01_01/timing",
                    "POST",
                    {"delta_sec": 0.10, "mode": "single", "prevent_overlap": True, "auto_fit_shots": True},
                )
                self.assertEqual(st, 200)
                d1 = {d["id"]: d for d in r1["dialogues"]}
                self.assertTrue(d1["line_01_01"]["timing_locked"])
                self.assertAlmostEqual(d1["line_01_01"]["global_start"], 0.28, places=3)
                self.assertAlmostEqual(d1["line_01_02"]["global_start"], 2.40, places=3)  # untouched!
                self.assertEqual(r1["summary"]["overlapping_dialogue_pairs"], 0)

                # 2) Single mode with prevent_overlap=True: huge rightward push (+5.0s) MUST clamp at next.start - dur - 0.02
                st, _, r2 = http_json(
                    f"{base}/api/dialogues/line_01_01/timing",
                    "POST",
                    {"delta_sec": 5.0, "mode": "single", "prevent_overlap": True},
                )
                self.assertEqual(st, 200)
                self.assertTrue(r2["clamped"])
                d2 = {d["id"]: d for d in r2["dialogues"]}
                self.assertAlmostEqual(d2["line_01_01"]["global_start"], 0.38, places=3)  # 2.40 - 2.00 - 0.02
                self.assertAlmostEqual(d2["line_01_02"]["global_start"], 2.40, places=3)
                self.assertEqual(r2["summary"]["overlapping_dialogue_pairs"], 0)

                # 3) Single mode with prevent_overlap=False: allows intentional A1/A2 overlap!
                st, _, r3 = http_json(
                    f"{base}/api/dialogues/line_01_01/timing",
                    "POST",
                    {"global_start": 1.20, "mode": "single", "prevent_overlap": False},
                )
                self.assertEqual(st, 200)
                d3 = {d["id"]: d for d in r3["dialogues"]}
                self.assertAlmostEqual(d3["line_01_01"]["global_start"], 1.20, places=3)
                self.assertAlmostEqual(d3["line_01_02"]["global_start"], 2.40, places=3)
                self.assertGreaterEqual(r3["summary"]["overlapping_dialogue_pairs"], 1)

                # Reset via auto_pack -> 0 overlap & all timing_locked=False
                st, _, rp = http_json(
                    f"{base}/api/timeline/auto_pack",
                    "POST",
                    {"lead_in_sec": 0.18, "gap_sec": 0.22, "tail_sec": 0.22, "sync_video_frames": False},
                )
                self.assertEqual(st, 200)
                self.assertEqual(rp["overlapping_dialogue_pairs"], 0)
                self.assertTrue(all(not d["timing_locked"] for d in rp["dialogues"]))

                # 4) ripple_shot on line_01_01 (+0.20s): shifts line_01_01 & line_01_02 only, leaves line_02_01 untouched!
                st, _, r4 = http_json(
                    f"{base}/api/dialogues/line_01_01/timing",
                    "POST",
                    {"delta_sec": 0.20, "mode": "ripple_shot", "prevent_overlap": True, "auto_fit_shots": True},
                )
                self.assertEqual(st, 200)
                d4 = {d["id"]: d for d in r4["dialogues"]}
                self.assertAlmostEqual(d4["line_01_01"]["global_start"], 0.38, places=3)
                self.assertAlmostEqual(d4["line_01_02"]["global_start"], 2.60, places=3)
                self.assertAlmostEqual(d4["line_02_01"]["global_start"], 4.80, places=3)  # shot 2 untouched!
                self.assertEqual(r4["summary"]["overlapping_dialogue_pairs"], 0)

                # 5) ripple_all on line_02_01 (+1.50s): shifts line_02_01..line_18_02 & expands seg_02 effective_duration_sec + target_frames_1p8k!
                seg2_before = next(s for s in r4["segments"] if s["idx"] == 2)
                last_before = d4["line_18_02"]["global_start"]
                st, _, r5 = http_json(
                    f"{base}/api/dialogues/line_02_01/timing",
                    "POST",
                    {"delta_sec": 1.50, "mode": "ripple_all", "prevent_overlap": True, "auto_fit_shots": True},
                )
                self.assertEqual(st, 200)
                d5 = {d["id"]: d for d in r5["dialogues"]}
                seg2_after = next(s for s in r5["segments"] if s["idx"] == 2)
                self.assertAlmostEqual(d5["line_01_02"]["global_start"], 2.60, places=3)  # earlier shot untouched!
                self.assertAlmostEqual(d5["line_02_01"]["global_start"], 6.30, places=3)
                self.assertAlmostEqual(d5["line_02_02"]["global_start"], 8.52, places=3)
                self.assertAlmostEqual(d5["line_18_02"]["global_start"], last_before + 1.50, places=3)
                self.assertAlmostEqual(seg2_after["global_end"], seg2_before["global_end"] + 1.50, places=3)
                self.assertAlmostEqual(r5["total_duration_sec"], r4["total_duration_sec"] + 1.50, places=3)
                self.assertGreater(seg2_after["effective_duration_sec"], seg2_before["effective_duration_sec"] + 1.4)
                self.assertGreater(seg2_after["target_frames_1p8k"], seg2_before["target_frames_1p8k"])
                self.assertEqual(r5["summary"]["overlapping_dialogue_pairs"], 0)

                # 6) Negative ripple_all (-0.50s) on line_02_01
                st, _, r6 = http_json(
                    f"{base}/api/dialogues/line_02_01/timing",
                    "POST",
                    {"delta_sec": -0.50, "mode": "ripple_all", "prevent_overlap": True, "auto_fit_shots": True},
                )
                self.assertEqual(st, 200)
                d6 = {d["id"]: d for d in r6["dialogues"]}
                self.assertAlmostEqual(d6["line_02_01"]["global_start"], 5.80, places=3)
                self.assertAlmostEqual(d6["line_18_02"]["global_start"], last_before + 1.00, places=3)

                # 7) Bulk POST /api/timeline/ripple_shift via from_line_id and from_time_sec
                st, _, r7 = http_json(
                    f"{base}/api/timeline/ripple_shift",
                    "POST",
                    {"from_line_id": "line_03_01", "delta_sec": 0.75, "auto_fit_shots": True},
                )
                self.assertEqual(st, 200)
                d7 = {d["id"]: d for d in r7["dialogues"]}
                self.assertAlmostEqual(d7["line_02_02"]["global_start"], d6["line_02_02"]["global_start"], places=3)
                self.assertAlmostEqual(d7["line_03_01"]["global_start"], d6["line_03_01"]["global_start"] + 0.75, places=3)
                self.assertAlmostEqual(d7["line_18_02"]["global_start"], d6["line_18_02"]["global_start"] + 0.75, places=3)

                st, _, r8 = http_json(
                    f"{base}/api/timeline/ripple_shift",
                    "POST",
                    {"from_time_sec": d7["line_04_01"]["global_start"] - 0.05, "delta_sec": 0.40, "auto_fit_shots": True},
                )
                self.assertEqual(st, 200)
                d8 = {d["id"]: d for d in r8["dialogues"]}
                self.assertAlmostEqual(d8["line_03_02"]["global_start"], d7["line_03_02"]["global_start"], places=3)
                self.assertAlmostEqual(d8["line_04_01"]["global_start"], d7["line_04_01"]["global_start"] + 0.40, places=3)
            finally:
                srv.shutdown()
                srv.server_close()

            # 8) Verify timing_locked & custom global_start persist cleanly across engine reload!
            reloaded = DragonStudioEngine(
                studio_root=work_dir,
                preset_path=STUDIO_DIR / "presets" / "dragon_king_18shots.json",
                llmoo_bin=str(mock_bin),
                models_dir=str(models_dir),
                backend="cpu",
            )
            proj_rel = reloaded.get_project_view()
            d_rel = {d["id"]: d for d in proj_rel["dialogues"]}
            self.assertTrue(d_rel["line_02_01"]["timing_locked"])
            self.assertAlmostEqual(d_rel["line_02_01"]["global_start"], 5.80, places=3)
            self.assertAlmostEqual(d_rel["line_04_01"]["global_start"], d8["line_04_01"]["global_start"], places=3)

    def test_04_non_distilled_vs_distilled_cli_invocation(self) -> None:
        with tempfile.TemporaryDirectory(prefix="dragon_studio_dit_cli_") as tmp:
            tmp_path = Path(tmp)

            # Case A: Base non-distilled ltx-video-2b-v0.9-F16.gguf (even with stale distilled state!)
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
            )
            # Simulate an old state.json migrated from 8-step distilled settings
            with eng_a._lock:
                eng_a.state["video_defaults"].update({"steps": 8, "cfg": 1.0, "distilled": True, "scheduler": "ltx_distilled", "teacache": 0.15})
                eng_a.state["segments"][0]["steps"] = 8
            eng_a._generate_one_segment(1)

            calls_a = [json.loads(line) for line in log_a.read_text(encoding="utf-8").splitlines() if line.strip()]
            vid_a = next(c["argv"] for c in calls_a if c["cmd"] == "video")
            self.assertNotIn("--distilled", vid_a)
            self.assertNotIn("ltx_distilled", vid_a)
            self.assertEqual(vid_a[vid_a.index("--steps") + 1], "20")
            self.assertEqual(float(vid_a[vid_a.index("--cfg") + 1]), 3.0)
            self.assertEqual(vid_a[vid_a.index("--scheduler") + 1], "euler")
            self.assertAlmostEqual(float(vid_a[vid_a.index("--teacache") + 1]), 0.05, places=3)

            # Case B: Distilled checkpoint (filename contains "distilled" or "0.9.5")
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
            # Create a compact 2-shot preset derived from the real 18-shot preset for fast full-pipeline verification
            full_preset = json.loads((STUDIO_DIR / "presets" / "dragon_king_18shots.json").read_text(encoding="utf-8"))
            mini_preset = dict(full_preset)
            mini_preset["segments"] = full_preset["segments"][:2]
            mini_preset["dialogues"] = [d for d in full_preset["dialogues"] if d["seg_idx"] in (1, 2)]
            mini_preset_path = tmp_path / "mini_preset.json"
            mini_preset_path.write_text(json.dumps(mini_preset, ensure_ascii=False, indent=2), encoding="utf-8")

            log_file = tmp_path / "pipeline.jsonl"
            models_dir = tmp_path / "models"
            create_dummy_weights(models_dir)
            mock_bin = tmp_path / "llmoo_af"
            # Each WAV is 1.9s -> 2 lines per shot = 0.18 + 1.9 + 0.22 + 1.9 + 0.22 = 4.42s -> 49 frames (1+8*6)!
            create_mock_llmoo_script(mock_bin, "v-af", log_file=log_file, wav_dur_sec=1.9, video_dur_sec=0.6)

            engine = DragonStudioEngine(
                studio_root=tmp_path / "studio",
                preset_path=mini_preset_path,
                llmoo_bin=str(mock_bin),
                models_dir=str(models_dir),
                backend="cpu",
            )
            port = free_port()
            srv = DragonStudioHTTPServer(("127.0.0.1", port), StudioRequestHandler, engine=engine, web_dir=STUDIO_DIR / "web")
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            base = f"http://127.0.0.1:{port}"
            try:
                # Stage 1 (Audio) MUST finish completely BEFORE Stage 2 (Video) starts!
                st, _, _ = http_json(f"{base}/api/generate_all", "POST", {"auto_frames_from_audio": True})
                self.assertEqual(st, 202)
                proj = wait_job_idle(base, timeout=30)

                calls = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines() if line.strip()]
                cmds = [c["cmd"] for c in calls]
                first_vid = cmds.index("video")
                last_tts = max(i for i, c in enumerate(cmds) if c == "tts")
                self.assertLess(last_tts, first_vid, f"Audio-First violated! Call order: {cmds}")

                # Check computed 1+8k frame count passed into llmoo video!
                expected_frames = compute_target_frames_1p8k(0.18 + 1.9 + 0.22 + 1.9 + 0.22, 10.0)
                self.assertEqual(expected_frames, 49)
                vid_calls = [c["argv"] for c in calls if c["cmd"] == "video"]
                self.assertEqual(len(vid_calls), 2)
                for vc in vid_calls:
                    self.assertEqual(int(vc[vc.index("--frames") + 1]), expected_frames)
                self.assertEqual(proj["summary"]["overlapping_dialogue_pairs"], 0)

                # Test POST /api/segments/regen_all_videos preserves WAVs (0 new TTS calls!)
                wav_mtime_before = (engine.studio_root / proj["dialogues"][0]["wav_rel"]).stat().st_mtime_ns
                n_calls_before = len(calls)
                st, _, _ = http_json(f"{base}/api/segments/regen_all_videos", "POST", {"refit_frames_from_audio": True})
                self.assertEqual(st, 202)
                wait_job_idle(base, timeout=20)
                calls_after = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines() if line.strip()][n_calls_before:]
                self.assertEqual([c["cmd"] for c in calls_after], ["video", "video"])
                self.assertEqual((engine.studio_root / proj["dialogues"][0]["wav_rel"]).stat().st_mtime_ns, wav_mtime_before)

                # Test auto_ripple_on_regen when a custom-timed dialogue grows longer!
                http_json(f"{base}/api/dialogues/line_01_01/timing", "POST", {"delta_sec": 0.10, "mode": "single"})
                _, _, p_pre = http_json(f"{base}/api/project")
                d_pre = {d["id"]: d for d in p_pre["dialogues"]}
                # [LONG] causes mock TTS to output 1.95s vs 1.90s (+0.05s) -> let's test a larger jump via duration edit
                with engine._lock:
                    engine._get_dialogue_locked("line_01_01")["actual_duration_sec"] = 0.80
                    engine._recompute_timeline()
                _, _, p_pre2 = http_json(f"{base}/api/project")
                d_pre2 = {d["id"]: d for d in p_pre2["dialogues"]}
                old_line2_start = d_pre2["line_01_02"]["global_start"]

                http_json(f"{base}/api/dialogue/line_01_01/regenerate", "POST", {"text": "[LONG] 变长测试台词"})
                p_post = wait_job_idle(base, timeout=15)
                d_post = {d["id"]: d for d in p_post["dialogues"]}
                # line_01_01 grew from 0.80s -> 1.95s (+1.15s), so line_01_02 rippled by +1.15s with 0 overlap!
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
            mini_preset["segments"] = full_preset["segments"][:2]
            mini_preset["dialogues"] = [d for d in full_preset["dialogues"] if d["seg_idx"] in (1, 2)]
            mini_preset_path = tmp_path / "mini_export.json"
            mini_preset_path.write_text(json.dumps(mini_preset, ensure_ascii=False, indent=2), encoding="utf-8")

            models_dir = tmp_path / "models"
            create_dummy_weights(models_dir)
            mock_bin = tmp_path / "llmoo_exp"
            # 0.6s raw video clips, 0.90s loud WAVs (amp=16000 -> ~ -9.2 dBFS), 2 lines/shot -> ~2.42s/shot -> ~4.84s total!
            create_mock_llmoo_script(mock_bin, "v-exp", wav_dur_sec=0.90, video_dur_sec=0.60, wav_amp=16000)

            engine = DragonStudioEngine(
                studio_root=tmp_path / "studio",
                preset_path=mini_preset_path,
                llmoo_bin=str(mock_bin),
                models_dir=str(models_dir),
                backend="cpu",
            )
            port = free_port()
            srv = DragonStudioHTTPServer(("127.0.0.1", port), StudioRequestHandler, engine=engine, web_dir=STUDIO_DIR / "web")
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            base = f"http://127.0.0.1:{port}"
            try:
                http_json(f"{base}/api/generate_all", "POST", {})
                proj = wait_job_idle(base, timeout=30)
                self.assertEqual(proj["summary"]["overlapping_dialogue_pairs"], 0)
                expected_dur = proj["total_duration_sec"]
                # Raw videos total only 1.20s, elastic total should be ~4.84s!
                self.assertGreater(expected_dur, 4.4)

                http_json(f"{base}/api/export", "POST", {})
                proj_exp = wait_job_idle(base, timeout=30)
                self.assertEqual(proj_exp["export"]["status"], "ready")
                exp_mp4 = engine.exports_dir / "dragon_king_18shots.mp4"
                self.assertTrue(exp_mp4.is_file())
                self.assertAlmostEqual(proj_exp["export"]["duration_sec"], expected_dur, delta=0.18)

                # Verify full volume preservation (normalize=0 -> within ~2.5 dB of original WAV, NOT -12/-31 dB!)
                src_wav_stats = analyze_wav_math(engine.studio_root / proj_exp["dialogues"][0]["wav_rel"])
                dls = proj_exp["dialogues"]

                # Extract active slice during line_01_01 AND silent gap between line_01_01 and line_01_02!
                s_active = tmp_path / "slice_active.wav"
                s_gap = tmp_path / "slice_gap.wav"
                t_active = dls[0]["global_start"] + 0.15
                t_gap = dls[0]["global_end"] + 0.04
                subprocess.run(
                    ["ffmpeg", "-y", "-v", "error", "-i", str(exp_mp4), "-ss", f"{t_active:.3f}", "-t", "0.55", "-ac", "1", "-ar", "24000", "-c:a", "pcm_s16le", str(s_active)],
                    check=True,
                )
                subprocess.run(
                    ["ffmpeg", "-y", "-v", "error", "-i", str(exp_mp4), "-ss", f"{t_gap:.3f}", "-t", "0.14", "-ac", "1", "-ar", "24000", "-c:a", "pcm_s16le", str(s_gap)],
                    check=True,
                )
                m_active = analyze_wav_math(s_active)
                m_gap = analyze_wav_math(s_gap)
                self.assertGreater(m_active["rms_dbfs"], src_wav_stats["rms_dbfs"] - 2.5, f"Exported audio attenuated! {m_active} vs {src_wav_stats}")
                self.assertLess(m_gap["rms_dbfs"], -40.0, f"Expected clean silent gap between lines, got {m_gap}")

                # Also verify last dialogue (line_02_02) is audible at its exact delayed position!
                s_last = tmp_path / "slice_last.wav"
                t_last = dls[-1]["global_start"] + 0.15
                subprocess.run(
                    ["ffmpeg", "-y", "-v", "error", "-i", str(exp_mp4), "-ss", f"{t_last:.3f}", "-t", "0.55", "-ac", "1", "-ar", "24000", "-c:a", "pcm_s16le", str(s_last)],
                    check=True,
                )
                m_last = analyze_wav_math(s_last)
                self.assertGreater(m_last["rms_dbfs"], src_wav_stats["rms_dbfs"] - 2.5)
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
            )
            port = free_port()
            srv = DragonStudioHTTPServer(("127.0.0.1", port), StudioRequestHandler, engine=engine, web_dir=STUDIO_DIR / "web")
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            base = f"http://127.0.0.1:{port}"

            try:
                # Health + Frontend HTML UI markers
                st, _, health = http_json(f"{base}/api/health")
                self.assertEqual(st, 200)
                self.assertTrue(health["ok"] and health["engine"]["has_video"] and health["engine"]["has_continuity_latents"] and health["engine"]["has_tts"])
                html = urllib.request.urlopen(f"{base}/").read().decode("utf-8")
                for marker in (
                    "VirtualTimelinePlayer",
                    "keep_ends",
                    "cascade_from_here",
                    "ripple_all",
                    "ripple_shot",
                    "autoPackTimeline",
                    "executeBatchRippleShift",
                    "setPointerCapture",
                    "video_playback_rate",
                ):
                    self.assertIn(marker, html)

                # Swarm status POST/GET
                st, _, _ = http_json(f"{base}/api/swarm_status", "POST", {"latest_audit": {"audit_id": 99}, "history": [{"audit_id": 99, "summary": "ok"}]})
                self.assertEqual(st, 200)
                st, _, sw = http_json(f"{base}/api/swarm_status")
                self.assertEqual(sw["latest_audit"]["audit_id"], 99)

                # Sequential video chaining seg 1, 2, 3
                for idx in (1, 2, 3):
                    http_json(f"{base}/api/segment/{idx}/regenerate", "POST", {"mode": "keep_ends", "seed": 7900 + idx})
                deadline = time.time() + 30
                while time.time() < deadline:
                    _, _, proj = http_json(f"{base}/api/project")
                    if proj["job"].get("status") == "failed":
                        raise AssertionError(f"Job failed: {proj['job']}")
                    if all(proj["segments"][i]["status"] == "ready" for i in (0, 1, 2)):
                        break
                    time.sleep(0.12)
                _, _, proj = http_json(f"{base}/api/project")
                self.assertTrue(all(proj["segments"][i]["status"] == "ready" for i in (0, 1, 2)))
                self.assertTrue(proj["segments"][1]["continuity_from_prev"]["exact_pin_pass"])
                self.assertTrue(proj["segments"][2]["continuity_from_prev"]["exact_pin_pass"])

                # HTTP 206 Partial Content Range streaming
                range_req = urllib.request.Request(f"{base}/api/media/segments/seg_01.mp4", headers={"Range": "bytes=0-1023"})
                with urllib.request.urlopen(range_req) as rr:
                    self.assertEqual(rr.status, 206)
                    self.assertEqual(len(rr.read()), 1024)
                    self.assertEqual(rr.headers.get("Accept-Ranges"), "bytes")
                    self.assertTrue(rr.headers.get("Content-Range", "").startswith("bytes 0-1023/"))

                # Bidirectional keep_ends on middle seg 2
                http_json(f"{base}/api/segment/2/regenerate", "POST", {"mode": "keep_ends", "seed": 9999, "prompt": "Updated middle shot"})
                deadline = time.time() + 15
                while time.time() < deadline:
                    _, _, proj = http_json(f"{base}/api/project")
                    if proj["segments"][1]["seed"] == 9999 and proj["job"].get("status") == "completed":
                        break
                    time.sleep(0.1)
                self.assertTrue(proj["segments"][1]["continuity_from_prev"]["exact_pin_pass"])
                self.assertTrue(proj["segments"][2]["continuity_from_prev"]["exact_pin_pass"])

                # Engine hot-reload mock_v1 -> mock_v2
                st, _, rel = http_json(
                    f"{base}/api/engine/reload",
                    "POST",
                    {"llmoo_bin": str(mock_v2), "reason": "unit_test_upgrade", "benchmark_delta": "2.0x faster", "resume": True},
                )
                self.assertEqual(st, 200)
                self.assertTrue(rel["ok"] and rel["reload"]["old_sha"] != rel["reload"]["new_sha"])

                # cascade_from_here starting at seg 17
                http_json(f"{base}/api/segment/17/regenerate", "POST", {"mode": "cascade_from_here", "seed": 8817})
                deadline = time.time() + 20
                while time.time() < deadline:
                    _, _, proj = http_json(f"{base}/api/project")
                    if proj["segments"][16]["status"] == "ready" and proj["segments"][17]["status"] == "ready" and proj["job"].get("status") == "completed":
                        break
                    time.sleep(0.1)
                self.assertTrue(proj["segments"][17]["continuity_from_prev"]["exact_pin_pass"])

                # Voice Gacha + Lock + Custom WAV Upload + Single Dialogue Regen
                st, _, gacha = http_json(f"{base}/api/voice/gacha", "POST", {"prompt": "霸气御姐", "temperature": 0.9, "seed": 555})
                self.assertEqual(st, 200)
                self.assertTrue(gacha["ok"] and gacha["card"]["audio_metrics"]["non_silent"])

                st, _, vc = http_json(f"{base}/api/character/yanqingcheng/voice", "POST", {"gacha_id": gacha["card"]["id"], "regenerate_lines": False})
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

                http_json(f"{base}/api/dialogue/line_01_01/regenerate", "POST", {"text": "三年之期已到！测试台词！", "temperature": 0.85})
                deadline = time.time() + 15
                while time.time() < deadline:
                    _, _, proj = http_json(f"{base}/api/project")
                    if proj["dialogues"][0]["status"] == "ready":
                        break
                    time.sleep(0.1)
                self.assertTrue(proj["dialogues"][0]["audio_metrics"]["non_silent"])

                # Export & Download
                http_json(f"{base}/api/export", "POST", {})
                deadline = time.time() + 20
                while time.time() < deadline:
                    _, _, proj = http_json(f"{base}/api/project")
                    if proj["export"].get("status") == "ready":
                        break
                    time.sleep(0.15)
                self.assertEqual(proj["export"]["status"], "ready")
                self.assertGreater(proj["export"]["size_bytes"], 1000)
                exp_data = urllib.request.urlopen(f"{base}/api/export/download").read()
                self.assertEqual(len(exp_data), proj["export"]["size_bytes"])
                srt_data = urllib.request.urlopen(f"{base}/api/export/srt").read().decode("utf-8")
                self.assertIn("三年之期已到", srt_data)
            finally:
                srv.shutdown()
                srv.server_close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
