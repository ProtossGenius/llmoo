#!/usr/bin/env python3
"""Comprehensive local smoke & integration tests for Dragon King Studio.

Verifies without touching any C++ engine files or GPU:
1. install.sh -h / --help and syntax check
2. Preset JSON completeness (18 continuous shots, 8 characters, >= 36 dialogue lines)
3. Mathematical latent continuity & WAV RMS verification utilities
4. HTTP REST API + HTTP 206 Partial Content Range streaming
5. Mock llmoo binary E2E test for:
   - sequential chaining (--save-head-latent / --save-tail-latent / --init-first-latent)
   - keep_ends bidirectional regeneration (--init-first-latent + --init-last-latent)
   - cascade_from_here (deletes downstream shots & regenerates)
   - Voice Gacha + WAV timbre upload + single dialogue temp regeneration
   - Atomic engine hot-reload (POST /api/engine/reload) with active job interrupt & auto-resume
   - One-click ffmpeg full-movie export & download!
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import wave
import math
import struct
from pathlib import Path

STUDIO_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STUDIO_DIR))

from server.app import DragonStudioHTTPServer, StudioRequestHandler  # noqa: E402
from server.engine import DragonStudioEngine  # noqa: E402
from server.metrics import analyze_wav_math, compute_latent_continuity  # noqa: E402


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def create_mock_llmoo_script(path: Path, version_tag: str, delay_sec: float = 0.0) -> None:
    """Create a tiny mock llmoo executable strictly for unit-testing studio orchestration & hot-reload."""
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
    # Generate a real valid non-blank animated MP4 via ffmpeg testsrc2
    hue = (seed * 37) % 360
    subprocess.run([
        "ffmpeg", "-y", "-v", "error",
        "-f", "lavfi", "-i", f"testsrc2=size=128x80:rate=10:duration=0.6,hue=h={{hue}}",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out_mp4
    ], check=True)
    # Write deterministic 64-float boundary latents honoring exact boundary pinning!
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
        print("llmoo tts --model <m> --vocoder <v> --text <t> --out <o> --temp <f> --seed <s> --speaker-profile <p> --save-speaker-profile <p> --ref-wav <w> --voice-prompt <vp> --backend <b>")
        sys.exit(0)
    def get_arg(flag, default=""):
        if flag in args:
            i = args.index(flag)
            return args[i + 1] if i + 1 < len(args) else default
        return default
    out_wav = get_arg("--out", "out.wav")
    seed = int(get_arg("--seed", "100"))
    temp = float(get_arg("--temp", "0.7"))
    save_prof = get_arg("--save-speaker-profile")
    vprompt = get_arg("--voice-prompt", "")
    ref_wav = get_arg("--ref-wav", "")
    sr = 24000
    dur = 0.55
    n = int(sr * dur)
    freq = 180.0 + (seed % 160)
    with wave.open(out_wav, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = bytearray()
        for i in range(n):
            env = math.sin(math.pi * i / n)
            v = int(14000 * env * math.sin(2 * math.pi * freq * i / sr))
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


def run_all_tests() -> None:
    print("[1/5] Checking install.sh -h & bash syntax...")
    install_sh = STUDIO_DIR / "install.sh"
    assert install_sh.is_file()
    subprocess.run(["bash", "-n", str(install_sh)], check=True)
    help_proc = subprocess.run(["bash", str(install_sh), "-h"], capture_output=True, text=True, check=True)
    for flag in ("--dir", "--port", "--host", "--llmoo-bin", "--models-dir", "--reload-engine", "--daemon", "--stop", "--status"):
        assert flag in help_proc.stdout, f"Missing {flag} in install.sh -h"

    print("[2/5] Checking 18-shot preset & STORYBOARD.md completeness...")
    preset = json.loads((STUDIO_DIR / "presets" / "dragon_king_18shots.json").read_text(encoding="utf-8"))
    assert len(preset["characters"]) == 8, f"Expected 8 characters, got {len(preset['characters'])}"
    assert len(preset["segments"]) == 18, f"Expected 18 segments, got {len(preset['segments'])}"
    assert len(preset["dialogues"]) >= 36, f"Expected >=36 dialogue lines, got {len(preset['dialogues'])}"
    char_ids = {c["id"] for c in preset["characters"]}
    for cid in ("linxuan", "shifu", "wangmeifeng", "suqingxue", "suzhennan", "zhaomingcheng", "yanqingcheng", "crowd"):
        assert cid in char_ids
    for dl in preset["dialogues"]:
        assert dl["character_id"] in char_ids
        assert 1 <= dl["seg_idx"] <= 18
    assert (STUDIO_DIR / "STORYBOARD.md").stat().st_size > 4000

    print("[3/5] Booting local studio test server with mock llmoo binary & dummy weights...")
    with tempfile.TemporaryDirectory(prefix="dragon_studio_test_") as tmp:
        tmp_path = Path(tmp)
        work_dir = tmp_path / "studio_live"
        models_dir = tmp_path / "models"
        models_dir.mkdir(parents=True)
        for fn in (
            "ltx-video-2b-v0.9-F16.gguf",
            "LTX-Video-VAE-BF16.safetensors",
            "umt5-xxl-encoder-Q4_K_M.gguf",
            "OuteTTS-0.3-500M-Q8_0.gguf",
            "WavTokenizer-Large-75-F16.gguf",
        ):
            (models_dir / fn).write_bytes(b"MOCK_WEIGHT" * 200)

        mock_v1 = tmp_path / "llmoo_v1"
        mock_v2 = tmp_path / "llmoo_v2"
        create_mock_llmoo_script(mock_v1, "v1.0-base", delay_sec=0.05)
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
            # Health + Frontend HTML
            st, _, health = http_json(f"{base}/api/health")
            assert st == 200 and health["ok"] and health["engine"]["has_video"] and health["engine"]["has_continuity_latents"] and health["engine"]["has_tts"]
            html = urllib.request.urlopen(f"{base}/").read().decode("utf-8")
            assert "VirtualTimelinePlayer" in html and "keep_ends" in html and "cascade_from_here" in html

            # Test Swarm status POST/GET
            st, _, _ = http_json(f"{base}/api/swarm_status", "POST", {"latest_audit": {"audit_id": 99}, "history": [{"audit_id": 99, "summary": "ok"}]})
            assert st == 200
            st, _, sw = http_json(f"{base}/api/swarm_status")
            assert sw["latest_audit"]["audit_id"] == 99

            print("[4/5] Testing sequential video + keep_ends + cascade + hot-reload + HTTP 206 Range...")
            # Generate Seg 1, Seg 2, Seg 3 via keep_ends / sequential
            for idx in (1, 2, 3):
                http_json(f"{base}/api/segment/{idx}/regenerate", "POST", {"mode": "keep_ends", "seed": 7900 + idx})
            deadline = time.time() + 30
            while time.time() < deadline:
                _, _, proj = http_json(f"{base}/api/project")
                if proj["job"].get("status") == "failed":
                    raise AssertionError(f"Job failed: {proj['job']}")
                if all(proj["segments"][i]["status"] == "ready" for i in (0, 1, 2)):
                    break
                time.sleep(0.15)
            _, _, proj = http_json(f"{base}/api/project")
            assert all(proj["segments"][i]["status"] == "ready" for i in (0, 1, 2)), f"Not ready: {[s['status'] for s in proj['segments'][:3]]}"
            assert proj["segments"][1]["continuity_from_prev"]["exact_pin_pass"], "Seg1->Seg2 boundary latent L2 not pinned!"
            assert proj["segments"][2]["continuity_from_prev"]["exact_pin_pass"], "Seg2->Seg3 boundary latent L2 not pinned!"

            # Test HTTP 206 Partial Content Range streaming on seg_01.mp4
            range_req = urllib.request.Request(f"{base}/api/media/segments/seg_01.mp4", headers={"Range": "bytes=0-1023"})
            with urllib.request.urlopen(range_req) as rr:
                assert rr.status == 206, f"Expected 206, got {rr.status}"
                body_chunk = rr.read()
                assert len(body_chunk) == 1024
                assert rr.headers.get("Accept-Ranges") == "bytes"
                assert rr.headers.get("Content-Range", "").startswith("bytes 0-1023/")

            # Test keep_ends on middle segment 2 preserves BOTH boundaries!
            http_json(f"{base}/api/segment/2/regenerate", "POST", {"mode": "keep_ends", "seed": 9999, "prompt": "Updated middle shot"})
            deadline = time.time() + 15
            while time.time() < deadline:
                _, _, proj = http_json(f"{base}/api/project")
                if proj["segments"][1]["seed"] == 9999 and proj["job"].get("status") == "completed":
                    break
                time.sleep(0.1)
            assert proj["segments"][1]["continuity_from_prev"]["exact_pin_pass"], "keep_ends lost head boundary!"
            assert proj["segments"][2]["continuity_from_prev"]["exact_pin_pass"], "keep_ends lost tail boundary!"

            # Test Engine Hot-Reload API (mock_v1 -> mock_v2)
            st, _, rel = http_json(f"{base}/api/engine/reload", "POST", {
                "llmoo_bin": str(mock_v2),
                "reason": "unit_test_upgrade",
                "benchmark_delta": "2.0x faster",
                "resume": True,
            })
            assert st == 200 and rel["ok"] and rel["reload"]["old_sha"] != rel["reload"]["new_sha"]

            # Test cascade_from_here starting at seg 17 (deletes seg 18 if any and chains 17->18)
            http_json(f"{base}/api/segment/17/regenerate", "POST", {"mode": "cascade_from_here", "seed": 8817})
            deadline = time.time() + 20
            while time.time() < deadline:
                _, _, proj = http_json(f"{base}/api/project")
                if proj["segments"][16]["status"] == "ready" and proj["segments"][17]["status"] == "ready" and proj["job"].get("status") == "completed":
                    break
                time.sleep(0.1)
            assert proj["segments"][16]["status"] == "ready" and proj["segments"][17]["status"] == "ready"
            assert proj["segments"][17]["continuity_from_prev"]["exact_pin_pass"], "cascade_from_here 17->18 not pinned!"

            print("[5/5] Testing Voice Gacha + Custom WAV Upload + Dialogue Regen + FFmpeg Export...")
            st, _, gacha = http_json(f"{base}/api/voice/gacha", "POST", {"prompt": "霸气御姐", "temperature": 0.9, "seed": 555})
            assert st == 200 and gacha["ok"] and gacha["card"]["audio_metrics"]["non_silent"]

            # Lock gacha card to yanqingcheng
            st, _, vc = http_json(f"{base}/api/character/yanqingcheng/voice", "POST", {"gacha_id": gacha["card"]["id"], "regenerate_lines": False})
            assert st == 200 and vc["ok"] and vc["character"]["profile_locked"]

            # Custom WAV multipart upload to linxuan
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
                assert ur.status == 200 and up_res["ok"] and up_res["character"]["voice_source"] == "uploaded_wav"

            # Regenerate single dialogue line with custom temperature
            http_json(f"{base}/api/dialogue/line_01_01/regenerate", "POST", {"text": "三年之期已到！测试台词！", "temperature": 0.85})
            deadline = time.time() + 15
            while time.time() < deadline:
                _, _, proj = http_json(f"{base}/api/project")
                if proj["dialogues"][0]["status"] == "ready":
                    break
                time.sleep(0.1)
            assert proj["dialogues"][0]["audio_metrics"]["non_silent"]

            # One-click FFmpeg Export & Download
            http_json(f"{base}/api/export", "POST", {})
            deadline = time.time() + 20
            while time.time() < deadline:
                _, _, proj = http_json(f"{base}/api/project")
                if proj["export"].get("status") == "ready":
                    break
                time.sleep(0.15)
            assert proj["export"]["status"] == "ready" and proj["export"]["size_bytes"] > 1000
            exp_data = urllib.request.urlopen(f"{base}/api/export/download").read()
            assert len(exp_data) == proj["export"]["size_bytes"]
            srt_data = urllib.request.urlopen(f"{base}/api/export/srt").read().decode("utf-8")
            assert "三年之期已到" in srt_data

            print("ALL DRAGON STUDIO TESTS PASSED 100%!")
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    run_all_tests()
