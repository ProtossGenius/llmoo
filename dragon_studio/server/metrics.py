"""Mathematical continuity, video integrity, and audio non-silence verification.

Zero vision/image inspection: all quality checks are computed strictly from
numerical boundary latents, pixel statistics, temporal frame differentials,
and PCM16 WAV waveform RMS/peak/duration metrics.
"""

from __future__ import annotations

import array
import json
import math
import os
import struct
import subprocess
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def load_latent_floats(path: str | Path) -> Optional[List[float]]:
    """Load a boundary latent file written by llmoo (--save-head-latent / --save-tail-latent).

    Supports both:
    - Raw little-endian float32 arrays (byte_len % 4 == 0)
    - Magic-headered llmoo latent binary formats (e.g. 'LMAT'/'LLAT' + version + dims + float32 payload)
    - JSON float array fallback if a tool outputs JSON
    """
    p = Path(path)
    if not p.is_file() or p.stat().st_size == 0:
        return None
    raw = p.read_bytes()
    if raw[:1] in (b"[", b"{"):
        try:
            obj = json.loads(raw.decode("utf-8"))
            if isinstance(obj, list):
                return [float(x) for x in obj]
            if isinstance(obj, dict) and isinstance(obj.get("data"), list):
                return [float(x) for x in obj["data"]]
        except Exception:
            pass

    offset = 0
    # Detect common 4-byte ASCII magic headers (e.g. LMAT, LLAT, LTXL, LAT0)
    if len(raw) >= 16 and all(32 <= b < 127 for b in raw[:4]):
        magic = raw[:4]
        if magic in (b"LLAT", b"LMAT", b"LTXL", b"LAT0", b"LAT1", b"VLAT"):
            # Try standard 16-byte or 20-byte or 24-byte header by checking declared element count
            for hdr_sz in (16, 20, 24, 32):
                if len(raw) > hdr_sz and (len(raw) - hdr_sz) % 4 == 0:
                    payload_n = (len(raw) - hdr_sz) // 4
                    # Check if any uint32 in header equals payload_n or product of dims equals payload_n
                    hdr_ints = struct.unpack("<" + "I" * ((hdr_sz - 4) // 4), raw[4:hdr_sz])
                    if payload_n in hdr_ints:
                        offset = hdr_sz
                        break
                    prod = 1
                    valid_dims = False
                    for v in hdr_ints:
                        if 1 <= v <= 1048576:
                            prod *= v
                            if prod == payload_n:
                                valid_dims = True
                                break
                    if valid_dims:
                        offset = hdr_sz
                        break
            if offset == 0 and len(raw) > 16 and (len(raw) - 16) % 4 == 0:
                offset = 16

    payload = raw[offset:]
    if len(payload) < 4 or len(payload) % 4 != 0:
        return None
    arr = array.array("f")
    arr.frombytes(payload)
    if os.sys.byteorder != "little":
        arr.byteswap()
    return list(arr)


def compute_latent_continuity(tail_lat_path: str | Path, head_lat_path: str | Path) -> Dict[str, Any]:
    """Compute exact L2 distance, RMSE, max abs diff, and cosine similarity between adjacent boundary latents."""
    a = load_latent_floats(tail_lat_path)
    b = load_latent_floats(head_lat_path)
    if a is None or b is None:
        return {
            "available": False,
            "reason": "missing_latent_file",
            "tail_exists": Path(tail_lat_path).is_file(),
            "head_exists": Path(head_lat_path).is_file(),
        }
    n = min(len(a), len(b))
    if n == 0:
        return {"available": False, "reason": "empty_latent"}

    sq_diff = 0.0
    max_abs = 0.0
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    nan_count = 0
    for i in range(n):
        va = a[i]
        vb = b[i]
        if not (math.isfinite(va) and math.isfinite(vb)):
            nan_count += 1
            continue
        d = va - vb
        sq_diff += d * d
        ad = abs(d)
        if ad > max_abs:
            max_abs = ad
        dot += va * vb
        norm_a += va * va
        norm_b += vb * vb

    l2 = math.sqrt(sq_diff)
    rmse = math.sqrt(sq_diff / max(1, n - nan_count))
    denom = math.sqrt(norm_a) * math.sqrt(norm_b)
    cosine = (dot / denom) if denom > 1e-12 else 0.0
    return {
        "available": True,
        "elements": n,
        "size_match": len(a) == len(b),
        "nan_count": nan_count,
        "l2_distance": round(l2, 6),
        "rmse": round(rmse, 6),
        "max_abs_diff": round(max_abs, 6),
        "cosine_similarity": round(cosine, 6),
        "continuous_pass": (nan_count == 0 and (rmse < 0.15 or cosine > 0.92)),
        "exact_pin_pass": (nan_count == 0 and l2 < 1e-3),
    }


def probe_video_metadata(video_path: str | Path) -> Dict[str, Any]:
    """Read exact container duration, dimensions, fps, and frame count via ffprobe."""
    p = Path(video_path)
    if not p.is_file() or p.stat().st_size == 0:
        return {"valid": False, "error": "missing_or_empty"}
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,r_frame_rate,avg_frame_rate,nb_frames,duration:format=duration,size",
        "-of",
        "json",
        str(p),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        if proc.returncode != 0:
            return {"valid": False, "error": proc.stderr.strip()[:200]}
        info = json.loads(proc.stdout)
        streams = info.get("streams") or []
        fmt = info.get("format") or {}
        if not streams:
            return {"valid": False, "error": "no_video_stream"}
        st = streams[0]
        width = int(st.get("width") or 0)
        height = int(st.get("height") or 0)
        dur_str = st.get("duration") or fmt.get("duration") or "0"
        duration = float(dur_str) if dur_str not in ("N/A", "", None) else 0.0
        rate_str = st.get("avg_frame_rate") or st.get("r_frame_rate") or "10/1"
        fps = 10.0
        if "/" in rate_str:
            num, den = rate_str.split("/", 1)
            if float(den) > 0:
                fps = float(num) / float(den)
        else:
            fps = float(rate_str)
        nb_frames_raw = st.get("nb_frames")
        nb_frames = int(nb_frames_raw) if (nb_frames_raw and str(nb_frames_raw).isdigit()) else int(round(duration * fps))
        return {
            "valid": width > 0 and height > 0 and duration > 0,
            "width": width,
            "height": height,
            "fps": round(fps, 3),
            "frames": nb_frames,
            "duration_sec": round(duration, 4),
            "size_bytes": p.stat().st_size,
        }
    except Exception as exc:
        return {"valid": False, "error": str(exc)}


def analyze_video_math(video_path: str | Path) -> Dict[str, Any]:
    """Numerically verify non-blank spatial variance and non-frozen temporal motion via ffmpeg raw pipe."""
    meta = probe_video_metadata(video_path)
    if not meta.get("valid"):
        return meta

    # Downsample to 64x40 RGB24 via ffmpeg strictly for fast exact numeric stats (zero vision!)
    sw, sh = 64, 40
    frame_bytes = sw * sh * 3
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(video_path),
        "-vf",
        f"scale={sw}:{sh}",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=20)
        if proc.returncode != 0 or len(proc.stdout) < frame_bytes:
            meta["math_verified"] = False
            meta["math_error"] = "ffmpeg_decode_failed"
            return meta
        buf = proc.stdout
        n_frames = len(buf) // frame_bytes
        frame_means: List[float] = []
        frame_stds: List[float] = []
        motion_l1s: List[float] = []
        prev_frame: Optional[bytes] = None
        for fi in range(n_frames):
            f = buf[fi * frame_bytes : (fi + 1) * frame_bytes]
            s = sum(f)
            mean = s / frame_bytes
            var = sum((b - mean) * (b - mean) for b in f) / frame_bytes
            frame_means.append(mean)
            frame_stds.append(math.sqrt(var))
            if prev_frame is not None:
                diff = sum(abs(a - b) for a, b in zip(f, prev_frame)) / frame_bytes
                motion_l1s.append(diff)
            prev_frame = f

        avg_mean = sum(frame_means) / max(1, len(frame_means))
        avg_std = sum(frame_stds) / max(1, len(frame_stds))
        min_std = min(frame_stds) if frame_stds else 0.0
        avg_motion = (sum(motion_l1s) / len(motion_l1s)) if motion_l1s else 0.0
        non_blank = avg_std > 3.0 and 2.0 < avg_mean < 253.0
        has_motion = avg_motion > 0.15 if len(motion_l1s) > 0 else True
        meta.update(
            {
                "decoded_frames": n_frames,
                "pixel_mean": round(avg_mean, 3),
                "pixel_std_avg": round(avg_std, 3),
                "pixel_std_min": round(min_std, 3),
                "temporal_motion_l1": round(avg_motion, 4),
                "non_blank": non_blank,
                "has_motion": has_motion,
                "math_verified": non_blank and (n_frames >= 2),
            }
        )
        return meta
    except Exception as exc:
        meta["math_verified"] = False
        meta["math_error"] = str(exc)
        return meta


def compute_boundary_frame_l1(prev_mp4: str | Path, next_mp4: str | Path) -> Dict[str, Any]:
    """Compute numerical RGB L1/PSNR between the last frame of prev_mp4 and first frame of next_mp4."""
    p1, p2 = Path(prev_mp4), Path(next_mp4)
    if not (p1.is_file() and p2.is_file()):
        return {"available": False}
    sw, sh = 64, 40
    fb = sw * sh * 3

    def _grab(path: Path, last: bool) -> Optional[bytes]:
        cmd = ["ffmpeg", "-v", "error"]
        if last:
            cmd += ["-sseof", "-0.5"]
        cmd += ["-i", str(path), "-vf", f"scale={sw}:{sh}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
        proc = subprocess.run(cmd, capture_output=True, timeout=15)
        if proc.returncode != 0 or len(proc.stdout) < fb:
            return None
        if last:
            n = len(proc.stdout) // fb
            return proc.stdout[(n - 1) * fb : n * fb]
        return proc.stdout[:fb]

    f1 = _grab(p1, last=True)
    f2 = _grab(p2, last=False)
    if f1 is None or f2 is None:
        return {"available": False}
    l1 = sum(abs(a - b) for a, b in zip(f1, f2)) / fb
    mse = sum((a - b) * (a - b) for a, b in zip(f1, f2)) / fb
    psnr = 99.0 if mse < 1e-9 else (10.0 * math.log10((255.0 * 255.0) / mse))
    return {
        "available": True,
        "pixel_l1": round(l1, 3),
        "pixel_psnr_db": round(psnr, 2),
    }


def extract_boundary_thumbnails(video_path: str | Path, head_png: str | Path, tail_png: str | Path) -> Tuple[bool, bool]:
    """Extract first and last frame PNG thumbnails for the browser NLE timeline UI."""
    vp = Path(video_path)
    if not vp.is_file():
        return False, False
    Path(head_png).parent.mkdir(parents=True, exist_ok=True)
    Path(tail_png).parent.mkdir(parents=True, exist_ok=True)

    r1 = subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", str(vp), "-frames:v", "1", "-vf", "scale=256:-1", str(head_png)],
        capture_output=True,
        timeout=15,
    )
    r2 = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-sseof",
            "-0.5",
            "-i",
            str(vp),
            "-update",
            "1",
            "-frames:v",
            "1",
            "-vf",
            "scale=256:-1",
            str(tail_png),
        ],
        capture_output=True,
        timeout=15,
    )
    return (r1.returncode == 0 and Path(head_png).is_file()), (r2.returncode == 0 and Path(tail_png).is_file())


def analyze_wav_math(wav_path: str | Path) -> Dict[str, Any]:
    """Pure Python stdlib mathematical verification of WAV duration, RMS dBFS, peak, and non-silence."""
    p = Path(wav_path)
    if not p.is_file() or p.stat().st_size < 44:
        return {"valid": False, "error": "missing_or_tiny_wav"}
    try:
        with wave.open(str(p), "rb") as wf:
            n_ch = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            sr = wf.getframerate()
            n_frames = wf.getnframes()
            raw = wf.readframes(n_frames)
        if sr <= 0 or n_frames <= 0:
            return {"valid": False, "error": "zero_frames"}
        duration = n_frames / float(sr)
        if sampwidth == 2:
            samples = array.array("h")
            samples.frombytes(raw[: (len(raw) // 2) * 2])
            if os.sys.byteorder != "little":
                samples.byteswap()
            scale = 32768.0
        elif sampwidth == 4:
            samples = array.array("i")
            samples.frombytes(raw[: (len(raw) // 4) * 4])
            if os.sys.byteorder != "little":
                samples.byteswap()
            scale = 2147483648.0
        elif sampwidth == 1:
            samples = [b - 128 for b in raw]
            scale = 128.0
        else:
            return {"valid": False, "error": f"unsupported_sampwidth_{sampwidth}"}

        n_samp = len(samples)
        if n_samp == 0:
            return {"valid": False, "error": "empty_samples"}

        sq_sum = 0.0
        peak = 0.0
        active = 0
        zcr = 0
        prev_pos = samples[0] >= 0
        step = max(1, n_samp // 120000)  # cap scan cost on very long clips
        checked = 0
        for i in range(0, n_samp, step):
            v = samples[i] / scale
            av = abs(v)
            sq_sum += v * v
            if av > peak:
                peak = av
            if av > 0.008:
                active += 1
            cur_pos = v >= 0.0
            if cur_pos != prev_pos:
                zcr += 1
                prev_pos = cur_pos
            checked += 1

        rms = math.sqrt(sq_sum / max(1, checked))
        rms_db = 20.0 * math.log10(max(rms, 1e-9))
        active_ratio = active / max(1, checked)
        non_silent = (rms > 0.003 and peak > 0.02 and duration >= 0.25)
        return {
            "valid": True,
            "sample_rate": sr,
            "channels": n_ch,
            "sampwidth": sampwidth,
            "frames": n_frames,
            "duration_sec": round(duration, 4),
            "rms": round(rms, 6),
            "rms_dbfs": round(rms_db, 2),
            "peak": round(peak, 5),
            "active_ratio": round(active_ratio, 4),
            "zcr_rate": round(zcr / max(1, checked), 5),
            "non_silent": non_silent,
            "size_bytes": p.stat().st_size,
        }
    except Exception as exc:
        return {"valid": False, "error": str(exc)}
