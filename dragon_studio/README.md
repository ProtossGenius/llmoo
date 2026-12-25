# 🐉 Dragon King Studio (`dragon_studio/`)

Mobile-responsive, NLE-style Continuous Video + Multi-Character Audio Drama Studio powered **100% by `llmoo`** on AMD RX 7900 XTX ROCm (and compatible with MLX / CUDA / CPU backends), shipping the complete 18-shot **《三年之期·歪嘴龙王》** drama preset.

## Key Architecture Highlights

1. **Zero-External-Dependency Backend (`server/app.py`, `server/engine.py`, `server/metrics.py`)**:
   - Pure Python 3 `ThreadingHTTPServer` with full **HTTP `206 Partial Content` Range streaming** (`/api/media/<path>`) for instant `<video>` & `<audio>` seeking.
   - **100% `llmoo` Inference**: invokes `llmoo video` (`LTX-Video-2B-v0.9-F16.gguf` + `LTX-Video-VAE-BF16.safetensors` + `umt5-xxl-encoder-Q4_K_M.gguf`) and `llmoo tts` (`OuteTTS-0.3-500M` + `WavTokenizer-Large-75-F16.gguf`).
   - **Mathematical Continuity & Integrity Verification** (zero vision dependency): exact boundary-latent L2 / RMSE / cosine similarity between consecutive shots, frame pixel mean/std-dev & temporal motion L1 checks, and PCM16 WAV RMS dBFS / peak / duration checks.
   - **Atomic Engine Hot-Reload (`POST /api/engine/reload` & `install.sh --reload-engine`)**: swaps `llmoo` binaries/plugins atomically, cleanly interrupts active subprocesses, persists progress in `runtime/state.json`, logs reload history, and auto-resumes from the exact last unfinished shot/dialogue line.

2. **Mobile-Responsive Virtual-Timeline NLE Frontend (`web/index.html`, Zero CDN Dependencies)**:
   - **Dual-Deck `<video>` + WebAudio Multi-Track Scheduler**: plays loose video segments (`segments/seg_01.mp4`..`seg_18.mp4`) and loose dialogue WAVs (`audio/line_XX_YY.wav`) as ONE seamless continuous movie with `<30ms` global scrubbing and synchronized floating subtitles.
   - **Storyboard Continuity Editor**: toggle between **`keep_ends`** ("保持首尾帧连续": bidirectional `--init-first-latent` + `--init-last-latent`) and **`cascade_from_here`** ("删掉后续重头生成": deletes `seg_{idx+1..18}` and chains anew).
   - **Character Filter & Multi-Character Voice Studio**: 8 locked character `SpeakerProfile`s, preset switching, custom WAV audio upload timbre extraction, prompt-driven **Voice Gacha** timbre cards, per-line text + temperature editing, and 1-click batch character re-synthesis.
   - **One-Click `ffmpeg` Export**: stitches all video clips + exact-timestamp `adelay`/`amix` voice tracks + SRT subtitles into a downloadable H.264+AAC `.mp4`.
   - **Live Swarm / Engine / Benchmark Dashboard**: auto-refreshes every 3s from `/api/live_status` and `/api/swarm_status`.

## Quick Start

```bash
# View all install & lifecycle flags
./dragon_studio/install.sh -h

# Deploy & run background daemon on AMD RX 7900 XTX (port 8788)
./dragon_studio/install.sh -d ~/dragon_studio_live -p 8788 --host 0.0.0.0 \
    --models-dir ~/models/llmoo_bench --backend rocm --daemon

# Check status & engine capability probe
./dragon_studio/install.sh -d ~/dragon_studio_live -p 8788 --status

# Atomically hot-swap a newly compiled/optimized llmoo binary & auto-resume
./dragon_studio/install.sh -d ~/dragon_studio_live -p 8788 \
    --reload-engine ~/workspace/llmoo/build_rocm/llmoo \
    --reload-reason "Optimized ROCm Video+TTS engine"

# Run automated unit & E2E integration tests
python3 dragon_studio/tests/test_studio.py
```

## Storyboard & Script Bible

See [STORYBOARD.md](STORYBOARD.md) and [presets/dragon_king_18shots.json](presets/dragon_king_18shots.json) for the full 18-shot plot, 8 locked visual/voice character profiles, and 37 timed dialogue lines.
