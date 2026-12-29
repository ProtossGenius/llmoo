#!/usr/bin/env python3
"""Dragon King Studio HTTP Server (Zero-External-Dep Python 3 ThreadingHTTPServer).

Serves:
- Consolidated 2-Tab NLE Studio & Multi-Stage Character Designer HTML5 frontend (`web/index.html`)
- HTTP 206 Partial Content Range streaming for video slices, merged episode MP4s, dialogue WAVs & ref images
- Full REST API for Multi-Episode management, Merge + Workspace Temp Cleanup + Timestamp-Based Restoration,
  Multi-Stage Character & Multi-Ref Image uploads/AI generation, Bilingual T5 prompt translation,
  Scene-Aware continuity video generation, NLE timing/ripple controls, Voice Gacha, and hot engine reload.
"""

from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import os
import re
import signal
import sys
import traceback
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, unquote, urlparse

SCRIPT_DIR = Path(__file__).resolve().parent
STUDIO_PARENT = SCRIPT_DIR.parent
if str(STUDIO_PARENT) not in sys.path:
    sys.path.insert(0, str(STUDIO_PARENT))

from server.engine import DragonStudioEngine, now_iso, translate_zh_to_en_prompt  # noqa: E402


ALLOWED_MEDIA_ROOTS = {"segments", "audio", "voices", "characters", "exports", "comparisons"}

mimetypes.add_type("video/mp4", ".mp4")
mimetypes.add_type("audio/wav", ".wav")
mimetypes.add_type("image/png", ".png")
mimetypes.add_type("image/jpeg", ".jpg")
mimetypes.add_type("image/jpeg", ".jpeg")
mimetypes.add_type("image/webp", ".webp")
mimetypes.add_type("application/x-subrip", ".srt")
mimetypes.add_type("application/json", ".json")


def parse_multipart_form_multi(
    content_type: str,
    body: bytes,
) -> Tuple[Dict[str, str], List[Tuple[str, str, bytes]]]:
    """Dependency-free multipart/form-data parser preserving MULTIPLE files with identical field names."""
    fields: Dict[str, str] = {}
    files_list: List[Tuple[str, str, bytes]] = []
    m = re.search(r'boundary=(?:"([^"]+)"|([^;\s]+))', content_type, re.IGNORECASE)
    if not m:
        return fields, files_list
    boundary = (m.group(1) or m.group(2)).encode("latin-1")
    delim = b"--" + boundary
    parts = body.split(delim)
    for part in parts[1:]:
        if part.startswith(b"--"):
            break
        if part.startswith(b"\r\n"):
            part = part[2:]
        if part.endswith(b"\r\n"):
            part = part[:-2]
        sep = part.find(b"\r\n\r\n")
        if sep < 0:
            continue
        raw_hdr = part[:sep].decode("utf-8", errors="replace")
        payload = part[sep + 4 :]
        name_m = re.search(r'name="([^"]+)"', raw_hdr)
        if not name_m:
            continue
        field_name = name_m.group(1)
        fn_m = re.search(r'filename="([^"]*)"', raw_hdr)
        if fn_m:
            files_list.append((field_name, fn_m.group(1), payload))
        else:
            fields[field_name] = payload.decode("utf-8", errors="replace")
    return fields, files_list


def parse_multipart_form(content_type: str, body: bytes) -> Tuple[Dict[str, str], Dict[str, Tuple[str, bytes]]]:
    fields, files_list = parse_multipart_form_multi(content_type, body)
    files_map: Dict[str, Tuple[str, bytes]] = {}
    for field_name, filename, payload in files_list:
        files_map[field_name] = (filename, payload)
    return fields, files_map


def parse_byte_range(range_header: str, file_size: int) -> Optional[Tuple[int, int]]:
    """Parse HTTP Range header `bytes=start-end` -> inclusive `(start, end)` or None."""
    if not range_header or file_size <= 0:
        return None
    m = re.match(r"bytes=(\d*)-(\d*)", range_header.strip())
    if not m:
        return None
    start_s, end_s = m.group(1), m.group(2)
    if start_s == "" and end_s == "":
        return None
    if start_s == "":
        suffix = int(end_s)
        if suffix <= 0:
            return None
        start = max(0, file_size - suffix)
        end = file_size - 1
    else:
        start = int(start_s)
        end = int(end_s) if end_s else (file_size - 1)
    if start >= file_size or start > end:
        return None
    end = min(end, file_size - 1)
    return start, end


class DragonStudioHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, server_address: Tuple[str, int], handler_cls: type, engine: DragonStudioEngine, web_dir: Path):
        super().__init__(server_address, handler_cls)
        self.engine = engine
        self.web_dir = web_dir.resolve()
        self.bind_host = server_address[0]
        self.bind_port = server_address[1]


class StudioRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: Any) -> None:
        path = getattr(self, "path", "")
        if path.startswith("/api/live_status") or path.startswith("/api/swarm_status") or path.startswith("/api/health"):
            return
        sys.stderr.write(f"[{now_iso()}] {self.address_string()} {fmt % args}\n")

    @property
    def engine(self) -> DragonStudioEngine:
        return self.server.engine  # type: ignore[attr-defined]

    @property
    def web_dir(self) -> Path:
        return self.server.web_dir  # type: ignore[attr-defined]

    def _send_cors_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, PATCH, DELETE, HEAD, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Range, Accept")

    def _send_json(self, obj: Any, status: int = 200) -> None:
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self._send_cors_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(raw)

    def _read_body(self, max_bytes: int = 64 * 1024 * 1024) -> bytes:
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length <= 0:
            return b""
        if length > max_bytes:
            raise ValueError(f"Request body too large ({length} > {max_bytes})")
        return self.rfile.read(length)

    def _read_json_body(self) -> Dict[str, Any]:
        raw = self._read_body()
        if not raw.strip():
            return {}
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON body must be an object")
        return data

    def _serve_file_with_range(
        self,
        file_path: Path,
        download_name: Optional[str] = None,
        cache_control: str = "no-cache",
    ) -> None:
        if not file_path.is_file():
            self._send_json({"ok": False, "error": "file_not_found"}, status=404)
            return

        file_size = file_path.stat().st_size
        ctype, _ = mimetypes.guess_type(str(file_path))
        if not ctype:
            ctype = "application/octet-stream"
        if ctype.startswith("text/") or ctype == "application/json":
            ctype += "; charset=utf-8"

        range_hdr = self.headers.get("Range")
        byte_range = parse_byte_range(range_hdr, file_size) if range_hdr else None

        if range_hdr and byte_range is None:
            self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
            self._send_cors_headers()
            self.send_header("Content-Range", f"bytes */{file_size}")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return

        if byte_range is not None:
            start, end = byte_range
            length = end - start + 1
            self.send_response(HTTPStatus.PARTIAL_CONTENT)
            self._send_cors_headers()
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
            self.send_header("Content-Length", str(length))
            self.send_header("Cache-Control", cache_control)
            if download_name:
                self.send_header("Content-Disposition", f'attachment; filename="{download_name}"')
            self.end_headers()
        else:
            start = 0
            length = file_size
            self.send_response(HTTPStatus.OK)
            self._send_cors_headers()
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(length))
            self.send_header("Cache-Control", cache_control)
            if download_name:
                self.send_header("Content-Disposition", f'attachment; filename="{download_name}"')
            self.end_headers()

        if self.command == "HEAD":
            return

        try:
            with file_path.open("rb") as f:
                f.seek(start)
                remaining = length
                while remaining > 0:
                    chunk = f.read(min(65536, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _resolve_safe_media_path(self, rel_path: str) -> Optional[Path]:
        clean = unquote(rel_path).lstrip("/")
        parts = Path(clean).parts
        if not parts or parts[0] not in ALLOWED_MEDIA_ROOTS or ".." in parts:
            return None
        resolved = (self.engine.studio_root / clean).resolve()
        try:
            resolved.relative_to(self.engine.studio_root)
        except ValueError:
            return None
        if resolved.is_file():
            return resolved
        # Backward-compat fallback: legacy segments/seg_01.mp4 -> segments/<active_ep_id>/seg_01.mp4
        if len(parts) == 2 and parts[0] in ("segments", "audio"):
            active_ep = self.engine.state.get("active_episode_id") or "ep_01"
            alt = (self.engine.studio_root / parts[0] / active_ep / parts[1]).resolve()
            try:
                alt.relative_to(self.engine.studio_root)
                if alt.is_file():
                    return alt
            except ValueError:
                pass
        return resolved

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self._send_cors_headers()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_HEAD(self) -> None:
        self.do_GET()

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        try:
            if path in ("/", "/index.html"):
                self._serve_file_with_range(self.web_dir / "index.html", cache_control="no-cache")
                return

            if path in ("/review", "/review.html", "/h3_review.html"):
                cand_rev = self.web_dir / "h3_review.html"
                if not cand_rev.is_file():
                    cand_rev = STUDIO_PARENT / "web" / "h3_review.html"
                self._serve_file_with_range(cand_rev, cache_control="no-cache")
                return

            if path == "/STORYBOARD.md":
                sb = self.engine.studio_root / "STORYBOARD.md"
                if not sb.is_file():
                    sb = STUDIO_PARENT / "STORYBOARD.md"
                self._serve_file_with_range(sb, cache_control="no-cache")
                return

            if path.startswith("/assets/"):
                rel = unquote(path[len("/assets/") :]).lstrip("/")
                if ".." not in Path(rel).parts:
                    cand = (self.web_dir / "assets" / rel).resolve()
                    try:
                        cand.relative_to(self.web_dir)
                        self._serve_file_with_range(cand)
                        return
                    except ValueError:
                        pass
                self._send_json({"ok": False, "error": "asset_not_found"}, status=404)
                return

            if path == "/api/health":
                st = self.engine.get_live_status()
                self._send_json(
                    {
                        "ok": True,
                        "service": "dragon_king_studio",
                        "host": self.server.bind_host,  # type: ignore[attr-defined]
                        "port": self.server.bind_port,  # type: ignore[attr-defined]
                        "time": now_iso(),
                        "active_episode_id": st.get("active_episode_id"),
                        "summary": st["summary"],
                        "workspace_disk": st.get("workspace_disk", {}),
                        "job": st["job"],
                        "engine": {
                            "llmoo_bin": st["engine"].get("llmoo_bin"),
                            "exists": st["engine"].get("exists"),
                            "sha256": st["engine"].get("sha256"),
                            "backend": st["engine"].get("backend"),
                            "has_video": st["engine"].get("has_video"),
                            "has_continuity_latents": st["engine"].get("has_continuity_latents"),
                            "has_ref_image": st["engine"].get("has_ref_image"),
                            "has_tts": st["engine"].get("has_tts"),
                            "models_ready": st["engine"].get("models_ready"),
                        },
                    }
                )
                return

            if path == "/api/project":
                self._send_json(self.engine.get_project_view())
                return

            if path == "/api/live_status":
                self._send_json(self.engine.get_live_status())
                return

            if path == "/api/swarm_status":
                self._send_json(self.engine.get_swarm_status())
                return

            if path == "/api/episodes":
                self._send_json(self.engine.list_episodes())
                return

            if path == "/api/characters":
                self._send_json(self.engine.get_characters_view())
                return

            if path in ("/api/resources", "/api/files"):
                qs = parse_qs(parsed.query)
                folder = (qs.get("folder") or [""])[0]
                kind = (qs.get("kind") or [""])[0]
                q = (qs.get("q") or [""])[0]
                self._send_json(self.engine.list_resources(folder=folder, kind=kind, query=q))
                return

            if path == "/api/tasks":
                qs = parse_qs(parsed.query)
                status_f = (qs.get("status") or [""])[0]
                mk_f = (qs.get("media_kind") or [""])[0]
                eng_f = (qs.get("engine") or qs.get("engine_code") or [""])[0]
                self._send_json(self.engine.list_tasks(status=status_f, media_kind=mk_f, engine_code=eng_f))
                return

            if path.startswith("/api/media/"):
                rel = path[len("/api/media/") :]
                resolved = self._resolve_safe_media_path(rel)
                if resolved is None:
                    self._send_json({"ok": False, "error": "invalid_media_path"}, status=403)
                    return
                qs = parse_qs(parsed.query)
                dl_flag = (qs.get("download") or ["0"])[0].lower() in ("1", "true", "yes")
                self._serve_file_with_range(
                    resolved,
                    download_name=resolved.name if dl_flag else None,
                    cache_control="no-cache",
                )
                return

            m_ep_dl = re.fullmatch(r"/api/episodes/([a-zA-Z0-9_-]+)/export/download", path)
            if m_ep_dl:
                ep_id = m_ep_dl.group(1)
                qs = parse_qs(parsed.query)
                eng = (qs.get("engine") or qs.get("video_engine") or [None])[0]
                mp4 = self.engine._ep_export_mp4(ep_id, eng)
                self._serve_file_with_range(mp4, download_name=mp4.name, cache_control="no-store")
                return

            m_ep_srt = re.fullmatch(r"/api/episodes/([a-zA-Z0-9_-]+)/export/srt", path)
            if m_ep_srt:
                ep_id = m_ep_srt.group(1)
                qs = parse_qs(parsed.query)
                eng = (qs.get("engine") or qs.get("video_engine") or [None])[0]
                srt = self.engine._ep_export_srt(ep_id, eng)
                self._serve_file_with_range(srt, download_name=srt.name, cache_control="no-store")
                return

            if path == "/api/export/download":
                ep_id = self.engine.state.get("active_episode_id") or "ep_01"
                qs = parse_qs(parsed.query)
                eng = (qs.get("engine") or qs.get("video_engine") or [None])[0]
                mp4 = self.engine._ep_export_mp4(ep_id, eng)
                if not mp4.is_file() and (eng in (None, "", "llmoo")):
                    mp4 = self.engine.exports_dir / "dragon_king_18shots.mp4"
                self._serve_file_with_range(mp4, download_name=mp4.name, cache_control="no-store")
                return

            if path == "/api/export/srt":
                ep_id = self.engine.state.get("active_episode_id") or "ep_01"
                qs = parse_qs(parsed.query)
                eng = (qs.get("engine") or qs.get("video_engine") or [None])[0]
                srt = self.engine._ep_export_srt(ep_id, eng)
                if not srt.is_file() and (eng in (None, "", "llmoo")):
                    srt = self.engine.exports_dir / "dragon_king_18shots.srt"
                self._serve_file_with_range(srt, download_name=srt.name, cache_control="no-store")
                return

            self._send_json({"ok": False, "error": f"not_found: {path}"}, status=404)
        except Exception as exc:
            traceback.print_exc()
            self._send_json({"ok": False, "error": str(exc)}, status=500)

    def do_PATCH(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        try:
            m_ep = re.fullmatch(r"/api/episodes/([a-zA-Z0-9_-]+)", path)
            if m_ep:
                res = self.engine.update_episode(m_ep.group(1), self._read_json_body())
                self._send_json(res)
                return

            m_ch = re.fullmatch(r"/api/characters/([a-zA-Z0-9_-]+)", path)
            if m_ch:
                res = self.engine.update_character(m_ch.group(1), self._read_json_body())
                self._send_json(res)
                return

            m_st = re.fullmatch(r"/api/characters/([a-zA-Z0-9_-]+)/stages/([a-zA-Z0-9_-]+)", path)
            if m_st:
                res = self.engine.update_character_stage(m_st.group(1), m_st.group(2), self._read_json_body())
                self._send_json(res)
                return

            m_seg = re.fullmatch(r"/api/segments?/(\d+)", path)
            if m_seg:
                res = self.engine.update_segment_fields(int(m_seg.group(1)), self._read_json_body())
                self._send_json(res)
                return

            self._send_json({"ok": False, "error": f"not_found: {path}"}, status=404)
        except KeyError as exc:
            self._send_json({"ok": False, "error": str(exc)}, status=404)
        except ValueError as exc:
            self._send_json({"ok": False, "error": str(exc)}, status=400)
        except RuntimeError as exc:
            self._send_json({"ok": False, "error": str(exc)}, status=409)
        except Exception as exc:
            traceback.print_exc()
            self._send_json({"ok": False, "error": str(exc)}, status=500)

    def do_DELETE(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        try:
            m_ep = re.fullmatch(r"/api/episodes/([a-zA-Z0-9_-]+)", path)
            if m_ep:
                res = self.engine.delete_episode(m_ep.group(1))
                self._send_json(res)
                return

            m_ref = re.fullmatch(r"/api/characters/([a-zA-Z0-9_-]+)/stages/([a-zA-Z0-9_-]+)/ref_images/([a-zA-Z0-9_.-]+)", path)
            if m_ref:
                res = self.engine.delete_stage_ref_image(m_ref.group(1), m_ref.group(2), m_ref.group(3))
                self._send_json(res)
                return

            m_st = re.fullmatch(r"/api/characters/([a-zA-Z0-9_-]+)/stages/([a-zA-Z0-9_-]+)", path)
            if m_st:
                res = self.engine.delete_character_stage(m_st.group(1), m_st.group(2))
                self._send_json(res)
                return

            m_ch = re.fullmatch(r"/api/characters/([a-zA-Z0-9_-]+)", path)
            if m_ch:
                res = self.engine.delete_character(m_ch.group(1))
                self._send_json(res)
                return

            self._send_json({"ok": False, "error": f"not_found: {path}"}, status=404)
        except KeyError as exc:
            self._send_json({"ok": False, "error": str(exc)}, status=404)
        except ValueError as exc:
            self._send_json({"ok": False, "error": str(exc)}, status=400)
        except RuntimeError as exc:
            self._send_json({"ok": False, "error": str(exc)}, status=409)
        except Exception as exc:
            traceback.print_exc()
            self._send_json({"ok": False, "error": str(exc)}, status=500)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)
        try:
            # --- Multi-Episode Management ---
            if path == "/api/episodes":
                res = self.engine.create_episode(self._read_json_body())
                self._send_json(res, status=201)
                return

            m_ep_sel = re.fullmatch(r"/api/episodes/([a-zA-Z0-9_-]+)/select", path)
            if m_ep_sel:
                _ = self._read_body()
                res = self.engine.select_episode(m_ep_sel.group(1))
                self._send_json(res)
                return

            m_ep_exp = re.fullmatch(r"/api/episodes/([a-zA-Z0-9_-]+)/export", path)
            if m_ep_exp:
                ep_id = m_ep_exp.group(1)
                body = self._read_json_body()
                v_eng = body.get("video_engine") or body.get("engine")
                if body.get("sync"):
                    info = self.engine._export_episode_sync(ep_id, report_progress=False, video_engine=v_eng)
                    self._send_json({"ok": True, "export": info, "project": self.engine.get_project_view()})
                else:
                    job_e: Dict[str, Any] = {"type": "export_movie", "episode_id": ep_id}
                    if v_eng:
                        job_e["video_engine"] = str(v_eng)
                    res = self.engine.enqueue_job(job_e)
                    self._send_json(res, status=202)
                return

            m_ep_clean = re.fullmatch(r"/api/episodes/([a-zA-Z0-9_-]+)/clean_temp", path)
            if m_ep_clean:
                body = self._read_json_body()
                res = self.engine.clean_episode_temp(
                    m_ep_clean.group(1),
                    auto_merge=bool(body.get("auto_merge", False)),
                    video_engine=body.get("video_engine") or body.get("engine"),
                )
                self._send_json(res)
                return

            m_ep_restore = re.fullmatch(r"/api/episodes/([a-zA-Z0-9_-]+)/restore", path)
            if m_ep_restore:
                body = self._read_json_body()
                res = self.engine.restore_episode_clips(
                    m_ep_restore.group(1),
                    seg_id=body.get("seg_id"),
                    seg_idx=body.get("seg_idx"),
                    video_engine=body.get("video_engine") or body.get("engine"),
                )
                self._send_json(res)
                return

            if path == "/api/engine/select":
                body = self._read_json_body()
                eng = str(body.get("video_engine") or body.get("engine") or "").strip()
                res = self.engine.select_video_engine(eng)
                self._send_json(res)
                return

            m_ep_add_seg = re.fullmatch(r"/api/episodes/([a-zA-Z0-9_-]+)/segments", path)
            if m_ep_add_seg:
                res = self.engine.add_segment(m_ep_add_seg.group(1), self._read_json_body())
                self._send_json(res, status=201)
                return

            m_ep_add_dl = re.fullmatch(r"/api/episodes/([a-zA-Z0-9_-]+)/dialogues", path)
            if m_ep_add_dl:
                res = self.engine.add_dialogue(m_ep_add_dl.group(1), self._read_json_body())
                self._send_json(res, status=201)
                return

            # --- Characters, Stages & Multi-Ref Images ---
            if path == "/api/characters":
                res = self.engine.create_character(self._read_json_body())
                self._send_json(res, status=201)
                return

            m_ch_stages = re.fullmatch(r"/api/characters/([a-zA-Z0-9_-]+)/stages", path)
            if m_ch_stages:
                res = self.engine.add_character_stage(m_ch_stages.group(1), self._read_json_body())
                self._send_json(res, status=201)
                return

            m_ref_up = re.fullmatch(r"/api/characters/([a-zA-Z0-9_-]+)/stages/([a-zA-Z0-9_-]+)/ref_images", path)
            if m_ref_up:
                cid, sid = m_ref_up.group(1), m_ref_up.group(2)
                ctype = self.headers.get("Content-Type", "")
                uploaded: List[Tuple[str, bytes]] = []
                if "multipart/form-data" in ctype.lower():
                    raw = self._read_body()
                    _, files_list = parse_multipart_form_multi(ctype, raw)
                    for _, fn, data in files_list:
                        if data:
                            uploaded.append((fn or "ref.png", data))
                else:
                    body = self._read_json_body()
                    imgs = body.get("images") or []
                    if isinstance(imgs, list):
                        for item in imgs:
                            if isinstance(item, dict) and item.get("data_b64"):
                                uploaded.append((str(item.get("filename") or "ref.png"), base64.b64decode(item["data_b64"])))
                    elif body.get("data_b64"):
                        uploaded.append((str(body.get("filename") or "ref.png"), base64.b64decode(body["data_b64"])))
                res = self.engine.add_stage_ref_images(cid, sid, uploaded)
                self._send_json(res, status=201)
                return

            m_ref_prim = re.fullmatch(r"/api/characters/([a-zA-Z0-9_-]+)/stages/([a-zA-Z0-9_-]+)/ref_images/([a-zA-Z0-9_.-]+)/primary", path)
            if m_ref_prim:
                res = self.engine.set_stage_primary_ref_image(m_ref_prim.group(1), m_ref_prim.group(2), m_ref_prim.group(3))
                self._send_json(res)
                return

            m_ref_gen = re.fullmatch(r"/api/characters/([a-zA-Z0-9_-]+)/stages/([a-zA-Z0-9_-]+)/generate_ref", path)
            if m_ref_gen:
                res = self.engine.generate_stage_ref_image(m_ref_gen.group(1), m_ref_gen.group(2), self._read_json_body())
                self._send_json(res, status=202 if res.get("queued") else 200)
                return

            # --- Task List & Right-Click Priority Jump-Queue APIs ---
            m_task_jump = re.fullmatch(r"/api/tasks/([a-zA-Z0-9_.-]+)/jump", path)
            if m_task_jump:
                body = self._read_json_body()
                res = self.engine.jump_task_queue(
                    m_task_jump.group(1),
                    action=str(body.get("action") or "jump"),
                )
                self._send_json(res)
                return

            m_task_cancel = re.fullmatch(r"/api/tasks/([a-zA-Z0-9_.-]+)/cancel", path)
            if m_task_cancel:
                _ = self._read_body()
                res = self.engine.cancel_task(m_task_cancel.group(1))
                self._send_json(res)
                return

            if path == "/api/tasks/clear_finished":
                _ = self._read_body()
                self._send_json(self.engine.clear_finished_tasks())
                return

            # --- Bilingual Prompt Translation (T5 CJK Guard / TranslateGemma-4B) ---
            if path == "/api/translate_prompt":
                body = self._read_json_body()
                text = str(body.get("text") or body.get("visual_prompt") or "")
                anchors = body.get("character_anchors") if isinstance(body.get("character_anchors"), list) else None
                tr = self.engine._translate_prompt_with_engine(text, anchors)
                self._send_json({"ok": True, **tr})
                return

            # --- Generation & Timeline APIs ---
            if path == "/api/generate_all":
                body = self._read_json_body()
                job: Dict[str, Any] = {
                    "type": "generate_all",
                    "force": bool(body.get("force", False)),
                    "force_videos": bool(body.get("force_videos", False)),
                    "force_audio": bool(body.get("force_audio", False)),
                    "video_only": bool(body.get("video_only", False)),
                    "audio_only": bool(body.get("audio_only", False)),
                }
                if body.get("episode_id"):
                    job["episode_id"] = str(body["episode_id"])
                if body.get("video_engine") or body.get("engine"):
                    job["video_engine"] = str(body.get("video_engine") or body.get("engine"))
                if "auto_frames_from_audio" in body:
                    job["auto_frames_from_audio"] = bool(body["auto_frames_from_audio"])
                if "refit_frames_from_audio" in body:
                    job["refit_frames_from_audio"] = bool(body["refit_frames_from_audio"])
                res = self.engine.enqueue_job(job)
                self._send_json(res, status=202)
                return

            if path == "/api/segments/regen_all_videos":
                body = self._read_json_body()
                refit = bool(body.get("refit_frames_from_audio", body.get("auto_frames_from_audio", True)))
                job = {
                    "type": "generate_all",
                    "force": False,
                    "force_videos": True,
                    "force_audio": False,
                    "video_only": True,
                    "audio_only": False,
                    "auto_frames_from_audio": refit,
                    "refit_frames_from_audio": refit,
                }
                if body.get("episode_id"):
                    job["episode_id"] = str(body["episode_id"])
                if body.get("video_engine") or body.get("engine"):
                    job["video_engine"] = str(body.get("video_engine") or body.get("engine"))
                res = self.engine.enqueue_job(job)
                self._send_json(res, status=202)
                return

            if path == "/api/jobs/cancel":
                self._send_json(self.engine.cancel_active_job())
                return

            m_dl_time = re.fullmatch(r"/api/dialogues?/([a-zA-Z0-9_-]+)/timing", path)
            if m_dl_time:
                res = self.engine.set_dialogue_timing(m_dl_time.group(1), self._read_json_body())
                self._send_json(res)
                return

            if path == "/api/timeline/ripple_shift":
                self._send_json(self.engine.ripple_shift_timeline(self._read_json_body()))
                return

            if path == "/api/timeline/auto_pack":
                self._send_json(self.engine.auto_pack_timeline(self._read_json_body()))
                return

            if path == "/api/timeline/settings":
                self._send_json(self.engine.update_timeline_settings(self._read_json_body()))
                return

            m_seg = re.fullmatch(r"/api/segments?/(\d+)/regenerate", path)
            if m_seg:
                res = self.engine.request_segment_regenerate(int(m_seg.group(1)), self._read_json_body())
                self._send_json(res, status=202)
                return

            m_seg_save = re.fullmatch(r"/api/segments?/(\d+)", path)
            if m_seg_save:
                res = self.engine.update_segment_fields(int(m_seg_save.group(1)), self._read_json_body())
                self._send_json(res)
                return

            m_char = re.fullmatch(r"/api/characters?/([a-zA-Z0-9_-]+)/voice", path)
            if m_char:
                cid = m_char.group(1)
                ctype = self.headers.get("Content-Type", "")
                if "multipart/form-data" in ctype.lower():
                    raw = self._read_body()
                    fields, files = parse_multipart_form(ctype, raw)
                    body: Dict[str, Any] = dict(fields)
                    if "regenerate_lines" in body:
                        body["regenerate_lines"] = str(body["regenerate_lines"]).lower() in ("1", "true", "yes", "on")
                    wav_bytes = None
                    for key in ("file", "wav", "audio", "ref_wav"):
                        if key in files:
                            wav_bytes = files[key][1]
                            break
                    if wav_bytes is None and files:
                        wav_bytes = next(iter(files.values()))[1]
                    res = self.engine.update_character_voice(cid, body, raw_wav_bytes=wav_bytes)
                else:
                    body = self._read_json_body()
                    res = self.engine.update_character_voice(cid, body)
                self._send_json(res)
                return

            if path == "/api/voice/gacha":
                self._send_json(self.engine.run_voice_gacha(self._read_json_body()))
                return

            m_dl = re.fullmatch(r"/api/dialogues?/([a-zA-Z0-9_-]+)/regenerate", path)
            if m_dl:
                res = self.engine.request_dialogue_regenerate(m_dl.group(1), self._read_json_body())
                self._send_json(res, status=202)
                return

            if path == "/api/export":
                body = self._read_json_body()
                job = {"type": "export_movie"}
                if body.get("episode_id"):
                    job["episode_id"] = str(body["episode_id"])
                if body.get("video_engine") or body.get("engine"):
                    job["video_engine"] = str(body.get("video_engine") or body.get("engine"))
                res = self.engine.enqueue_job(job)
                self._send_json(res, status=202)
                return

            if path == "/api/engine/reload":
                body = self._read_json_body()
                res = self.engine.reload_engine(
                    new_llmoo_bin=str(body.get("llmoo_bin") or ""),
                    reason=str(body.get("reason") or "api_engine_reload"),
                    benchmark_delta=str(body.get("benchmark_delta") or ""),
                    resume=bool(body.get("resume", True)),
                )
                self._send_json(res, status=200 if res.get("ok") else 400)
                return

            if path == "/api/swarm_status":
                body = self._read_json_body()
                merge = (qs.get("merge", ["0"])[0] in ("1", "true", "yes")) or bool(body.pop("_merge", False))
                updated = self.engine.update_swarm_status(body, merge=merge)
                self._send_json({"ok": True, "swarm_status": updated})
                return

            self._send_json({"ok": False, "error": f"not_found: {path}"}, status=404)
        except KeyError as exc:
            self._send_json({"ok": False, "error": str(exc)}, status=404)
        except ValueError as exc:
            self._send_json({"ok": False, "error": str(exc)}, status=400)
        except RuntimeError as exc:
            self._send_json({"ok": False, "error": str(exc)}, status=409)
        except Exception as exc:
            traceback.print_exc()
            self._send_json({"ok": False, "error": str(exc)}, status=500)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Dragon King Studio — Multi-Episode llmoo Continuous Video + Multi-Character Audio Drama Server"
    )
    parser.add_argument("--host", default="0.0.0.0", help="HTTP bind host (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8788, help="HTTP bind port (default: 8788)")
    parser.add_argument("--dir", dest="studio_dir", default=str(STUDIO_PARENT), help="Studio runtime & media directory")
    parser.add_argument("--web-dir", default="", help="Frontend HTML directory (default: <dir>/web)")
    parser.add_argument("--preset", default="", help="Preset storyboard JSON path")
    parser.add_argument("--llmoo-bin", default="", help="Path to llmoo executable")
    parser.add_argument("--models-dir", default=os.path.expanduser("~/models/llmoo_bench"), help="Directory with LTX/T5/OuteTTS weights")
    parser.add_argument("--backend", default="", help="Preferred llmoo compute backend (rocm|mlx|cuda|cpu|auto)")
    args = parser.parse_args(argv)

    studio_dir = Path(os.path.expanduser(args.studio_dir)).resolve()
    web_dir = Path(os.path.expanduser(args.web_dir)).resolve() if args.web_dir else (studio_dir / "web")
    if not (web_dir / "index.html").is_file():
        web_dir = STUDIO_PARENT / "web"

    preset_path = Path(os.path.expanduser(args.preset)).resolve() if args.preset else (studio_dir / "presets" / "dragon_king_18shots.json")
    if not preset_path.is_file():
        preset_path = STUDIO_PARENT / "presets" / "dragon_king_18shots.json"

    engine = DragonStudioEngine(
        studio_root=studio_dir,
        preset_path=preset_path,
        llmoo_bin=args.llmoo_bin,
        models_dir=args.models_dir,
        backend=args.backend,
    )
    srv = DragonStudioHTTPServer((args.host, args.port), StudioRequestHandler, engine=engine, web_dir=web_dir)

    def _handle_sig(signum: int, _frame: Any) -> None:
        sys.stderr.write(f"[{now_iso()}] Received signal {signum}, shutting down Dragon King Studio...\n")
        engine.stop_idle_translator()
        engine._terminate_active_process()
        raise KeyboardInterrupt()

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    sys.stderr.write(
        f"[{now_iso()}] Dragon King Studio listening on http://{args.host}:{args.port} "
        f"(dir={studio_dir}, llmoo={engine.llmoo_bin}, backend={engine.backend}, models={engine.models_dir})\n"
    )
    sys.stderr.flush()
    try:
        srv.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
