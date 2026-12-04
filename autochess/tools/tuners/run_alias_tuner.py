# -*- coding: utf-8 -*-
"""run_alias_tuner.py - 缩写中文名标注工具本地服务（静态页 + /api/get_aliases + /api/save_aliases，端口 8765）。"""
from __future__ import annotations
import json, pathlib, sys, urllib.parse, webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer; from typing import Any, Optional
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from tools._common import get_logger
from core.infra.atomic_io import atomic_write_json as _shared_atomic_write_json
from core.infra.config import get_gallery_dir
logger = get_logger("AliasTunerServer"); ROOT_DIR = pathlib.Path(__file__).resolve().parents[2]
DOCS_DIR = ROOT_DIR / "docs"; DATA_DIR = ROOT_DIR / "data"; GALLERY_DIR = get_gallery_dir(); HTML_FILE = DOCS_DIR / "abbreviation_name_tuner.html"
ALIAS_GALLERY_FILE = GALLERY_DIR / "character_alias.json"; ALIAS_DATA_FILE = DATA_DIR / "character_alias.json"
DEFAULT_PORT = 8765; MAX_PAYLOAD_SIZE = 5 * 1024 * 1024; _HTML_CACHE_MTIME: Optional[float] = None; _HTML_CACHE_BYTES: Optional[bytes] = None
def load_html_bytes() -> bytes:
    global _HTML_CACHE_MTIME, _HTML_CACHE_BYTES
    mtime = HTML_FILE.stat().st_mtime
    if _HTML_CACHE_BYTES is None or mtime != _HTML_CACHE_MTIME: _HTML_CACHE_BYTES, _HTML_CACHE_MTIME = HTML_FILE.read_bytes(), mtime
    return _HTML_CACHE_BYTES
def is_safe_origin(origin_or_referer: Optional[str]) -> bool:
    if not origin_or_referer: return True
    try: return urllib.parse.urlparse(origin_or_referer).hostname in ("localhost", "127.0.0.1", "::1", "0.0.0.0")
    except Exception: return False
def atomic_write_json(file_path: pathlib.Path, data: Any, indent: int = 2) -> None: _shared_atomic_write_json(file_path, data, indent=indent, backup=True)
def _send(handler, code: int, payload: bytes, ctype: str = "application/json; charset=utf-8") -> None: handler.send_response(code); handler.send_header("Content-Type", ctype); handler.send_header("Content-Length", str(len(payload))); handler.end_headers(); handler.wfile.write(payload)
def _err(handler, code: int, message: str) -> None: _send(handler, code, json.dumps({"status": "error", "message": message}).encode("utf-8"))
class AliasTunerRequestHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs): super().__init__(*args, directory=str(DOCS_DIR), **kwargs)
    def do_GET(self):
        if self.path in ("/", "/index.html", "/tuner", "/abbreviation_name_tuner.html"):
            if not HTML_FILE.exists(): self.send_error(404, "HTML 文件未找到，请先运行 build_alias_tuner_html.py 编译"); return
            _send(self, 200, load_html_bytes(), "text/html; charset=utf-8"); return
        if self.path == "/api/get_aliases":
            data, hit = {}, next(((p, l) for p, l in ((ALIAS_GALLERY_FILE, "gallery"), (ALIAS_DATA_FILE, "data")) if p.exists()), None)
            if hit is not None:
                try: data = json.loads(hit[0].read_text(encoding="utf-8"))
                except Exception as e: logger.warning(f"读取 {hit[1]} 别名字典失败: {e}")
            _send(self, 200, json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")); return
        super().do_GET()
    def do_POST(self):
        if self.path != "/api/save_aliases": self.send_error(404, "未知接口"); return
        origin = self.headers.get("Origin"); referer = self.headers.get("Referer"); sec_fetch_site = self.headers.get("Sec-Fetch-Site", "").lower()
        if sec_fetch_site == "cross-site" or (origin and not is_safe_origin(origin)) or (referer and not is_safe_origin(referer)):
            logger.warning(f"拦截非法跨站 CSRF 攻击请求: Origin={origin}, Referer={referer}"); _err(self, 403, "CSRF Forbidden: untrusted origin/referer"); return
        raw_content_length = self.headers.get("Content-Length")
        try: content_length = int(raw_content_length) if raw_content_length is not None else 0
        except (TypeError, ValueError): content_length = -1
        if content_length < 0: logger.warning(f"非法 Content-Length 已拒绝: {raw_content_length!r}"); _err(self, 400, "Bad Request: invalid Content-Length header"); return
        if content_length > MAX_PAYLOAD_SIZE: logger.warning(f"请求体过大已拒绝: {content_length} bytes > {MAX_PAYLOAD_SIZE}"); _err(self, 413, "Payload Too Large: exceeds 5MB limit"); return
        body = self.rfile.read(min(content_length, MAX_PAYLOAD_SIZE)) if content_length > 0 else b""
        try: payload = json.loads(body.decode("utf-8"))
        except Exception: _err(self, 400, "Invalid JSON format"); return
        if not isinstance(payload, dict): _err(self, 400, "Invalid JSON schema: Root must be an object"); return
        aliases = payload.get("aliases")
        if aliases is None or not isinstance(aliases, dict): _err(self, 400, "Invalid schema: 'aliases' must be a dictionary"); return
        try:
            clean_map = {str(k).strip(): str(v).strip() for k, v in aliases.items() if str(v).strip()}
            atomic_write_json(ALIAS_GALLERY_FILE, clean_map); logger.info(f"已原子持久化保存 {len(clean_map)} 条别名映射至: {ALIAS_GALLERY_FILE}")
            atomic_write_json(ALIAS_DATA_FILE, clean_map); logger.info(f"已原子同步备份至: {ALIAS_DATA_FILE}")
            resp = {"status": "ok", "saved_count": len(clean_map), "file_gallery": str(ALIAS_GALLERY_FILE), "file_data": str(ALIAS_DATA_FILE)}
            _send(self, 200, json.dumps(resp, ensure_ascii=False).encode("utf-8"))
        except Exception as e: logger.error(f"保存别名失败: {e}", exc_info=True); _err(self, 500, str(e))
def run_server(port: int = DEFAULT_PORT, auto_open: bool = True):
    if not HTML_FILE.exists():
        logger.info("未检出已编译的 HTML 文件，正在自动执行初次编译...")
        try: from tools.tuners.build_alias_tuner_html import main as build_html; build_html()
        except Exception as e: logger.error(f"自动编译 HTML 失败: {e}")
    try: httpd = ThreadingHTTPServer(("127.0.0.1", port), AliasTunerRequestHandler)
    except OSError: port = port + 1; httpd = ThreadingHTTPServer(("127.0.0.1", port), AliasTunerRequestHandler)
    url = f"http://127.0.0.1:{port}/abbreviation_name_tuner.html"
    logger.info("=" * 65); logger.info("🌟 缩写中文名标注服务已成功启动！"); logger.info(f"🌐 访问地址: {url}"); logger.info(f"📂 关联图库: {GALLERY_DIR}")
    logger.info("💡 提示: 页面支持浏览器 localStorage 实时存盘，点击『保存到项目』将自动同步至 JSON"); logger.info("=" * 65)
    if auto_open:
        try: webbrowser.open(url)
        except Exception: pass
    try: httpd.serve_forever()
    except KeyboardInterrupt: logger.info("正在停止标注服务...")
    finally: httpd.server_close()
if __name__ == "__main__": run_server(port=int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else DEFAULT_PORT, auto_open=True)
