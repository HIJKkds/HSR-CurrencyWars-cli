# -*- coding: utf-8 -*-
"""
run_alias_tuner.py - 缩写中文名标注工具 · 本地专用服务与快速启动器

功能：
1. 启动轻量级高并发本地 HTTP 服务器 (默认端口 8765)
2. 提供静态页面服务与 RESTful 交互 API:
   - GET / 或者 GET /abbreviation_name_tuner.html -> 标注页面
   - GET /api/get_aliases -> 获取当前已保存的所有中文别名字典
   - POST /api/save_aliases -> 双向持久化保存到 A:\\YOLO\\deep_metric\\gallery\\character_alias.json 及 data 目录
3. 自动在操作系统默认浏览器中打开页面，开箱即用
"""

import os
import sys
import json
import logging
import webbrowser
import shutil
import time
import urllib.parse
from typing import Optional, Any
from pathlib import Path
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger("AliasTunerServer")

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
from core.infra.config import get_gallery_dir

DOCS_DIR = ROOT_DIR / "docs"
DATA_DIR = ROOT_DIR / "data"
GALLERY_DIR = get_gallery_dir()
HTML_FILE = DOCS_DIR / "abbreviation_name_tuner.html"
ALIAS_GALLERY_FILE = GALLERY_DIR / "character_alias.json"
ALIAS_DATA_FILE = DATA_DIR / "character_alias.json"

DEFAULT_PORT = 8765
MAX_PAYLOAD_SIZE = 5 * 1024 * 1024  # 5MB 最大请求限制

# F15f: 1.75MB 单文件 HTML 的 (mtime, bytes) 缓存，mtime 未变时直接复用
_HTML_CACHE_MTIME: Optional[float] = None
_HTML_CACHE_BYTES: Optional[bytes] = None


def load_html_bytes() -> bytes:
    """读取标注页 HTML；文件 mtime 未变化时直接返回缓存字节（输出与原实现完全相同）"""
    global _HTML_CACHE_MTIME, _HTML_CACHE_BYTES
    mtime = HTML_FILE.stat().st_mtime
    if _HTML_CACHE_BYTES is None or mtime != _HTML_CACHE_MTIME:
        _HTML_CACHE_BYTES = HTML_FILE.read_bytes()
        _HTML_CACHE_MTIME = mtime
    return _HTML_CACHE_BYTES


def is_safe_origin(origin_or_referer: Optional[str]) -> bool:
    """验证 Origin 或 Referer 是否来自本地合法回环地址 (CSRF 防御)"""
    if not origin_or_referer:
        return True
    try:
        parsed = urllib.parse.urlparse(origin_or_referer)
        return parsed.hostname in ("localhost", "127.0.0.1", "::1", "0.0.0.0")
    except Exception:
        return False


def atomic_write_json(file_path: Path, data: Any, indent: int = 2) -> None:
    """
    采用临时文件写入 + replace 原子写入机制 (Atomic Write)，并在覆写前自动保留 .bak 备份文件
    """
    file_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. 自动保留 .bak 备份文件
    if file_path.exists():
        bak_file = file_path.with_suffix(file_path.suffix + ".bak")
        try:
            shutil.copy2(file_path, bak_file)
        except Exception as e:
            logger.warning(f"备份文件失败 ({bak_file}): {e}")

    # 2. 同目录临时文件写入 (同分区保障 os.replace 原子性)
    tmp_file = file_path.with_suffix(file_path.suffix + f".tmp_{os.getpid()}_{int(time.time() * 1000)}")
    try:
        with open(tmp_file, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=indent)
            f.flush()
            os.fsync(f.fileno())

        # 3. 原子重命名覆盖目标文件
        os.replace(tmp_file, file_path)
    finally:
        if tmp_file.exists():
            try:
                tmp_file.unlink()
            except Exception:
                pass


class AliasTunerRequestHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(DOCS_DIR), **kwargs)

    def do_GET(self):
        # 根路径与页面重定向
        if self.path in ("/", "/index.html", "/tuner", "/abbreviation_name_tuner.html"):
            if not HTML_FILE.exists():
                self.send_error(404, "HTML 文件未找到，请先运行 build_alias_tuner_html.py 编译")
                return
            content = load_html_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)
            return

        # 获取已有别名映射
        if self.path == "/api/get_aliases":
            data = {}
            if ALIAS_GALLERY_FILE.exists():
                try:
                    with open(ALIAS_GALLERY_FILE, "r", encoding="utf-8") as f:
                        data = json.load(f)
                except Exception as e:
                    logger.warning(f"读取 gallery 别名字典失败: {e}")
            elif ALIAS_DATA_FILE.exists():
                try:
                    with open(ALIAS_DATA_FILE, "r", encoding="utf-8") as f:
                        data = json.load(f)
                except Exception as e:
                    logger.warning(f"读取 data 别名字典失败: {e}")

            resp_bytes = json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(resp_bytes)))
            self.end_headers()
            self.wfile.write(resp_bytes)
            return

        super().do_GET()

    def do_POST(self):
        if self.path == "/api/save_aliases":
            # 1. CSRF 跨域防御校验 (阻断恶意第三方页面伪造提交)
            origin = self.headers.get("Origin")
            referer = self.headers.get("Referer")
            sec_fetch_site = self.headers.get("Sec-Fetch-Site", "").lower()
            if sec_fetch_site == "cross-site" or (origin and not is_safe_origin(origin)) or (referer and not is_safe_origin(referer)):
                logger.warning(f"拦截非法跨站 CSRF 攻击请求: Origin={origin}, Referer={referer}")
                err_bytes = json.dumps({"status": "error", "message": "CSRF Forbidden: untrusted origin/referer"}).encode("utf-8")
                self.send_response(403)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(err_bytes)))
                self.end_headers()
                self.wfile.write(err_bytes)
                return

            # 2. 请求体大小限制校验 (Content-Length 缺失/负数/非法时必须容错，绝不抛异常导致连接中断)
            raw_content_length = self.headers.get("Content-Length")
            try:
                content_length = int(raw_content_length) if raw_content_length is not None else 0
            except (TypeError, ValueError):
                content_length = -1

            if content_length < 0:
                logger.warning(f"非法 Content-Length 已拒绝: {raw_content_length!r}")
                err_bytes = json.dumps({"status": "error", "message": "Bad Request: invalid Content-Length header"}).encode("utf-8")
                self.send_response(400)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(err_bytes)))
                self.end_headers()
                self.wfile.write(err_bytes)
                return

            if content_length > MAX_PAYLOAD_SIZE:
                logger.warning(f"请求体过大已拒绝: {content_length} bytes > {MAX_PAYLOAD_SIZE}")
                err_bytes = json.dumps({"status": "error", "message": "Payload Too Large: exceeds 5MB limit"}).encode("utf-8")
                self.send_response(413)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(err_bytes)))
                self.end_headers()
                self.wfile.write(err_bytes)
                return

            # 读取长度强制收敛到安全上限内，防止伪造超大 Content-Length 拖死工作线程
            body = self.rfile.read(min(content_length, MAX_PAYLOAD_SIZE)) if content_length > 0 else b""

            # 3. JSON 解析与 Schema 类型结构校验
            try:
                payload = json.loads(body.decode("utf-8"))
            except Exception:
                err_bytes = json.dumps({"status": "error", "message": "Invalid JSON format"}).encode("utf-8")
                self.send_response(400)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(err_bytes)))
                self.end_headers()
                self.wfile.write(err_bytes)
                return

            if not isinstance(payload, dict):
                err_bytes = json.dumps({"status": "error", "message": "Invalid JSON schema: Root must be an object"}).encode("utf-8")
                self.send_response(400)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(err_bytes)))
                self.end_headers()
                self.wfile.write(err_bytes)
                return

            aliases = payload.get("aliases")
            if aliases is None or not isinstance(aliases, dict):
                err_bytes = json.dumps({"status": "error", "message": "Invalid schema: 'aliases' must be a dictionary"}).encode("utf-8")
                self.send_response(400)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(err_bytes)))
                self.end_headers()
                self.wfile.write(err_bytes)
                return

            try:
                # 规范化清理空值
                clean_map = {str(k).strip(): str(v).strip() for k, v in aliases.items() if str(v).strip()}

                # 4. 原子安全落盘 (Atomic Write) 与自动 .bak 备份
                # 1) 存入图库根目录 (供度量与识别引擎挂载)
                atomic_write_json(ALIAS_GALLERY_FILE, clean_map)
                logger.info(f"已原子持久化保存 {len(clean_map)} 条别名映射至: {ALIAS_GALLERY_FILE}")

                # 2) 同步备份至 data 目录
                atomic_write_json(ALIAS_DATA_FILE, clean_map)
                logger.info(f"已原子同步备份至: {ALIAS_DATA_FILE}")

                resp = {
                    "status": "ok",
                    "saved_count": len(clean_map),
                    "file_gallery": str(ALIAS_GALLERY_FILE),
                    "file_data": str(ALIAS_DATA_FILE)
                }
                resp_bytes = json.dumps(resp, ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(resp_bytes)))
                self.end_headers()
                self.wfile.write(resp_bytes)
            except Exception as e:
                logger.error(f"保存别名失败: {e}", exc_info=True)
                err_bytes = json.dumps({"status": "error", "message": str(e)}).encode("utf-8")
                self.send_response(500)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(err_bytes)))
                self.end_headers()
                self.wfile.write(err_bytes)
            return

        self.send_error(404, "未知接口")


def run_server(port: int = DEFAULT_PORT, auto_open: bool = True):
    # 若 HTML 尚未生成，自动调用编译
    if not HTML_FILE.exists():
        logger.info("未检出已编译的 HTML 文件，正在自动执行初次编译...")
        try:
            try:
                from tools.tuners.build_alias_tuner_html import main as build_html
            except ImportError:
                from build_alias_tuner_html import main as build_html
            build_html()
        except Exception as e:
            logger.error(f"自动编译 HTML 失败: {e}")

    server_address = ("127.0.0.1", port)
    try:
        httpd = ThreadingHTTPServer(server_address, AliasTunerRequestHandler)
    except OSError:
        port = port + 1
        server_address = ("127.0.0.1", port)
        httpd = ThreadingHTTPServer(server_address, AliasTunerRequestHandler)

    url = f"http://127.0.0.1:{port}/abbreviation_name_tuner.html"
    logger.info("=" * 65)
    logger.info("🌟 缩写中文名标注服务已成功启动！")
    logger.info(f"🌐 访问地址: {url}")
    logger.info(f"📂 关联图库: {GALLERY_DIR}")
    logger.info("💡 提示: 页面支持浏览器 localStorage 实时存盘，点击『保存到项目』将自动同步至 JSON")
    logger.info("=" * 65)

    if auto_open:
        try:
            webbrowser.open(url)
        except Exception:
            pass

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        logger.info("正在停止标注服务...")
    finally:
        httpd.server_close()


if __name__ == "__main__":
    port_arg = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else DEFAULT_PORT
    run_server(port=port_arg, auto_open=True)
