# -*- coding: utf-8 -*-
"""
core/agent_bridge/daemon.py - 本地常驻视觉与操控守护进程（零冷启动，单次 observe < 150ms）

仅绑定 127.0.0.1 回环地址，进程内常驻单一 `CurrencyWarsBridge` 实例（YOLO + ArcFace + DeepMetric +
PaddleOCR + StarRailCapture + ActionExecutor + BoardLedger），CLI 通过极简 HTTP JSON 通信。
"""
from __future__ import annotations

import ctypes
from ctypes import wintypes
import json
import logging
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from core.agent_bridge.overlay_feed import (
    OverlayFeedStore,
    get_overlay_feed_path,
    get_overlay_state_path,
)
from core.agent_bridge.protocol import DEFAULT_DAEMON_HOST, DEFAULT_DAEMON_PORT
from core.agent_bridge.runtime import CurrencyWarsBridge
from core.infra.action import ClickMode
from core.infra.atomic_io import atomic_write_json
from core.infra.config import get_project_root
from core.infra.elevation import is_admin

logger = logging.getLogger("AgentBridge.Daemon")


def get_daemon_state_path() -> Path:
    return Path(get_project_root()) / "logs" / "cw_bridge_daemon.json"


def read_daemon_state() -> Optional[Dict[str, Any]]:
    p = get_daemon_state_path()
    if not p.is_file():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def write_daemon_state(host: str, port: int, pid: int, dry_run: bool) -> None:
    p = get_daemon_state_path()
    payload = {
        "host": host,
        "port": int(port),
        "pid": int(pid),
        "dry_run": bool(dry_run),
        "started_at": time.time(),
    }
    atomic_write_json(p, payload)


def clear_daemon_state(expected_pid: Optional[int] = None) -> None:
    p = get_daemon_state_path()
    if not p.is_file():
        return
    if expected_pid is not None:
        cur = read_daemon_state()
        if cur and int(cur.get("pid") or 0) != int(expected_pid):
            return
    try:
        p.unlink(missing_ok=True)
    except Exception:
        pass


class _ExclusiveThreadingHTTPServer(ThreadingHTTPServer):
    """Windows 上关闭 SO_REUSEADDR 避免双进程同时绑定同一回环端口导致脑裂。"""

    allow_reuse_address = sys.platform != "win32"


class BridgeDaemonServer:
    """基于 stdlib ThreadingHTTPServer 的本地常驻视觉+操控服务端。"""

    def __init__(
        self,
        bridge: CurrencyWarsBridge,
        *,
        host: str = DEFAULT_DAEMON_HOST,
        port: int = DEFAULT_DAEMON_PORT,
        write_state_file: bool = True,
        auto_overlay: bool = False,
    ) -> None:
        self.bridge = bridge
        self.host = str(host or DEFAULT_DAEMON_HOST)
        self.port = int(port)
        self.write_state_file = bool(write_state_file)
        self.auto_overlay = bool(auto_overlay)
        self._overlay_manually_closed = False
        self._overlay_spawned_by_server = False
        self._last_overlay_ensure_ts: float = 0.0
        self._overlay_lock = threading.Lock()
        self._httpd: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self._shutdown_requested = threading.Event()
        self.overlay_feed = OverlayFeedStore(
            persist_path=get_overlay_feed_path() if self.write_state_file else None
        )

    def ensure_overlay_for_game(
        self,
        *,
        force: bool = False,
        width: int = 390,
        height: int = 470,
        opacity: float = 0.92,
        follow_game: bool = True,
    ) -> Dict[str, Any]:
        """由守护进程自身拉起悬浮窗（继承管理员完整性级别，稳压管理员权限游戏窗口之上）。"""
        with self._overlay_lock:
            cur = get_overlay_status()
            if cur.get("running"):
                return {"ok": True, "already_running": True, "overlay": cur}
            if not force:
                if not self.auto_overlay or self._overlay_manually_closed:
                    return {"ok": True, "skipped": True, "reason": "overlay_disabled", "overlay": cur}
                now = time.monotonic()
                if now - self._last_overlay_ensure_ts < 5.0:
                    return {"ok": True, "skipped": True, "reason": "throttled", "overlay": cur}
                self._last_overlay_ensure_ts = now
                try:
                    from core.infra.game_window import find_game_window

                    hwnd, _title = find_game_window(require_visible=True, require_non_minimized=False)
                except Exception:
                    hwnd = None
                if not hwnd:
                    return {"ok": True, "skipped": True, "reason": "game_not_running", "overlay": cur}
            else:
                self._overlay_manually_closed = False

            res = spawn_overlay_background(
                host=self.host,
                port=self.bound_port,
                width=width,
                height=height,
                opacity=opacity,
                follow_game=follow_game,
            )
            if res.get("ok"):
                self._overlay_spawned_by_server = True
            return res

    @property
    def bound_port(self) -> int:
        if self._httpd is not None:
            return int(self._httpd.server_address[1])
        return self.port

    def _make_handler(self):
        server_ref = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                logger.debug("HTTP %s - " + format, self.address_string(), *args)

            def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)
                try:
                    self.wfile.flush()
                except Exception:
                    pass

            def _read_json(self) -> Dict[str, Any]:
                raw_len = int(self.headers.get("Content-Length") or "0")
                if raw_len <= 0:
                    return {}
                raw = self.rfile.read(raw_len)
                if not raw:
                    return {}
                data = json.loads(raw.decode("utf-8"))
                return data if isinstance(data, dict) else {}

            def do_GET(self) -> None:
                parsed = urllib.parse.urlsplit(self.path)
                path = parsed.path.rstrip("/")
                if path in ("", "/health", "/status"):
                    qs = urllib.parse.parse_qs(parsed.query)
                    want_lite = str((qs.get("lite") or ["0"])[0]).strip().lower() in ("1", "true", "yes")
                    if want_lite:
                        st = server_ref.bridge.status(lite=True)
                        st["daemon"] = {"running": True}
                        self._send_json(200, st)
                        return
                    st = server_ref.bridge.status()
                    st["daemon"] = {
                        "running": True,
                        "host": server_ref.host,
                        "port": server_ref.bound_port,
                        "pid": os.getpid(),
                    }
                    st["overlay"] = get_overlay_status()
                    self._send_json(200, st)
                    return
                if path == "/overlay/feed":
                    qs = urllib.parse.parse_qs(parsed.query)
                    try:
                        since = int((qs.get("since") or ["0"])[0])
                    except Exception:
                        since = 0
                    self._send_json(200, server_ref.overlay_feed.snapshot(since=since))
                    return
                self._send_json(404, {"ok": False, "error": f"Unknown endpoint: {self.path}"})

            def do_POST(self) -> None:
                path = urllib.parse.urlsplit(self.path).path.rstrip("/")
                try:
                    body = self._read_json()
                except Exception as exc:
                    self._send_json(400, {"ok": False, "error": f"Invalid JSON body: {exc}"})
                    return

                try:
                    if path == "/observe":
                        res = server_ref.bridge.observe(
                            image_path=body.get("image_path") or body.get("image"),
                            run_ocr=bool(body.get("run_ocr", True)),
                            save_annotated=body.get("save_annotated"),
                            with_hints=bool(body.get("with_hints", False)),
                            compact=bool(body.get("compact", True)),
                            lite=bool(body.get("lite", False)),
                            fields=body.get("fields"),
                            diagnostics=bool(body.get("diagnostics", False)),
                        )
                        if isinstance(res, dict) and res.get("ok"):
                            server_ref.overlay_feed.update_hud(
                                {
                                    **res,
                                    "admin": bool(is_admin()),
                                    "dry_run": bool(server_ref.bridge.dry_run),
                                }
                            )
                            if server_ref.auto_overlay and not body.get("image_path") and not body.get("image"):
                                threading.Thread(
                                    target=server_ref.ensure_overlay_for_game,
                                    kwargs={"force": False},
                                    daemon=True,
                                ).start()
                        self._send_json(200, res)
                        return

                    if path == "/act":
                        act = str(body.get("action") or body.get("action_type") or "").strip()
                        params = body.get("params") if isinstance(body.get("params"), dict) else {
                            k: v for k, v in body.items()
                            if k not in (
                                "action", "action_type", "dry_run",
                                "observe_after", "observe_delay_s",
                                "observe_with_hints", "observe_compact", "observe_fields",
                                "thought", "thinking", "next_plan", "plan", "output",
                            )
                        }
                        # 若 Agent 在动作中附带了思考链/下一步思路，先推送到悬浮窗再执行键鼠动作
                        t_msg = str(body.get("thinking") or body.get("thought") or "").strip()
                        p_msg = str(body.get("next_plan") or body.get("plan") or "").strip()
                        o_msg = str(body.get("output") or "").strip()
                        if t_msg or p_msg or o_msg:
                            server_ref.overlay_feed.push(
                                thinking=t_msg,
                                next_plan=p_msg,
                                output=o_msg,
                                action=act,
                                kind="thought",
                            )
                        if server_ref.auto_overlay:
                            threading.Thread(
                                target=server_ref.ensure_overlay_for_game,
                                kwargs={"force": False},
                                daemon=True,
                            ).start()

                        res = server_ref.bridge.execute(
                            act,
                            params,
                            dry_run=body.get("dry_run"),
                            observe_after=bool(body.get("observe_after", False)),
                            observe_delay_s=float(body.get("observe_delay_s", 0.25)),
                            observe_with_hints=bool(body.get("observe_with_hints", False)),
                            observe_compact=bool(body.get("observe_compact", True)),
                            observe_fields=body.get("observe_fields"),
                        )
                        if isinstance(res, dict):
                            summary_msg = str(res.get("message") or act).strip()
                            if res.get("reason") and not res.get("ok"):
                                summary_msg = f"{act} ({res.get('reason')})"
                            server_ref.overlay_feed.push(
                                action=summary_msg,
                                kind="action",
                                ok=bool(res.get("ok", False)),
                                dry_run=bool(res.get("dry_run", False)),
                            )
                            obs_after = res.get("observation")
                            if isinstance(obs_after, dict) and obs_after.get("ok"):
                                server_ref.overlay_feed.update_hud(
                                    {
                                        **obs_after,
                                        "admin": bool(is_admin()),
                                        "dry_run": bool(server_ref.bridge.dry_run),
                                    }
                                )
                        self._send_json(200, res)
                        return

                    if path in ("/overlay/push", "/thought"):
                        if server_ref.auto_overlay:
                            threading.Thread(
                                target=server_ref.ensure_overlay_for_game,
                                kwargs={"force": False},
                                daemon=True,
                            ).start()
                        push_res = server_ref.overlay_feed.push(
                            thinking=str(body.get("thinking") or body.get("thought") or ""),
                            next_plan=str(body.get("next_plan") or body.get("plan") or ""),
                            output=str(body.get("output") or body.get("message") or ""),
                            action=str(body.get("action") or ""),
                            kind=str(body.get("kind") or ""),
                            ok=body.get("ok"),
                            dry_run=body.get("dry_run"),
                        )
                        push_res["overlay"] = get_overlay_status()
                        self._send_json(200, push_res)
                        return

                    if path == "/overlay/ensure":
                        res = server_ref.ensure_overlay_for_game(
                            force=bool(body.get("force", True)),
                            width=int(body.get("width") or 390),
                            height=int(body.get("height") or 470),
                            opacity=float(body.get("opacity") or 0.92),
                            follow_game=bool(body.get("follow_game", True)),
                        )
                        self._send_json(200, res)
                        return

                    if path == "/overlay/close":
                        server_ref._overlay_manually_closed = True
                        res = stop_overlay_process()
                        self._send_json(200, res)
                        return

                    if path == "/overlay/clear":
                        self._send_json(200, server_ref.overlay_feed.clear())
                        return

                    if path == "/query":
                        res = server_ref.bridge.query(
                            str(body.get("kind") or "summary"),
                            name=str(body.get("name") or ""),
                            bond=str(body.get("bond") or ""),
                            limit=int(body.get("limit") or 10),
                        )
                        self._send_json(200, res)
                        return

                    if path == "/coach":
                        cmd = str(body.get("command") or "poll").strip()
                        params = (
                            body.get("params")
                            if isinstance(body.get("params"), dict)
                            else {k: v for k, v in body.items() if k != "command"}
                        )
                        res = server_ref.bridge.coach(cmd, params)
                        if isinstance(res, dict) and res.get("ok") and cmd.lower().replace("-", "_") == "guide":
                            g = res.get("guidance") or {}
                            pc = str(g.get("primary_carry") or "")
                            mb = str(g.get("main_bond") or "")
                            rsn = str(g.get("reasoning") or "")
                            plan_txt = " | ".join(x for x in (f"主C:{pc}" if pc else "", f"主羁绊:{mb}" if mb else "") if x)
                            if plan_txt or rsn:
                                server_ref.overlay_feed.push(
                                    thinking=rsn,
                                    next_plan=plan_txt or "LLM 教练指令已更新",
                                    output=f"[Coach] {plan_txt}",
                                    action="coach_guide",
                                    kind="thought",
                                )
                        self._send_json(200, res)
                        return

                    if path == "/config":
                        res = server_ref.bridge.configure(
                            dry_run=body.get("dry_run"),
                            require_foreground=body.get("require_foreground"),
                            click_mode=body.get("click_mode"),
                            capture_mode=body.get("capture_mode"),
                            capture_fps=body.get("capture_fps"),
                            capture_min_interval_s=body.get("capture_min_interval_s"),
                        )
                        self._send_json(200, res)
                        return

                    if path == "/shutdown":
                        self._send_json(200, {"ok": True, "message": "daemon shutting down"})
                        server_ref._shutdown_requested.set()

                        def _deferred_stop() -> None:
                            time.sleep(0.05)
                            server_ref.stop()

                        threading.Thread(target=_deferred_stop, daemon=True).start()
                        return

                    self._send_json(404, {"ok": False, "error": f"Unknown endpoint: {self.path}"})
                except Exception as exc:
                    self._send_json(500, {"ok": False, "error": f"Server error: {exc}"})

        return _Handler

    def start(self, *, blocking: bool = False) -> Tuple[str, int]:
        if self._httpd is not None:
            return self.host, self.bound_port
        self._httpd = _ExclusiveThreadingHTTPServer((self.host, self.port), self._make_handler())
        self._httpd.daemon_threads = True
        actual_port = int(self._httpd.server_address[1])
        if self.write_state_file:
            write_daemon_state(self.host, actual_port, os.getpid(), self.bridge.dry_run)
        if self.auto_overlay:
            threading.Thread(
                target=self.ensure_overlay_for_game,
                kwargs={"force": False},
                daemon=True,
                name="CWOverlayAutoEnsure",
            ).start()
        if blocking:
            try:
                self._httpd.serve_forever(poll_interval=0.25)
            finally:
                self.stop()
            return self.host, actual_port
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            kwargs={"poll_interval": 0.2},
            daemon=True,
            name="CWBridgeDaemon",
        )
        self._thread.start()
        return self.host, actual_port

    def stop(self) -> None:
        httpd = self._httpd
        self._httpd = None
        if httpd is not None:
            try:
                httpd.shutdown()
            except Exception:
                pass
            try:
                httpd.server_close()
            except Exception:
                pass
        if self.write_state_file:
            clear_daemon_state(expected_pid=os.getpid())
        if self._overlay_spawned_by_server or self.auto_overlay:
            try:
                stop_overlay_process()
            except Exception:
                pass
            self._overlay_spawned_by_server = False
        try:
            self.bridge.close()
        except Exception:
            pass


class BridgeHttpClient:
    """CLI 与常驻守护进程之间的极简零依赖 HTTP 客户端。"""

    def __init__(
        self,
        host: str = DEFAULT_DAEMON_HOST,
        port: int = DEFAULT_DAEMON_PORT,
        timeout_s: float = 30.0,
    ) -> None:
        self.host = host
        self.port = int(port)
        self.timeout_s = float(timeout_s)

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def health(self, timeout_s: float = 1.5, *, lite: bool = False) -> Optional[Dict[str, Any]]:
        try:
            suffix = "/health?lite=1" if lite else "/health"
            req = urllib.request.Request(f"{self.base_url}{suffix}", method="GET")
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception:
            return None

    def post(self, endpoint: str, payload: Optional[Dict[str, Any]] = None, timeout_s: Optional[float] = None) -> Dict[str, Any]:
        data = json.dumps(payload or {}, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}{endpoint}",
            data=data,
            headers={"Content-Type": "application/json; charset=utf-8"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=float(timeout_s or self.timeout_s)) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raw = b""
            try:
                raw = exc.read()
            except Exception:
                pass
            if raw:
                try:
                    parsed = json.loads(raw.decode("utf-8"))
                    if isinstance(parsed, dict):
                        parsed.setdefault("ok", False)
                        parsed.setdefault("http_status", int(exc.code))
                        return parsed
                except Exception:
                    pass
            return {
                "ok": False,
                "error": f"HTTP {exc.code}: {exc.reason}",
                "http_status": int(exc.code),
                "reason": "http_error",
            }
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            return {
                "ok": False,
                "error": f"无法连接本地守护进程 ({self.host}:{self.port}): {exc}",
                "reason": "connection_error",
            }


def stop_daemon_gracefully(
    *,
    host: str = DEFAULT_DAEMON_HOST,
    port: int = DEFAULT_DAEMON_PORT,
    wait_stop_s: float = 4.0,
) -> Dict[str, Any]:
    """优雅关闭常驻守护进程，等待端口释放并清理过期状态文件（幂等）。"""
    client = BridgeHttpClient(host=host, port=port)
    live = client.health(timeout_s=1.0)
    if live is None:
        st = read_daemon_state()
        stale_cleaned = False
        if st and int(st.get("port") or 0) == int(port):
            pid = int(st.get("pid") or 0)
            if not _is_pid_alive(pid):
                clear_daemon_state(expected_pid=pid or None)
                stale_cleaned = True
        return {
            "ok": True,
            "stopped": False,
            "stale_state_cleaned": stale_cleaned,
            "message": f"守护进程未运行 ({host}:{port})",
        }

    detail = client.post("/shutdown", {}, timeout_s=3.0)
    deadline = time.monotonic() + max(0.5, float(wait_stop_s))
    while time.monotonic() < deadline:
        if client.health(timeout_s=0.35) is None:
            return {"ok": True, "stopped": True, "detail": detail}
        time.sleep(0.12)

    return {
        "ok": True,
        "stopped": True,
        "shutdown_pending": True,
        "detail": detail,
        "message": f"已发送关闭指令，但端口 {host}:{port} 在 {wait_stop_s:.1f}s 内尚未完全释放",
    }


def _launch_elevated_uac(
    python_exe: str,
    args: List[str],
    cwd: str,
    *,
    show_window: bool = False,
) -> Tuple[bool, int]:
    """通过 Windows 官方 UAC（ShellExecuteW runas）以管理员权限拉起子进程。

    返回 `(launched_ok, shell_execute_code)`。
    Windows 约定返回值 > 32 表示用户已同意 UAC 且进程拉起成功；<= 32 表示用户取消或失败。
    """
    if sys.platform != "win32":
        return False, 0
    params = subprocess.list2cmdline(args)
    shell32 = ctypes.windll.shell32
    shell32.ShellExecuteW.argtypes = [
        wintypes.HWND,
        wintypes.LPCWSTR,
        wintypes.LPCWSTR,
        wintypes.LPCWSTR,
        wintypes.LPCWSTR,
        ctypes.c_int,
    ]
    shell32.ShellExecuteW.restype = wintypes.HINSTANCE
    show_cmd = 1 if show_window else 0  # SW_SHOWNORMAL=1, SW_HIDE=0
    ret = int(shell32.ShellExecuteW(None, "runas", str(python_exe), params, str(cwd), show_cmd) or 0)
    return (ret > 32), ret


def spawn_daemon_background(
    *,
    host: str = DEFAULT_DAEMON_HOST,
    port: int = DEFAULT_DAEMON_PORT,
    dry_run: bool = False,
    require_foreground: bool = True,
    click_mode: Optional[str] = None,
    capture_mode: str = "on_demand",
    capture_fps: float = 2.0,
    capture_min_interval_s: float = 0.35,
    device: Optional[str] = None,
    eager_vision: bool = True,
    elevated: Optional[bool] = None,
    auto_overlay: bool = True,
    wait_ready_s: float = 40.0,
) -> Dict[str, Any]:
    """在后台启动独立常驻视觉+操控守护进程，并等待 /health 就绪。

    权限策略：
    - `elevated=None`（默认）：实机操控模式（`dry_run=False`）自动通过 Windows 官方 UAC 提权为管理员，
      使 Win32 SendInput / WindMouse 能操控管理员权限运行的《崩坏：星穹铁道》，而 Antigravity / DSH
      自身保持普通权限；`dry_run=True` 演练模式默认不触发 UAC。
    - `elevated=True`：强制管理员权限启动；若当前已有普通权限守护进程在运行，则自动优雅停机并无缝升级为管理员进程。
    - `elevated=False`：强制不触发 UAC，以当前权限启动。
    """
    want_elevated = (not dry_run) if elevated is None else bool(elevated)
    client = BridgeHttpClient(host=host, port=port)
    upgraded_from_non_admin = False

    existing = client.health(timeout_s=0.8)
    if existing and existing.get("ok"):
        existing_admin = bool(existing.get("admin", False))
        if sys.platform == "win32" and want_elevated and not existing_admin:
            logger.info("检测到非管理员守护进程，正在优雅关闭并升级为管理员权限实例...")
            try:
                client.post("/shutdown", {}, timeout_s=3.0)
            except Exception:
                pass
            stop_deadline = time.monotonic() + 5.0
            while time.monotonic() < stop_deadline:
                if client.health(timeout_s=0.4) is None:
                    break
                time.sleep(0.2)
            upgraded_from_non_admin = True
        else:
            return {
                "ok": True,
                "already_running": True,
                "admin": existing_admin,
                "status": existing,
            }

    working_root = str(get_project_root())
    log_path = Path(working_root) / "logs" / "cw_bridge_daemon.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    py_args: List[str] = [
        "-X",
        "utf8",
        "-m",
        "core.agent_bridge.cli",
        "--host",
        str(host),
        "--port",
        str(port),
        "daemon",
        "start",
        "--foreground",
        "--log-file",
        str(log_path),
    ]
    if dry_run:
        py_args.append("--dry-run")
    if not require_foreground:
        py_args.append("--no-foreground-guard")
    if click_mode:
        py_args.extend(["--click-mode", str(click_mode)])
    if capture_mode:
        py_args.extend(["--capture-mode", str(capture_mode)])
    if capture_fps is not None:
        py_args.extend(["--capture-fps", str(float(capture_fps))])
    if capture_min_interval_s is not None:
        py_args.extend(["--capture-interval", str(float(capture_min_interval_s))])
    if device:
        py_args.extend(["--device", str(device)])
    if not eager_vision:
        py_args.append("--lazy-vision")
    if not auto_overlay:
        py_args.append("--no-overlay")

    need_uac = (sys.platform == "win32") and want_elevated and (not is_admin())

    if need_uac:
        launched, ret_code = _launch_elevated_uac(sys.executable, py_args, working_root, show_window=False)
        if not launched:
            return {
                "ok": False,
                "uac_cancelled": True,
                "shell_execute_code": ret_code,
                "error": (
                    f"Windows UAC 管理员提权被取消或失败 (code={ret_code})。"
                    "实机操控管理员权限的《崩坏：星穹铁道》需要允许 UAC 弹窗；"
                    "若仅需离线/只读观察或演练，请改用 --dry-run 或 --no-elevate。"
                ),
                "log_file": str(log_path),
            }

        deadline = time.monotonic() + max(5.0, float(wait_ready_s))
        while time.monotonic() < deadline:
            st = client.health(timeout_s=0.8)
            if st and st.get("ok"):
                return {
                    "ok": True,
                    "already_running": False,
                    "elevated_via_uac": True,
                    "upgraded_from_non_admin": upgraded_from_non_admin,
                    "admin": bool(st.get("admin", False)),
                    "pid": (st.get("daemon") or {}).get("pid"),
                    "log_file": str(log_path),
                    "status": st,
                }
            time.sleep(0.35)

        return {
            "ok": False,
            "elevated_via_uac": True,
            "error": f"管理员守护进程等待就绪超时 ({wait_ready_s}s)，请查看日志 {log_path}",
            "log_file": str(log_path),
        }

    cmd = [sys.executable, *py_args]
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONPATH"] = working_root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

    log_f = open(log_path, "ab")

    creationflags = 0
    if sys.platform == "win32":
        creationflags = getattr(subprocess, "DETACHED_PROCESS", 0x00000008) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)

    proc = subprocess.Popen(
        cmd,
        cwd=working_root,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=log_f,
        stderr=log_f,
        creationflags=creationflags,
        close_fds=True,
    )
    log_f.close()

    deadline = time.monotonic() + max(3.0, float(wait_ready_s))
    while time.monotonic() < deadline:
        st = client.health(timeout_s=0.8)
        if st and st.get("ok"):
            return {
                "ok": True,
                "already_running": False,
                "elevated_via_uac": False,
                "upgraded_from_non_admin": upgraded_from_non_admin,
                "admin": bool(st.get("admin", False)),
                "pid": proc.pid,
                "log_file": str(log_path),
                "status": st,
            }
        if proc.poll() is not None:
            return {
                "ok": False,
                "error": f"守护进程启动后提前退出 (exit={proc.returncode})，请查看日志 {log_path}",
                "log_file": str(log_path),
            }
        time.sleep(0.3)

    return {
        "ok": False,
        "error": f"等待守护进程就绪超时 ({wait_ready_s}s)，请查看日志 {log_path}",
        "pid": proc.pid,
        "log_file": str(log_path),
    }


def _is_pid_alive(pid: int) -> bool:
    if not pid or pid <= 0:
        return False
    if sys.platform == "win32":
        try:
            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            STILL_ACTIVE = 259
            kernel32 = ctypes.windll.kernel32
            h = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
            if not h:
                return False
            try:
                code = wintypes.DWORD(0)
                ok = kernel32.GetExitCodeProcess(h, ctypes.byref(code))
                return bool(ok and code.value == STILL_ACTIVE)
            finally:
                kernel32.CloseHandle(h)
        except Exception:
            return False
    try:
        os.kill(int(pid), 0)
        return True
    except Exception:
        return False


def get_overlay_status() -> Dict[str, Any]:
    """查询独立置顶 Agent 思维悬浮窗的运行状态。"""
    p = get_overlay_state_path()
    if not p.is_file():
        return {"running": False}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        pid = int(data.get("pid") or 0)
        if _is_pid_alive(pid):
            return {
                "running": True,
                "pid": pid,
                "host": data.get("host") or DEFAULT_DAEMON_HOST,
                "port": int(data.get("port") or DEFAULT_DAEMON_PORT),
            }
    except Exception:
        pass
    return {"running": False}


def spawn_overlay_background(
    *,
    host: str = DEFAULT_DAEMON_HOST,
    port: int = DEFAULT_DAEMON_PORT,
    width: int = 390,
    height: int = 470,
    opacity: float = 0.92,
    follow_game: bool = True,
) -> Dict[str, Any]:
    """在后台拉起独立置顶 Agent 思维悬浮窗（幂等，避免重复弹窗）。"""
    cur = get_overlay_status()
    if cur.get("running"):
        return {
            "ok": True,
            "already_running": True,
            "overlay": cur,
        }

    working_root = str(get_project_root())
    py_exe = Path(sys.executable)
    if sys.platform == "win32":
        pyw = py_exe.with_name("pythonw.exe")
        launcher_exe = str(pyw if pyw.is_file() else py_exe)
    else:
        launcher_exe = str(py_exe)

    cmd = [
        launcher_exe,
        "-X",
        "utf8",
        "-m",
        "core.agent_bridge.overlay",
        "--host",
        str(host),
        "--port",
        str(port),
        "--width",
        str(int(width)),
        "--height",
        str(int(height)),
        "--opacity",
        str(float(opacity)),
    ]
    if not follow_game:
        cmd.append("--no-follow-game")

    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONPATH"] = working_root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

    log_path = Path(working_root) / "logs" / "cw_agent_overlay.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_f = open(log_path, "ab")

    creationflags = 0
    if sys.platform == "win32":
        creationflags = (
            getattr(subprocess, "DETACHED_PROCESS", 0x00000008)
            | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
        )

    proc = subprocess.Popen(
        cmd,
        cwd=working_root,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=log_f,
        stderr=log_f,
        creationflags=creationflags,
        close_fds=True,
    )
    log_f.close()

    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        st = get_overlay_status()
        if st.get("running"):
            return {
                "ok": True,
                "already_running": False,
                "overlay": st,
                "log_file": str(log_path),
            }
        if proc.poll() is not None:
            return {
                "ok": False,
                "error": f"悬浮窗进程提前退出 (exit={proc.returncode})，请查看日志 {log_path}",
                "log_file": str(log_path),
            }
        time.sleep(0.15)

    return {
        "ok": True,
        "already_running": False,
        "overlay": {"running": True, "pid": proc.pid, "host": host, "port": int(port)},
        "log_file": str(log_path),
    }


def stop_overlay_process() -> Dict[str, Any]:
    """关闭正在运行的独立置顶 Agent 思维悬浮窗。"""
    st = get_overlay_status()
    if not st.get("running"):
        return {"ok": True, "stopped": False, "message": "悬浮窗未运行"}
    pid = int(st.get("pid") or 0)
    try:
        if sys.platform == "win32":
            subprocess.run(
                ["taskkill", "/PID", str(pid), "/T", "/F"],
                capture_output=True,
                timeout=5,
            )
        else:
            os.kill(pid, 15)
        p = get_overlay_state_path()
        p.unlink(missing_ok=True)
        return {"ok": True, "stopped": True, "pid": pid}
    except Exception as exc:
        return {"ok": False, "stopped": False, "pid": pid, "error": str(exc)}


__all__ = [
    "BridgeDaemonServer",
    "BridgeHttpClient",
    "get_daemon_state_path",
    "read_daemon_state",
    "write_daemon_state",
    "clear_daemon_state",
    "spawn_daemon_background",
    "stop_daemon_gracefully",
    "get_overlay_status",
    "spawn_overlay_background",
    "stop_overlay_process",
]
