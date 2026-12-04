# -*- coding: utf-8 -*-
"""daemon.py - Agent Bridge 后端发现与本地 HTTP 客户端（唯一生产托管：桌面端 18765 统一后端）。

旧独立 18766 守护进程（BridgeDaemonServer / 单实例租约 / PyQt6 悬浮窗拉起）已彻底下线：
桌面端 CurrencyWarDesktop 托管 FastAPI 统一后端（/api/v1/agent/*）与 Tauri 悬浮窗。
本模块只保留：状态文件读写、/health 探测、统一后端发现与零依赖回环 HTTP 客户端。
"""
from __future__ import annotations

import ctypes, json, os, socket, sys, time, urllib.error, urllib.request
from ctypes import wintypes
from pathlib import Path
from typing import Any, Dict, List, Optional

from core.agent_bridge.protocol import ( BRIDGE_IMPL,
    CONTRACT_VERSION, DEFAULT_DAEMON_HOST,
    DEFAULT_DAEMON_PORT, UNIFIED_AGENT_PREFIX,
    UNIFIED_API_HOST, UNIFIED_API_PORT,
    get_contract_digest, read_unified_api_state,
)
from core.infra.atomic_io import atomic_write_json
from core.infra.config import get_project_root

logger = None  # 兼容旧引用（logging.getLogger 在 cli 侧统一配置）


def get_daemon_state_path() -> Path:
    return Path(get_project_root()) / "logs" / "cw_bridge_daemon.json"


def read_daemon_state() -> Optional[Dict[str, Any]]:
    """读取旧守护进程状态文件（legacy 兼容）；缺失/损坏返回 None。"""
    try:
        p = get_daemon_state_path()
        data = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def write_daemon_state(host: str, port: int, pid: int, dry_run: bool, *, token: Optional[str] = None,
                       boot_id: Optional[str] = None, impl: str = BRIDGE_IMPL) -> None:
    """写入归属明确的状态文件（含会话 token，供 CLI/DSH 插件自动鉴权）。"""
    payload: Dict[str, Any] = { "host": host, "port": int(port), "pid": int(pid), "dry_run": bool(dry_run),
        "started_at": time.time(), "impl": str(impl), "boot_id": str(boot_id or ""),
        "contract_version": CONTRACT_VERSION, "contract_digest": get_contract_digest(), }
    if token:
        payload["token"] = str(token)
    atomic_write_json(get_daemon_state_path(), payload)


def clear_daemon_state(expected_pid: Optional[int] = None) -> None:
    """清理状态文件；expected_pid 不匹配时不动（避免误删他人状态）。"""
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


class BridgeHttpClient:
    """CLI 与后端之间的极简零依赖 HTTP 客户端（强制绕过系统代理直连本地回环）。"""

    _LOOPBACK_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def __init__(self, host: str = DEFAULT_DAEMON_HOST, port: int = DEFAULT_DAEMON_PORT,
                 timeout_s: float = 30.0, token: Optional[str] = None, api_prefix: str = "") -> None:
        self.host = host
        self.port = int(port)
        self.timeout_s = float(timeout_s)
        self.token = str(token).strip() if token else None
        self.api_prefix = str(api_prefix or "").strip()  # 统一后端前缀，如 "/api/v1/agent"

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def map_endpoint(self, endpoint: str) -> str:
        """把原生端点映射到统一后端前缀（保持查询串原样）。"""
        ep = str(endpoint or "")
        if not self.api_prefix:
            return ep
        path, sep, query = ep.partition("?")
        mapped = path if path.startswith(self.api_prefix) else self.api_prefix.rstrip("/") + "/" + path.lstrip("/")
        return mapped + (sep + query if sep else "")

    def _auth_token(self) -> Optional[str]:
        """显式 token 优先；否则按端口读统一后端/旧守护进程状态文件，最后读 CW_API_TOKEN。"""
        if self.token:
            return self.token
        for state in (read_unified_api_state(), read_daemon_state()):
            if not state:
                continue
            try:
                if int(state.get("port") or 0) != int(self.port):
                    continue
            except (TypeError, ValueError):
                continue
            token = str(state.get("token") or "").strip()
            if token:
                return token
        return str(os.environ.get("CW_API_TOKEN", "") or "").strip() or None

    def _headers(self, extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
        headers = dict(extra or {})
        token = self._auth_token()
        if token:
            headers.setdefault("Authorization", f"Bearer {token}")
            headers.setdefault("X-CW-Token", token)
        return headers

    def _request(self, endpoint: str, *, method: str = "GET", payload: Optional[Dict[str, Any]] = None, timeout_s: Optional[float] = None) -> Optional[Any]:
        """统一请求出口：GET/POST 共用前缀映射、鉴权与超时（异常一律返回 None）。"""
        data = None
        headers = self._headers()
        if payload is not None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json; charset=utf-8"
        req = urllib.request.Request( f"{self.base_url}{self.map_endpoint(endpoint)}", data=data, headers=headers, method=method
        )
        with self._LOOPBACK_OPENER.open(req, timeout=float(timeout_s or self.timeout_s)) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def health(self, timeout_s: float = 1.5, *, lite: bool = False) -> Optional[Dict[str, Any]]:
        try:
            return self._request("/health?lite=1" if lite else "/health", timeout_s=timeout_s)
        except Exception:
            return None

    def get(self, endpoint: str, timeout_s: Optional[float] = None) -> Optional[Any]:
        """GET 请求（供 overlay feed 等只读端点复用统一前缀/鉴权）。"""
        try:
            return self._request(endpoint, timeout_s=timeout_s)
        except Exception:
            return None

    def post(self, endpoint: str, payload: Optional[Dict[str, Any]] = None, timeout_s: Optional[float] = None) -> Dict[str, Any]:
        try:
            res = self._request(endpoint, method="POST", payload=payload or {}, timeout_s=timeout_s)
            return res if isinstance(res, dict) else {"ok": True, "result": res}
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
            return {"ok": False, "error": f"HTTP {exc.code}: {exc.reason}", "http_status": int(exc.code), "reason": "http_error"}
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            return {"ok": False, "reason": "connection_error", "error": f"无法连接本地后端 ({self.host}:{self.port}): {exc}"}


def _is_pid_alive(pid: int) -> bool:
    if not pid or pid <= 0:
        return False
    if sys.platform == "win32":
        try:
            PROCESS_QUERY_LIMITED_INFORMATION, STILL_ACTIVE = 0x1000, 259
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


def probe_daemon_state(host: str = DEFAULT_DAEMON_HOST, port: int = DEFAULT_DAEMON_PORT, *, health_timeout_s: float = 0.6) -> Dict[str, Any]:
    """探测后端可用性，明确区分 running / busy / absent（busy 时禁止静默降级为进程内注入）。"""
    host_s, port_i = str(host or DEFAULT_DAEMON_HOST), int(port)
    if BridgeHttpClient(host=host_s, port=port_i).health(timeout_s=health_timeout_s) is not None:
        return {"status": "running", "host": host_s, "port": port_i}
    state = read_daemon_state() or {}
    pid = int(state.get("pid") or 0)
    try:
        with socket.create_connection((host_s, port_i), timeout=0.3):
            tcp_open = True
    except OSError:
        tcp_open = False
    if tcp_open or (int(state.get("port") or 0) == port_i and pid and _is_pid_alive(pid)):
        return {"status": "busy", "host": host_s, "port": port_i, "pid": pid or None, "tcp_open": tcp_open, "state_file": state or None}
    return {"status": "absent", "host": host_s, "port": port_i, "state_file": state or None}


#: 统一后端只读探活端点（桌面端 FastAPI 的 /api/v1/system/health 免鉴权，便于零配置发现）。
UNIFIED_HEALTH_PATH = "/api/v1/system/health"


def _backend_token(port: int) -> Optional[str]:
    """按端口解析会话 token：状态文件（统一后端/旧守护进程）优先，其次 CW_API_TOKEN。"""
    return BridgeHttpClient(port=port)._auth_token()


def _backend(mode: str, host: str, port: int, *, reachable: bool = True, token: Optional[str] = None) -> Dict[str, Any]:
    is_unified = (mode == "unified_api") or (int(port) == UNIFIED_API_PORT)
    return { "mode": mode, "host": str(host), "port": int(port),
        "api_prefix": UNIFIED_AGENT_PREFIX if is_unified else "", "token": token if token is not None else _backend_token(int(port)),
        "base_url": f"http://{host}:{int(port)}", "reachable": bool(reachable), }


def probe_unified_api(host: str = UNIFIED_API_HOST, port: int = UNIFIED_API_PORT, *, timeout_s: float = 0.6) -> bool:
    """探测桌面端统一后端是否在线（走免鉴权的 /api/v1/system/health，零配置即可发现）。"""
    try:
        req = urllib.request.Request( f"http://{host}:{int(port)}{UNIFIED_HEALTH_PATH}",
            headers={"Accept": "application/json"}, method="GET", )
        with BridgeHttpClient._LOOPBACK_OPENER.open(req, timeout=timeout_s) as resp:
            if int(getattr(resp, "status", 0) or 0) != 200:
                return False
            data = json.loads(resp.read().decode("utf-8"))
            return bool(isinstance(data, dict) and data.get("ok"))
    except Exception:
        return False


def probe_legacy_daemon(host: str = DEFAULT_DAEMON_HOST, port: int = DEFAULT_DAEMON_PORT, *, timeout_s: float = 0.6) -> bool:
    """探测旧独立 Agent Bridge 守护进程（原生 /health 端点，仅 legacy 兼容）。"""
    try:
        st = BridgeHttpClient(host=host, port=port).health(timeout_s=timeout_s)
        return bool(st and st.get("ok"))
    except Exception:
        return False


def _candidate_ports(state: Optional[Dict[str, Any]], default: int) -> List[int]:
    try:
        recorded = int((state or {}).get("port") or 0)
    except (TypeError, ValueError):
        recorded = 0
    out: List[int] = []
    for cand in (recorded, default):
        if cand > 0 and cand not in out:
            out.append(cand)
    return out


def resolve_active_backend(host: Optional[str] = None, port: Optional[int] = None) -> Dict[str, Any]:
    """解析当前应连接的 Agent Bridge 后端（桌面端统一后端优先，legacy 仅兜底）。

    1. 未显式指定端口：优先探测 127.0.0.1:18765 统一后端（/api/v1/agent/*）；
    2. 其次探测状态文件记录的统一后端端口（非默认端口部署）；
    3. 再兜底探测旧独立守护进程（18766 或状态文件端口），仅用于 legacy 兼容；
    4. 显式指定端口时只探测该端口。
    """
    h = str(host or UNIFIED_API_HOST)
    if port is not None:
        p = int(port)
        if probe_unified_api(h, p):
            return _backend("unified_api", h, p)
        if probe_legacy_daemon(h, p):
            return _backend("legacy_daemon", h, p)
        return _backend("unified_api" if p == UNIFIED_API_PORT else "absent", h, p, reachable=False)
    for cand in _candidate_ports(read_unified_api_state(), UNIFIED_API_PORT):
        if probe_unified_api(h, cand):
            return _backend("unified_api", h, cand)
    for cand in _candidate_ports(read_daemon_state(), DEFAULT_DAEMON_PORT):
        if probe_legacy_daemon(h, cand):
            return _backend("legacy_daemon", h, cand)
    return _backend("absent", h, UNIFIED_API_PORT, reachable=False)


def make_backend_client(backend: Dict[str, Any], *, timeout_s: float = 30.0) -> BridgeHttpClient:
    """按 resolve_active_backend 的结果构造带前缀与 token 的 HTTP 客户端。"""
    info = backend or {}
    return BridgeHttpClient( host=str(info.get("host") or UNIFIED_API_HOST),
        port=int(info.get("port") or UNIFIED_API_PORT), timeout_s=timeout_s,
        token=info.get("token"), api_prefix=str(info.get("api_prefix") or ""),
    )


__all__ = [ "BridgeHttpClient", "get_daemon_state_path", "read_daemon_state", "write_daemon_state",
    "clear_daemon_state", "probe_daemon_state", "UNIFIED_HEALTH_PATH", "probe_unified_api",
    "probe_legacy_daemon", "resolve_active_backend", "make_backend_client", ]
