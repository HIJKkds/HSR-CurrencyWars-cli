# -*- coding: utf-8 -*-
"""
core/infra/local_auth.py - 本地回环服务共享安全中间件（FastAPI :18765 与 Agent Bridge :18766 共用）

设计目标（单一事实源，禁止两端各写一套）：
- 仅接受回环 Host（`127.0.0.1` / `localhost` / `[::1]`，可带端口），放行 TestClient 的 `testserver`；
- 无 `Origin` 头 = 非浏览器本地 CLI/客户端；有 `Origin` 时仅放行 Tauri WebView 与回环来源；
- 拒绝跨源 / 非法 Origin 的写请求，以及可被 `no-cors` 表单伪造的 `text/plain` POST（CSRF 简单请求特征）；
- Bearer / `X-CW-Token` 令牌以 `hmac.compare_digest` 恒定时间比对，避免时序侧信道。
"""
from __future__ import annotations

import hmac
import re
import secrets
from typing import Iterable, Optional, Sequence

__all__ = [
    "TOKEN_BYTES",
    "SAFE_WRITE_METHODS",
    "generate_session_token",
    "extract_bearer_token",
    "is_allowed_host",
    "is_allowed_origin",
    "is_csrf_simple_post",
    "verify_bearer_token",
]

#: 会话令牌熵（字节）。32 字节 = 256 bit，十六进制编码后 64 字符。
TOKEN_BYTES = 32

#: 需要写权限校验的 HTTP 方法。
SAFE_WRITE_METHODS: Sequence[str] = ("POST", "PUT", "PATCH", "DELETE")

_LOOPBACK_HOST_RE = re.compile(
    r"^(?:(?:127\.0\.0\.1|localhost)(?::\d{1,5})?|\[::1\](?::\d{1,5})?|testserver(?::\d{1,5})?)$",
    re.IGNORECASE,
)

_ALLOWED_ORIGIN_RE = re.compile(
    r"^(?:"
    r"tauri://localhost"
    r"|https?://(?:tauri\.localhost|127\.0\.0\.1|localhost)(?::\d{1,5})?"
    r")$",
    re.IGNORECASE,
)

#: 浏览器可在「无预检」情况下直接发出的简单 Content-Type（`no-cors` 表单攻击向量）。
_SIMPLE_CONTENT_TYPES = frozenset({"", "text/plain", "application/x-www-form-urlencoded", "multipart/form-data"})


def generate_session_token() -> str:
    """生成 32 字节密码学安全随机会话令牌（64 位十六进制字符串）。"""
    return secrets.token_hex(TOKEN_BYTES)


def extract_bearer_token(auth_header: Optional[str]) -> Optional[str]:
    """从 `Authorization: Bearer <tok>` 头中提取令牌；非法/缺失返回 None。"""
    if not auth_header:
        return None
    raw = str(auth_header).strip()
    prefix, sep, rest = raw.partition(" ")
    if not sep or prefix.lower() != "bearer":
        return None
    token = rest.strip()
    return token or None


def _normalize_origin(origin_header: Optional[str]) -> Optional[str]:
    if origin_header is None:
        return None
    return str(origin_header).strip()


def is_allowed_host(host_header: Optional[str]) -> bool:
    """仅放行回环 Host（可带端口）与测试客户端 `testserver`；空 Host 一律拒绝。"""
    host = str(host_header or "").strip()
    if not host:
        return False
    return bool(_LOOPBACK_HOST_RE.match(host))


def is_allowed_origin(origin_header: Optional[str]) -> bool:
    """校验 `Origin`。

    - 无 `Origin` 头（None 或空串）：非浏览器 CLI / 本地客户端，允许；
    - `Origin: null`（沙箱 iframe / opaque origin）：拒绝；
    - 其余仅放行 `tauri://localhost`、`http(s)://tauri.localhost`、
      `http(s)://127.0.0.1[:port]`、`http(s)://localhost[:port]`。
    """
    origin = _normalize_origin(origin_header)
    if origin is None or origin == "":
        return True
    if origin.lower() == "null":
        return False
    return bool(_ALLOWED_ORIGIN_RE.match(origin))


def is_csrf_simple_post(
    method: Optional[str],
    content_type: Optional[str],
    origin: Optional[str],
) -> bool:
    """判断是否为「必须拒绝」的 CSRF 简单写请求。

    返回 True 表示该请求带有跨源攻击特征，调用方应立即以 403 拒绝：

    1. 非写方法（GET/HEAD/OPTIONS/TRACE）永远返回 False（无副作用）；
    2. 携带非法/不可信 `Origin` 的写请求返回 True（跨源写）；
    3. 有 `Origin` 且方法为 POST 但 `Content-Type` 为 `text/plain` 或缺失时返回 True
       —— 浏览器可无预检直接发出的 `no-cors` 表单特征，本服务只接受 JSON；
    4. 无 `Origin` 头（本地 CLI）返回 False。
    """
    verb = str(method or "").upper()
    if verb not in SAFE_WRITE_METHODS:
        return False

    origin_norm = _normalize_origin(origin)
    if origin_norm is None or origin_norm == "":
        return False
    if not is_allowed_origin(origin_norm):
        return True

    base_type = str(content_type or "").split(";")[0].strip().lower()
    if verb == "POST" and base_type in _SIMPLE_CONTENT_TYPES:
        return True
    return False


def _token_candidates(
    auth_header: Optional[str],
    x_cw_token: Optional[str],
    extra_tokens: Optional[Iterable[Optional[str]]] = None,
) -> list:
    candidates = []
    bearer = extract_bearer_token(auth_header)
    if bearer:
        candidates.append(bearer)
    if x_cw_token:
        tok = str(x_cw_token).strip()
        if tok:
            candidates.append(tok)
    for extra in extra_tokens or ():
        if extra:
            tok = str(extra).strip()
            if tok:
                candidates.append(tok)
    return candidates


def verify_bearer_token(
    expected_token: Optional[str],
    auth_header: Optional[str],
    x_cw_token: Optional[str] = None,
) -> bool:
    """恒定时间校验 Bearer / `X-CW-Token` 令牌。

    - `expected_token` 为空 = 未启用鉴权，直接放行（向后兼容纯内存单测）；
    - 任一候选令牌与期望令牌相等即通过（兼容两种请求头 + query `token`）；
    - 一律使用 `hmac.compare_digest`（bytes 形式，兼容非 ASCII 攻击载荷不抛异常）。
    """
    if not expected_token:
        return True
    expected_bytes = str(expected_token).encode("utf-8")
    for candidate in _token_candidates(auth_header, x_cw_token):
        try:
            if hmac.compare_digest(candidate.encode("utf-8"), expected_bytes):
                return True
        except (TypeError, ValueError):
            continue
    return False
