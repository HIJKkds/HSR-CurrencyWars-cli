# -*- coding: utf-8 -*-
"""
core/agent_bridge/overlay.py - 货币战争独立置顶悬浮窗（展示 Agent 思考链、下一步思路与输出）

核心工程特性：
1. 始终置顶于《崩坏：星穹铁道》窗口之上（WS_EX_TOPMOST + 轻柔定时置顶维护）；
2. 绝对不抢占游戏焦点（WS_EX_NOACTIVATE + Qt.WindowDoesNotAcceptFocus + WA_ShowWithoutActivating），
   确保 require_foreground 守护与 Win32 SendInput 零冲突；
3. 对截屏/视觉识别完全隐身（SetWindowDisplayAffinity WDA_EXCLUDEFROMCAPTURE = 0x11），
   玩家肉眼清晰可见，但 YOLO / ArcFace / PaddleOCR 永远不会被悬浮窗遮挡；
4. 支持一键鼠标穿透（WS_EX_TRANSPARENT + 全局热键 Ctrl+Shift+T 随时切换）、折叠为单行思路条、
   透明度循环、自由拖动与边缘缩放；
5. 双通道实时拉取：优先从本地守护进程 `GET /overlay/feed` 轮询，守护进程未启动时自动兜底读取
   `logs/cw_overlay_feed.json`。
"""
from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes
import html
import json
import os
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.agent_bridge.overlay_feed import (
    get_overlay_feed_path,
    get_overlay_state_path,
    read_file_feed_snapshot,
)
from core.agent_bridge.protocol import DEFAULT_DAEMON_HOST, DEFAULT_DAEMON_PORT
from core.infra.game_window import find_game_client_rect, find_game_window

# Win32 constants
GWL_EXSTYLE = -20
WS_EX_TRANSPARENT = 0x00000020
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_TOPMOST = 0x00000008
WS_EX_NOACTIVATE = 0x08000000
HWND_TOPMOST = -1
SWP_NOSIZE = 0x0001
SWP_NOMOVE = 0x0002
SWP_NOACTIVATE = 0x0010
SWP_FRAMECHANGED = 0x0020
WDA_EXCLUDEFROMCAPTURE = 0x00000011

WM_HOTKEY = 0x0312
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
VK_T = 0x54
HOTKEY_ID_CLICKTHROUGH = 0x4357  # 'CW'


def _find_star_rail_client_rect() -> Optional[Tuple[int, int, int, int]]:
    """探测《崩坏：星穹铁道》窗口客户区屏幕坐标 (left, top, width, height)。"""
    return find_game_client_rect(min_width=300, min_height=200)


def _probe_game_window_state(own_hwnd: int = 0) -> Dict[str, Any]:
    """轻量探测游戏窗口是否存活、是否最小化、是否处于前台，驱动悬浮窗随游戏显隐与退出。"""
    hwnd, _title = find_game_window(require_visible=True, require_non_minimized=False)
    if not hwnd:
        return {"found": False, "hwnd": None, "rect": None, "minimized": False, "foreground": False}
    minimized = False
    fg = False
    if sys.platform == "win32":
        try:
            u32 = ctypes.windll.user32
            minimized = bool(u32.IsIconic(int(hwnd)))
            fg_hwnd = int(u32.GetForegroundWindow() or 0)
            fg = (fg_hwnd == int(hwnd)) or (own_hwnd > 0 and fg_hwnd == int(own_hwnd))
        except Exception:
            pass
    else:
        fg = True
    rect = None if minimized else find_game_client_rect(min_width=300, min_height=200)
    return {
        "found": True,
        "hwnd": int(hwnd),
        "rect": rect,
        "minimized": minimized,
        "foreground": fg,
    }


def _apply_win32_overlay_styles(
    hwnd: int,
    *,
    click_through: bool = False,
    exclude_from_capture: bool = True,
) -> Dict[str, bool]:
    """应用不抢焦点、置顶、可选鼠标穿透与防截屏遮挡的 Win32 扩展样式。"""
    result = {"styled": False, "capture_excluded": False}
    if sys.platform != "win32" or not hwnd:
        return result
    try:
        user32 = ctypes.windll.user32
        get_wl = getattr(user32, "GetWindowLongPtrW", user32.GetWindowLongW)
        set_wl = getattr(user32, "SetWindowLongPtrW", user32.SetWindowLongW)
        ex_style = int(get_wl(hwnd, GWL_EXSTYLE))
        ex_style |= WS_EX_TOPMOST | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW
        if click_through:
            ex_style |= WS_EX_TRANSPARENT
        else:
            ex_style &= ~WS_EX_TRANSPARENT
        set_wl(hwnd, GWL_EXSTYLE, ex_style)
        user32.SetWindowPos(
            hwnd,
            HWND_TOPMOST,
            0,
            0,
            0,
            0,
            SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_FRAMECHANGED,
        )
        result["styled"] = True
    except Exception:
        pass

    if exclude_from_capture:
        try:
            ok = int(ctypes.windll.user32.SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE))
            result["capture_excluded"] = bool(ok)
        except Exception:
            result["capture_excluded"] = False
    return result


def _reinforce_topmost(hwnd: int) -> None:
    if sys.platform != "win32" or not hwnd:
        return
    try:
        ctypes.windll.user32.SetWindowPos(
            hwnd,
            HWND_TOPMOST,
            0,
            0,
            0,
            0,
            SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE,
        )
    except Exception:
        pass


def _write_overlay_state(host: str, port: int, pid: int) -> None:
    from core.infra.atomic_io import atomic_write_json

    p = get_overlay_state_path()
    atomic_write_json(
        p,
        {
            "pid": int(pid),
            "host": str(host),
            "port": int(port),
            "started_at": round(time.time(), 3),
        },
    )


def _clear_overlay_state(expected_pid: Optional[int] = None) -> None:
    p = get_overlay_state_path()
    if not p.is_file():
        return
    if expected_pid is not None:
        try:
            cur = json.loads(p.read_text(encoding="utf-8"))
            if int(cur.get("pid") or 0) != int(expected_pid):
                return
        except Exception:
            pass
    try:
        p.unlink(missing_ok=True)
    except Exception:
        pass


def _fetch_http_feed(host: str, port: int, since: int, timeout_s: float = 0.45) -> Optional[Dict[str, Any]]:
    try:
        url = f"http://{host}:{port}/overlay/feed?since={int(since)}"
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data if isinstance(data, dict) else None
    except Exception:
        return None


def _post_http_clear(host: str, port: int) -> bool:
    try:
        req = urllib.request.Request(
            f"http://{host}:{port}/overlay/clear",
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=0.8) as resp:
            return resp.status == 200
    except Exception:
        return False


def format_entry_html(entry: Dict[str, Any]) -> str:
    """将单条 feed 事件渲染为暗金玻璃风 HTML 卡片，方便测试与复用。"""
    t_str = html.escape(str(entry.get("time_str") or ""))
    thinking = html.escape(str(entry.get("thinking") or "")).replace("\n", "<br/>")
    next_plan = html.escape(str(entry.get("next_plan") or "")).replace("\n", "<br/>")
    output = html.escape(str(entry.get("output") or "")).replace("\n", "<br/>")
    action = html.escape(str(entry.get("action") or ""))
    kind = str(entry.get("kind") or "thought").lower()
    ok_flag = entry.get("ok")
    dry_flag = bool(entry.get("dry_run", False))

    if kind == "action" and action and not (thinking or next_plan or output):
        icon = "✓" if ok_flag is not False else "✗"
        color = "#6ee7b7" if ok_flag is not False else "#fca5a5"
        dry_tag = ' <span style="color:#fbbf24;">[演练]</span>' if dry_flag else ""
        return (
            f'<div style="margin:3px 0;padding:4px 8px;border-radius:7px;'
            f'background:rgba(255,255,255,0.045);border-left:2px solid {color};'
            f'font-size:11.5px;color:#cbd5e1;">'
            f'<span style="color:#64748b;font-family:Consolas,monospace;">{t_str}</span> '
            f'<span style="color:{color};font-weight:600;">{icon} {action}</span>{dry_tag}'
            f'</div>'
        )

    parts: List[str] = []
    if thinking:
        parts.append(
            f'<div style="margin-bottom:4px;">'
            f'<span style="color:#7dd3fc;font-weight:600;font-size:11.5px;">💭 思考</span>'
            f'<span style="color:#64748b;font-size:10.5px;margin-left:6px;font-family:Consolas,monospace;">{t_str}</span>'
            f'<div style="color:#cfe0f5;font-size:12.5px;line-height:1.45;margin-top:2px;">{thinking}</div>'
            f'</div>'
        )
    if next_plan:
        parts.append(
            f'<div style="margin-bottom:4px;padding:4px 7px;border-radius:6px;'
            f'background:rgba(216,179,108,0.13);border:1px solid rgba(216,179,108,0.32);">'
            f'<span style="color:#f5d88e;font-weight:600;font-size:11.5px;">🎯 下一步</span> '
            f'<span style="color:#fdf2d0;font-size:12.5px;line-height:1.42;">{next_plan}</span>'
            f'</div>'
        )
    if output:
        time_inline = (
            ""
            if thinking
            else f'<span style="color:#64748b;font-size:10.5px;margin-left:6px;font-family:Consolas,monospace;">{t_str}</span>'
        )
        parts.append(
            f'<div style="margin-bottom:2px;">'
            f'<span style="color:#f3dc9e;font-weight:600;font-size:11.5px;">💬 输出</span>{time_inline}'
            f'<div style="color:#f1f5f9;font-size:12.5px;line-height:1.48;margin-top:2px;">{output}</div>'
            f'</div>'
        )
    if action:
        icon = "⚡"
        parts.append(
            f'<div style="color:#86efac;font-size:11px;margin-top:3px;font-family:Consolas,monospace;">'
            f'{icon} {action}'
            f'</div>'
        )

    border_col = "rgba(125,211,252,0.32)" if thinking else "rgba(216,179,108,0.38)"
    return (
        f'<div style="margin:5px 0;padding:7px 9px;border-radius:9px;'
        f'background:rgba(255,255,255,0.055);border:1px solid {border_col};">'
        + "".join(parts)
        + "</div>"
    )


def run_overlay_app(
    *,
    host: str = DEFAULT_DAEMON_HOST,
    port: int = DEFAULT_DAEMON_PORT,
    width: int = 390,
    height: int = 470,
    opacity: float = 0.92,
    follow_game: bool = True,
    exit_grace_s: float = 12.0,
) -> int:
    """启动独立 PyQt6 置顶 Agent 思维悬浮窗主事件循环。"""
    from PyQt6.QtCore import QPoint, Qt, QTimer
    from PyQt6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
    from PyQt6.QtWidgets import (
        QApplication,
        QFrame,
        QHBoxLayout,
        QLabel,
        QPushButton,
        QSizeGrip,
        QTextBrowser,
        QVBoxLayout,
        QWidget,
    )

    # 高 DPI 锐利文字
    os.environ.setdefault("QT_ENABLE_HIGHDPI_SCALING", "1")
    app = QApplication.instance() or QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(True)

    class AgentThoughtOverlay(QWidget):
        def __init__(self) -> None:
            super().__init__(None)
            self._host = host
            self._port = int(port)
            self._last_seq = 0
            self._connected_http = False
            self._ever_connected_http = False
            self._http_lost_since: Optional[float] = None
            self._follow_game = bool(follow_game)
            self._exit_grace_s = max(2.0, float(exit_grace_s))
            self._ever_saw_game = False
            self._game_missing_since: Optional[float] = None
            self._click_through = False
            self._collapsed = False
            self._expanded_height = max(280, int(height))
            self._opacity_levels = [0.92, 0.78, 0.62]
            self._opacity_idx = 0
            self._user_moved = False
            self._drag_offset: Optional[QPoint] = None
            self._html_blocks: List[str] = []
            self._capture_excluded = False
            self._last_hud_text: str = ""
            self._last_dot_connected: Optional[bool] = None
            self._last_plan_text: str = ""
            self._feed_lock = threading.Lock()
            self._pending_snap: Optional[Dict[str, Any]] = None
            self._pending_connected: bool = False
            self._stop_poller = threading.Event()
            self._poller_seq = 0

            # 无边框 + 置顶 + 工具窗（不占任务栏）+ 不接收焦点
            self.setWindowFlags(
                Qt.WindowType.FramelessWindowHint
                | Qt.WindowType.WindowStaysOnTopHint
                | Qt.WindowType.Tool
                | Qt.WindowType.WindowDoesNotAcceptFocus
            )
            self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
            self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
            self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            self.setWindowTitle("货币战争 · Agent 思维窗")
            self.setMinimumSize(300, 128)
            self.resize(max(320, int(width)), self._expanded_height)
            self.setWindowOpacity(max(0.45, min(1.0, float(opacity))))

            self._build_ui()
            self._position_initial()

            # 后台非阻塞拉取线程（守护进程离线时自适应退避，绝不卡死 Qt 主线程拖动/点击）
            self._poller_thread = threading.Thread(
                target=self._poll_worker_loop,
                daemon=True,
                name="CWOverlayFeedPoller",
            )
            self._poller_thread.start()

            # UI 刷新定时器 (220ms，纯内存消费后台拉取结果，零 I/O 阻塞)
            self._poll_timer = QTimer(self)
            self._poll_timer.setInterval(220)
            self._poll_timer.timeout.connect(self._poll_feed)
            self._poll_timer.start()

            # 随游戏生命周期维护置顶、显隐与自动退出 (450ms，纯 Win32 轻量检查)
            self._top_timer = QTimer(self)
            self._top_timer.setInterval(450)
            self._top_timer.timeout.connect(self._maintain_topmost)
            self._top_timer.start()

        def _build_ui(self) -> None:
            font_base = QFont("Microsoft YaHei UI", 9)
            self.setFont(font_base)

            outer = QVBoxLayout(self)
            outer.setContentsMargins(10, 10, 10, 10)
            outer.setSpacing(7)

            # 1. Header bar (draggable)
            header = QHBoxLayout()
            header.setContentsMargins(2, 0, 2, 0)
            header.setSpacing(6)

            self.dot_label = QLabel("●")
            self.dot_label.setStyleSheet("color: #e09f5a; font-size: 11px;")
            header.addWidget(self.dot_label)

            self.title_label = QLabel("Agent 思维窗")
            self.title_label.setStyleSheet(
                "color: #f3dc9e; font-size: 13px; font-weight: 700; letter-spacing: 0.4px;"
            )
            header.addWidget(self.title_label)

            self.shield_badge = QLabel("防遮挡")
            self.shield_badge.setToolTip("已启用 Windows WDA_EXCLUDEFROMCAPTURE，视觉截屏不可见本悬浮窗")
            self.shield_badge.setStyleSheet(
                "color: #93c5fd; background: rgba(59,130,246,0.18); "
                "border: 1px solid rgba(147,197,253,0.35); border-radius: 6px; "
                "padding: 1px 5px; font-size: 10px;"
            )
            header.addWidget(self.shield_badge)
            header.addStretch(1)

            btn_qss = (
                "QPushButton { color: #cbd5e1; background: rgba(255,255,255,0.07); "
                "border: 1px solid rgba(255,255,255,0.12); border-radius: 6px; "
                "padding: 2px 6px; font-size: 11px; }"
                "QPushButton:hover { background: rgba(216,179,108,0.22); color: #fef3c7; "
                "border-color: rgba(216,179,108,0.55); }"
            )

            self.btn_pass = QPushButton("穿透")
            self.btn_pass.setToolTip("切换鼠标穿透（全局快捷键 Ctrl+Shift+T 可随时恢复）")
            self.btn_pass.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            self.btn_pass.setStyleSheet(btn_qss)
            self.btn_pass.clicked.connect(self.toggle_click_through)
            header.addWidget(self.btn_pass)

            self.btn_alpha = QPushButton("透明")
            self.btn_alpha.setToolTip("循环切换悬浮窗透明度")
            self.btn_alpha.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            self.btn_alpha.setStyleSheet(btn_qss)
            self.btn_alpha.clicked.connect(self._cycle_opacity)
            header.addWidget(self.btn_alpha)

            self.btn_collapse = QPushButton("折叠")
            self.btn_collapse.setToolTip("折叠/展开思考链历史，仅保留下一步思路条")
            self.btn_collapse.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            self.btn_collapse.setStyleSheet(btn_qss)
            self.btn_collapse.clicked.connect(self._toggle_collapse)
            header.addWidget(self.btn_collapse)

            self.btn_clear = QPushButton("清空")
            self.btn_clear.setToolTip("清空当前思维记录")
            self.btn_clear.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            self.btn_clear.setStyleSheet(btn_qss)
            self.btn_clear.clicked.connect(self._clear_feed)
            header.addWidget(self.btn_clear)

            self.btn_close = QPushButton("×")
            self.btn_close.setToolTip("关闭悬浮窗")
            self.btn_close.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            self.btn_close.setFixedWidth(24)
            self.btn_close.setStyleSheet(
                "QPushButton { color: #fca5a5; background: rgba(239,68,68,0.14); "
                "border: 1px solid rgba(239,68,68,0.32); border-radius: 6px; "
                "padding: 2px 4px; font-size: 12px; font-weight: 700; }"
                "QPushButton:hover { background: rgba(239,68,68,0.35); color: #ffffff; }"
            )
            self.btn_close.clicked.connect(self.close)
            header.addWidget(self.btn_close)

            outer.addLayout(header)

            # 2. Mini HUD bar
            self.hud_bar = QLabel(f"等待连接本地守护进程 ({self._host}:{self._port}) · Ctrl+Shift+T 切换穿透")
            self.hud_bar.setStyleSheet(
                "color: #94a3b8; background: rgba(255,255,255,0.045); "
                "border: 1px solid rgba(255,255,255,0.08); border-radius: 7px; "
                "padding: 4px 8px; font-size: 11px;"
            )
            outer.addWidget(self.hud_bar)

            # 3. Sticky "接下来想做什么" Next Plan card
            self.plan_frame = QFrame()
            self.plan_frame.setStyleSheet(
                "QFrame { background: rgba(216,179,108,0.13); "
                "border: 1px solid rgba(216,179,108,0.45); border-radius: 10px; }"
            )
            plan_lay = QVBoxLayout(self.plan_frame)
            plan_lay.setContentsMargins(9, 6, 9, 7)
            plan_lay.setSpacing(2)

            plan_hdr = QLabel("🎯 接下来想做什么")
            plan_hdr.setStyleSheet("color: #f5d88e; font-size: 11px; font-weight: 700; border: none; background: transparent;")
            plan_lay.addWidget(plan_hdr)

            self.plan_text = QLabel("等待 Agent 观察当前局面并同步下一步思路…")
            self.plan_text.setWordWrap(True)
            self.plan_text.setStyleSheet("color: #fef9e7; font-size: 12.5px; border: none; background: transparent;")
            plan_lay.addWidget(self.plan_text)
            outer.addWidget(self.plan_frame)

            # 4. Scrollable thinking + output stream
            self.stream = QTextBrowser()
            self.stream.setOpenExternalLinks(False)
            self.stream.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            self.stream.setStyleSheet(
                "QTextBrowser { background: rgba(9,12,20,0.58); color: #e2e8f0; "
                "border: 1px solid rgba(255,255,255,0.09); border-radius: 10px; padding: 6px; }"
                "QScrollBar:vertical { background: transparent; width: 6px; margin: 4px 1px; }"
                "QScrollBar::handle:vertical { background: rgba(216,179,108,0.38); border-radius: 3px; min-height: 24px; }"
                "QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0px; }"
            )
            self.stream.setHtml(
                '<div style="color:#94a3b8;font-size:12px;padding:8px 4px;line-height:1.6;">'
                '已就绪 ✨<br/>当 Agent 观察局面、思考策略或执行操作时，这里会实时置顶显示：'
                '<br/>• <span style="color:#7dd3fc;">💭 思考链</span>（局势判断与思路）'
                '<br/>• <span style="color:#f5d88e;">🎯 下一步计划</span>（准备买什么 / 站哪 / 给谁装）'
                '<br/>• <span style="color:#f3dc9e;">💬 输出与动作</span>（实时回执，不抢游戏焦点）'
                '</div>'
            )
            outer.addWidget(self.stream, 1)

            # 5. Subtle footer + resize grip
            footer = QHBoxLayout()
            footer.setContentsMargins(2, 0, 0, 0)
            self.footer_hint = QLabel("拖动顶栏移动 · Ctrl+Shift+T 开关穿透 · Shift+ESC 紧急熔断")
            self.footer_hint.setStyleSheet("color: #64748b; font-size: 10px;")
            footer.addWidget(self.footer_hint, 1)

            self.grip = QSizeGrip(self)
            self.grip.setFixedSize(14, 14)
            self.grip.setStyleSheet("background: transparent;")
            footer.addWidget(self.grip, 0, Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignRight)
            outer.addLayout(footer)

        def paintEvent(self, _event: Any) -> None:
            painter = QPainter(self)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            rect = self.rect().adjusted(1, 1, -1, -1)
            path = QPainterPath()
            path.addRoundedRect(rect.x(), rect.y(), rect.width(), rect.height(), 14.0, 14.0)
            painter.fillPath(path, QColor(14, 18, 28, 228))
            border_color = QColor(96, 165, 250, 175) if self._click_through else QColor(216, 179, 108, 135)
            painter.setPen(QPen(border_color, 1.4))
            painter.drawPath(path)

        def showEvent(self, event: Any) -> None:
            super().showEvent(event)
            hwnd = int(self.winId())
            info = _apply_win32_overlay_styles(
                hwnd,
                click_through=self._click_through,
                exclude_from_capture=True,
            )
            self._capture_excluded = bool(info.get("capture_excluded"))
            self.shield_badge.setVisible(self._capture_excluded)
            if sys.platform == "win32":
                try:
                    ctypes.windll.user32.RegisterHotKey(
                        hwnd,
                        HOTKEY_ID_CLICKTHROUGH,
                        MOD_CONTROL | MOD_SHIFT,
                        VK_T,
                    )
                except Exception:
                    pass

        def closeEvent(self, event: Any) -> None:
            self._stop_poller.set()
            if sys.platform == "win32":
                try:
                    ctypes.windll.user32.UnregisterHotKey(int(self.winId()), HOTKEY_ID_CLICKTHROUGH)
                except Exception:
                    pass
            _clear_overlay_state(expected_pid=os.getpid())
            super().closeEvent(event)

        def nativeEvent(self, eventType: Any, message: Any) -> Tuple[bool, int]:
            if sys.platform == "win32" and eventType in (b"windows_generic_MSG", b"windows_dispatcher_MSG"):
                try:
                    msg = wintypes.MSG.from_address(int(message))
                    if msg.message == WM_HOTKEY and msg.wParam == HOTKEY_ID_CLICKTHROUGH:
                        self.toggle_click_through()
                        return True, 0
                except Exception:
                    pass
            return super().nativeEvent(eventType, message)

        def mousePressEvent(self, event: Any) -> None:
            if event.button() == Qt.MouseButton.LeftButton and event.position().y() <= 46:
                self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
                self._user_moved = True
                event.accept()
                return
            super().mousePressEvent(event)

        def mouseMoveEvent(self, event: Any) -> None:
            if self._drag_offset is not None and (event.buttons() & Qt.MouseButton.LeftButton):
                self.move(event.globalPosition().toPoint() - self._drag_offset)
                event.accept()
                return
            super().mouseMoveEvent(event)

        def mouseReleaseEvent(self, event: Any) -> None:
            self._drag_offset = None
            super().mouseReleaseEvent(event)

        def _position_initial(self) -> None:
            rect = _find_star_rail_client_rect()
            if rect is not None:
                gx, gy, gw, _gh = rect
                x = gx + max(12, gw - self.width() - 18)
                y = gy + 18
                self.move(x, y)
                return
            screen = app.primaryScreen()
            if screen is not None:
                geo = screen.availableGeometry()
                self.move(geo.right() - self.width() - 22, geo.top() + 26)

        def _maintain_topmost(self) -> None:
            own_hwnd = int(self.winId())
            now = time.monotonic()

            if self._connected_http:
                self._ever_connected_http = True
                self._http_lost_since = None
            elif self._ever_connected_http and self._http_lost_since is None:
                self._http_lost_since = now

            if not self._follow_game:
                _reinforce_topmost(own_hwnd)
                if not self._user_moved:
                    rect = _find_star_rail_client_rect()
                    if rect is not None:
                        gx, gy, gw, _gh = rect
                        target_x = gx + max(12, gw - self.width() - 18)
                        target_y = gy + 18
                        if abs(self.x() - target_x) > 12 or abs(self.y() - target_y) > 12:
                            self.move(target_x, target_y)
                return

            gstate = _probe_game_window_state(own_hwnd=own_hwnd)
            if gstate["found"]:
                self._ever_saw_game = True
                self._game_missing_since = None
                should_show = (not gstate["minimized"]) and (
                    bool(gstate["foreground"]) or (self._drag_offset is not None)
                )
                if should_show:
                    rect = gstate.get("rect")
                    if rect is not None and not self._user_moved:
                        gx, gy, gw, _gh = rect
                        target_x = gx + max(12, gw - self.width() - 18)
                        target_y = gy + 18
                        if abs(self.x() - target_x) > 12 or abs(self.y() - target_y) > 12:
                            self.move(target_x, target_y)
                    if not self.isVisible():
                        self.show()
                        _apply_win32_overlay_styles(
                            own_hwnd,
                            click_through=self._click_through,
                            exclude_from_capture=True,
                        )
                    else:
                        _reinforce_topmost(own_hwnd)
                else:
                    if self.isVisible():
                        self.hide()
                return

            # 游戏窗口不存在：立刻隐藏，避免残留桌面；若曾检测到游戏（或守护进程已退出）超过宽限期则自动退出
            if self.isVisible():
                self.hide()
            if self._game_missing_since is None:
                self._game_missing_since = now
            if self._ever_saw_game and (now - self._game_missing_since) >= self._exit_grace_s:
                self.close()
                app.quit()
                return
            if (
                self._ever_connected_http
                and self._http_lost_since is not None
                and (now - self._http_lost_since) >= max(8.0, self._exit_grace_s)
            ):
                self.close()
                app.quit()
                return

        def toggle_click_through(self) -> None:
            self._click_through = not self._click_through
            _apply_win32_overlay_styles(
                int(self.winId()),
                click_through=self._click_through,
                exclude_from_capture=True,
            )
            if self._click_through:
                self.btn_pass.setText("穿透中")
                self.footer_hint.setText("当前鼠标穿透已开启 · 按 Ctrl+Shift+T 恢复可拖动/点击")
            else:
                self.btn_pass.setText("穿透")
                self.footer_hint.setText("拖动顶栏移动 · Ctrl+Shift+T 开关穿透 · Shift+ESC 紧急熔断")
            self.update()

        def _cycle_opacity(self) -> None:
            self._opacity_idx = (self._opacity_idx + 1) % len(self._opacity_levels)
            val = self._opacity_levels[self._opacity_idx]
            self.setWindowOpacity(val)
            self.btn_alpha.setText(f"{int(val * 100)}%")

        def _toggle_collapse(self) -> None:
            self._collapsed = not self._collapsed
            self.stream.setVisible(not self._collapsed)
            self.footer_hint.setVisible(not self._collapsed)
            self.grip.setVisible(not self._collapsed)
            if self._collapsed:
                self._expanded_height = max(260, self.height())
                self.btn_collapse.setText("展开")
                self.setFixedHeight(146)
            else:
                self.setMinimumHeight(240)
                self.setMaximumHeight(16777215)
                self.resize(self.width(), self._expanded_height)
                self.btn_collapse.setText("折叠")

        def _clear_feed(self) -> None:
            self._html_blocks.clear()
            self._last_plan_text = ""
            self.plan_text.setText("等待 Agent 观察当前局面并同步下一步思路…")
            self.stream.setHtml('<div style="color:#64748b;font-size:12px;padding:8px;">已清空记录。</div>')
            _post_http_clear(self._host, self._port)
            try:
                from core.infra.atomic_io import atomic_write_json

                p = get_overlay_feed_path()
                if p.is_file():
                    atomic_write_json(p, {"ok": True, "seq": self._last_seq, "latest_next_plan": "", "entries": []})
            except Exception:
                pass

        def _render_hud(self, hud: Dict[str, Any], connected: bool) -> None:
            if self._last_dot_connected is not connected:
                self._last_dot_connected = connected
                if connected:
                    self.dot_label.setStyleSheet("color: #52be8c; font-size: 11px;")
                else:
                    self.dot_label.setStyleSheet("color: #e09f5a; font-size: 11px;")

            if not hud:
                text = (
                    "已连接守护进程 · 等待首次 observe"
                    if connected
                    else f"等待守护进程 ({self._host}:{self._port}) · 本地文件模式"
                )
            else:
                chunks: List[str] = []
                if hud.get("stage"):
                    chunks.append(f"阶段 {hud['stage']}")
                if hud.get("gold") is not None:
                    chunks.append(f"💰{hud['gold']}")
                if hud.get("hp") is not None:
                    chunks.append(f"❤️{hud['hp']}")
                if hud.get("current_pop") is not None and hud.get("max_pop") is not None:
                    chunks.append(f"👥{hud['current_pop']}/{hud['max_pop']}")
                if hud.get("state_id"):
                    chunks.append(str(hud["state_id"]))
                if hud.get("dry_run") is True:
                    chunks.append("演练")
                elif hud.get("admin") is True:
                    chunks.append("管理员")
                text = "  ·  ".join(chunks) if chunks else "已连接守护进程"

            if text != self._last_hud_text:
                self._last_hud_text = text
                self.hud_bar.setText(text)

        def _poll_worker_loop(self) -> None:
            """后台拉取线程：连接时 220ms 极速增量轮询，离线时 HTTP 退避至 1.5s + 按文件 mtime 按需读兜底。"""
            next_http_try = 0.0
            last_file_mtime_ns = -1
            feed_path = get_overlay_feed_path()

            while not self._stop_poller.is_set():
                now = time.monotonic()
                with self._feed_lock:
                    cur_seq = self._poller_seq

                snap: Optional[Dict[str, Any]] = None
                connected = False

                if now >= next_http_try:
                    snap = _fetch_http_feed(self._host, self._port, cur_seq, timeout_s=0.35 if self._pending_connected else 0.18)
                    if snap is not None and snap.get("ok"):
                        connected = True
                    else:
                        next_http_try = now + 1.5

                if not connected:
                    try:
                        mtime_ns = feed_path.stat().st_mtime_ns if feed_path.is_file() else -1
                    except Exception:
                        mtime_ns = -1
                    if mtime_ns != last_file_mtime_ns and mtime_ns >= 0:
                        last_file_mtime_ns = mtime_ns
                        snap = read_file_feed_snapshot(since=cur_seq, persist_path=feed_path)

                if snap is not None and snap.get("ok"):
                    remote_seq = int(snap.get("seq") or 0)
                    with self._feed_lock:
                        if remote_seq < self._poller_seq:
                            self._poller_seq = 0
                        new_entries = snap.get("entries") or []
                        if self._pending_snap is not None and self._pending_snap.get("entries") and new_entries:
                            merged = list(self._pending_snap["entries"])
                            seen_s = {int(e.get("seq") or 0) for e in merged}
                            for e in new_entries:
                                es = int(e.get("seq") or 0)
                                if es not in seen_s:
                                    merged.append(e)
                                    seen_s.add(es)
                            snap = {**snap, "entries": merged}
                        for e in new_entries:
                            es = int(e.get("seq") or 0)
                            if es > self._poller_seq:
                                self._poller_seq = es
                        self._pending_snap = snap
                        self._pending_connected = connected
                else:
                    with self._feed_lock:
                        self._pending_connected = connected

                self._stop_poller.wait(0.22)

        def _poll_feed(self) -> None:
            with self._feed_lock:
                snap = self._pending_snap
                self._pending_snap = None
                connected = self._pending_connected

            self._connected_http = connected
            if not snap or not snap.get("ok"):
                if not connected and not self._last_hud_text:
                    self._render_hud({}, connected=False)
                elif self._last_dot_connected is not connected:
                    self._render_hud({}, connected=connected)
                return

            self._render_hud(snap.get("hud") or {}, connected=connected)

            latest_plan = str(snap.get("latest_next_plan") or "").strip()
            if latest_plan and latest_plan != self._last_plan_text:
                self._last_plan_text = latest_plan
                self.plan_text.setText(latest_plan)

            remote_seq = int(snap.get("seq") or 0)
            if remote_seq < self._last_seq:
                # 守护进程重启，重置序列号
                self._last_seq = 0
                self._html_blocks.clear()

            new_entries = snap.get("entries") or []
            if not new_entries:
                return

            sb = self.stream.verticalScrollBar()
            at_bottom = (sb.maximum() - sb.value()) <= 28

            for entry in new_entries:
                seq = int(entry.get("seq") or 0)
                if seq > self._last_seq:
                    self._last_seq = seq
                card = format_entry_html(entry)
                if int(entry.get("repeat_count") or 0) > 1 and self._html_blocks and "等待 " in self._html_blocks[-1]:
                    self._html_blocks[-1] = card
                else:
                    self._html_blocks.append(card)

            if len(self._html_blocks) > 80:
                self._html_blocks = self._html_blocks[-80:]

            self.stream.setHtml("".join(self._html_blocks))
            if at_bottom:
                sb.setValue(sb.maximum())

    win = AgentThoughtOverlay()
    _write_overlay_state(host, port, os.getpid())
    if follow_game:
        init_game = _probe_game_window_state()
        if init_game["found"] and (not init_game["minimized"]) and init_game["foreground"]:
            win.show()
        else:
            # 随游戏待命：游戏进入前台后 450ms 内自动无感浮现
            win.hide()
    else:
        win.show()
    try:
        return int(app.exec())
    finally:
        _clear_overlay_state(expected_pid=os.getpid())


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="货币战争独立置顶 Agent 思维链悬浮窗")
    p.add_argument("--host", default=DEFAULT_DAEMON_HOST)
    p.add_argument("--port", type=int, default=DEFAULT_DAEMON_PORT)
    p.add_argument("--width", type=int, default=390)
    p.add_argument("--height", type=int, default=470)
    p.add_argument("--opacity", type=float, default=0.92)
    p.add_argument("--no-follow-game", dest="follow_game", action="store_false", default=True, help="禁用随游戏显隐/退出，始终强制显示在桌面")
    p.add_argument("--exit-grace-s", type=float, default=12.0, help="游戏窗口关闭后自动退出悬浮窗的宽限秒数")
    args = p.parse_args(argv)
    return run_overlay_app(
        host=args.host,
        port=args.port,
        width=args.width,
        height=args.height,
        opacity=args.opacity,
        follow_game=bool(args.follow_game),
        exit_grace_s=float(args.exit_grace_s),
    )


if __name__ == "__main__":
    raise SystemExit(main())
