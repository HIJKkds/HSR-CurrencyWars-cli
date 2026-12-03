# -*- coding: utf-8 -*-
"""
api/game_detector.py - 《崩坏：星穹铁道》启动与窗口前置检测服务

规则与 core/infra/capture.py 保持一致：
- 进程名：StarRail.exe
- 窗口标题：崩坏：星穹铁道 / 崩坏: 星穹铁道 / Honkai: Star Rail (UnityWndClass)
只有检测到游戏进程且游戏主窗口有效时，才允许前端解锁运行。
"""
from __future__ import annotations

import subprocess
import sys
import threading
import time
from typing import Callable, Optional, Tuple

from api.event_bus import EventBus
from api.schemas import GameProcessStatus
from core.infra.elevation import ensure_system_context, is_admin
from core.infra.game_window import (
    TARGET_CLASS,
    TARGET_PROCESS,
    TARGET_PROCESSES,
    TARGET_TITLES,
    is_cloud_game_title,
    probe_game_window,
)


class GameProcessDetector:
    """《崩坏：星穹铁道》及《云·星穹铁道》PC 桌面客户端进程与窗口状态检测器"""

    TARGET_PROCESS = TARGET_PROCESS
    TARGET_PROCESSES = TARGET_PROCESSES
    TARGET_TITLES = TARGET_TITLES
    TARGET_CLASS = TARGET_CLASS

    def __init__(
        self,
        event_bus: Optional[EventBus] = None,
        poll_interval_s: float = 0.6,
        custom_probe: Optional[Callable[[], GameProcessStatus]] = None,
    ) -> None:
        self._event_bus = event_bus
        self._poll_interval = max(0.25, float(poll_interval_s))
        self._custom_probe = custom_probe
        self._lock = threading.RLock()
        self._latest = GameProcessStatus()
        self._had_seen_game = False
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    @property
    def latest(self) -> GameProcessStatus:
        with self._lock:
            return self._latest

    def detect(self, emit_if_changed: bool = True) -> GameProcessStatus:
        """立即执行一次游戏进程与窗口检测"""
        if self._custom_probe is not None:
            status = self._custom_probe()
        else:
            status = self._probe_windows()

        changed = False
        game_just_closed = False
        with self._lock:
            prev = self._latest
            if status.process_running or status.window_found or status.detected:
                self._had_seen_game = True
            elif self._had_seen_game and (prev.process_running or prev.window_found or prev.detected):
                game_just_closed = True

            changed = (
                prev.detected != status.detected
                or prev.process_running != status.process_running
                or prev.window_found != status.window_found
                or prev.window_minimized != status.window_minimized
                or prev.is_foreground != status.is_foreground
                or prev.hwnd != status.hwnd
                or prev.client_x != status.client_x
                or prev.client_y != status.client_y
                or prev.width != status.width
                or prev.height != status.height
            )
            self._latest = status

        if emit_if_changed and self._event_bus is not None:
            if changed:
                self._event_bus.publish("game.status", status.model_dump())
            if game_just_closed:
                self._event_bus.publish("game.closed", {"checked_at": status.checked_at})
        return status

    def start_watching(self) -> None:
        """启动后台轻量轮询，游戏启动或退出时实时通知前端"""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._watch_loop,
                name="GameProcessWatcher",
                daemon=True,
            )
            self._thread.start()

    def stop_watching(self) -> None:
        self._stop_event.set()
        t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=1.5)

    def _watch_loop(self) -> None:
        # 启动后先做一次立即检测
        try:
            self.detect(emit_if_changed=True)
        except Exception:
            pass
        while not self._stop_event.wait(self._poll_interval):
            try:
                self.detect(emit_if_changed=True)
            except Exception:
                pass

    def _probe_windows(self) -> GameProcessStatus:
        now = time.time()
        if sys.platform != "win32":
            return GameProcessStatus(
                detected=False,
                message="当前非 Windows 环境，无法检测游戏进程",
                checked_at=now,
            )

        ensure_system_context()
        admin_flag = is_admin()
        info = self._find_game_window_win32()
        hwnd = info["hwnd"]
        title = info["title"]
        pid = info["pid"]
        is_minimized = info["minimized"]
        width = info["w"]
        height = info["h"]
        is_fg = info["is_foreground"]
        process_running = pid is not None or self._is_process_running_win32()

        if hwnd and not is_minimized and width > 0 and height > 0:
            fg_suffix = "" if is_fg else "（未置顶，暂停操作）"
            display_name = "云·星穹铁道" if is_cloud_game_title(title) else "崩坏：星穹铁道"
            return GameProcessStatus(
                detected=True,
                process_running=True,
                window_found=True,
                window_minimized=False,
                is_foreground=is_fg,
                is_admin=admin_flag,
                pid=pid,
                hwnd=hwnd,
                window_title=title,
                width=width,
                height=height,
                client_x=info["client_x"],
                client_y=info["client_y"],
                win_x=info["win_x"],
                win_y=info["win_y"],
                win_width=info["win_w"],
                win_height=info["win_h"],
                message=f"已检测到《{display_name}》({width}×{height}){fg_suffix}",
                checked_at=now,
            )

        if hwnd and is_minimized:
            display_name = "云·星穹铁道" if is_cloud_game_title(title) else "崩坏：星穹铁道"
            return GameProcessStatus(
                detected=False,
                process_running=True,
                window_found=True,
                window_minimized=True,
                is_foreground=False,
                is_admin=admin_flag,
                pid=pid,
                hwnd=hwnd,
                window_title=title,
                width=width,
                height=height,
                message=f"《{display_name}》窗口已最小化，请先还原游戏窗口",
                checked_at=now,
            )

        if process_running:
            return GameProcessStatus(
                detected=False,
                process_running=True,
                window_found=False,
                is_foreground=False,
                is_admin=admin_flag,
                pid=pid,
                message="检测到 StarRail.exe 正在启动，等待游戏窗口就绪",
                checked_at=now,
            )

        return GameProcessStatus(
            detected=False,
            process_running=False,
            window_found=False,
            is_foreground=False,
            is_admin=admin_flag,
            message="未检测到《崩坏：星穹铁道》，请先启动游戏",
            checked_at=now,
        )

    def _find_game_window_win32(self) -> dict:
        return probe_game_window(target_titles=self.TARGET_TITLES, target_class=self.TARGET_CLASS)

    def _is_process_running_win32(self) -> bool:
        """兜底检测原生 StarRail.exe 或云·星穹铁道客户端进程是否存在（例如启动器刚拉起窗口尚未显示）"""
        for proc_name in getattr(self, "TARGET_PROCESSES", (self.TARGET_PROCESS,)):
            try:
                res = subprocess.run(
                    ["tasklist", "/FI", f"IMAGENAME eq {proc_name}", "/NH"],
                    capture_output=True,
                    text=True,
                    timeout=1.5,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                if proc_name.lower() in (res.stdout or "").lower():
                    return True
            except Exception:
                continue
        return False


Dict_Holder = dict
