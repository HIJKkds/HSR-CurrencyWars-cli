# -*- coding: utf-8 -*-
"""
core/state_machine/_runner/guards.py - 运行器安全守卫、16x MAD 视觉等待、UNKNOWN 超时采集与热键绑定
"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from core.infra.action import ActionExecutor
from core.settings import GLOBAL_SETTINGS
from core.state_machine.base import ActionResult
from core.state_machine.context import PerceptionContext

logger = logging.getLogger("CurrencyWarRunner.Guards")


class RunnerGuardMonitor:
    """运行器安全守护监视器：自动战斗按 V 防抖、UNKNOWN 12s 截图、16x MAD 视觉过渡锁与热键联动。"""

    @staticmethod
    def combat_in_progress_guard(runner: Any, ctx: PerceptionContext) -> ActionResult:
        """战斗进行中守护：若检出 btn_auto_battle 说明未开启自动战斗，模拟按 V 开启（带 1.5s 防抖）。"""
        dets = getattr(ctx, "detections", []) or []
        if any(d.get("class_name") == "btn_auto_battle" for d in dets):
            now = time.monotonic()
            last_v = float(getattr(runner, "_last_auto_v_ts", 0.0) or 0.0)
            if now - last_v >= 1.5:
                runner._last_auto_v_ts = now
                if hasattr(runner.executor, "press_v"):
                    runner.executor.press_v()
                return ActionResult(
                    success=True,
                    action_type="auto_battle_toggled_v",
                    message="检测到未开启自动战斗 (btn_auto_battle)，已模拟按键 V 开启",
                )
        return ActionResult(success=True, action_type="combat_running", message="自动战斗进行中...")

    @staticmethod
    def check_unknown_timeout_snapshot(runner: Any, frame: Any, current_state_val: str) -> None:
        """连续处于 UNKNOWN 超过 12 秒时绝不乱点，仅记录告警日志并低频保存 1 张现场截图方便排查。"""
        now = time.monotonic()
        if current_state_val != "unknown":
            runner._unknown_since_ts = None
            return
        if getattr(runner, "_unknown_since_ts", None) is None:
            runner._unknown_since_ts = now
            return
        elapsed = now - float(runner._unknown_since_ts)
        last_snap = float(getattr(runner, "_last_unknown_snap_ts", 0.0) or 0.0)
        if elapsed >= 12.0 and (now - last_snap) >= 30.0:
            runner._last_unknown_snap_ts = now
            runner.log(f"[告警] 已连续 {elapsed:.1f}s 处于 UNKNOWN（不执行盲点），正在保存现场排查截图...")
            if frame is not None and getattr(frame, "size", 0) > 0:
                try:
                    import datetime as _dt
                    import cv2
                    from core.infra.config import get_project_root

                    bad_dir = Path(get_project_root()) / "captures" / "bad_cases"
                    bad_dir.mkdir(parents=True, exist_ok=True)
                    ts = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
                    out_p = bad_dir / f"unknown_timeout_{ts}.png"
                    ok, buf = cv2.imencode(".png", frame)
                    if ok:
                        buf.tofile(str(out_p))
                except Exception as exc:
                    logger.debug("保存 UNKNOWN 超时截图失败: %s", exc)

    @staticmethod
    def wait_for_visual_transition(
        runner: Any,
        prev_dets_count: int = 0,
        timeout: Optional[float] = None,
        baseline_det_count: Optional[int] = None,
    ) -> bool:
        """引入 16 倍下采样像素差分 MAD 检测过渡动画结束，避免每帧执行全图 YOLO 推理。"""
        eff_timeout = (
            float(timeout)
            if timeout is not None
            else float(GLOBAL_SETTINGS.timing.visual_transition_timeout_s)
        )
        baseline = prev_dets_count if baseline_det_count is None else baseline_det_count
        start_t = time.time()
        prev_thumb = None
        changed_once = False

        while time.time() - start_t < eff_timeout:
            ActionExecutor.check_kill_switch()
            time.sleep(GLOBAL_SETTINGS.timing.visual_transition_poll_interval_s)
            if runner._stop_event.is_set() or runner._paused:
                return True

            frame, _, _ = runner._grab_frame(allow_desktop_fallback=False, fallback_timeout=0.4)
            if frame is None:
                continue

            curr_thumb = (
                frame[::16, ::16, 1].astype(np.int16)
                if frame.ndim == 3 and frame.shape[2] > 1
                else frame[::16, ::16].astype(np.int16)
            )

            if prev_thumb is not None:
                mad = float(np.mean(np.abs(curr_thumb - prev_thumb)))
                if mad > 2.5:
                    changed_once = True
                    prev_thumb = curr_thumb
                    continue
                if changed_once and mad < 0.8:
                    cur_count = 0
                    if runner.recognizer and hasattr(runner.recognizer, "count_detections"):
                        cur_count = runner.recognizer.count_detections(frame)
                    elif runner.recognizer and hasattr(runner.recognizer, "recognize"):
                        cur_count = len(runner.recognizer.recognize(frame).get("detections", []))
                    if cur_count > 0:
                        return True

            prev_thumb = curr_thumb

            if not changed_once and (time.time() - start_t) >= 0.20:
                if runner.recognizer and hasattr(runner.recognizer, "count_detections"):
                    cur_count = runner.recognizer.count_detections(frame)
                elif runner.recognizer and hasattr(runner.recognizer, "recognize"):
                    cur_count = len(runner.recognizer.recognize(frame).get("detections", []))
                else:
                    continue

                if cur_count != baseline and cur_count > 0:
                    return True

        return False

    @staticmethod
    def bind_hotkey_manager(
        runner: Any,
        hotkey_mgr: Any,
        on_snapshot: Optional[Callable[[], None]] = None,
    ) -> None:
        """将 SystemHotkeyManager 热键（F8 暂停 / F9 抓拍 / Shift+Esc 熔断）绑定到运行器控制面。"""
        if hotkey_mgr is None:
            return
        hk_cfg = getattr(GLOBAL_SETTINGS, "hotkey", None)
        fg_only = bool(getattr(hk_cfg, "require_foreground_for_keys", True))

        def _on_emergency() -> None:
            if hasattr(runner.executor, "abort_all"):
                runner.executor.abort_all()
            runner.stop()

        pause_id = getattr(hotkey_mgr, "HOTKEY_ID_PAUSE", 101)
        emerg_id = getattr(hotkey_mgr, "HOTKEY_ID_EMERGENCY", 102)
        snap_id = getattr(hotkey_mgr, "HOTKEY_ID_SNAPSHOT", 103)

        hotkey_mgr.register_callback(pause_id, runner.toggle_pause, foreground_only=fg_only)
        hotkey_mgr.register_callback(emerg_id, _on_emergency, foreground_only=False)
        if on_snapshot is not None:
            hotkey_mgr.register_callback(snap_id, on_snapshot, foreground_only=fg_only)


__all__ = ["RunnerGuardMonitor"]
