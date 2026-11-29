# -*- coding: utf-8 -*-
"""
core/infra/async_action_executor.py - 微秒级混合定时器与拟人鼠标物理轨迹原语

核心原语：
1. AdaptiveWindMouse: 自适应紧迫度动态缩放 WindMouse 拟人鼠标物理模型 (mu in [0.0, 1.0])；
2. MicrosecondTimer: 混合微秒级定时器，按需懒加载 timeBeginPeriod(1) + 混合自旋睡眠 (time.sleep(0) 出让 GIL)。
"""
from __future__ import annotations

import atexit
import ctypes
import logging
import math
import random
import sys
import threading
import time
from typing import List, Optional, Tuple

from core.settings import GLOBAL_SETTINGS

logger = logging.getLogger("AsyncActionPrimitives")

try:
    winmm = ctypes.windll.winmm
except Exception:
    winmm = None

_winmm_lock = threading.Lock()
_winmm_period_active = False
_original_switch_interval: Optional[float] = None


def _ensure_winmm_timer_period() -> None:
    """按需懒加载请求 Windows 1ms 高精度系统定时器分辨率，并优化 Python GIL 调度周期"""
    global _winmm_period_active, _original_switch_interval
    with _winmm_lock:
        if not _winmm_period_active:
            if winmm is not None:
                try:
                    res = winmm.timeBeginPeriod(1)
                    if res == 0:
                        _winmm_period_active = True
                except Exception as e:
                    logger.debug(f"winmm.timeBeginPeriod(1) failed: {e}")
            try:
                if _original_switch_interval is None:
                    _original_switch_interval = sys.getswitchinterval()
                if sys.getswitchinterval() > 0.0005:
                    sys.setswitchinterval(0.0005)
            except Exception:
                pass


def _release_winmm_timer_period() -> None:
    """释放 Windows 定时器分辨率设置，恢复系统与 Python 默认设置"""
    global _winmm_period_active, _original_switch_interval
    with _winmm_lock:
        if _winmm_period_active and winmm is not None:
            try:
                winmm.timeEndPeriod(1)
                _winmm_period_active = False
            except Exception:
                pass
        if _original_switch_interval is not None:
            try:
                sys.setswitchinterval(_original_switch_interval)
                _original_switch_interval = None
            except Exception:
                pass


atexit.register(_release_winmm_timer_period)


class MicrosecondTimer:
    """
    高精度微秒级混合定时器（首次休眠时按需惰性初始化 timeBeginPeriod）
    """

    @staticmethod
    def sleep_precise(duration_sec: float) -> None:
        if duration_sec <= 0:
            return
        if not getattr(GLOBAL_SETTINGS.mouse, "winmm_hybrid_timer", True):
            time.sleep(duration_sec)
            return
        _ensure_winmm_timer_period()
        perf_counter = time.perf_counter
        target = perf_counter() + duration_sec
        if duration_sec > 0.002:
            time.sleep(duration_sec - 0.0015)
        while True:
            rem = target - perf_counter()
            if rem <= 0.0:
                break
            if rem > 0.00025:
                time.sleep(0)

    @classmethod
    def sleep_us(cls, microseconds: float) -> None:
        """按微秒单位执行高精度混合休眠"""
        if microseconds > 0:
            cls.sleep_precise(float(microseconds) / 1_000_000.0)

    @classmethod
    def release(cls) -> None:
        """显式释放 Windows 定时器分辨率"""
        _release_winmm_timer_period()


class AdaptiveWindMouse:
    """
    自适应紧迫度 WindMouse 拟人化物理鼠标轨迹生成器（实时联动 GLOBAL_SETTINGS.mouse）
    """

    @staticmethod
    def generate_path(
        start_x: int,
        start_y: int,
        end_x: int,
        end_y: int,
        urgency: Optional[float] = None,
        *,
        max_step: Optional[float] = None,
        max_step_px: Optional[float] = None,
        urgency_mu: Optional[float] = None,
        gravity: Optional[float] = None,
        wind: Optional[float] = None,
        damping_dist: Optional[float] = None,
        target_tolerance: Optional[float] = None,
    ) -> List[Tuple[int, int]]:
        m_cfg = GLOBAL_SETTINGS.mouse
        eff_urgency = urgency if urgency is not None else (urgency_mu if urgency_mu is not None else getattr(m_cfg, "urgency_mu", 0.5))
        urgency_val = max(0.0, min(1.0, float(eff_urgency)))
        raw_max_step = max_step if max_step is not None else (max_step_px if max_step_px is not None else getattr(m_cfg, "max_step", 41.23))
        max_step_cap = min(44.5, max(5.0, float(raw_max_step)))
        grav_cfg = max(0.5, float(getattr(m_cfg, "gravity", 9.0) if gravity is None else gravity))
        wind_cfg = max(0.0, float(getattr(m_cfg, "wind", 3.0) if wind is None else wind))
        arrival_radius = max(1.0, float(getattr(m_cfg, "damping_dist", 15.0) if damping_dist is None else damping_dist))
        tol_radius = max(0.5, float(getattr(m_cfg, "target_tolerance", 1.5) if target_tolerance is None else target_tolerance))

        hypot = math.hypot
        gauss = random.gauss
        inv_sqrt3 = 1.0 / 1.732

        sx_i, sy_i = int(start_x), int(start_y)
        ex_i, ey_i = int(end_x), int(end_y)
        dx, dy = float(ex_i - sx_i), float(ey_i - sy_i)
        dist = hypot(dx, dy)
        if dist <= tol_radius or dist < 2.0:
            return [(sx_i, sy_i), (ex_i, ey_i)]

        step_dist = 18.0 + 36.0 * urgency_val
        expected_steps = max(8, int(dist / step_dist))
        max_steps = expected_steps * 2

        gravity_base = grav_cfg * (1.0 + 2.5 * urgency_val)
        wind_base = wind_cfg * (1.0 - 0.7 * urgency_val)
        wind_sigma_outer = max(0.01, wind_base)
        max_vel = (dist / expected_steps) * (1.3 + 1.2 * urgency_val)
        eff_max_vel_outer = min(max_step_cap, max(1.5, max_vel))
        inv_arrival = 1.0 / arrival_radius

        cur_x, cur_y = float(sx_i), float(sy_i)
        vx, vy = 0.0, 0.0
        wind_x, wind_y = 0.0, 0.0
        last_pt = (sx_i, sy_i)
        path: List[Tuple[int, int]] = [last_pt]

        for _ in range(max_steps):
            d_x, d_y = ex_i - cur_x, ey_i - cur_y
            d_mag = hypot(d_x, d_y)
            if d_mag <= tol_radius:
                break

            if d_mag < arrival_radius:
                ratio = d_mag * inv_arrival
                g_eff = gravity_base * ratio
                w_sigma = max(0.01, wind_base * ratio)
                damping = 0.5 + 0.3 * ratio
                eff_max_vel = min(max_step_cap, max(1.5, max_vel * ratio))
            else:
                g_eff = gravity_base
                w_sigma = wind_sigma_outer
                damping = inv_sqrt3
                eff_max_vel = eff_max_vel_outer

            wind_x = (wind_x * inv_sqrt3) + gauss(0.0, w_sigma)
            wind_y = (wind_y * inv_sqrt3) + gauss(0.0, w_sigma)

            inv_d = g_eff / d_mag
            vx = (vx * damping) + wind_x + d_x * inv_d
            vy = (vy * damping) + wind_y + d_y * inv_d

            v_mag = hypot(vx, vy)
            if v_mag > eff_max_vel:
                scale = eff_max_vel / v_mag
                vx *= scale
                vy *= scale

            cur_x += vx
            cur_y += vy
            pt = (int(round(cur_x)), int(round(cur_y)))
            if pt != last_pt:
                path.append(pt)
                last_pt = pt

        last_x, last_y = last_pt
        rem_dx = float(ex_i - last_x)
        rem_dy = float(ey_i - last_y)
        rem_dist = hypot(rem_dx, rem_dy)

        if rem_dist > max_step_cap:
            sub_cap = max(5.0, max_step_cap * 0.85)
            n_sub = int(math.ceil(rem_dist / sub_cap))
            inv_n_sub = 1.0 / float(n_sub)
            for k in range(1, n_sub):
                t = k * inv_n_sub
                sub_pt = (int(round(last_x + rem_dx * t)), int(round(last_y + rem_dy * t)))
                if sub_pt != last_pt:
                    path.append(sub_pt)
                    last_pt = sub_pt
            if (ex_i, ey_i) != last_pt:
                path.append((ex_i, ey_i))
        elif last_pt != (ex_i, ey_i):
            path.append((ex_i, ey_i))

        if len(path) < 2:
            path.append((ex_i, ey_i))

        return path


__all__ = [
    "MicrosecondTimer",
    "AdaptiveWindMouse",
]
