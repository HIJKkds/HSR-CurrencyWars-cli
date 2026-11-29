# -*- coding: utf-8 -*-
"""
core/state_machine/subtasks/interaction.py - 状态机物理点击、卡片与确认按钮复合交互及几何校验
"""
from __future__ import annotations

import logging
import math
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from core.infra.action import ActionExecutor
from core.settings import GLOBAL_SETTINGS
from core.state_machine.context import PerceptionContext
from core.state_machine.subtasks.ocr_guards import is_btn_battle_in_action

logger = logging.getLogger("SubTasks.Interaction")
_INTERACTION_LOCK = threading.RLock()


def get_ctx_resolution(ctx: Optional[Any]) -> Tuple[Optional[int], Optional[int]]:
    """安全提取 PerceptionContext 中的捕获帧宽高 (cap_w, cap_h)"""
    if ctx is not None and hasattr(ctx, "resolution"):
        res = ctx.resolution
        if isinstance(res, (tuple, list)) and len(res) >= 2 and res[0] > 0 and res[1] > 0:
            return int(res[0]), int(res[1])
    return None, None


def _is_valid_box(
    box: Any,
    cap_w: Optional[int] = None,
    cap_h: Optional[int] = None,
) -> bool:
    """校验包围盒是否可用于点击：四元组、非负、宽高为正，且落于有效画面边界内"""
    if not isinstance(box, (list, tuple)) or len(box) < 4:
        return False
    try:
        x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    except (TypeError, ValueError):
        return False
    if not (math.isfinite(x1) and math.isfinite(y1) and math.isfinite(x2) and math.isfinite(y2)):
        return False
    if x1 < 0.0 or y1 < 0.0 or x2 <= x1 or y2 <= y1:
        return False
    cx = (x1 + x2) * 0.5
    cy = (y1 + y2) * 0.5
    if cap_w is not None and cap_w > 0:
        if x1 >= float(cap_w) or cx >= float(cap_w):
            return False
    if cap_h is not None and cap_h > 0:
        if y1 >= float(cap_h) or cy >= float(cap_h):
            return False
    return True


def _is_valid_center(
    center: Any,
    cap_w: Optional[int] = None,
    cap_h: Optional[int] = None,
) -> bool:
    """校验中心点是否可用于点击：二元组、非负、非 (0,0) 占位，且落于有效画面边界内"""
    if not isinstance(center, (list, tuple)) or len(center) != 2:
        return False
    if center[0] is None or center[1] is None:
        return False
    try:
        cx, cy = float(center[0]), float(center[1])
    except (TypeError, ValueError):
        return False
    if not (math.isfinite(cx) and math.isfinite(cy)):
        return False
    if (cx == 0.0 and cy == 0.0) or cx < 0.0 or cy < 0.0:
        return False
    if cap_w is not None and cap_w > 0 and cx >= float(cap_w):
        return False
    if cap_h is not None and cap_h > 0 and cy >= float(cap_h):
        return False
    return True


def _call_click_fallback(
    executor: Any,
    x: int,
    y: int,
    cap_w: Optional[int],
    cap_h: Optional[int],
) -> Any:
    """调用 executor.click 并在签名不兼容 mock/fake 时回退到纯 (x, y) 调用"""
    try:
        return executor.click(x, y, is_capture_coords=True, cap_w=cap_w, cap_h=cap_h)
    except TypeError:
        return executor.click(x, y)


def click_target(
    executor: Optional[ActionExecutor],
    target: Optional[Dict[str, Any]],
    ctx: Optional[Any] = None,
) -> bool:
    """原子化点击目标几何框或中心点 (透传 cap_w, cap_h 自适应多分辨率缩放)

    严格几何校验：坐标框需满足 x2>x1 且 y2>y1，中心点不得为 (0,0) 占位；
    两者均非法时返回 False（绝不点击非法/占位坐标）。
    """
    if not target or not executor:
        return False

    # 防误触补丁：若目标为 btn_battle 且处于行动中（敌方行动中/我方行动中），严格跳过点击
    if target.get("class_name") in GLOBAL_SETTINGS.ocr.confirm_class_names:
        if is_btn_battle_in_action(target, ctx):
            logger.info(
                "检测到 btn_battle 处于行动中状态（%s），拦截点击",
                target.get("ocr_text", "行动中"),
            )
            return False

    cap_w, cap_h = get_ctx_resolution(ctx)
    box = target.get("box")
    center = target.get("center")

    if _is_valid_box(box, cap_w=cap_w, cap_h=cap_h):
        if hasattr(executor, "click_box"):
            res = executor.click_box(box, cap_w=cap_w, cap_h=cap_h)
            if isinstance(res, dict) and res.get("skipped"):
                return False
            return True if res is None else bool(res)
        if hasattr(executor, "click"):
            res = _call_click_fallback(executor, int((box[0] + box[2]) / 2), int((box[1] + box[3]) / 2), cap_w, cap_h)
            if isinstance(res, dict) and res.get("skipped"):
                return False
            return True if res is None else bool(res)

    if _is_valid_center(center, cap_w=cap_w, cap_h=cap_h):
        cx, cy = int(center[0]), int(center[1])
        if hasattr(executor, "click_box"):
            bx1 = max(0, cx - 4)
            by1 = max(0, cy - 4)
            bx2 = min(cap_w, cx + 4) if (cap_w is not None and cap_w > 0) else (cx + 4)
            by2 = min(cap_h, cy + 4) if (cap_h is not None and cap_h > 0) else (cy + 4)
            res = executor.click_box([bx1, by1, bx2, by2], use_gaussian_jitter=False, cap_w=cap_w, cap_h=cap_h)
            if isinstance(res, dict) and res.get("skipped"):
                return False
            return True if res is None else bool(res)
        if hasattr(executor, "click"):
            res = _call_click_fallback(executor, cx, cy, cap_w, cap_h)
            if isinstance(res, dict) and res.get("skipped"):
                return False
            return True if res is None else bool(res)

    return False


def _click_card_and_confirm(
    executor: Optional[ActionExecutor],
    card: Optional[Dict[str, Any]],
    confirm_btn: Optional[Dict[str, Any]],
    ctx: Optional[PerceptionContext] = None,
    delay_s: Optional[float] = None,
    refresh_state: Optional[Dict[str, Any]] = None,
) -> bool:
    """先点击候选卡片，等待 Unity UI 选中态激活后再点击确认按钮

    返回 bool：卡片点击成功或确认按钮点击成功即 True（内部以 click_target 返回值判定）。
    """
    eff_delay = delay_s if delay_s is not None else max(0.22, GLOBAL_SETTINGS.timing.modal_card_to_confirm_delay_s)
    clicked = False
    card_center = card.get("center") if isinstance(card, dict) else None

    # 获取或使用三选一缓存状态防短时重复点击同一卡片
    state = refresh_state
    if state is None:
        try:
            from core.state_machine.nodes.shared_helpers import _three_card_refresh_state
            state = _three_card_refresh_state
        except Exception:
            state = {}

    now = time.time()
    skip_card_click = False
    with _INTERACTION_LOCK:
        last_center = state.get("last_clicked_card_center") if isinstance(state, dict) else None
        last_ts = float(state.get("last_clicked_card_ts", 0.0)) if isinstance(state, dict) else 0.0
        if confirm_btn is not None and card_center and last_center:
            dist = ((card_center[0] - last_center[0]) ** 2 + (card_center[1] - last_center[1]) ** 2) ** 0.5
            if dist <= 30 and (now - last_ts) < 1.5:
                skip_card_click = True

    if card and not skip_card_click:
        clicked = click_target(executor, card, ctx=ctx) or clicked
        if card_center and isinstance(state, dict):
            with _INTERACTION_LOCK:
                state["last_clicked_card_center"] = card_center
                state["last_clicked_card_ts"] = now

    if confirm_btn:
        if card and not skip_card_click and executor and not getattr(executor, "dry_run", False) and eff_delay > 0:
            time.sleep(eff_delay)
        return bool(click_target(executor, confirm_btn, ctx=ctx))
    return bool(clicked)


def card_left_axis(det: Dict[str, Any]) -> float:
    """提取检测目标的水平排序基准坐标（优先 box 左边界，回退 center[0]）"""
    box = det.get("box") if isinstance(det, dict) else None
    if isinstance(box, (list, tuple)) and len(box) >= 4:
        try:
            return float(box[0])
        except (TypeError, ValueError):
            pass
    center = det.get("center") if isinstance(det, dict) else None
    if isinstance(center, (list, tuple)) and len(center) >= 2:
        try:
            return float(center[0])
        except (TypeError, ValueError):
            pass
    return 0.0


def is_same_button(
    btn_a: Optional[Dict[str, Any]],
    btn_b: Optional[Dict[str, Any]],
    tol_px: float = 24.0,
) -> bool:
    """判断两个检测按钮是否指向同一屏幕位置，避免同一位置连续点击两次"""
    if not isinstance(btn_a, dict) or not isinstance(btn_b, dict):
        return False
    ca = btn_a.get("center")
    cb = btn_b.get("center")
    if isinstance(ca, (list, tuple)) and len(ca) >= 2 and isinstance(cb, (list, tuple)) and len(cb) >= 2:
        try:
            dx = float(ca[0]) - float(cb[0])
            dy = float(ca[1]) - float(cb[1])
            return (dx * dx + dy * dy) <= float(tol_px) * float(tol_px)
        except (TypeError, ValueError):
            return False
    return False


def drag_safe(
    executor: Optional[ActionExecutor],
    from_pt: Any,
    to_pt: Any,
    cap_w: Optional[int] = None,
    cap_h: Optional[int] = None,
) -> bool:
    """带起止坐标校验的安全拖拽包装函数"""
    if not executor or not _is_valid_center(from_pt, cap_w=cap_w, cap_h=cap_h) or not _is_valid_center(to_pt, cap_w=cap_w, cap_h=cap_h):
        return False
    sx, sy = int(from_pt[0]), int(from_pt[1])
    ex, ey = int(to_pt[0]), int(to_pt[1])
    if hasattr(executor, "drag"):
        try:
            res = executor.drag(sx, sy, ex, ey, cap_w=cap_w, cap_h=cap_h)
        except TypeError:
            res = executor.drag(sx, sy, ex, ey)
        if isinstance(res, dict) and res.get("skipped"):
            return False
        return True if res is None else bool(res)
    return False


__all__ = [
    "get_ctx_resolution",
    "_is_valid_box",
    "_is_valid_center",
    "click_target",
    "_click_card_and_confirm",
    "card_left_axis",
    "is_same_button",
    "drag_safe",
]
