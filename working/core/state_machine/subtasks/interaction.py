# -*- coding: utf-8 -*-
"""
core/state_machine/subtasks/interaction.py - 状态机物理点击、卡片与确认按钮复合交互及几何校验
"""
from __future__ import annotations

import logging
import math
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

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


def _resolve_roi_bounds(
    box_or_pt: Any,
    frame_w: int,
    frame_h: int,
    patch_radius: int = 32,
) -> Optional[Tuple[int, int, int, int]]:
    if box_or_pt is None or frame_w <= 0 or frame_h <= 0:
        return None
    if isinstance(box_or_pt, dict):
        target = box_or_pt.get("box") or box_or_pt.get("center")
    else:
        target = box_or_pt
    if not isinstance(target, (list, tuple)):
        return None
    try:
        if len(target) >= 4:
            x1, y1, x2, y2 = (int(round(float(v))) for v in target[:4])
        elif len(target) >= 2:
            cx, cy = int(round(float(target[0]))), int(round(float(target[1])))
            r = max(8, int(patch_radius))
            x1, y1, x2, y2 = cx - r, cy - r, cx + r, cy + r
        else:
            return None
    except (TypeError, ValueError):
        return None
    x1 = max(0, min(frame_w - 1, x1))
    y1 = max(0, min(frame_h - 1, y1))
    x2 = max(x1 + 1, min(frame_w, x2))
    y2 = max(y1 + 1, min(frame_h, y2))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def verify_local_slot_roi_changed(
    pre_frame: Any,
    post_frame: Any,
    src_box_or_pt: Any,
    dst_box_or_pt: Any = None,
    *,
    mad_threshold: float = 2.0,
    patch_radius: int = 32,
) -> bool:
    """轻量局部像素回读：检查源槽/目标槽局部区域在拖拽后是否发生可见变化。"""
    if pre_frame is None or post_frame is None:
        return True
    try:
        import numpy as np

        pre_arr = np.asarray(pre_frame)
        post_arr = np.asarray(post_frame)
    except Exception:
        return True
    if pre_arr.size == 0 or post_arr.size == 0 or pre_arr.shape != post_arr.shape:
        return True
    if not bool(np.any(pre_arr)) and not bool(np.any(post_arr)):
        return True
    fh, fw = int(pre_arr.shape[0]), int(pre_arr.shape[1])
    checked = False
    for target in (src_box_or_pt, dst_box_or_pt):
        bounds = _resolve_roi_bounds(target, fw, fh, patch_radius=patch_radius)
        if bounds is None:
            continue
        x1, y1, x2, y2 = bounds
        pre_crop = pre_arr[y1:y2, x1:x2].astype(np.float32)
        post_crop = post_arr[y1:y2, x1:x2].astype(np.float32)
        if pre_crop.size == 0:
            continue
        checked = True
        mad = float(np.mean(np.abs(pre_crop - post_crop)))
        if mad >= float(mad_threshold):
            return True
    return not checked


def drag_safe(
    executor: Optional[ActionExecutor],
    from_pt: Any,
    to_pt: Any,
    cap_w: Optional[int] = None,
    cap_h: Optional[int] = None,
    *,
    verify_fn: Optional[Callable[[], bool]] = None,
    verify_delay_s: float = 0.0,
    result_out: Optional[Dict[str, Any]] = None,
) -> bool:
    """带起止坐标校验与可选落点回读校验的安全拖拽包装函数"""
    def _set_result(ok_val: bool, reason_val: str = "") -> None:
        if isinstance(result_out, dict):
            result_out["ok"] = bool(ok_val)
            result_out["reason"] = str(reason_val or "")

    if not executor or not _is_valid_center(from_pt, cap_w=cap_w, cap_h=cap_h) or not _is_valid_center(to_pt, cap_w=cap_w, cap_h=cap_h):
        _set_result(False, "invalid_drag_coords")
        return False
    sx, sy = int(from_pt[0]), int(from_pt[1])
    ex, ey = int(to_pt[0]), int(to_pt[1])
    if not hasattr(executor, "drag"):
        _set_result(False, "executor_no_drag")
        return False

    try:
        res = executor.drag(sx, sy, ex, ey, cap_w=cap_w, cap_h=cap_h)
    except TypeError:
        res = executor.drag(sx, sy, ex, ey)

    if isinstance(res, dict) and res.get("skipped"):
        _set_result(False, str(res.get("reason") or "drag_skipped"))
        return False
    drag_ok = True if res is None else bool(res)
    if not drag_ok:
        _set_result(False, str(res.get("reason") if isinstance(res, dict) else "") or "drag_failed")
        return False

    is_dry = bool(getattr(executor, "dry_run", False))
    if not is_dry and verify_fn is not None:
        if verify_delay_s > 0.0:
            time.sleep(float(verify_delay_s))
        try:
            landed = bool(verify_fn())
        except Exception as exc:
            logger.warning("拖拽落点回读异常，按未落地处理: %s", exc)
            landed = False
        if not landed:
            logger.warning("检测到拖拽未落地（源/目标槽位未发生预期迁移），拒绝提交脏台账: (%d,%d)->(%d,%d)", sx, sy, ex, ey)
            _set_result(False, "drag_no_drop")
            return False

    _set_result(True, "")
    return True


def drag_with_readback(
    executor: Optional[ActionExecutor],
    from_pt: Any,
    to_pt: Any,
    cap_w: Optional[int] = None,
    cap_h: Optional[int] = None,
    *,
    verify_fn: Optional[Callable[[], bool]] = None,
    verify_delay_s: float = 0.0,
) -> Dict[str, Any]:
    """执行安全拖拽并返回结构化回执 ``{"ok": bool, "reason": str}``。"""
    meta: Dict[str, Any] = {"ok": False, "reason": ""}
    ok = drag_safe(
        executor,
        from_pt,
        to_pt,
        cap_w=cap_w,
        cap_h=cap_h,
        verify_fn=verify_fn,
        verify_delay_s=verify_delay_s,
        result_out=meta,
    )
    return {"ok": bool(ok), "reason": str(meta.get("reason") or ("" if ok else "drag_failed"))}


__all__ = [
    "get_ctx_resolution",
    "_is_valid_box",
    "_is_valid_center",
    "click_target",
    "_click_card_and_confirm",
    "card_left_axis",
    "is_same_button",
    "verify_local_slot_roi_changed",
    "drag_safe",
    "drag_with_readback",
]
