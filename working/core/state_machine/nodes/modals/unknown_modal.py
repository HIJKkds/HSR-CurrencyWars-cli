# -*- coding: utf-8 -*-
"""
core/state_machine/nodes/modals/unknown_modal.py - 强制退出、忽略面板（翡翠黑市）与未知弹窗采样兜底插件

完整保留 B 类未完成功能：`_save_unknown_modal_sample` 10s 限流样本落盘 `captures/bad_cases/`。
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from core.infra.action import ActionExecutor
from core.state_machine.base import ActionResult
from core.state_machine.context import PerceptionContext
from core.state_machine.nodes.modals.base import SpecialModalContext, click_safe_exit

logger = logging.getLogger("StateNodes.SpecialModals.Unknown")

_FALLBACK_IGNORED_KWS: Tuple[str, ...] = ("翡翠", "黑市", "翡翠黑市")


def save_unknown_modal_sample(
    node: Any,
    ctx: PerceptionContext,
    cards_with_ocr: List[Tuple[Dict[str, Any], str]],
) -> None:
    """未知特殊多选弹窗落盘 1 份截图与 OCR 摘要到 captures/bad_cases/（10s 限流），便于收集真实样本。"""
    now = time.monotonic()
    last_ts = float(getattr(node, "_last_badcase_save_ts", 0.0) or 0.0)
    if now - last_ts < 10.0:
        return
    frame = getattr(ctx, "frame", None)
    if frame is None or getattr(frame, "size", 0) == 0:
        return
    try:
        import datetime as _dt
        import cv2
        from core.infra.config import get_project_root

        bad_dir = Path(get_project_root()) / "captures" / "bad_cases"
        bad_dir.mkdir(parents=True, exist_ok=True)
        ts = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        img_path = bad_dir / f"special_unknown_{ts}.png"
        ok, buf = cv2.imencode(".png", frame)
        if ok:
            buf.tofile(str(img_path))
        meta = {
            "timestamp": ts,
            "card_ocr": [txt for _, txt in cards_with_ocr],
            "all_ocr": str(getattr(ctx, "all_ocr_text", "") or "")[:600],
        }
        (bad_dir / f"special_unknown_{ts}.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        if hasattr(node, "_last_badcase_save_ts"):
            node._last_badcase_save_ts = now
    except Exception as exc:
        logger.debug("保存未知特殊多选样本失败: %s", exc)


class ForceExitHandler:
    """特殊覆盖强制安全退出插件 (priority=10)。"""

    name = "force_safe_exit"
    priority = 10

    def match(self, modal_ctx: SpecialModalContext) -> Optional[bool]:
        return True if modal_ctx.special_prefs.get("force_safe_exit") else None

    def execute(
        self,
        modal_ctx: SpecialModalContext,
        matched: Any,
        executor: ActionExecutor,
    ) -> ActionResult:
        click_safe_exit(executor, modal_ctx.ctx)
        return ActionResult(
            success=True,
            action_type="special_override_exit",
            message="命中 special_multi_select_preferences.force_safe_exit，点击左下角安全空位退出",
        )


class IgnoredPanelHandler:
    """显式忽略面板插件（如翡翠黑市）(priority=20)。"""

    name = "ignored_panels"
    priority = 20

    def match(self, modal_ctx: SpecialModalContext) -> Optional[Tuple[str, ...]]:
        kw_section = modal_ctx.ui_keywords.get("ignored_panels") or {}
        ignored_kws = tuple(
            (modal_ctx.special_cfg.get("ignored_panels") or {}).get("keywords")
            or kw_section.get("keywords")
            or _FALLBACK_IGNORED_KWS
        )
        if any(kw and kw in modal_ctx.all_card_text for kw in ignored_kws):
            return ignored_kws
        return None

    def execute(
        self,
        modal_ctx: SpecialModalContext,
        matched: Any,
        executor: ActionExecutor,
    ) -> ActionResult:
        click_safe_exit(executor, modal_ctx.ctx)
        return ActionResult(
            success=True,
            action_type="special_ignored_exit",
            message="检测到翡翠黑市/忽略面板特征，直接点击左下角安全空位退出",
        )


class UnknownModalHandler:
    """未知弹窗兜底插件：10s 限流保存未知弹窗样本后点击安全空位退出 (priority=999)。"""

    name = "unknown_modal"
    priority = 999

    def match(self, modal_ctx: SpecialModalContext) -> Optional[bool]:
        return True

    def execute(
        self,
        modal_ctx: SpecialModalContext,
        matched: Any,
        executor: ActionExecutor,
    ) -> ActionResult:
        save_unknown_modal_sample(modal_ctx.node, modal_ctx.ctx, modal_ctx.cards_with_ocr)
        click_safe_exit(executor, modal_ctx.ctx)
        return ActionResult(
            success=True,
            action_type="special_default_exit",
            message="特殊多选未匹配已配置业务分支（翡翠黑市/未知弹窗），点击左下角安全空位退出",
        )


__all__ = [
    "ForceExitHandler",
    "IgnoredPanelHandler",
    "UnknownModalHandler",
    "save_unknown_modal_sample",
]
