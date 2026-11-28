# -*- coding: utf-8 -*-
"""
core/state_machine/nodes/modals/chimera_garden.py - 奇美拉花园弹窗插件

保留 B 类 TODO_ 前缀过滤、阶段权重打分与「确认选择」btn_battle 点击逻辑。
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from core.infra.action import ActionExecutor
from core.state_machine.base import ActionResult
from core.state_machine.context import PerceptionContext
from core.state_machine.flows import PickTopKAndConfirmFlow
from core.state_machine.nodes.modals.base import (
    SpecialModalContext,
    det_center,
    find_modal_confirm_button,
)
from core.state_machine.subtasks import click_target, extract_detection_ocr_text

_DEFAULT_TODO_PREFIX = "TODO_"
_DEFAULT_TRIGGER_KWS = ("奇美拉", "奇美拉花园")
_DEFAULT_CONFIRM_KWS = ("确认选择",)


def find_confirm_selection_btn(
    ctx: PerceptionContext,
    ui_keywords: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """优先寻找 OCR 文本含「确认选择」的 btn_battle/btn_confirm，找不到再回退通用弹窗确认键。"""
    ch_kw = (ui_keywords or {}).get("chimera_garden") or {}
    confirm_kws = [
        str(k).strip()
        for k in (ch_kw.get("confirm_button_keywords") or _DEFAULT_CONFIRM_KWS)
        if str(k).strip()
    ]
    dets = getattr(ctx, "detections", []) or []
    for det in dets:
        if det.get("class_name") not in ("btn_battle", "btn_confirm"):
            continue
        txt = "".join(str(extract_detection_ocr_text(det, ctx) or "").split())
        if any(kw in txt for kw in confirm_kws):
            return det
    return find_modal_confirm_button(ctx)


def match_chimera_garden_cards(
    cards_with_ocr: List[Tuple[Dict[str, Any], str]],
    chimera_cfg: Dict[str, Any],
    full_ocr_text: str,
    ui_keywords: Optional[Dict[str, Any]] = None,
) -> List[Tuple[Dict[str, Any], str]]:
    """匹配奇美拉花园子状态：自动跳过 TODO_ 占位项。"""
    ch_kw = (ui_keywords or {}).get("chimera_garden") or {}
    todo_prefix = str(ch_kw.get("todo_prefix") or _DEFAULT_TODO_PREFIX)
    by_name = chimera_cfg.get("by_name") if isinstance(chimera_cfg.get("by_name"), dict) else {}
    trigger_kws = [
        str(k).strip()
        for k in (chimera_cfg.get("trigger_keywords") or ch_kw.get("trigger_keywords") or _DEFAULT_TRIGGER_KWS)
        if str(k).strip()
    ]

    kw_pairs: List[Tuple[str, str]] = []
    for cname, entry in by_name.items():
        cn = str(cname or "").strip()
        if not cn or cn.startswith(todo_prefix):
            continue
        kw_pairs.append((cn, cn))
        if isinstance(entry, dict):
            for alias in entry.get("aliases") or ():
                al = str(alias or "").strip()
                if al and not al.startswith(todo_prefix):
                    kw_pairs.append((al, cn))

    if not kw_pairs:
        # 无详细全量奇美拉配置文本时：只要触发词命中即返回全部卡片（由执行层默认选最左侧确保对局顺利通过）
        if cards_with_ocr and any(tk in full_ocr_text for tk in trigger_kws):
            ordered = sorted(cards_with_ocr, key=lambda pair: det_center(pair[0])[0])
            return [(c, ("".join(str(t or "").split())[:16] or f"奇美拉选项{i + 1}")) for i, (c, t) in enumerate(ordered)]
        return []

    kw_pairs.sort(key=lambda pair: len(pair[0]), reverse=True)
    matched: List[Tuple[Dict[str, Any], str]] = []
    seen_cards: Set[int] = set()
    for idx, (card, txt) in enumerate(cards_with_ocr):
        clean_txt = "".join(str(txt or "").split())
        if not clean_txt:
            continue
        for kw, canonical in kw_pairs:
            if kw in clean_txt and idx not in seen_cards:
                matched.append((card, canonical))
                seen_cards.add(idx)
                break

    if len(matched) >= 2:
        return matched
    if len(matched) == 1 and any(tk in full_ocr_text for tk in trigger_kws):
        return matched
    return []


class ChimeraGardenHandler:
    """奇美拉花园弹窗插件：保留 TODO_ 过滤、阶段权重打分与「确认选择」btn_battle。"""

    name = "chimera_garden"
    priority = 50

    def match(self, modal_ctx: SpecialModalContext) -> Optional[List[Tuple[Dict[str, Any], str]]]:
        matched = match_chimera_garden_cards(
            modal_ctx.cards_with_ocr,
            modal_ctx.chimera_cfg,
            modal_ctx.full_ocr_text,
            ui_keywords=modal_ctx.ui_keywords,
        )
        return matched if matched else None

    def execute(
        self,
        modal_ctx: SpecialModalContext,
        matched: List[Tuple[Dict[str, Any], str]],
        executor: ActionExecutor,
    ) -> ActionResult:
        ctx = modal_ctx.ctx
        chimera_cfg = modal_ctx.chimera_cfg or {}
        by_name = chimera_cfg.get("by_name") if isinstance(chimera_cfg.get("by_name"), dict) else {}
        default_w = float(chimera_cfg.get("default_weight", 60.0) or 60.0)
        ov_weights = (
            modal_ctx.special_prefs.get("chimera_weights")
            if isinstance(modal_ctx.special_prefs.get("chimera_weights"), dict)
            else {}
        )

        stage_str = ""
        try:
            from core.state_machine.match_state import GLOBAL_MATCH_STATE

            stage_str = str(getattr(GLOBAL_MATCH_STATE, "stage", "") or "").strip()
        except Exception:
            stage_str = ""
        if not stage_str:
            stage_str = str(getattr(ctx, "stage_code", "") or "").strip()

        def _score_chimera(cname: str) -> float:
            if cname in ov_weights:
                try:
                    return float(ov_weights[cname])
                except (TypeError, ValueError):
                    pass
            entry = by_name.get(cname)
            if isinstance(entry, (int, float)):
                return float(entry)
            if not isinstance(entry, dict):
                return default_w

            stage_map = entry.get("stage_weights")
            if isinstance(stage_map, dict) and stage_str:
                if stage_str in stage_map:
                    return float(stage_map[stage_str])
                plane_prefix = stage_str.split("-")[0] + "-" if "-" in stage_str else stage_str
                if plane_prefix in stage_map:
                    return float(stage_map[plane_prefix])
                plane_num = stage_str.split("-")[0]
                if plane_num in stage_map:
                    return float(stage_map[plane_num])

            return float(entry.get("weight", default_w) or default_w)

        ranked = sorted(
            matched,
            key=lambda pair: (_score_chimera(pair[1]), -det_center(pair[0])[0]),
            reverse=True,
        )
        winner_card, winner_name = ranked[0]
        winner_score = _score_chimera(winner_name)

        confirm_btn = find_confirm_selection_btn(ctx, ui_keywords=modal_ctx.ui_keywords)
        if confirm_btn is None:
            if not click_target(executor, winner_card, ctx=ctx):
                return ActionResult(
                    success=False,
                    action_type="special_chimera_click_failed",
                    message=f"奇美拉花园点击【{winner_name}】失败",
                )
            return ActionResult(
                success=False,
                action_type="special_chimera_confirm_missing",
                message=f"奇美拉花园已选定【{winner_name}】，但未找到 OCR 为「确认选择」的 btn_battle",
            )

        name_by_id = {id(card): cname for card, cname in matched}
        flow = PickTopKAndConfirmFlow(
            scanner=lambda _c: [card for card, _ in matched],
            scorer=lambda card, _c: _score_chimera(name_by_id.get(id(card), "")),
            top_k=1,
            confirm_locator=lambda _c: confirm_btn,
            click_delay_s=0.15,
            dedup_same_button=False,
            picked_action_type="special_chimera_garden_picked",
            failed_action_type="special_chimera_click_failed",
        )
        res = flow.run_detailed(ctx, executor)
        if not res.success:
            return ActionResult(
                success=False,
                action_type="special_chimera_confirm_failed",
                message=f"奇美拉花园点击或「确认选择」失败（目标=【{winner_name}】）",
            )

        # 确认选定奇美拉后，将本次选中的规范/OCR 名称登记进全局临时记录表 GLOBAL_MATCH_STATE.selected_chimeras，
        # 作为后续奇美拉协同策略与对局汇总查询的引子。
        picked_name = (
            name_by_id.get(id(res.selected_items[0]), winner_name)
            if getattr(res, "selected_items", None)
            else winner_name
        )
        try:
            from core.state_machine.match_state import GLOBAL_MATCH_STATE

            GLOBAL_MATCH_STATE.add_selected_chimera(picked_name)
        except Exception:
            pass

        return ActionResult(
            success=True,
            action_type="special_chimera_garden_picked",
            message=(
                f"奇美拉花园已选定【{picked_name}】"
                f"(节点={stage_str or '未知'}, 评分={winner_score:.1f}) 并点击「确认选择」"
            ),
        )


__all__ = [
    "ChimeraGardenHandler",
    "find_confirm_selection_btn",
    "match_chimera_garden_cards",
]
