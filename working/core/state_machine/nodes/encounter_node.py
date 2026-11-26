# -*- coding: utf-8 -*-
"""
core/state_machine/nodes/encounter_node.py - 遭遇卡片选择节点 (StateID.ENCOUNTER)
"""
from __future__ import annotations

import logging
import re
from typing import Any, Optional, Tuple

from core.decision.board_ledger import BoardLedger
from core.decision.currency_war_policy import CurrencyWarPolicyEngine
from core.decision.equipment_engine import EquipmentManager
from core.infra.action import ActionExecutor
from core.season.repository import get_data_repository
from core.settings import GLOBAL_SETTINGS
from core.state_machine._scorer.types import is_boss_preview_card
from core.state_machine.base import ActionResult, BaseStateNode, StateID
from core.state_machine.context import PerceptionContext
from core.state_machine.nodes.shared_helpers import (
    _card_left_axis,
    _extract_slot_ocr_if_needed,
    _get_card_ocr_text,
)
from core.state_machine.subtasks import _click_card_and_confirm, find_confirm_target, get_ctx_resolution

logger = logging.getLogger("StateNodes.Encounter")

_RE_LEVEL = re.compile(r"(?:难度|Lv\.?|LV\.?|等级)\s*(\d+)")
_RE_NUM_LEVEL = re.compile(r"(\d+)\s*(?:级|星|难度)")


def _score_encounter_card_risk(text: str, high_risk_kws: Tuple[str, ...], low_risk_kws: Tuple[str, ...]) -> float:
    """计算遭遇卡片风险分（越高代表越难，越低代表越稳妥）。绝不点击刷新，固定取风险最低卡片。"""
    clean = "".join(str(text or "").split())
    risk = 0.0
    if any(k and k in clean for k in high_risk_kws):
        risk += 100.0
    if any(k and k in clean for k in low_risk_kws):
        risk -= 100.0
    star_cnt = clean.count("★")
    if star_cnt > 0:
        risk += star_cnt * 10.0
    m = _RE_LEVEL.search(clean) or _RE_NUM_LEVEL.search(clean)
    if m:
        try:
            risk += int(m.group(1)) * 5.0
        except ValueError:
            pass
    return risk


class EncounterStateNode(BaseStateNode):
    """状态 7：遭遇选择节点"""

    state_id = StateID.ENCOUNTER

    def __init__(
        self,
        policy_engine: Optional[CurrencyWarPolicyEngine] = None,
        board_ledger: Optional[BoardLedger] = None,
        equipment_mgr: Optional[EquipmentManager] = None,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.policy_engine = policy_engine
        self.board_ledger = board_ledger
        self.equipment_mgr = equipment_mgr

    def step(self, ctx: PerceptionContext, executor: ActionExecutor) -> ActionResult:
        dets = getattr(ctx, "detections", []) or []
        cap_w, cap_h = get_ctx_resolution(ctx)
        eff_w = float(cap_w or 1920)
        eff_h = float(cap_h or 1080)
        raw_cards = (
            list(ctx.get_unique_cards("slot_shop"))
            if hasattr(ctx, "get_unique_cards")
            else [d for d in dets if d.get("class_name") == "slot_shop"]
        )
        cards = [c for c in raw_cards if not is_boss_preview_card(c, eff_w, eff_h)]
        cards.sort(key=_card_left_axis)
        _extract_slot_ocr_if_needed(cards, ctx)

        confirm_btn = find_confirm_target(ctx)
        chosen_card = cards[0] if cards else None

        # 绝不点击 btn_refresh；对比左右两卡难度关键词/等级，始终选择低难度卡片求稳
        if len(cards) >= 2:
            enc_kw = get_data_repository().get_ui_keywords("encounter")
            high_risk_kws = tuple(enc_kw.get("high_risk_keywords") or GLOBAL_SETTINGS.ocr.encounter_high_risk_keywords)
            low_risk_kws = tuple(enc_kw.get("low_risk_keywords") or GLOBAL_SETTINGS.ocr.encounter_low_risk_keywords)
            scored_cards = [
                (_score_encounter_card_risk(_get_card_ocr_text(c, ctx), high_risk_kws, low_risk_kws), idx, c)
                for idx, c in enumerate(cards)
            ]
            scored_cards.sort(key=lambda item: (item[0], item[1]))
            chosen_card = scored_cards[0][2]

        if chosen_card or confirm_btn:
            ok = _click_card_and_confirm(executor, chosen_card, confirm_btn, ctx=ctx)
            if not ok:
                return ActionResult(
                    success=False,
                    action_type="encounter_click_failed",
                    message="遭遇卡片或确认按钮坐标无效，点击失败",
                )
            return ActionResult(
                success=True,
                action_type="encounter_confirmed" if confirm_btn else "encounter_confirm_pending",
                message="已选择遭遇卡片并确认" if confirm_btn else "已选择遭遇卡片，等待确认按钮",
            )

        return ActionResult(success=True, action_type="encounter_idle", message="等待遭遇卡片")


__all__ = ["EncounterStateNode"]
