from __future__ import annotations
import logging
from typing import Any, Optional
from core.decision.board_ledger import BoardLedger
from core.decision.currency_war_policy import CurrencyWarPolicyEngine
from core.decision.equipment_engine import EquipmentManager, is_functional_item
from core.infra.action import ActionExecutor
from core.season.manager import get_season_manager
from core.settings import GLOBAL_SETTINGS
from core.state_machine.base import ActionResult, BaseStateNode, StateID
from core.state_machine.context import PerceptionContext
from core.state_machine.subtasks import _click_card_and_confirm, click_target, find_confirm_button_by_ocr
logger = logging.getLogger("StateNodes.Armament")
def _resolve_eq(node: Any, name: Any) -> str: resolve = getattr(getattr(node, "equipment_mgr", None), "resolve_equipment_name", None); return resolve(name) if callable(resolve) else str(name or "").strip()
def _field_optimal_advs(node: Any) -> list:
    out: list = []
    if not (node.board_ledger and node.equipment_mgr): return out
    fields = [f for f in getattr(node.board_ledger, "field_slots", []) if getattr(f, "is_occupied", False) and getattr(f, "role_name", "") and not getattr(f, "is_placeholder", False)]; scorer = getattr(node.policy_engine, "calculate_role_score", None) if node.policy_engine else None
    if callable(scorer): fields.sort(key = lambda f: float(scorer(f.role_name)), reverse = True)
    for f in fields:
        opts = node.equipment_mgr.get_character_optimal_equipments(f.role_name)
        if opts: out.append((f.role_name, opts))
    return out
def _guide_equip_priorities(node: Any) -> Any:
    lm_scorer = getattr(node.policy_engine, "lineup_model_scorer", None) if node.policy_engine else None
    if lm_scorer is None or not getattr(lm_scorer, "has_guides", False): return None
    if not hasattr(lm_scorer, "get_guide_equipment_priorities"): return None
    try:
        from core.decision.lineup_model_scorer import collect_live_match_context
        mctx = collect_live_match_context(node.policy_engine); owned = [f.role_name for f in getattr(node.board_ledger, "field_slots", []) if getattr(f, "is_occupied", False) and getattr(f, "role_name", "")]
        return lm_scorer.get_guide_equipment_priorities(owned_roles = owned, stage_plane = mctx["stage_plane"], environment = mctx["environment"], strategies = mctx["strategies"], items = mctx["items"], main_bond = mctx["main_bond"], top_k = 3,)
    except Exception: return None
def _synergy_bonus(node: Any, std_name: str, backpack_items: list, field_advs: list) -> tuple:
    season_mgr = get_season_manager(); buyer = node.equipment_mgr
    best_bonus, best_reason = 0.0, ""
    for bp in backpack_items:
        synth = getattr(buyer, "synthesize_items", None); product = (synth(bp, std_name) if callable(synth) else None) or (season_mgr.get_synthesis_product(bp, std_name) if season_mgr else None)
        if not product: continue
        prod_std = _resolve_eq(node, product) or product; hit_carry = False
        for carry_idx, (r_name, opts) in enumerate(field_advs):
            if prod_std not in opts: continue
            rank = opts.index(prod_std); bonus = (35.0 + (6 - rank) * 3.0) * max(0.4, 1.0 - carry_idx * 0.2) + buyer.calculate_item_score(prod_std)
            if bonus > best_bonus: best_bonus = bonus; best_reason = f"与【{bp}】合成【{r_name}】第{rank + 1}神装【{prod_std}】"
            hit_carry = True; break
        if not hit_carry and best_bonus <= 0.0: best_bonus = float(GLOBAL_SETTINGS.equipment.synthesis_bonus_score); best_reason = f"与【{bp}】合成【{prod_std}】"
    return best_bonus, best_reason
def _ingredient_bonus(node: Any, std_name: str, field_advs: list) -> tuple:
    for carry_idx, (r_name, opts) in enumerate(field_advs):
        for rank, adv_name in enumerate(opts):
            comps = node.equipment_mgr.get_advanced_item_components(adv_name)
            if comps and (std_name == comps[0] or std_name == comps[1]): gain = (15.0 + (6 - rank) * 1.5) * max(0.4, 1.0 - carry_idx * 0.2); return gain, f"储备主力【{r_name}】神装【{adv_name}】配方原料"
    return 0.0, ""
def _candidate_score(node: Any, std_name: str, main_bond: str, support_bonds: set, field_advs: list, backpack_items: list, guide_prio: Any) -> tuple:
    score = node.equipment_mgr.calculate_item_score(std_name); reason = "常规装备"
    if not std_name or is_functional_item(std_name): return score, reason
    matched_top6 = False
    if main_bond and f"{main_bond}星徽" == std_name:
        score += 65.0; reason = f"主羁绊【{main_bond}】核心转职星徽"
        matched_top6 = True
    elif support_bonds and any(f"{sb}星徽" == std_name for sb in support_bonds):
        score += 48.0; reason = f"辅助羁绊星徽【{std_name}】"
        matched_top6 = True
    else:
        for carry_idx, (r_name, opts) in enumerate(field_advs):
            if std_name in opts:
                rank = opts.index(std_name); score += (50.0 + (6 - rank) * 5.0) * max(0.4, 1.0 - carry_idx * 0.2)
                reason = f"命中主力【{r_name}】第{rank + 1}顺位神装"; matched_top6 = True
                break
    if not matched_top6:
        bonus, bonus_reason = _synergy_bonus(node, std_name, backpack_items, field_advs)
        if bonus <= 0.0: bonus, bonus_reason = _ingredient_bonus(node, std_name, field_advs)
        if bonus > 0.0: score += bonus; reason = bonus_reason
    if isinstance(guide_prio, dict):
        adv_p = list(guide_prio.get("advanced_priority") or ()); basic_p = list(guide_prio.get("basic_priority") or ())
        if std_name in adv_p: score += max(12.0, 26.0 - adv_p.index(std_name) * 2.5); reason = f"{reason}+攻略核心成装"
        elif std_name in basic_p: score += max(6.0, 15.0 - basic_p.index(std_name) * 2.0); reason = f"{reason}+攻略优先散件"
    return score, reason
class ArmamentBoxStateNode(BaseStateNode):
    state_id = StateID.ARMAMENT_BOX
    def __init__(self, equipment_mgr: Optional[EquipmentManager] = None, board_ledger: Optional[BoardLedger] = None, policy_engine: Optional[CurrencyWarPolicyEngine] = None, * args: Any, ** kwargs: Any,) -> None:
        super().__init__(* args, ** kwargs); self.equipment_mgr = equipment_mgr or EquipmentManager()
        self.board_ledger = board_ledger or BoardLedger(); self.policy_engine = policy_engine or CurrencyWarPolicyEngine()
    def step(self, ctx: PerceptionContext, executor: ActionExecutor) -> ActionResult:
        dets = getattr(ctx, "detections", []) or []; items = [d for d in dets if d.get("class_name") in ("slot_item", "slot_shop") and not d.get("is_empty", False)]
        confirm_btn = find_confirm_button_by_ocr(ctx)
        if not items:
            if confirm_btn:
                if not click_target(executor, confirm_btn, ctx = ctx): return ActionResult(success = False, action_type = "armament_box_click_failed", message = "战备箱确认按钮坐标无效或点击失败",)
                return ActionResult(success = True, action_type = "armament_box_confirmed", message = "直接确认战备箱")
            return ActionResult(success = True, action_type = "armament_box_idle", message = "等待战备箱选项")
        backpack_items = [_resolve_eq(self, it.item_name) or it.item_name for it in (self.board_ledger.unassigned_items if self.board_ledger else []) if getattr(it, "item_name", "")]; field_advs = _field_optimal_advs(self)
        main_bond = getattr(self.policy_engine, "main_bond", "") if self.policy_engine else ""; get_supports = getattr(self.policy_engine, "get_active_support_bonds", None) if self.policy_engine else None
        support_bonds = set(get_supports()) if callable(get_supports) else set(); guide_prio = _guide_equip_priorities(self)
        scored = []
        for idx, it in enumerate(items):
            m = it.get("match"); raw_name = ((m.get("friendly_name") or m.get("canonical_name", "")) if isinstance(m, dict) else "") or it.get("name", "")
            std_name = _resolve_eq(self, raw_name) or raw_name; score, reason = _candidate_score(self, std_name, main_bond, support_bonds, field_advs, backpack_items, guide_prio)
            scored.append({"item": it, "name": std_name or raw_name or "战备物品", "score": round(score, 4), "idx": idx, "reason": reason,})
        scored.sort(key = lambda x: (x["score"], - x["idx"]), reverse = True); winner = scored[0]
        if not _click_card_and_confirm(executor, winner["item"], confirm_btn, ctx = ctx): return ActionResult(success = False, action_type = "armament_box_click_failed", message = f"战备【{winner['name']}】坐标无效或点击失败",)
        return ActionResult(success = True, action_type = "armament_box_picked", message = f"已选取战备【{winner['name']}】({winner['reason']})并确认",)
__all__ = ["ArmamentBoxStateNode"]
