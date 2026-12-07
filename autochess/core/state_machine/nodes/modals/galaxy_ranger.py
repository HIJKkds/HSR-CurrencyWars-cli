from __future__ import annotations
from typing import Any, Dict, List, Optional, Sequence, Tuple
from core.decision.mechanics.traits import get_trait_registry
from core.infra.action import ActionExecutor
from core.state_machine.base import ActionResult
from core.state_machine.context import PerceptionContext
from core.state_machine.flows import PickTopKAndConfirmFlow
from core.state_machine.nodes.modals.base import (SpecialModalContext, det_center, extract_role_from_ocr, resolve_role_name,)
_FALLBACK_EXCLUDED_ROLE = "不死途"; _FALLBACK_BOND_NAME = "巡海游侠"
class GalaxyRangerHandler:
    name = "galaxy_ranger"; priority = 70
    def _get_excluded_roles(self, modal_ctx: SpecialModalContext) -> List[str]:
        gr_kw = modal_ctx.ui_keywords.get("galaxy_ranger") or {}
        try: from_traits = list(get_trait_registry().get_ranger_excluded_roles())
        except Exception: from_traits = []
        base = from_traits or list(gr_kw.get("excluded_roles") or (_FALLBACK_EXCLUDED_ROLE,)); return [str(r).strip() for r in base if str(r).strip()]
    def match (self, modal_ctx: SpecialModalContext) -> Optional[List[Tuple[Dict[str, Any], str]]]:
        if not (3 <= len(modal_ctx.shop_cards) <= 4) or modal_ctx.modal_confirm_btn is None: return None
        bl = modal_ctx.board_ledger
        if bl is None or not hasattr(bl, "get_front_row_roles"): return None
        excluded_roles = self._get_excluded_roles(modal_ctx); front_roles = bl.get_front_row_roles(exclude_roles = excluded_roles)
        if not front_roles: return None
        excluded_set = set(excluded_roles); ranger_matched: List[Tuple[Dict[str, Any], str]] = []
        for card, txt in modal_ctx.cards_with_ocr:
            hit_role = extract_role_from_ocr(txt, front_roles)
            if hit_role and hit_role not in excluded_set: ranger_matched.append((card, hit_role))
        return ranger_matched if len(ranger_matched) >= 2 else None
    def execute(self, modal_ctx: SpecialModalContext, matched: List[Tuple[Dict[str, Any], str]], executor: ActionExecutor,) -> ActionResult:
        ctx = modal_ctx.ctx; pe = modal_ctx.policy_engine
        bl = modal_ctx.board_ledger; prefs = modal_ctx.special_prefs
        gr_kw = modal_ctx.ui_keywords.get("galaxy_ranger") or {}; bond_name = str(gr_kw.get("bond_name") or _FALLBACK_BOND_NAME)
        excluded_set = {resolve_role_name(pe, str(r)) or str(r).strip() for r in (prefs.get("ranger_excluded_roles") or ()) if str(r).strip()}; preferred_set = {resolve_role_name(pe, str(r)) or str(r).strip() for r in (prefs.get("ranger_preferred_roles") or ()) if str(r).strip()}
        pool = [pair for pair in matched if (resolve_role_name(pe, pair[1]) or pair[1]) not in excluded_set and pair[1] not in excluded_set] or matched
        ml_bonuses: Dict[str, float] = {}
        lm_scorer = getattr(pe, "lineup_model_scorer", None) if pe is not None else None
        if lm_scorer is not None and getattr(lm_scorer, "is_available", False) and bl is not None:
            try:
                board_r = [str(getattr(u, "role_name", "") or "").strip() for u in (getattr(bl, "field_slots", ()) or ()) if getattr(u, "is_occupied", False) and getattr(u, "role_name", "")]
                bench_r = [str(getattr(u, "role_name", "") or "").strip() for u in (getattr(bl, "bench_slots", ()) or ()) if getattr(u, "is_occupied", False) and getattr(u, "role_name", "")]
                cand_r = [r for _, r in pool if r]
                ml_bonuses = lm_scorer.score_candidates(board_r, bench_r, cand_r, ctx=ctx, ledger=bl) or {}
            except Exception:
                ml_bonuses = {}
        def _score_ranger_role(role: str) -> float:
            if pe is None: sc = 100.0
            elif hasattr(pe, "_score_role_effective"): sc = float(pe._score_role_effective(role))
            else: sc = float(pe.calculate_role_score(role))
            std_r = resolve_role_name(pe, role) or role
            sc += float(ml_bonuses.get(role, ml_bonuses.get(std_r, 0.0)) or 0.0)
            if role in preferred_set or std_r in preferred_set: sc += 500.0
            return sc
        role_by_id = {id(card): role for card, role in pool}; picked_roles: List[str] = []
        def _on_complete(selected: Sequence[Dict[str, Any]], _c: PerceptionContext, _exe: ActionExecutor,) -> None:
            if not selected: return
            w_role = role_by_id.get(id(selected[0]), "")
            if w_role:
                picked_roles.append(w_role)
                if bl is not None and hasattr(bl, "record_temporary_bond"): bl.record_temporary_bond(w_role, bond_name)
        flow = PickTopKAndConfirmFlow(scanner = lambda _c: [card for card, _ in pool], scorer = lambda card, _c: _score_ranger_role(role_by_id.get(id(card), "")), top_k = 1, confirm_locator = lambda _c: modal_ctx.modal_confirm_btn, on_complete = _on_complete, click_delay_s = 0.15, dedup_same_button = False, picked_action_type = "special_ranger_picked", failed_action_type = "special_ranger_click_failed",); res = flow.run_detailed(ctx, executor)
        if not res.success or not res.selected_candidates:
            ranked = sorted(pool, key = lambda pair: (_score_ranger_role(pair[1]), - det_center(pair[0])[0]), reverse = True,); fallback_role = ranked[0][1] if ranked else ""
            return ActionResult(success = False, action_type = "special_ranger_click_failed", message = f"巡海游侠点击前排角色【{fallback_role}】或确认失败",)
        winner_role = picked_roles[0] if picked_roles else role_by_id.get(id(res.selected_candidates[0]), ""); return ActionResult(success = True, action_type = "special_ranger_picked", message = f"{bond_name}已选定前排最高权重角色【{winner_role}】加入羁绊并确认",)
__all__ = ["GalaxyRangerHandler"]
