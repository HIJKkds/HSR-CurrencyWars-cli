# -*- coding: utf-8 -*-
"""core/decision/rules/supply_rules.py - Layer III 补给/装备组合评分与选列规则。"""
from __future__ import annotations
from typing import Any, Dict, List, Optional, Sequence, Tuple
from core.decision._duck import _get
from core.decision.mechanics._repo import fetch_data_repository
from core.decision.mechanics.equipment_catalog import is_functional_item
from core.decision.rules.shop_rules import resolve_eval_stage
_EMPTY_ITEM_TOKENS = ("empty", "none", "null", "")
_BAG_EMPTY_TOKENS = ("empty", "none", "null", "空")
_EMBLEM_SUFFIX_FALLBACK = "星徽"
def _emblem_suffix() -> str:
    try: return str(fetch_data_repository().get_emblem_suffix() or "").strip() or _EMBLEM_SUFFIX_FALLBACK
    except Exception: return _EMBLEM_SUFFIX_FALLBACK
def _is_empty_item_name(name: Any) -> bool:
    s = str(name or "").strip().lower(); return s in _EMPTY_ITEM_TOKENS or "empty" in s or s in ("空", "未知")
def _ocr_text(det: Dict[str, Any]) -> str:
    ocr = det.get("ocr"); return str(det.get("ocr_text") or det.get("text") or (ocr.get("raw_text") if isinstance(ocr, dict) else "") or "")
def _std_name(eq_mgr: Any, name: str) -> str:
    return (eq_mgr.resolve_equipment_name(name) or name) if (eq_mgr is not None and name and hasattr(eq_mgr, "resolve_equipment_name")) else name
def _best_slot(name: str, advs: Sequence[Tuple[str, List[str]]]) -> Optional[Tuple[int, int, float]]:
    hit = next(((idx, opts.index(name)) for idx, (_role, opts) in enumerate(advs) if name in opts), None)
    return (hit[0], hit[1], max(0.4, 1.0 - hit[0] * 0.2)) if hit else None
def _synth_bonus(eq_mgr: Any, std_name: str, advs: Sequence[Tuple[str, List[str]]], bag_items: Any) -> float:
    if bag_items is None:
        try: from core.state_machine.match_state import GLOBAL_MATCH_STATE; bag_items = getattr(GLOBAL_MATCH_STATE, "bag_items", ()) or ()
        except Exception: bag_items = ()
    resolved: List[str] = []
    for bp in bag_items or ():
        raw = bp.strip() if isinstance(bp, str) else str(_get(bp, "item_name", "") or "").strip()
        st = _std_name(eq_mgr, raw) if raw and raw.lower() not in _BAG_EMPTY_TOKENS else ""; resolved.extend([st] if st else [])
    if not resolved: return 0.0
    synth_fn = getattr(eq_mgr, "synthesize_items", None)
    if not callable(synth_fn):
        try: from core.season.manager import get_season_manager; synth_fn = get_season_manager().get_synthesis_product
        except Exception: synth_fn = None
    best = 0.0
    if not callable(synth_fn): return best
    for bp_std in resolved:
        product = synth_fn(bp_std, std_name)
        if not product: continue
        slot = _best_slot(_std_name(eq_mgr, product), advs)
        if slot is not None: best = max(best, (35.0 + (6 - slot[1]) * 3.0) * slot[2])
    return best
def _component_bonus(eq_mgr: Any, std_name: str, advs: Sequence[Tuple[str, List[str]]]) -> float:
    for carry_idx, (_role, opts) in enumerate(advs):
        for rank, adv_name in enumerate(opts):
            comps = eq_mgr.get_advanced_item_components(adv_name)
            if comps and (std_name == comps[0] or std_name == comps[1]): return (15.0 + (6 - rank) * 1.5) * max(0.4, 1.0 - carry_idx * 0.2)
    return 0.0
class SupplyRules:
    @staticmethod
    def score_supply_item(engine: Any, item_det: Dict[str, Any], eq_mgr: Any, field_optimal_advs: List[Tuple[str, List[str]]], *,
                          bag_items: Optional[Sequence[Any]] = None, guide_equip_prio: Optional[Dict[str, Any]] = None) -> Tuple[float, str, bool]:
        m = item_det.get("match"); raw_name = ((m.get("friendly_name") or m.get("canonical_name", "")) if isinstance(m, dict) else "") or str(item_det.get("name") or item_det.get("item_name") or "")
        if _is_empty_item_name(raw_name): return 0.0, "", False
        std_name, base_score, is_high_value = _std_name(eq_mgr, raw_name), 0.0, False
        try: base_score = float(eq_mgr.calculate_item_score(std_name)) if (eq_mgr is not None and std_name and hasattr(eq_mgr, "calculate_item_score")) else 0.0
        except Exception: base_score = 0.0
        if std_name and not is_functional_item(std_name):
            emblem_suffix = _emblem_suffix()
            if engine.main_bond and f"{engine.main_bond}{emblem_suffix}" == std_name: base_score += 65.0; is_high_value = True
            elif hasattr(engine, "get_active_support_bonds") and any(f"{sb}{emblem_suffix}" == std_name for sb in (engine.get_active_support_bonds() or ())): base_score += 48.0; is_high_value = True
            else:
                slot = _best_slot(std_name, field_optimal_advs)
                if slot is not None: base_score += (50.0 + (6 - slot[1]) * 5.0) * slot[2]; is_high_value = True
                elif field_optimal_advs and eq_mgr is not None:
                    synth_bonus = _synth_bonus(eq_mgr, std_name, field_optimal_advs, bag_items)
                    if synth_bonus > 0.0: base_score += synth_bonus; is_high_value = True
                    elif hasattr(eq_mgr, "get_advanced_item_components"): base_score += _component_bonus(eq_mgr, std_name, field_optimal_advs)
        if isinstance(guide_equip_prio, dict) and std_name and not is_functional_item(std_name):
            for key, top, step, floor in (("advanced_priority", 28.0, 2.5, 12.0), ("basic_priority", 16.0, 2.0, 6.0)):
                prio = list(guide_equip_prio.get(key) or ())
                if std_name in prio: base_score += max(floor, top - prio.index(std_name) * step); is_high_value = is_high_value or key == "advanced_priority"; break
        ov = engine.special_overrides; supply_kws = getattr(ov, "supply_priority_keywords", None) if ov is not None else None
        if isinstance(supply_kws, dict) and supply_kws:
            combined_txt = f"{std_name} {raw_name} {_ocr_text(item_det)}".strip()
            for kw, bonus in supply_kws.items():
                if kw and kw in combined_txt: base_score += float(bonus); is_high_value = True
        return round(base_score, 4), (std_name or raw_name), is_high_value
    @classmethod
    def plan_supply_decision(cls, engine: Any, ctx: Any, field_units: Optional[Sequence[Any]] = None, bench_units: Optional[Sequence[Any]] = None,
                             has_refreshed: bool = False, *, equipment_mgr: Optional[Any] = None, role_refresh_threshold: float = 150.0,
                             item_score_weight: float = 1.0) -> Dict[str, Any]:
        engine.derive_main_bond(field_units, bench_units); dets = getattr(ctx, "detections", []) if ctx else []
        shop_cards = ctx.get_unique_cards("slot_shop") if hasattr(ctx, "get_unique_cards") else [d for d in dets if d.get("class_name") == "slot_shop"]
        item_cards = [d for d in dets if d.get("class_name") == "slot_item"]; refresh_btn = next((d for d in dets if d.get("class_name") == "btn_refresh"), None)
        confirm_btn = next((d for d in dets if d.get("class_name") in ("btn_battle", "btn_confirm")), None); eq_mgr = equipment_mgr
        if eq_mgr is None and item_cards:
            try: from core.decision.equipment_engine import EquipmentManager; eq_mgr = EquipmentManager()
            except Exception: eq_mgr = None
        field_count = len(field_units or ()); eval_stage = "late" if field_count >= 8 else ("mid" if field_count >= 5 else "early"); field_optimal_advs: List[Tuple[str, List[str]]] = []
        if eq_mgr is not None and field_units:
            seen_field, ranked_field = set(), []
            for u in field_units:
                rn = engine._extract_unit_raw_name(u)
                if rn and rn not in seen_field: seen_field.add(rn); ranked_field.append((engine._score_role_effective(rn, stage=eval_stage), rn))
            ranked_field.sort(key=lambda x: x[0], reverse=True)
            field_optimal_advs.extend([(rn, opts) for _sc, rn in ranked_field for opts in (eq_mgr.get_character_optimal_equipments(rn),) if opts])
        def _geo(d: Dict[str, Any]) -> Tuple[float, float]:
            if isinstance(b := d.get("box"), (list, tuple)) and len(b) >= 4 and float(b[2]) > float(b[0]): return (float(b[0]) + float(b[2])) * 0.5, float(b[2]) - float(b[0])
            c = d.get("center"); return (float(c[0]) if isinstance(c, (list, tuple)) and len(c) >= 2 else 0.0), 160.0
        bundles: List[Dict[str, Any]] = []
        def _add_bundle(card: Any, item: Any = None) -> Dict[str, Any]:
            cx, width = _geo(card if card is not None else item); bundles.append({"index": len(bundles), "x": cx, "width": width, "shop_card": card, "item_cards": [] if item is None else [item]}); return bundles[-1]
        if shop_cards:
            for card in sorted(shop_cards, key=lambda d: _geo(d)[0]): _add_bundle(card)
            orphan_items: List[Dict[str, Any]] = []
            for it in item_cards:
                ix = _geo(it)[0]; best_b = min(bundles, key=lambda b: abs(b["x"] - ix))
                if abs(best_b["x"] - ix) <= max(90.0, best_b["width"] * 0.85): best_b["item_cards"].append(it)
                else: orphan_items.append(it)
            for it in sorted(orphan_items, key=lambda d: _geo(d)[0]):
                ix = _geo(it)[0]; matched = next((b for b in bundles if b["shop_card"] is None and abs(b["x"] - ix) <= 95.0), None)
                if matched is not None: matched["item_cards"].append(it)
                else: _add_bundle(None, it)
        elif item_cards:
            for it in sorted(item_cards, key=lambda d: _geo(d)[0]):
                ix, iw = _geo(it); matched = next((b for b in bundles if abs(b["x"] - ix) <= max(80.0, iw * 0.85)), None)
                if matched is not None: matched["item_cards"].append(it); matched["x"] = sum(_geo(x)[0] for x in matched["item_cards"]) / len(matched["item_cards"])
                else: _add_bundle(None, it)
        bag_items_ctx: Optional[Sequence[Any]] = None; extra_info = getattr(ctx, "extra_info", None) if ctx is not None else None
        if isinstance(extra_info, dict) and "_ledger_bag_items" in extra_info: bag_items_ctx = extra_info.get("_ledger_bag_items") or ()
        else:
            try: from core.state_machine.match_state import GLOBAL_MATCH_STATE; bag_items_ctx = getattr(GLOBAL_MATCH_STATE, "bag_items", ()) or ()
            except Exception: bag_items_ctx = ()
        scored_bundles: List[Dict[str, Any]] = []; supply_role_bonuses: Dict[str, float] = {}; guide_equip_prio: Optional[Dict[str, Any]] = None; any_high_value_item, max_role_score = False, 0.0
        ov_supply_kws = getattr(engine.special_overrides, "supply_priority_keywords", None) if engine.special_overrides else None; scorer = getattr(engine, "lineup_model_scorer", None)
        if scorer is not None and (getattr(scorer, "is_available", False) or getattr(scorer, "has_guides", False)):
            try:
                from core.decision.lineup_model_scorer import build_live_score_kwargs
                supply_ledger = extra_info.get("_ledger") if isinstance(extra_info, dict) else None
                explicit_items = bag_items_ctx if (isinstance(extra_info, dict) and "_ledger_bag_items" in extra_info and bag_items_ctx) else None
                score_kwargs = build_live_score_kwargs(engine, ctx=ctx, ledger=supply_ledger, board_roles=field_units, bench_roles=bench_units, eval_stage=eval_stage, items=explicit_items)
                if getattr(scorer, "has_guides", False) and hasattr(scorer, "get_guide_equipment_priorities"):
                    guide_equip_prio = scorer.get_guide_equipment_priorities(owned_roles=list(field_units or ()) + list(bench_units or ()),
                                                                            stage_plane=score_kwargs["stage_plane"], environment=score_kwargs["environment"],
                                                                            strategies=score_kwargs["strategies"], items=score_kwargs["items"], main_bond=score_kwargs["main_bond"] or "", top_k=3)
                if getattr(scorer, "is_available", False):
                    cand_names: List[str] = []
                    for b in bundles:
                        rn = engine._extract_unit_raw_name(b["shop_card"]) if b["shop_card"] is not None else ""
                        if rn:
                            std_rn = engine.resolve_role_name(rn) or rn
                            if std_rn not in cand_names: cand_names.append(std_rn)
                    if cand_names: supply_role_bonuses = scorer.score_candidates(board_roles=field_units or [], bench_roles=bench_units or [], candidate_roles=cand_names, **score_kwargs)
            except Exception: supply_role_bonuses, guide_equip_prio = {}, None
        for b in bundles:
            scard = b["shop_card"]; role_name = engine._extract_unit_raw_name(scard) if scard is not None else ""; role_score = float(engine._score_role_effective(role_name, stage=eval_stage)) if role_name else 0.0
            if role_name and supply_role_bonuses: role_score += float(supply_role_bonuses.get(engine.resolve_role_name(role_name) or role_name, 0.0)) * 0.85
            role_cost = int(engine.get_character_cost(role_name)) if role_name else 0; bonds = engine._get_effective_role_bonds(role_name, raw_input=role_name) if role_name else []
            has_main_bond = bool(engine.main_bond and engine.main_bond in bonds)
            if isinstance(ov_supply_kws, dict) and ov_supply_kws and scard is not None:
                bundle_role_txt = f"{role_name} {_ocr_text(scard)}".strip()
                for kw, bonus in ov_supply_kws.items():
                    if kw and kw in bundle_role_txt: role_score += float(bonus); any_high_value_item = True
            if role_score > max_role_score: max_role_score = role_score
            item_score_sum, item_names = 0.0, []
            for it in b["item_cards"]:
                iscore, iname, is_hv = cls.score_supply_item(engine, it, eq_mgr, field_optimal_advs, bag_items=bag_items_ctx, guide_equip_prio=guide_equip_prio); item_score_sum += iscore
                if iname and not _is_empty_item_name(iname): item_names.append(iname)
                if is_hv: any_high_value_item = True
            click_card = scard if scard is not None else (b["item_cards"][0] if b["item_cards"] else None); weighted = item_score_sum * float(item_score_weight)
            scored_bundles.append({"index": b["index"], "x": b["x"], "card": click_card, "role_name": role_name, "role_cost": role_cost, "role_score": round(role_score, 4),
                                   "item_names": item_names, "item_score": round(weighted, 4), "total_score": round(role_score + weighted, 4), "has_main_bond": has_main_bond,
                                   "center": click_card.get("center", (0, 0)) if click_card else (0, 0), "box": click_card.get("box", [0, 0, 0, 0]) if click_card else [0, 0, 0, 0]})
        if refresh_btn is not None and not has_refreshed and scored_bundles and not (max_role_score >= float(role_refresh_threshold) or any_high_value_item):
            reason = (f"补给最高角色分({max_role_score:.1f})低于阈值({role_refresh_threshold:.1f})且无高价值神装/星徽，执行本节点唯一 1 次刷新" if shop_cards else "纯装备补给未检出核心神装/星徽，执行本节点唯一 1 次刷新")
            return {"action_type": "supply_refreshed", "target": refresh_btn, "center": refresh_btn.get("center", (0, 0)), "box": refresh_btn.get("box", [0, 0, 0, 0]), "reason": reason}
        if scored_bundles:
            scored_bundles.sort(key=lambda x: (x["total_score"], -x["x"]), reverse=True); best = scored_bundles[0]; label_parts = []
            if best["role_name"]: label_parts.append(f"角色【{best['role_name']}】({best['role_cost']}费/{best['role_score']:.1f}分)")
            if best["item_names"]: label_parts.append(f"装备{'+'.join(best['item_names'])}({best['item_score']:.1f}分)")
            desc = " + ".join(label_parts) or "未知补给列"
            return {"action_type": "supply_picked", "target": best["card"], "center": best["center"], "box": best["box"], "role_name": best["role_name"], "item_names": best["item_names"],
                    "total_score": best["total_score"], "confirm_btn": confirm_btn, "reason": f"选定补给最优列: {desc} | 总分={best['total_score']:.1f}"}
        return {"action_type": "supply_picked", "target": None, "confirm_btn": confirm_btn, "center": confirm_btn.get("center", (0, 0)) if confirm_btn else (0, 0),
                "box": confirm_btn.get("box", [0, 0, 0, 0]) if confirm_btn else [0, 0, 0, 0], "role_name": "", "reason": "点击确认退出补给"}
__all__ = ["SupplyRules"]
