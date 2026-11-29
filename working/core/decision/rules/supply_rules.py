# -*- coding: utf-8 -*-
"""
core/decision/rules/supply_rules.py - Layer III supply/armament bundle scoring
and selection rules.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from core.decision.mechanics.equipment_catalog import is_functional_item
from core.decision.rules.shop_rules import resolve_eval_stage

_EMPTY_ITEM_TOKENS = ("empty", "none", "null", "")


def _is_empty_item_name(name: Any) -> bool:
    """判断装备名是否等价于空槽（绝不把 empty 当成一件装备参与计分与日志展示）。"""
    s = str(name or "").strip().lower()
    if s in _EMPTY_ITEM_TOKENS:
        return True
    if "empty" in s:
        return True
    return s in ("空", "未知")


class SupplyRules:
    """Business rules for scoring and selecting supply bundles."""

    @staticmethod
    def score_supply_item(
        engine: Any,
        item_det: Dict[str, Any],
        eq_mgr: Any,
        field_optimal_advs: List[Tuple[str, List[str]]],
        *,
        bag_items: Optional[Sequence[Any]] = None,
        guide_equip_prio: Optional[Dict[str, Any]] = None,
    ) -> Tuple[float, str, bool]:
        """Compute composite score for a single supply slot_item."""
        m = item_det.get("match")
        raw_name = (
            (m.get("friendly_name") or m.get("canonical_name", ""))
            if isinstance(m, dict)
            else ""
        ) or str(item_det.get("name") or item_det.get("item_name") or "")
        if _is_empty_item_name(raw_name):
            # 空槽 / 低置信占位：不计分也不进日志标签，避免「装备empty(0.0分)」误导
            return 0.0, "", False
        std_name = raw_name
        if eq_mgr is not None and hasattr(eq_mgr, "resolve_equipment_name") and raw_name:
            std_name = eq_mgr.resolve_equipment_name(raw_name) or raw_name

        base_score = 0.0
        if eq_mgr is not None and std_name and hasattr(eq_mgr, "calculate_item_score"):
            try:
                base_score = float(eq_mgr.calculate_item_score(std_name))
            except Exception:
                base_score = 0.0

        is_high_value = False
        if std_name and not is_functional_item(std_name):
            if engine.main_bond and f"{engine.main_bond}星徽" == std_name:
                base_score += 65.0
                is_high_value = True
            elif hasattr(engine, "get_active_support_bonds") and any(
                f"{sb}星徽" == std_name for sb in (engine.get_active_support_bonds() or ())
            ):
                base_score += 48.0
                is_high_value = True
            else:
                matched_optimal = False
                for carry_idx, (_r_name, opts) in enumerate(field_optimal_advs):
                    if std_name in opts:
                        rank = opts.index(std_name)
                        carry_decay = max(0.4, 1.0 - carry_idx * 0.2)
                        base_score += (50.0 + (6 - rank) * 5.0) * carry_decay
                        is_high_value = True
                        matched_optimal = True
                        break

                # 联动背包现有散件：若候选散件可与背包散件直接配对合成在场主 C 的最优成装，赋予高额凑成装加分
                best_synth_bonus = 0.0
                if not matched_optimal and field_optimal_advs and eq_mgr is not None:
                    resolved_bag: List[str] = []
                    src_bag = bag_items
                    if src_bag is None:
                        try:
                            from core.state_machine.match_state import GLOBAL_MATCH_STATE

                            src_bag = getattr(GLOBAL_MATCH_STATE, "bag_items", ()) or ()
                        except Exception:
                            src_bag = ()
                    for bp in src_bag or ():
                        bp_raw = (
                            bp.strip()
                            if isinstance(bp, str)
                            else str(
                                (bp.get("item_name") if isinstance(bp, dict) else getattr(bp, "item_name", ""))
                                or ""
                            ).strip()
                        )
                        if not bp_raw or bp_raw.lower() in ("empty", "none", "null", "空"):
                            continue
                        bp_std = (
                            eq_mgr.resolve_equipment_name(bp_raw) or bp_raw
                            if hasattr(eq_mgr, "resolve_equipment_name")
                            else bp_raw
                        )
                        if bp_std:
                            resolved_bag.append(bp_std)

                    if resolved_bag:
                        synth_fn = getattr(eq_mgr, "synthesize_items", None)
                        if not callable(synth_fn):
                            try:
                                from core.season.manager import get_season_manager

                                synth_fn = get_season_manager().get_synthesis_product
                            except Exception:
                                synth_fn = None
                        if callable(synth_fn):
                            for bp_std in resolved_bag:
                                product = synth_fn(bp_std, std_name)
                                if not product:
                                    continue
                                prod_std = (
                                    eq_mgr.resolve_equipment_name(product) or product
                                    if hasattr(eq_mgr, "resolve_equipment_name")
                                    else product
                                )
                                for carry_idx, (_r_name, opts) in enumerate(field_optimal_advs):
                                    if prod_std in opts:
                                        rank = opts.index(prod_std)
                                        carry_decay = max(0.4, 1.0 - carry_idx * 0.2)
                                        cand_bonus = (35.0 + (6 - rank) * 3.0) * carry_decay
                                        if cand_bonus > best_synth_bonus:
                                            best_synth_bonus = cand_bonus
                                        break
                        if best_synth_bonus > 0.0:
                            base_score += best_synth_bonus
                            is_high_value = True

                if not is_high_value and eq_mgr is not None and hasattr(eq_mgr, "get_advanced_item_components"):
                    for carry_idx, (_r_name, opts) in enumerate(field_optimal_advs):
                        found_comp = False
                        for rank, adv_name in enumerate(opts):
                            comps = eq_mgr.get_advanced_item_components(adv_name)
                            if comps and (std_name == comps[0] or std_name == comps[1]):
                                carry_decay = max(0.4, 1.0 - carry_idx * 0.2)
                                base_score += (15.0 + (6 - rank) * 1.5) * carry_decay
                                found_comp = True
                                break
                        if found_comp:
                            break

        if isinstance(guide_equip_prio, dict) and std_name and not is_functional_item(std_name):
            adv_prio = list(guide_equip_prio.get("advanced_priority") or ())
            basic_prio = list(guide_equip_prio.get("basic_priority") or ())
            if std_name in adv_prio:
                idx_a = adv_prio.index(std_name)
                base_score += max(12.0, 28.0 - idx_a * 2.5)
                is_high_value = True
            elif std_name in basic_prio:
                idx_b = basic_prio.index(std_name)
                base_score += max(6.0, 16.0 - idx_b * 2.0)

        ov = engine.special_overrides
        supply_kws = getattr(ov, "supply_priority_keywords", None) if ov is not None else None
        if isinstance(supply_kws, dict) and supply_kws:
            ocr_txt = str(
                item_det.get("ocr_text")
                or item_det.get("text")
                or (item_det.get("ocr", {}).get("raw_text") if isinstance(item_det.get("ocr"), dict) else "")
                or ""
            )
            combined_txt = f"{std_name} {raw_name} {ocr_txt}".strip()
            for kw, bonus in supply_kws.items():
                if kw and kw in combined_txt:
                    base_score += float(bonus)
                    is_high_value = True

        return round(base_score, 4), (std_name or raw_name), is_high_value

    @classmethod
    def plan_supply_decision(
        cls,
        engine: Any,
        ctx: Any,
        field_units: Optional[Sequence[Any]] = None,
        bench_units: Optional[Sequence[Any]] = None,
        has_refreshed: bool = False,
        *,
        equipment_mgr: Optional[Any] = None,
        role_refresh_threshold: float = 150.0,
        item_score_weight: float = 1.0,
    ) -> Dict[str, Any]:
        """Score supply columns (0..5 shop cards + 1..10 items) and decide refresh vs pick."""
        engine.derive_main_bond(field_units, bench_units)
        dets = getattr(ctx, "detections", []) if ctx else []
        shop_cards = (
            ctx.get_unique_cards("slot_shop")
            if hasattr(ctx, "get_unique_cards")
            else [d for d in dets if d.get("class_name") == "slot_shop"]
        )
        item_cards = [d for d in dets if d.get("class_name") == "slot_item"]
        refresh_btn = next((d for d in dets if d.get("class_name") == "btn_refresh"), None)
        confirm_btn = next((d for d in dets if d.get("class_name") in ("btn_battle", "btn_confirm")), None)

        eq_mgr = equipment_mgr
        if eq_mgr is None and item_cards:
            try:
                from core.decision.equipment_engine import EquipmentManager

                eq_mgr = EquipmentManager()
            except Exception:
                eq_mgr = None

        field_count = len(field_units or ())
        eval_stage = resolve_eval_stage(
            max_pop=max(5, field_count) if field_count >= 5 else 5,
            cur_round=10 if field_count >= 8 else (5 if field_count >= 5 else 1),
        )
        # Preserve exact stage cutoffs from original supply planner
        eval_stage = "late" if field_count >= 8 else ("mid" if field_count >= 5 else "early")

        field_optimal_advs: List[Tuple[str, List[str]]] = []
        if eq_mgr is not None and field_units:
            seen_field: Set[str] = set()
            ranked_field: List[Tuple[float, str]] = []
            for u in field_units:
                rn = engine._extract_unit_raw_name(u)
                if not rn or rn in seen_field:
                    continue
                seen_field.add(rn)
                ranked_field.append((engine._score_role_effective(rn, stage=eval_stage), rn))
            ranked_field.sort(key=lambda x: x[0], reverse=True)
            for _sc, rn in ranked_field:
                opts = eq_mgr.get_character_optimal_equipments(rn)
                if opts:
                    field_optimal_advs.append((rn, opts))

        def _det_cx(d: Dict[str, Any]) -> float:
            b = d.get("box")
            if isinstance(b, (list, tuple)) and len(b) >= 4 and float(b[2]) > float(b[0]):
                return (float(b[0]) + float(b[2])) * 0.5
            c = d.get("center")
            if isinstance(c, (list, tuple)) and len(c) >= 2:
                return float(c[0])
            return 0.0

        def _det_width(d: Dict[str, Any]) -> float:
            b = d.get("box")
            if isinstance(b, (list, tuple)) and len(b) >= 4 and float(b[2]) > float(b[0]):
                return float(b[2]) - float(b[0])
            return 160.0

        bundles: List[Dict[str, Any]] = []
        if shop_cards:
            sorted_shops = sorted(shop_cards, key=_det_cx)
            for idx, card in enumerate(sorted_shops):
                bundles.append({
                    "index": idx,
                    "x": _det_cx(card),
                    "width": _det_width(card),
                    "shop_card": card,
                    "item_cards": [],
                })
            orphan_items: List[Dict[str, Any]] = []
            for it in item_cards:
                ix = _det_cx(it)
                best_b = min(bundles, key=lambda b: abs(b["x"] - ix))
                tol = max(90.0, best_b["width"] * 0.85)
                if abs(best_b["x"] - ix) <= tol:
                    best_b["item_cards"].append(it)
                else:
                    orphan_items.append(it)
            for it in sorted(orphan_items, key=_det_cx):
                ix = _det_cx(it)
                matched_orphan = next((b for b in bundles if b["shop_card"] is None and abs(b["x"] - ix) <= 95.0), None)
                if matched_orphan is not None:
                    matched_orphan["item_cards"].append(it)
                else:
                    bundles.append({
                        "index": len(bundles),
                        "x": ix,
                        "width": _det_width(it),
                        "shop_card": None,
                        "item_cards": [it],
                    })
        elif item_cards:
            for it in sorted(item_cards, key=_det_cx):
                ix = _det_cx(it)
                iw = _det_width(it)
                tol = max(80.0, iw * 0.85)
                matched = next((b for b in bundles if abs(b["x"] - ix) <= tol), None)
                if matched is not None:
                    matched["item_cards"].append(it)
                    matched["x"] = sum(_det_cx(x) for x in matched["item_cards"]) / len(matched["item_cards"])
                else:
                    bundles.append({
                        "index": len(bundles),
                        "x": ix,
                        "width": iw,
                        "shop_card": None,
                        "item_cards": [it],
                    })

        bag_items_ctx: Optional[Sequence[Any]] = None
        extra_info = getattr(ctx, "extra_info", None) if ctx is not None else None
        if isinstance(extra_info, dict) and "_ledger_bag_items" in extra_info:
            bag_items_ctx = extra_info.get("_ledger_bag_items") or ()
        else:
            try:
                from core.state_machine.match_state import GLOBAL_MATCH_STATE

                bag_items_ctx = getattr(GLOBAL_MATCH_STATE, "bag_items", ()) or ()
            except Exception:
                bag_items_ctx = ()

        scored_bundles: List[Dict[str, Any]] = []
        any_high_value_item = False
        max_role_score = 0.0
        ov_supply_kws = getattr(engine.special_overrides, "supply_priority_keywords", None) if engine.special_overrides else None

        # 接入阵容推理模型：统一通过 build_live_score_kwargs 构造上下文，消除与商店/Agent Hints 的参数 Skew
        supply_role_bonuses: Dict[str, float] = {}
        guide_equip_prio: Optional[Dict[str, Any]] = None
        scorer = getattr(engine, "lineup_model_scorer", None)
        if scorer is not None and (getattr(scorer, "is_available", False) or getattr(scorer, "has_guides", False)):
            try:
                from core.decision.lineup_model_scorer import build_live_score_kwargs

                supply_ledger = extra_info.get("_ledger") if isinstance(extra_info, dict) else None
                explicit_items = (
                    bag_items_ctx
                    if (isinstance(extra_info, dict) and "_ledger_bag_items" in extra_info and bag_items_ctx)
                    else None
                )
                score_kwargs = build_live_score_kwargs(
                    engine,
                    ctx=ctx,
                    ledger=supply_ledger,
                    board_roles=field_units,
                    bench_roles=bench_units,
                    eval_stage=eval_stage,
                    items=explicit_items,
                )
                if getattr(scorer, "has_guides", False) and hasattr(scorer, "get_guide_equipment_priorities"):
                    guide_equip_prio = scorer.get_guide_equipment_priorities(
                        owned_roles=list(field_units or ()) + list(bench_units or ()),
                        stage_plane=score_kwargs["stage_plane"],
                        environment=score_kwargs["environment"],
                        strategies=score_kwargs["strategies"],
                        items=score_kwargs["items"],
                        main_bond=score_kwargs["main_bond"] or "",
                        top_k=3,
                    )
                if getattr(scorer, "is_available", False):
                    cand_names = []
                    for b in bundles:
                        rn = engine._extract_unit_raw_name(b["shop_card"]) if b["shop_card"] is not None else ""
                        if rn:
                            std_rn = engine.resolve_role_name(rn) or rn
                            if std_rn not in cand_names:
                                cand_names.append(std_rn)
                    if cand_names:
                        supply_role_bonuses = scorer.score_candidates(
                            board_roles=field_units or [],
                            bench_roles=bench_units or [],
                            candidate_roles=cand_names,
                            **score_kwargs,
                        )
            except Exception:
                supply_role_bonuses = {}
                guide_equip_prio = None

        for b in bundles:
            scard = b["shop_card"]
            role_name = engine._extract_unit_raw_name(scard) if scard is not None else ""
            role_score = float(engine._score_role_effective(role_name, stage=eval_stage)) if role_name else 0.0
            if role_name and supply_role_bonuses:
                std_rn = engine.resolve_role_name(role_name) or role_name
                role_score += float(supply_role_bonuses.get(std_rn, 0.0)) * 0.85
            role_cost = int(engine.get_character_cost(role_name)) if role_name else 0
            bonds = engine._get_effective_role_bonds(role_name, raw_input=role_name) if role_name else []
            has_main_bond = bool(engine.main_bond and engine.main_bond in bonds)
            if isinstance(ov_supply_kws, dict) and ov_supply_kws and scard is not None:
                scard_ocr = str(
                    scard.get("ocr_text")
                    or scard.get("text")
                    or (scard.get("ocr", {}).get("raw_text") if isinstance(scard.get("ocr"), dict) else "")
                    or ""
                )
                bundle_role_txt = f"{role_name} {scard_ocr}".strip()
                for kw, bonus in ov_supply_kws.items():
                    if kw and kw in bundle_role_txt:
                        role_score += float(bonus)
                        any_high_value_item = True
            if role_score > max_role_score:
                max_role_score = role_score

            item_score_sum = 0.0
            item_names: List[str] = []
            for it in b["item_cards"]:
                iscore, iname, is_hv = cls.score_supply_item(
                    engine,
                    it,
                    eq_mgr,
                    field_optimal_advs,
                    bag_items=bag_items_ctx,
                    guide_equip_prio=guide_equip_prio,
                )
                item_score_sum += iscore
                if iname and not _is_empty_item_name(iname):
                    item_names.append(iname)
                if is_hv:
                    any_high_value_item = True

            total_score = round(role_score + item_score_sum * float(item_score_weight), 4)
            click_card = scard if scard is not None else (b["item_cards"][0] if b["item_cards"] else None)
            scored_bundles.append({
                "index": b["index"],
                "x": b["x"],
                "card": click_card,
                "role_name": role_name,
                "role_cost": role_cost,
                "role_score": round(role_score, 4),
                "item_names": item_names,
                "item_score": round(item_score_sum * float(item_score_weight), 4),
                "total_score": total_score,
                "has_main_bond": has_main_bond,
                "center": click_card.get("center", (0, 0)) if click_card else (0, 0),
                "box": click_card.get("box", [0, 0, 0, 0]) if click_card else [0, 0, 0, 0],
            })

        if refresh_btn is not None and not has_refreshed and scored_bundles:
            has_desired_role = max_role_score >= float(role_refresh_threshold)
            should_refresh = not (has_desired_role or any_high_value_item)
            if should_refresh:
                return {
                    "action_type": "supply_refreshed",
                    "target": refresh_btn,
                    "center": refresh_btn.get("center", (0, 0)),
                    "box": refresh_btn.get("box", [0, 0, 0, 0]),
                    "reason": (
                        f"补给最高角色分({max_role_score:.1f})低于阈值({role_refresh_threshold:.1f})且无高价值神装/星徽，执行本节点唯一 1 次刷新"
                        if shop_cards
                        else "纯装备补给未检出核心神装/星徽，执行本节点唯一 1 次刷新"
                    ),
                }

        if scored_bundles:
            scored_bundles.sort(key=lambda x: (x["total_score"], -x["x"]), reverse=True)
            best = scored_bundles[0]
            label_parts = []
            if best["role_name"]:
                label_parts.append(f"角色【{best['role_name']}】({best['role_cost']}费/{best['role_score']:.1f}分)")
            if best["item_names"]:
                label_parts.append(f"装备{'+'.join(best['item_names'])}({best['item_score']:.1f}分)")
            desc = " + ".join(label_parts) or "未知补给列"
            return {
                "action_type": "supply_picked",
                "target": best["card"],
                "center": best["center"],
                "box": best["box"],
                "role_name": best["role_name"],
                "item_names": best["item_names"],
                "total_score": best["total_score"],
                "confirm_btn": confirm_btn,
                "reason": f"选定补给最优列: {desc} | 总分={best['total_score']:.1f}",
            }

        return {
            "action_type": "supply_picked",
            "target": None,
            "confirm_btn": confirm_btn,
            "center": confirm_btn.get("center", (0, 0)) if confirm_btn else (0, 0),
            "box": confirm_btn.get("box", [0, 0, 0, 0]) if confirm_btn else [0, 0, 0, 0],
            "role_name": "",
            "reason": "点击确认退出补给",
        }


__all__ = ["SupplyRules"]
