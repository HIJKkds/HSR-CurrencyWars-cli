# -*- coding: utf-8 -*-
"""
core/decision/equipment_engine.py - 右侧背包限定 + 角色最优进阶装备定制 + 散件合成优先 + 防弹回自适应装备引擎门面

图鉴索引与持件追踪已下沉至 `core.decision.mechanics.equipment_catalog` 与 `equipment_tracker`（全面接入 DataRepository），
本文件保留 `EquipmentManager` 及全部公开查询/规划接口 100% 向后兼容。
"""
from __future__ import annotations

import collections
import logging
from typing import Any, Dict, FrozenSet, List, Optional, Set, Tuple

from core.decision.board_ledger import BoardLedger, FieldSlotState
from core.decision.mechanics.equipment_catalog import (
    EquipmentCatalog,
    is_basic_equipment,
    is_clickable_special_item,
    is_functional_item,
    is_non_basic_equipment,
    is_wearable_equipment,
    matches_item_set as _matches_item_set,
    normalize_equip_name as _normalize_name,
)
from core.decision.mechanics.equipment_tracker import (
    EquipmentTracker,
    center_grid as _center_grid,
)
from core.settings import GLOBAL_SETTINGS

logger = logging.getLogger("EquipmentEngine")

BASIC_EQUIPMENT_NAMES: FrozenSet[str] = GLOBAL_SETTINGS.equipment.basic_equipment_names


def _make_click_action(center: Tuple[int, int], box: List[int], name: str, desc: str) -> Dict[str, Any]:
    return {
        "action_type": "click_item",
        "from_pos": center,
        "target": {"center": center, "box": box},
        "center": center,
        "box": box,
        "item_name": name,
        "reason": f"点击打开{desc}【{name}】",
    }


class EquipmentManager:
    """
    装备穿戴管理器门面：委托 `EquipmentCatalog` 与 `EquipmentTracker`。
    """

    def __init__(
        self,
        data_path: Optional[str] = None,
        policy_engine: Optional[Any] = None,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        self.data_path = data_path
        self.policy_engine = policy_engine

        self._catalog = EquipmentCatalog(data_path=data_path)
        self._tracker = EquipmentTracker()

        # 保留既有实例属性字典/集合直接引用，兼容所有单测与外部检查
        self._tried_click_cells: Set[Tuple[int, int]] = self._tracker.tried_click_cells
        self._tried_equip_pairs: Set[Tuple[str, Tuple[int, int]]] = self._tracker.tried_equip_pairs
        self._suspect_full: Set[Tuple[int, int]] = self._tracker.suspect_full
        self._fail_strikes: Dict[Tuple[int, int], int] = self._tracker.fail_strikes
        self._hero_equipped_items: Dict[Any, List[str]] = self._tracker.hero_equipped_items
        self._hero_equipped_items_by_role: Dict[str, List[str]] = self._tracker.hero_equipped_items_by_role

        self._character_preferences: Dict[str, List[str]] = self._catalog.character_preferences
        self._norm_char_preferences: Dict[str, List[str]] = self._catalog.norm_char_preferences
        self._alias_map: Dict[str, str] = self._catalog.alias_map
        self._equipment_weights: Dict[str, float] = self._catalog.equipment_weights
        self._norm_eq_weights: Dict[str, float] = self._catalog.norm_eq_weights
        self._basic_items: Set[str] = self._catalog.basic_items
        self._norm_basic_items: Set[str] = self._catalog.norm_basic_items
        self._advanced_items: Set[str] = self._catalog.advanced_items
        self._norm_advanced_items: Set[str] = self._catalog.norm_advanced_items
        self._synthesis_recipes: Dict[Tuple[str, str], str] = self._catalog.synthesis_recipes
        self._norm_synth_recipes: Dict[Tuple[str, str], str] = self._catalog.norm_synth_recipes
        self._advanced_to_components: Dict[str, Tuple[str, str]] = self._catalog.advanced_to_components
        self._norm_adv_to_components: Dict[str, Tuple[str, str]] = self._catalog.norm_adv_to_components
        self._norm_canon_items: Dict[str, str] = self._catalog.norm_canon_items
        self._resolve_equip_cache: Dict[str, str] = self._catalog.resolve_equip_cache
        self._resolve_char_cache: Dict[str, str] = self._catalog.resolve_char_cache
        self._rule_locked_equip_roles: Set[str] = set()
        self._rule_undroppable_items: Set[str] = set()
        self._rule_item_weight_bonuses: Dict[str, float] = {}

    @property
    def _last_round_num(self) -> int:
        return self._tracker.last_round_num

    @_last_round_num.setter
    def _last_round_num(self, value: int) -> None:
        self._tracker.last_round_num = int(value)

    @property
    def _last_unassigned_count(self) -> int:
        return self._tracker.last_unassigned_count

    @_last_unassigned_count.setter
    def _last_unassigned_count(self, value: int) -> None:
        self._tracker.last_unassigned_count = int(value)

    @property
    def _pending_pair(self) -> Optional[Tuple[str, Tuple[int, int], str]]:
        return self._tracker.pending_pair

    @_pending_pair.setter
    def _pending_pair(self, value: Optional[Tuple[str, Tuple[int, int], str]]) -> None:
        self._tracker.pending_pair = value

    @property
    def _pending_unassigned(self) -> int:
        return self._tracker.pending_unassigned

    @_pending_unassigned.setter
    def _pending_unassigned(self, value: int) -> None:
        self._tracker.pending_unassigned = int(value)

    @property
    def _prev_frame_bag_names(self) -> collections.Counter:
        return self._tracker.prev_frame_bag_names

    @_prev_frame_bag_names.setter
    def _prev_frame_bag_names(self, value: collections.Counter) -> None:
        self._tracker.prev_frame_bag_names = value

    @property
    def _has_prev_frame_bag(self) -> bool:
        return self._tracker.has_prev_frame_bag

    @_has_prev_frame_bag.setter
    def _has_prev_frame_bag(self, value: bool) -> None:
        self._tracker.has_prev_frame_bag = bool(value)

    @property
    def _sorted_char_names(self) -> List[str]:
        return self._catalog.sorted_char_names

    def _load_equipment_data(self) -> None:
        """委托 EquipmentCatalog 通过 DataRepository 重新加载配置"""
        self._catalog.reload()

    def reload_data(self) -> None:
        """热重载全部装备与角色偏好配置"""
        self._catalog.reload()

    def reset_for_new_match(self) -> None:
        """跨局清空英雄已穿戴装备记忆、弹回黑名单与规则覆盖"""
        self._tracker.reset_for_new_match()
        self._rule_locked_equip_roles.clear()
        self._rule_undroppable_items.clear()
        self._rule_item_weight_bonuses.clear()

    def set_rule_overrides(
        self,
        *,
        locked_equip_roles: Optional[Any] = None,
        undroppable_items: Optional[Any] = None,
        item_weight_bonuses: Optional[Dict[str, float]] = None,
    ) -> None:
        """同步统一规则总线的装备锁、不可脱改件与散件/成装权重加成（零硬编码规则名）。"""
        self._rule_locked_equip_roles = {
            str(r).strip() for r in (locked_equip_roles or ()) if str(r).strip()
        }
        self._rule_undroppable_items = {
            str(it).strip() for it in (undroppable_items or ()) if str(it).strip()
        }
        cleaned_bonuses: Dict[str, float] = {}
        for k, v in (item_weight_bonuses or {}).items():
            ks = str(k or "").strip()
            if not ks:
                continue
            try:
                cleaned_bonuses[ks] = float(v)
            except (TypeError, ValueError):
                continue
        self._rule_item_weight_bonuses = cleaned_bonuses

    def _is_role_equip_locked(self, role_name: str) -> bool:
        if not self._rule_locked_equip_roles:
            return False
        raw = str(role_name or "").strip()
        if not raw:
            return False
        if raw in self._rule_locked_equip_roles:
            return True
        resolved = self.resolve_character_name(raw)
        return bool(resolved and resolved in self._rule_locked_equip_roles)

    def _get_rule_item_weight_mult(self, item_name: str) -> float:
        if not self._rule_item_weight_bonuses:
            return 1.0
        raw = str(item_name or "").strip()
        if not raw:
            return 1.0
        if raw in self._rule_item_weight_bonuses:
            return float(self._rule_item_weight_bonuses[raw])
        resolved = self.resolve_equipment_name(raw)
        if resolved and resolved in self._rule_item_weight_bonuses:
            return float(self._rule_item_weight_bonuses[resolved])
        return 1.0

    def apply_character_equipment_overrides(
        self,
        overrides: Dict[str, List[str]],
        merge: bool = True,
    ) -> None:
        """Runtime injection of per-character recommended equipment lists."""
        self._catalog.apply_character_equipment_overrides(overrides, merge=merge)

    def _extract_bag_item_name(self, item: Any) -> str:
        return self._tracker.extract_bag_item_name(item, self._catalog)

    def verify_bag_item_stability(
        self,
        current_items: List[Any],
        require_two_frame_confirm: bool = False,
    ) -> List[Any]:
        return self._tracker.verify_bag_item_stability(
            current_items,
            self._catalog,
            require_two_frame_confirm=require_two_frame_confirm,
        )

    def resolve_equipment_name(
        self,
        item_name: str = "",
        *,
        raw_label_or_text: Optional[str] = None,
    ) -> str:
        return self._catalog.resolve_equipment_name(item_name, raw_label_or_text=raw_label_or_text)

    def resolve_character_name(
        self,
        role_name: str = "",
        policy: Optional[Any] = None,
        *,
        raw_label_or_text: Optional[str] = None,
    ) -> str:
        return self._catalog.resolve_character_name(
            role_name,
            policy=policy,
            raw_label_or_text=raw_label_or_text,
            default_policy=self.policy_engine,
        )

    def get_character_optimal_equipments(self, role_name: str) -> List[str]:
        return self._catalog.get_character_optimal_equipments(role_name, policy=self.policy_engine)

    def get_equipment_weight(self, item_name: str) -> float:
        return self._catalog.get_equipment_weight(item_name) * self._get_rule_item_weight_mult(item_name)

    def is_basic_item(self, item_name: str) -> bool:
        return self._catalog.is_basic_item(item_name)

    def is_advanced_equipment(self, item_name: str) -> bool:
        return self._catalog.is_advanced_equipment(item_name)

    def get_advanced_item_components(self, adv_name: str) -> Optional[Tuple[str, str]]:
        return self._catalog.get_advanced_item_components(adv_name)

    def synthesize_items(self, comp1: str, comp2: str) -> Optional[str]:
        return self._catalog.synthesize_items(comp1, comp2)

    def get_hero_equipped_items(self, slot: Any) -> List[str]:
        """获取英雄当前已穿戴/持有的装备列表（融合视觉识别、角色名记忆与格子记忆兜底）

        TODO(视觉配装匹配预留):
        后续待视觉模型对场上/备战席角色下方 slot_item 的几何归属匹配投入生产后，
        在此切换为“以视觉实时检出为主权威源、仅在短暂遮挡帧回退穿戴记忆”的策略。
        """
        return self._tracker.get_hero_equipped_items(slot, self._catalog, policy=self.policy_engine)

    def is_functional_item(self, item_name: str) -> bool:
        return is_functional_item(item_name)

    def is_known_character(self, role_name: str, policy: Optional[Any] = None) -> bool:
        if not role_name or role_name in ("empty", "unknown"):
            return False
        pe = policy or self.policy_engine
        if pe and hasattr(pe, "is_known_character"):
            return bool(pe.is_known_character(role_name))
        try:
            from core.season.manager import get_season_manager

            mgr = get_season_manager()
            if mgr and mgr.get_character(role_name):
                return True
        except Exception:
            pass
        return False

    def is_wearable_equipment(self, item_name: str) -> bool:
        return is_wearable_equipment(item_name)

    def is_basic_equipment(self, item_name: str) -> bool:
        return self.is_basic_item(item_name)

    def is_non_basic_equipment(self, item_name: str) -> bool:
        return is_non_basic_equipment(item_name)

    def is_slot_full_non_basic(self, slot: FieldSlotState) -> bool:
        role_name = getattr(slot, "role_name", "") if not isinstance(slot, dict) else slot.get("role_name", "")
        if self._is_role_equip_locked(str(role_name or "")):
            return True
        return self._tracker.is_slot_full_non_basic(slot, self._catalog, policy=self.policy_engine)

    def calculate_item_score(self, item_name: str) -> float:
        return self._catalog.calculate_item_score(item_name) * self._get_rule_item_weight_mult(item_name)

    def _get_hero_score(self, role_name: str, policy: Optional[Any] = None) -> float:
        pe = policy or self.policy_engine
        if pe and hasattr(pe, "calculate_role_score"):
            try:
                return float(pe.calculate_role_score(role_name))
            except Exception:
                pass
        return GLOBAL_SETTINGS.equipment.default_fallback_score

    def _sort_field_candidates(
        self,
        candidates: List[FieldSlotState],
        item_name: str,
        policy: Optional[Any] = None,
    ) -> List[FieldSlotState]:
        pe = policy or self.policy_engine
        emblem_bond: Optional[str] = None
        try:
            from core.season.manager import get_season_manager

            mgr = get_season_manager()
            if mgr:
                emblem_bond = mgr.get_emblem_bond(item_name)
        except Exception:
            pass

        valid_candidates = [s for s in candidates if not self.is_slot_full_non_basic(s)]

        def _prio(slot: FieldSlotState) -> Tuple[int, int, float]:
            rname = slot.role_name
            if not pe:
                return (1, 1, GLOBAL_SETTINGS.equipment.default_fallback_score)
            bonds = pe.get_character_bonds(rname) if hasattr(pe, "get_character_bonds") else []
            not_has_emblem = 1 if (not emblem_bond or emblem_bond not in bonds) else 0
            has_main = 1 if (getattr(pe, "main_bond", "") and pe.main_bond in bonds) else 0
            score = self._get_hero_score(rname, policy=pe)
            return (not_has_emblem, has_main, score)

        return sorted(valid_candidates, key=_prio, reverse=True)

    def plan_equipment_actions(
        self,
        ledger: BoardLedger,
        policy_engine: Optional[Any] = None,
        require_two_frame_confirm: bool = False,
    ) -> Optional[List[Dict[str, Any]]]:
        if not ledger:
            return None

        active_roles: Set[str] = set()
        for s in (list(ledger.field_slots) + list(ledger.bench_slots)):
            rn = (getattr(s, "role_name", "") or "").strip()
            if rn and rn.lower() != "empty":
                active_roles.add(rn)
                res_rn = self.resolve_character_name(rn)
                if res_rn:
                    active_roles.add(res_rn)

        cur_round = getattr(ledger, "round_num", 1)
        self._tracker.reset_for_round(cur_round, active_roles, reset_two_frame_bag=require_two_frame_confirm)
        self._tracker.prune_inactive_roles(active_roles)

        actionable_items = [
            it for it in ledger.unassigned_items
            if getattr(it, "item_name", "") and getattr(it, "item_name", "") != "empty"
            and getattr(it, "center", (0, 0)) != (0, 0)
            and not is_functional_item(it.item_name)
        ]
        actionable_count = len(actionable_items)

        self._tracker.reconcile_pending_equip(actionable_count, self._catalog)

        for b in ledger.bench_slots:
            if not getattr(b, "is_occupied", False) or not getattr(b, "role_name", ""):
                continue
            b_name = b.role_name.strip()
            if not is_functional_item(b_name) and is_clickable_special_item(b_name):
                b_center = getattr(b, "center", (0, 0))
                if b_center == (0, 0):
                    continue
                cell_key = _center_grid(b_center)
                if self._tracker.mark_click_tried(cell_key):
                    delta = GLOBAL_SETTINGS.equipment.click_box_half_size
                    b_box = getattr(b, "box", [b_center[0] - delta, b_center[1] - delta, b_center[0] + delta, b_center[1] + delta])
                    return [_make_click_action(b_center, b_box, b_name, "备战席特殊物品")]

        if not actionable_items:
            self._tracker.last_unassigned_count = 0
            return None

        self._tracker.update_unassigned_count(actionable_count)

        pe = policy_engine or self.policy_engine
        raw_candidates = [
            s for s in ledger.field_slots
            if s.is_occupied and s.role_name and s.center != (0, 0)
            and not getattr(s, "is_placeholder", False)
            and self.is_known_character(s.role_name, policy=pe)
            and not self.is_slot_full_non_basic(s)
            and _center_grid(s.center) not in self._suspect_full
        ]

        bench_candidates = [
            b for b in ledger.bench_slots
            if b.is_occupied and b.role_name and b.center != (0, 0)
            and not getattr(b, "is_placeholder", False)
            and not is_functional_item(b.role_name)
            and not is_clickable_special_item(b.role_name)
            and self.is_known_character(b.role_name, policy=pe)
            and not self.is_slot_full_non_basic(b)
            and _center_grid(b.center) not in self._suspect_full
        ]

        eval_candidates: List[Tuple[Any, bool]] = [(s, True) for s in raw_candidates] + [(b, False) for b in bench_candidates]

        for it in actionable_items:
            name, center = it.item_name, it.center
            cell_key = _center_grid(center)
            if is_clickable_special_item(name):
                if self._tracker.mark_click_tried(cell_key):
                    delta = GLOBAL_SETTINGS.equipment.click_box_half_size
                    it_box = getattr(it, "box", [center[0] - delta, center[1] - delta, center[0] + delta, center[1] + delta])
                    return [_make_click_action(center, it_box, name, "装备栏特殊物品")]

        if not eval_candidates:
            return None

        planning_items = (
            self.verify_bag_item_stability(actionable_items, require_two_frame_confirm=True)
            if require_two_frame_confirm
            else actionable_items
        )
        if not planning_items:
            return None

        candidate_moves: List[Dict[str, Any]] = []
        backpack_basic_counts: Dict[str, int] = {}
        for it in planning_items:
            iname = getattr(it, "item_name", "")
            if iname and self.is_basic_item(iname):
                backpack_basic_counts[iname] = backpack_basic_counts.get(iname, 0) + 1

        opt_map: Dict[str, List[str]] = {
            s.role_name: self.get_character_optimal_equipments(s.role_name) for s, _ in eval_candidates
        }
        equipped_cache: Dict[int, List[str]] = {
            id(s): self.get_hero_equipped_items(s) for s, _ in eval_candidates
        }
        comps_cache: Dict[str, Optional[Tuple[str, str]]] = {}

        def _comps_of(adv_name: str) -> Optional[Tuple[str, str]]:
            if adv_name not in comps_cache:
                comps_cache[adv_name] = self.get_advanced_item_components(adv_name)
            return comps_cache[adv_name]

        for it_idx, it in enumerate(planning_items):
            it_name = getattr(it, "item_name", "")
            if not it_name or not is_wearable_equipment(it_name):
                continue
            if is_clickable_special_item(it_name):
                continue

            it_weight = self.get_equipment_weight(it_name)
            is_it_basic = self.is_basic_item(it_name)

            for target_slot, is_field in eval_candidates:
                target_grid = _center_grid(target_slot.center)
                if target_grid in self._suspect_full:
                    continue

                hero_name = target_slot.role_name
                curr_equipped = equipped_cache[id(target_slot)]
                non_basic_count = sum(1 for x in curr_equipped if not self.is_basic_item(x))
                basic_on_hero = [x for x in curr_equipped if self.is_basic_item(x)]
                total_items = len(curr_equipped)

                if non_basic_count >= GLOBAL_SETTINGS.equipment.max_non_basic_per_hero:
                    continue

                can_synthesize_on_hero = bool(
                    is_it_basic and basic_on_hero and any(self.synthesize_items(b, it_name) for b in basic_on_hero)
                )

                if not is_field and not can_synthesize_on_hero:
                    continue

                pair_key = (it_name, target_grid)
                if pair_key in self._tried_equip_pairs and not can_synthesize_on_hero:
                    continue

                hero_score = self._get_hero_score(hero_name, policy=pe)
                optimal_advs = opt_map.get(hero_name)
                if optimal_advs is None:
                    optimal_advs = self.get_character_optimal_equipments(hero_name)
                    opt_map[hero_name] = optimal_advs

                if not is_it_basic:
                    if total_items >= 3:
                        continue
                    if it_name in optimal_advs:
                        rank = optimal_advs.index(it_name)
                        score = 100000.0 + (6 - rank) * 10000.0 + it_weight * 500.0 + hero_score
                        candidate_moves.append({
                            "score": score,
                            "it_idx": it_idx,
                            "hero_score": hero_score,
                            "item": it,
                            "slot": target_slot,
                            "target_grid": target_grid,
                            "reason": f"为【{hero_name}】直接穿戴最优第{rank + 1}顺位进阶装备【{it_name}】(权重{it_weight})",
                        })
                        continue

                    emblem_bonus = 0.0
                    try:
                        from core.season.manager import get_season_manager

                        mgr = get_season_manager()
                        if mgr and pe and hasattr(pe, "get_character_bonds"):
                            ebond = mgr.get_emblem_bond(it_name)
                            if ebond and ebond in pe.get_character_bonds(hero_name):
                                emblem_bonus = 5000.0
                    except Exception:
                        pass

                    score = 10000.0 + emblem_bonus + it_weight * 100.0 + hero_score
                    candidate_moves.append({
                        "score": score,
                        "it_idx": it_idx,
                        "hero_score": hero_score,
                        "item": it,
                        "slot": target_slot,
                        "target_grid": target_grid,
                        "reason": f"为【{hero_name}】穿戴进阶装备/星徽【{it_name}】(权重{it_weight})",
                    })
                    continue

                if basic_on_hero:
                    held_basic = basic_on_hero[0]
                    synthesized_adv = self.synthesize_items(held_basic, it_name)
                    if synthesized_adv:
                        adv_weight = self.get_equipment_weight(synthesized_adv)
                        if synthesized_adv in optimal_advs:
                            rank = optimal_advs.index(synthesized_adv)
                            score = 90000.0 + (6 - rank) * 10000.0 + adv_weight * 500.0 + it_weight * 100.0 + hero_score
                            candidate_moves.append({
                                "score": score,
                                "it_idx": it_idx,
                                "hero_score": hero_score,
                                "item": it,
                                "slot": target_slot,
                                "target_grid": target_grid,
                                "reason": f"使用【{it_name}】与持有【{held_basic}】立即合成【{hero_name}】最优第{rank + 1}顺位【{synthesized_adv}】",
                            })
                            continue
                        score = 20000.0 + adv_weight * 200.0 + it_weight * 50.0 + hero_score
                        candidate_moves.append({
                            "score": score,
                            "it_idx": it_idx,
                            "hero_score": hero_score,
                            "item": it,
                            "slot": target_slot,
                            "target_grid": target_grid,
                            "reason": f"使用【{it_name}】与持有【{held_basic}】为【{hero_name}】合成为进阶装备【{synthesized_adv}】",
                        })
                        continue
                    continue

                if total_items >= 3:
                    continue

                remaining_slots = GLOBAL_SETTINGS.equipment.max_non_basic_per_hero - total_items
                matched_ranks: List[Tuple[int, str, str]] = []
                for r, adv_name in enumerate(optimal_advs):
                    comps = _comps_of(adv_name)
                    if comps and (it_name == comps[0] or it_name == comps[1]):
                        other_c = comps[1] if it_name == comps[0] else comps[0]
                        matched_ranks.append((r, adv_name, other_c))

                if matched_ranks:
                    best_rank, target_adv, other_comp = matched_ranks[0]
                    adv_weight = self.get_equipment_weight(target_adv)
                    if other_comp == it_name:
                        has_both = backpack_basic_counts.get(it_name, 0) >= 2
                    else:
                        has_both = backpack_basic_counts.get(other_comp, 0) >= 1

                    if has_both:
                        score = 70000.0 + (6 - best_rank) * 8000.0 + adv_weight * 500.0 + it_weight * 100.0 + hero_score
                        candidate_moves.append({
                            "score": score,
                            "it_idx": it_idx,
                            "hero_score": hero_score,
                            "item": it,
                            "slot": target_slot,
                            "target_grid": target_grid,
                            "reason": f"背包原料齐备，为【{hero_name}】预装【{it_name}】以合成最优第{best_rank + 1}顺位【{target_adv}】",
                        })
                    elif remaining_slots >= 2:
                        score = 5000.0 + (6 - best_rank) * 500.0 + adv_weight * 100.0 + it_weight * 20.0 + hero_score
                        candidate_moves.append({
                            "score": score,
                            "it_idx": it_idx,
                            "hero_score": hero_score,
                            "item": it,
                            "slot": target_slot,
                            "target_grid": target_grid,
                            "reason": f"为【{hero_name}】预装散件【{it_name}】以备合成最优第{best_rank + 1}顺位【{target_adv}】",
                        })
                    continue

                if not optimal_advs and remaining_slots >= 2:
                    score = 1000.0 + it_weight * 10.0 + hero_score
                    candidate_moves.append({
                        "score": score,
                        "it_idx": it_idx,
                        "hero_score": hero_score,
                        "item": it,
                        "slot": target_slot,
                        "target_grid": target_grid,
                        "reason": f"为【{hero_name}】穿戴基础散件【{it_name}】(权重{it_weight})",
                    })

        if not candidate_moves:
            return None

        candidate_moves.sort(key=lambda m: (m["score"], -m["it_idx"], m["hero_score"]), reverse=True)
        best = candidate_moves[0]

        chosen_it = best["item"]
        target_slot = best["slot"]
        target_grid = best["target_grid"]
        it_name = getattr(chosen_it, "item_name", "")

        self._tracker.record_pending_equip(
            it_name,
            target_grid,
            getattr(target_slot, "role_name", ""),
            actionable_count,
        )

        return [{
            "from_pos": chosen_it.center,
            "drag_from": chosen_it.center,
            "to_pos": target_slot.center,
            "drag_to": target_slot.center,
            "item_name": it_name,
            "target_role": target_slot.role_name,
            "hero_name": target_slot.role_name,
            "target_slot_id": target_slot.slot_id,
            "action_type": "equip_item",
            "reason": best["reason"],
        }]

    def save_character_preferences(self, data: Dict[str, Any]) -> bool:
        return self._catalog.save_character_preferences(data)

    def save_equipment_weights(self, weights: Dict[str, float]) -> bool:
        return self._catalog.save_equipment_weights(weights)


__all__ = [
    "EquipmentManager",
    "is_functional_item",
    "is_clickable_special_item",
    "is_wearable_equipment",
    "is_basic_equipment",
    "is_non_basic_equipment",
    "BASIC_EQUIPMENT_NAMES",
]
