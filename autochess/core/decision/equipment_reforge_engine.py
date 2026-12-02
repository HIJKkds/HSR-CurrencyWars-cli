# -*- coding: utf-8 -*-
"""
core/decision/equipment_reforge_engine.py - 工业级装备重铸、拆卸与动态规划分配引擎

合成配方加载已全面接入 `EquipmentCatalog` / `DataRepository`（零未缓存 `open()`，零硬编码 `season_2`），
保留 `ReforgeActionType`, `ReforgeDecision`, `SynthesisMatrixCompiler`, `EquipmentReforgeEngine` 全部接口。
"""
from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, FrozenSet, List, Optional, Set, Tuple

import numpy as np

from core.decision.mechanics.equip_transfer_reservation import (
    EquipTransferLedger,
    get_default_equip_transfer_ledger,
)
from core.decision.mechanics.equipment_catalog import EquipmentCatalog
from core.settings import GLOBAL_SETTINGS

logger = logging.getLogger("EquipmentReforgeEngine")

# 纯辅助 / 生存向成装（效果依赖对我方施放技能/治疗/护盾/光环，除非明确在主 C 推荐榜内，否则在主 C 身上属于不适配占位装）
SUPPORT_ONLY_NON_CARRY_ITEMS: FrozenSet[str] = frozenset({
    "信心注入器",
    "痛觉阻断芯片",
    "掩体生成枪",
    "光能盾牌",
    "绝对热量",
    "很硬的甲",
    "生命之环",
    "胜利之旗",
    "闪光手榴弹",
    "流星飞翼",
})


def _strip_priv_suffix(item_name: str) -> str:
    s = str(item_name or "").strip()
    return s[:-3] if s.endswith("·特权") else s


def is_support_only_non_carry_item(item_name: str, desired_items: Optional[List[str]] = None) -> bool:
    """判断装备是否属于主 C 不适配的纯辅助/生存装（若显式在主 C 推荐清单内则视为适配）。"""
    base = _strip_priv_suffix(item_name)
    if not base or base not in SUPPORT_ONLY_NON_CARRY_ITEMS:
        return False
    desired_bases = {_strip_priv_suffix(x) for x in (desired_items or ()) if x}
    return base not in desired_bases


class ReforgeActionType(str, Enum):
    NONE = "none"
    USE_WRENCH_DETACH = "use_wrench_detach"
    USE_FURNACE_REFORGE = "use_furnace_reforge"
    SYNTHESIZE_COMBO = "synthesize_combo"


@dataclass
class ReforgeDecision:
    action_type: ReforgeActionType = ReforgeActionType.NONE
    tool_name: str = ""
    tool_slot_index: int = -1
    target_slot_index: int = -1
    target_role_name: str = ""
    reason: str = ""
    # 被剥离的具体装备名（供上层建立「神装定向转移预留」）
    detached_item_name: str = ""
    target_carry_name: str = ""


class SynthesisMatrixCompiler:
    """Precompiles an O(1) symmetric 2D integer lookup matrix for equipment synthesis."""

    def __init__(self, item_recipes: Optional[Dict[str, Tuple[str, str]]] = None) -> None:
        recipes = dict(item_recipes or {})
        basic_set: Set[str] = set()
        for comps in recipes.values():
            if len(comps) == 2:
                basic_set.add(str(comps[0]).strip())
                basic_set.add(str(comps[1]).strip())

        self.basic_items: List[str] = sorted(x for x in basic_set if x)
        self.advanced_items: List[str] = sorted(str(k).strip() for k in recipes.keys() if str(k).strip())

        self.n_basic: int = len(self.basic_items)
        self.n_advanced: int = len(self.advanced_items)

        self.basic_to_id: Dict[str, int] = {name: idx for idx, name in enumerate(self.basic_items)}
        self.adv_to_id: Dict[str, int] = {
            name: self.n_basic + idx for idx, name in enumerate(self.advanced_items)
        }
        self.id_to_name: Dict[int, str] = {
            **{idx: name for name, idx in self.basic_to_id.items()},
            **{idx: name for name, idx in self.adv_to_id.items()},
        }
        self.name_to_id: Dict[str, int] = {**self.basic_to_id, **self.adv_to_id}

        self.matrix: np.ndarray = np.full((self.n_basic, self.n_basic), -1, dtype=np.int32)
        self.decomp: Dict[int, Tuple[int, int]] = {}

        for adv_raw, comps in recipes.items():
            adv_name = str(adv_raw).strip()
            if not adv_name or len(comps) != 2:
                continue
            c1, c2 = str(comps[0]).strip(), str(comps[1]).strip()
            if c1 not in self.basic_to_id or c2 not in self.basic_to_id or adv_name not in self.adv_to_id:
                continue
            i = self.basic_to_id[c1]
            j = self.basic_to_id[c2]
            adv_id = self.adv_to_id[adv_name]
            self.matrix[i, j] = adv_id
            self.matrix[j, i] = adv_id
            self.decomp[adv_id] = (i, j)

    def lookup_recipe(self, comp_a: str, comp_b: str) -> Optional[str]:
        if not comp_a or not comp_b:
            return None
        i = self.basic_to_id.get(comp_a) or self.basic_to_id.get(str(comp_a).strip())
        if i is None:
            i = self.basic_to_id.get(str(comp_a).strip())
        j = self.basic_to_id.get(comp_b)
        if j is None:
            j = self.basic_to_id.get(str(comp_b).strip())
        if i is None or j is None:
            return None
        adv_id = int(self.matrix[i, j])
        if adv_id < 0:
            return None
        return self.id_to_name.get(adv_id)

    def get_components(self, adv_name: str) -> Optional[Tuple[str, str]]:
        if not adv_name:
            return None
        adv_id = self.adv_to_id.get(adv_name)
        if adv_id is None:
            adv_id = self.adv_to_id.get(str(adv_name).strip())
        if adv_id is None:
            return None
        pair = self.decomp.get(adv_id)
        if pair is None:
            return None
        return (self.id_to_name[pair[0]], self.id_to_name[pair[1]])

    def is_basic(self, name: str) -> bool:
        return bool(name) and str(name).strip() in self.basic_to_id

    def is_advanced(self, name: str) -> bool:
        return bool(name) and str(name).strip() in self.adv_to_id

    def encode_bag_vector(self, basic_names: List[str]) -> np.ndarray:
        vec = np.zeros(self.n_basic, dtype=np.int32)
        for name in basic_names:
            idx = self.basic_to_id.get(str(name).strip())
            if idx is not None:
                vec[idx] += 1
        return vec


class EquipmentReforgeEngine:
    """高级装备重铸与自动化调度引擎"""

    WRENCH_IDENTIFIERS = {"czbs", "拆装扳手", "wrench"}
    FURNACE_IDENTIFIERS = {"yjl", "冶金炉", "furnace"}

    @staticmethod
    def _load_real_recipes() -> Dict[str, Tuple[str, str]]:
        """通过 EquipmentCatalog + DataRepository 加载真实合成树配方（零硬编码目录）"""
        try:
            return EquipmentCatalog().load_recipe_map()
        except Exception as exc:
            logger.warning("加载 equipment_synthesis_tree.json 配方失败: %s", exc)
            return {}

    def __init__(
        self,
        item_recipes: Optional[Dict[str, Tuple[str, str]]] = None,
        max_bag_slots: int = 10,
        transfer_ledger: Optional[EquipTransferLedger] = None,
    ) -> None:
        self.item_recipes: Dict[str, Tuple[str, str]] = (
            dict(item_recipes) if item_recipes is not None else self._load_real_recipes()
        )
        self.max_bag_slots = max_bag_slots
        self.matrix_compiler = SynthesisMatrixCompiler(self.item_recipes)
        self.locked_equip_roles: Set[str] = set()
        self.undroppable_items: Set[str] = set()
        # 与 EquipmentManager 共享的神装定向转移预留台账（未注入时使用进程默认单例）
        self.transfer_ledger: EquipTransferLedger = transfer_ledger or get_default_equip_transfer_ledger()

    def set_rule_overrides(
        self,
        *,
        locked_equip_roles: Optional[Any] = None,
        undroppable_items: Optional[Any] = None,
    ) -> None:
        """同步统一规则总线的装备锁与不可拆卸改件集合（零中文规则名硬编码）。"""
        self.locked_equip_roles = {
            str(r).strip() for r in (locked_equip_roles or ()) if str(r).strip()
        }
        self.undroppable_items = {
            str(it).strip() for it in (undroppable_items or ()) if str(it).strip()
        }

    def plan_reforge_and_detachment(
        self,
        bag_items: List[Dict[str, Any]],
        field_units: List[Dict[str, Any]],
        main_carry_name: str,
        desired_completed_items: List[str],
        *,
        round_num: Optional[int] = None,
        ts: Optional[float] = None,
    ) -> ReforgeDecision:
        season_cfg = getattr(GLOBAL_SETTINGS, "season", None)
        allow_czbs = bool(getattr(season_cfg, "czbs", True))
        allow_yjl = bool(getattr(season_cfg, "yjl", True))

        # 回合推进时先按 TTL 清理过期的神装定向转移预留
        self.transfer_ledger.on_round_change(round_num, ts=ts)

        wrench_slot = self._find_tool_slot(bag_items, self.WRENCH_IDENTIFIERS)
        furnace_slot = self._find_tool_slot(bag_items, self.FURNACE_IDENTIFIERS)

        occupied_bag_count = len([it for it in bag_items if it.get("item_name")])
        free_bag_slots = max(0, self.max_bag_slots - occupied_bag_count)

        main_carry = next((u for u in field_units if u.get("role_name") == main_carry_name), None)
        carry_equipped = list(main_carry.get("equipped_items", [])) if main_carry else []
        missing_items = [item for item in desired_completed_items if item not in carry_equipped]
        carry_equip_locked = bool(main_carry_name and main_carry_name in self.locked_equip_roles)

        if allow_czbs and wrench_slot is not None and not carry_equip_locked and len(carry_equipped) < 3 and missing_items:
            if free_bag_slots < 2:
                logger.warning(f"【拆装扳手守卫】背包剩余空槽 ({free_bag_slots}) < 2，拒绝执行拆解以防溢出掉地！")
            else:
                for u_idx, u in enumerate(field_units):
                    u_name = u.get("role_name", "")
                    if u_name == main_carry_name:
                        continue
                    if u_name in self.locked_equip_roles:
                        continue
                    u_items = list(u.get("equipped_items", []))
                    for it in u_items:
                        if it in self.undroppable_items:
                            continue
                        if it not in missing_items:
                            continue
                        # 已处于定向转移预留中的神装：既不重复剥离，也绝不再作为剥离源
                        if self.transfer_ledger.is_reserved(it, ts=ts, round_num=round_num):
                            logger.info(
                                "【拆装扳手跳过】神装【%s】已处于定向转移预留中（目标主 C【%s】），本次不再重复剥离【%s】",
                                it,
                                main_carry_name,
                                u_name,
                            )
                            continue
                        logger.info(f"【拆装扳手触发】从过渡角色【{u_name}】剥离核心神装【{it}】转移至主 C【{main_carry_name}】")
                        # 底层登记定向转移预留：禁止重新穿回 source_role，优先分配给目标主 C
                        self.transfer_ledger.reserve(
                            it,
                            main_carry_name,
                            u_name,
                            round_num=round_num,
                            ts=ts,
                            reason=f"拆装扳手剥离 {it} 转移至主 C",
                        )
                        return ReforgeDecision(
                            action_type=ReforgeActionType.USE_WRENCH_DETACH,
                            tool_name="czbs",
                            tool_slot_index=wrench_slot,
                            target_slot_index=int(u.get("slot_id", u_idx)),
                            target_role_name=u_name,
                            reason=f"剥离神装 {it} 赋能主 C",
                            detached_item_name=str(it),
                            target_carry_name=str(main_carry_name or ""),
                        )

        components_in_bag = [
            (idx, it) for idx, it in enumerate(bag_items)
            if it.get("item_name") and not self._is_tool_item(it.get("item_name", ""))
        ]
        bag_comp_names = [str(it.get("item_name", "")).strip() for _idx, it in components_in_bag]
        craftable = self.optimal_item_assignment_dp(bag_comp_names, missing_items)

        # 模式 B：主 C 自身穿戴了不适配装备（如大黑塔穿了信心注入器，或满 3 格被非心愿装占坑且背包有心愿成装/可合成）
        # 条件：本回合尚无指向主 C 的在途转移预留（防止同回合连烧两把扳手），且要么背包已有可替换升级装、要么主 C 已满 3 格被错装卡死！
        has_pending_for_carry = any(
            self.transfer_ledger.is_target(r.item_name, main_carry_name, ts=ts, round_num=round_num)
            for r in self.transfer_ledger.active_reservations(ts=ts, round_num=round_num)
        )
        if (
            allow_czbs
            and wrench_slot is not None
            and main_carry is not None
            and not carry_equip_locked
            and not has_pending_for_carry
            and carry_equipped
        ):
            desired_bases = {_strip_priv_suffix(x) for x in (desired_completed_items or ()) if x}
            missing_bases = {_strip_priv_suffix(x) for x in missing_items if x}
            bag_has_desired_adv = any(
                _strip_priv_suffix(n) in missing_bases and not self.matrix_compiler.is_basic(n)
                for n in bag_comp_names
            )
            bag_has_upgrade = bag_has_desired_adv or bool(craftable)

            hard_mismatches: List[str] = []
            soft_non_desired: List[str] = []
            for eq in carry_equipped:
                eq_s = str(eq or "").strip()
                if not eq_s or self.matrix_compiler.is_basic(eq_s) or eq_s in self.undroppable_items or "星徽" in eq_s:
                    continue
                if self.transfer_ledger.is_reserved(eq_s, ts=ts, round_num=round_num):
                    continue
                base_eq = _strip_priv_suffix(eq_s)
                if is_support_only_non_carry_item(eq_s, desired_completed_items):
                    hard_mismatches.append(eq_s)
                elif desired_bases and base_eq not in desired_bases:
                    soft_non_desired.append(eq_s)

            # 找出可承接被拆下不适配装备的友军（优先非主 C 且装备未满 3 件）
            non_carry_allies = [
                u for u in field_units
                if u.get("role_name") and u.get("role_name") != main_carry_name
                and u.get("role_name") not in self.locked_equip_roles
            ]
            open_ally = next(
                (u for u in non_carry_allies if len(u.get("equipped_items") or []) < 3),
                None,
            )

            items_to_evict: List[str] = []
            if hard_mismatches and (bag_has_upgrade or (len(carry_equipped) >= 3 and open_ally is not None)):
                items_to_evict = list(hard_mismatches)
            elif len(carry_equipped) >= 3 and soft_non_desired and bag_has_upgrade:
                items_to_evict = list(soft_non_desired)

            if items_to_evict:
                need_free = max(2, len(carry_equipped))
                if free_bag_slots < need_free:
                    logger.warning(
                        f"【主C错装拆解守卫】背包剩余空槽 ({free_bag_slots}) < 主 C 已穿件数 ({need_free})，暂缓拆解防溢出！"
                    )
                else:
                    target_ally_name = str((open_ally or (non_carry_allies[0] if non_carry_allies else {})).get("role_name") or "__non_carry__")
                    for bad_it in items_to_evict:
                        self.transfer_ledger.reserve(
                            bad_it,
                            target_ally_name,
                            main_carry_name,
                            round_num=round_num,
                            ts=ts,
                            reason=f"拆装扳手清理主 C【{main_carry_name}】不适配装备 {bad_it}，禁止回穿",
                        )
                    carry_idx = next((i for i, u in enumerate(field_units) if u is main_carry), 0)
                    logger.info(
                        f"【主C错装拆解触发】对主 C【{main_carry_name}】使用拆装扳手，剥离不适配装备 {items_to_evict}（禁止回穿并分流至【{target_ally_name}】）"
                    )
                    return ReforgeDecision(
                        action_type=ReforgeActionType.USE_WRENCH_DETACH,
                        tool_name="czbs",
                        tool_slot_index=wrench_slot,
                        target_slot_index=int(main_carry.get("slot_id", carry_idx)),
                        target_role_name=main_carry_name,
                        reason=f"清理主 C 不适配装备 {','.join(items_to_evict)} 腾位换装",
                        detached_item_name=items_to_evict[0],
                        target_carry_name=str(main_carry_name or ""),
                    )

        if craftable and main_carry is not None and not carry_equip_locked and len(carry_equipped) < 3:
            target_adv, c1, _c2 = craftable[0]
            first_pair = next(((idx, it) for idx, it in components_in_bag if it.get("item_name") == c1), None)
            if first_pair is not None:
                f_idx, first_comp = first_pair
                carry_idx = next((i for i, u in enumerate(field_units) if u is main_carry), 0)
                return ReforgeDecision(
                    action_type=ReforgeActionType.SYNTHESIZE_COMBO,
                    tool_name=c1,
                    tool_slot_index=int(first_comp.get("slot_id", f_idx)),
                    target_slot_index=int(main_carry.get("slot_id", carry_idx)),
                    target_role_name=main_carry_name,
                    reason=f"直接合成心愿成装 {target_adv}",
                )

        if allow_yjl and furnace_slot is not None and len(components_in_bag) >= 3:
            needed_counts: Counter = Counter()
            for comp_item in (missing_items or desired_completed_items):
                if comp_item in self.item_recipes:
                    c1, c2 = self.item_recipes[comp_item]
                    needed_counts[c1] += 1
                    needed_counts[c2] += 1

            bag_counts = Counter(bag_comp_names)
            redundant_pair = next(
                ((idx, it) for idx, it in components_in_bag if it.get("item_name") not in needed_counts),
                None,
            )
            if redundant_pair is None:
                redundant_pair = next(
                    (
                        (idx, it) for idx, it in components_in_bag
                        if bag_counts[str(it.get("item_name", ""))] >= 3
                        and bag_counts[str(it.get("item_name", ""))] > needed_counts.get(str(it.get("item_name", "")), 0)
                    ),
                    None,
                )

            if redundant_pair is not None:
                r_idx, redundant_comp = redundant_pair
                r_name = redundant_comp.get("item_name", "")
                r_slot = int(redundant_comp.get("slot_id", r_idx))
                logger.info(f"【冶金炉触发】背包冗余散件【{r_name}】阻塞心愿合成，执行重铸刷新")
                return ReforgeDecision(
                    action_type=ReforgeActionType.USE_FURNACE_REFORGE,
                    tool_name="yjl",
                    tool_slot_index=furnace_slot,
                    target_slot_index=r_slot,
                    target_role_name="",
                    reason=f"重铸冗余散件 {r_name}",
                )

        return ReforgeDecision(action_type=ReforgeActionType.NONE)

    def optimal_item_assignment_dp(
        self,
        available_components: List[str],
        desired_items: List[str],
    ) -> List[Tuple[str, str, str]]:
        recipes = self.item_recipes
        candidates = [t for t in desired_items if t in recipes]
        if not candidates or not available_components:
            return []

        init_counts = Counter(available_components)
        relevant_comps = sorted({c for t in candidates for c in recipes[t]})
        comp_to_idx = {c: i for i, c in enumerate(relevant_comps)}
        init_tuple = tuple(init_counts.get(c, 0) for c in relevant_comps)

        n_cands = len(candidates)
        cand_specs = [
            (
                t,
                recipes[t][0],
                recipes[t][1],
                comp_to_idx[recipes[t][0]],
                comp_to_idx[recipes[t][1]],
                100.0 + (n_cands - idx) * 0.01,
            )
            for idx, t in enumerate(candidates)
        ]

        memo: Dict[Tuple[int, Tuple[int, ...]], Tuple[float, List[Tuple[str, str, str]]]] = {}

        def _dfs(idx: int, counts_t: Tuple[int, ...]) -> Tuple[float, List[Tuple[str, str, str]]]:
            if idx >= n_cands:
                return 0.0, []
            state = (idx, counts_t)
            cached = memo.get(state)
            if cached is not None:
                return cached

            best_score, best_plan = _dfs(idx + 1, counts_t)

            target, req1, req2, i1, i2, item_gain = cand_specs[idx]
            can_craft = (counts_t[i1] >= 2) if i1 == i2 else (counts_t[i1] >= 1 and counts_t[i2] >= 1)
            if can_craft:
                next_list = list(counts_t)
                next_list[i1] -= 1
                next_list[i2] -= 1
                sub_score, sub_plan = _dfs(idx + 1, tuple(next_list))
                cand_score = sub_score + item_gain
                if cand_score > best_score:
                    best_score = cand_score
                    best_plan = [(target, req1, req2)] + sub_plan

            memo[state] = (best_score, best_plan)
            return best_score, best_plan

        _, result = _dfs(0, init_tuple)
        return result

    def solve_three_pool_equipment_plan(
        self,
        bag_items: List[Dict[str, Any]],
        field_units: List[Dict[str, Any]],
        role_preferences: Dict[str, List[str]],
        role_weights: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        season_cfg = getattr(GLOBAL_SETTINGS, "season", None)
        allow_czbs = bool(getattr(season_cfg, "czbs", True))
        allow_yjl = bool(getattr(season_cfg, "yjl", True))

        wrench_slot = self._find_tool_slot(bag_items, self.WRENCH_IDENTIFIERS)
        furnace_slot = self._find_tool_slot(bag_items, self.FURNACE_IDENTIFIERS)

        occupied_bag_count = len([it for it in bag_items if it.get("item_name")])
        free_bag_slots = max(0, self.max_bag_slots - occupied_bag_count)

        components_in_bag: List[Dict[str, Any]] = []
        completed_in_bag: List[Dict[str, Any]] = []
        for it in bag_items:
            name = str(it.get("item_name", "")).strip()
            if not name or self._is_tool_item(name):
                continue
            if self.matrix_compiler.is_advanced(name) or name in self.item_recipes:
                completed_in_bag.append(it)
            else:
                components_in_bag.append(it)

        bag_comp_names = [str(it.get("item_name", "")).strip() for it in components_in_bag]
        basic_vector = self.matrix_compiler.encode_bag_vector(bag_comp_names)
        bag_basic_counts: Counter = Counter(bag_comp_names)

        def _unit_weight(unit: Dict[str, Any]) -> float:
            uname = str(unit.get("role_name", ""))
            if role_weights is not None and uname in role_weights:
                return float(role_weights[uname])
            if "weight" in unit and unit["weight"] is not None:
                return float(unit["weight"])
            return float(max(1, int(unit.get("star", 1))))

        def _rank_score(prefs: List[str], item_name: str) -> float:
            if item_name not in prefs:
                return 0.0
            rank = prefs.index(item_name)
            return float(max(len(prefs), 6) - rank)

        def _utility(unit: Dict[str, Any], item_name: str) -> float:
            uname = str(unit.get("role_name", ""))
            prefs = list(role_preferences.get(uname, []))
            return _unit_weight(unit) * _rank_score(prefs, item_name)

        core_open_pool: List[Dict[str, Any]] = []
        unit_state: Dict[int, Dict[str, Any]] = {}
        for idx, u in enumerate(field_units):
            uname = str(u.get("role_name", ""))
            equipped = [str(x).strip() for x in u.get("equipped_items", []) if x]
            star = int(u.get("star", 1))
            weight = _unit_weight(u)
            slot_id = int(u.get("slot_id", idx))
            non_basic_count = sum(
                1 for x in equipped if self.matrix_compiler.is_advanced(x) or x in self.item_recipes
            )
            unit_state[idx] = {
                "unit": u,
                "role_name": uname,
                "slot_id": slot_id,
                "star": star,
                "weight": weight,
                "equipped": list(equipped),
                "non_basic_count": non_basic_count,
                "prefs": list(role_preferences.get(uname, [])),
            }
            if non_basic_count < 3:
                for eq in equipped:
                    comp_id = self.matrix_compiler.basic_to_id.get(eq)
                    if comp_id is not None:
                        core_open_pool.append({
                            "unit_idx": idx,
                            "role_name": uname,
                            "slot_id": slot_id,
                            "star": star,
                            "weight": weight,
                            "component": eq,
                            "component_id": comp_id,
                        })

        actions: List[Dict[str, Any]] = []
        reserved_bag_indices: Set[int] = set()
        remaining_unit_slots: Dict[int, int] = {
            idx: max(0, 3 - len(st["equipped"])) for idx, st in unit_state.items()
        }
        fulfilled_items: Dict[int, Set[str]] = {
            idx: set(st["equipped"]) for idx, st in unit_state.items()
        }

        p1_candidates: List[Tuple[float, int, float, int, Dict[str, Any], int, str]] = []
        for open_entry in core_open_pool:
            u_idx = open_entry["unit_idx"]
            b_open_id = open_entry["component_id"]
            st = unit_state[u_idx]
            for bag_idx, bag_it in enumerate(components_in_bag):
                b_bag_name = str(bag_it.get("item_name", "")).strip()
                b_bag_id = self.matrix_compiler.basic_to_id.get(b_bag_name)
                if b_bag_id is None:
                    continue
                adv_id = int(self.matrix_compiler.matrix[b_open_id, b_bag_id])
                if adv_id < 0:
                    continue
                target_adv = self.matrix_compiler.id_to_name[adv_id]
                if target_adv in fulfilled_items[u_idx]:
                    continue
                util = _utility(st["unit"], target_adv)
                if util <= 0.0:
                    continue
                p1_candidates.append((
                    util,
                    st["star"],
                    st["weight"],
                    -bag_idx,
                    open_entry,
                    bag_idx,
                    target_adv,
                ))

        p1_candidates.sort(key=lambda x: (x[0], x[1], x[2], x[3]), reverse=True)
        completed_open_keys: Set[Tuple[int, str]] = set()
        for util, _star, _w, _neg_bi, open_entry, bag_idx, target_adv in p1_candidates:
            u_idx = open_entry["unit_idx"]
            open_key = (u_idx, open_entry["component"])
            if bag_idx in reserved_bag_indices or open_key in completed_open_keys:
                continue
            if target_adv in fulfilled_items[u_idx]:
                continue
            reserved_bag_indices.add(bag_idx)
            completed_open_keys.add(open_key)
            fulfilled_items[u_idx].add(target_adv)
            bag_it = components_in_bag[bag_idx]
            bag_comp = str(bag_it.get("item_name", "")).strip()
            bag_slot = int(bag_it.get("slot_id", -1))
            actions.append({
                "priority": 1,
                "action_type": ReforgeActionType.SYNTHESIZE_COMBO.value,
                "operation": "complete_open_component",
                "utility": util,
                "target_role": open_entry["role_name"],
                "target_slot_id": open_entry["slot_id"],
                "item_name": target_adv,
                "tool_name": bag_comp,
                "tool_slot_index": bag_slot,
                "components": (open_entry["component"], bag_comp),
                "reason": (
                    f"使用背包散件【{bag_comp}】补全【{open_entry['role_name']}】已有散件"
                    f"【{open_entry['component']}】合成【{target_adv}】"
                ),
            })

        recoverable_temp_pool: List[Dict[str, Any]] = []
        carries = sorted(
            [
                st for idx, st in unit_state.items()
                if st["star"] >= 2 and remaining_unit_slots[idx] > 0
            ],
            key=lambda s: (s["weight"], s["star"]),
            reverse=True,
        )
        p2_candidates: List[Tuple[float, Dict[str, Any], Dict[str, Any], str]] = []
        for _src_idx, src_st in unit_state.items():
            for eq in src_st["equipped"]:
                if not (self.matrix_compiler.is_advanced(eq) or eq in self.item_recipes):
                    continue
                for carry_st in carries:
                    if carry_st["slot_id"] == src_st["slot_id"] and carry_st["role_name"] == src_st["role_name"]:
                        continue
                    is_lower_weight = (
                        src_st["weight"] < carry_st["weight"]
                        or (src_st["weight"] == carry_st["weight"] and eq not in src_st["prefs"])
                    )
                    if not is_lower_weight:
                        continue
                    if eq in carry_st["equipped"] or eq not in carry_st["prefs"]:
                        continue
                    util = _utility(carry_st["unit"], eq)
                    if util <= 0.0:
                        continue
                    can_detach = bool(allow_czbs and wrench_slot is not None and free_bag_slots >= 2)
                    rec_entry = {
                        "source_role": src_st["role_name"],
                        "source_slot_id": src_st["slot_id"],
                        "source_weight": src_st["weight"],
                        "item_name": eq,
                        "target_role": carry_st["role_name"],
                        "target_slot_id": carry_st["slot_id"],
                        "target_utility": util,
                        "can_detach": can_detach,
                    }
                    recoverable_temp_pool.append(rec_entry)
                    if can_detach:
                        p2_candidates.append((util, src_st, carry_st, eq))

        if p2_candidates:
            p2_candidates.sort(key=lambda x: (x[0], x[2]["weight"], x[2]["star"]), reverse=True)
            util, src_st, carry_st, eq = p2_candidates[0]
            actions.append({
                "priority": 2,
                "action_type": ReforgeActionType.USE_WRENCH_DETACH.value,
                "operation": "wrench_detach",
                "utility": util,
                "target_role": src_st["role_name"],
                "target_slot_id": src_st["slot_id"],
                "for_carry_role": carry_st["role_name"],
                "item_name": eq,
                "tool_name": "czbs",
                "tool_slot_index": wrench_slot,
                "reason": (
                    f"使用拆装扳手从低权重过渡角色【{src_st['role_name']}】剥离【{eq}】"
                    f"赋能核心主C【{carry_st['role_name']}】"
                ),
            })

        remaining_bag_indices = [
            i for i in range(len(components_in_bag)) if i not in reserved_bag_indices
        ]
        remaining_bag_names = [
            str(components_in_bag[i].get("item_name", "")).strip() for i in remaining_bag_indices
        ]
        ranked_demands: List[Tuple[float, int, str, int]] = []
        for u_idx, st in unit_state.items():
            if remaining_unit_slots[u_idx] <= 0:
                continue
            for rank_idx, adv_name in enumerate(st["prefs"]):
                if adv_name not in self.item_recipes or adv_name in fulfilled_items[u_idx]:
                    continue
                util = _utility(st["unit"], adv_name)
                if util > 0.0:
                    ranked_demands.append((util, -rank_idx, adv_name, u_idx))

        ranked_demands.sort(key=lambda x: (x[0], x[1]), reverse=True)
        per_unit_queued: Counter = Counter()
        filtered_demands: List[Tuple[float, str, int]] = []
        for util, _neg_r, adv_name, u_idx in ranked_demands:
            if per_unit_queued[u_idx] < remaining_unit_slots[u_idx]:
                filtered_demands.append((util, adv_name, u_idx))
                per_unit_queued[u_idx] += 1

        desired_for_dp = [adv_name for _util, adv_name, _u_idx in filtered_demands]
        dp_plan = self.optimal_item_assignment_dp(remaining_bag_names, desired_for_dp)

        assigned_demand_indices: Set[int] = set()
        for target_adv, req1, req2 in dp_plan:
            matched_demand: Optional[Tuple[int, float, int]] = None
            for d_idx, (util, adv_name, u_idx) in enumerate(filtered_demands):
                if d_idx in assigned_demand_indices or adv_name != target_adv:
                    continue
                if remaining_unit_slots[u_idx] <= 0 or target_adv in fulfilled_items[u_idx]:
                    continue
                matched_demand = (d_idx, util, u_idx)
                break
            if matched_demand is None:
                continue

            d_idx, util, u_idx = matched_demand
            idx1 = next(
                (
                    i for i in remaining_bag_indices
                    if i not in reserved_bag_indices
                    and str(components_in_bag[i].get("item_name", "")).strip() == req1
                ),
                None,
            )
            if idx1 is None:
                continue
            idx2 = next(
                (
                    i for i in remaining_bag_indices
                    if i != idx1 and i not in reserved_bag_indices
                    and str(components_in_bag[i].get("item_name", "")).strip() == req2
                ),
                None,
            )
            if idx2 is None:
                continue

            assigned_demand_indices.add(d_idx)
            reserved_bag_indices.add(idx1)
            reserved_bag_indices.add(idx2)
            remaining_unit_slots[u_idx] -= 1
            fulfilled_items[u_idx].add(target_adv)

            st = unit_state[u_idx]
            slot1 = int(components_in_bag[idx1].get("slot_id", -1))
            actions.append({
                "priority": 3,
                "action_type": ReforgeActionType.SYNTHESIZE_COMBO.value,
                "operation": "bag_craft_dp",
                "utility": util,
                "target_role": st["role_name"],
                "target_slot_id": st["slot_id"],
                "item_name": target_adv,
                "tool_name": req1,
                "tool_slot_index": slot1,
                "components": (req1, req2),
                "reason": f"DP最优合成【{target_adv}】({req1}+{req2}) 装备至【{st['role_name']}】",
            })

        if allow_yjl and furnace_slot is not None and len(components_in_bag) >= 3:
            needed_counts = Counter()
            for u_idx, st in unit_state.items():
                if remaining_unit_slots[u_idx] <= 0 and not any(
                    (u_idx, eq) not in completed_open_keys
                    for eq in st["equipped"]
                    if eq in self.matrix_compiler.basic_to_id
                ):
                    continue
                for adv_name in st["prefs"]:
                    if adv_name in fulfilled_items[u_idx] or adv_name not in self.item_recipes:
                        continue
                    c1, c2 = self.item_recipes[adv_name]
                    needed_counts[c1] += 1
                    needed_counts[c2] += 1

            unreserved_items = [
                components_in_bag[i]
                for i in range(len(components_in_bag))
                if i not in reserved_bag_indices
            ]
            unreserved_counts: Counter = Counter(
                str(it.get("item_name", "")).strip() for it in unreserved_items
            )

            reforge_candidate = next(
                (
                    it for it in unreserved_items
                    if needed_counts.get(str(it.get("item_name", "")).strip(), 0) == 0
                ),
                None,
            )
            if reforge_candidate is None:
                reforge_candidate = next(
                    (
                        it for it in unreserved_items
                        if unreserved_counts[str(it.get("item_name", "")).strip()] > needed_counts.get(
                            str(it.get("item_name", "")).strip(), 0
                        )
                    ),
                    None,
                )

            if reforge_candidate is not None:
                r_name = str(reforge_candidate.get("item_name", "")).strip()
                r_slot = int(reforge_candidate.get("slot_id", -1))
                actions.append({
                    "priority": 4,
                    "action_type": ReforgeActionType.USE_FURNACE_REFORGE.value,
                    "operation": "furnace_reforge",
                    "utility": 0.0,
                    "target_role": "",
                    "target_slot_id": r_slot,
                    "item_name": r_name,
                    "tool_name": "yjl",
                    "tool_slot_index": furnace_slot,
                    "reason": f"零边际贡献散件【{r_name}】滞留且散件总数>=3，使用冶金炉重铸",
                })

        actions.sort(key=lambda a: (a["priority"], -a["utility"]))
        top_action = actions[0] if actions else None
        if top_action is not None:
            top_decision = ReforgeDecision(
                action_type=ReforgeActionType(top_action["action_type"]),
                tool_name=str(top_action.get("tool_name", "")),
                tool_slot_index=int(top_action.get("tool_slot_index", -1)),
                target_slot_index=int(top_action.get("target_slot_id", -1)),
                target_role_name=str(top_action.get("target_role", "")),
                reason=str(top_action.get("reason", "")),
            )
        else:
            top_decision = ReforgeDecision(action_type=ReforgeActionType.NONE)

        return {
            "pools": {
                "bag_pool": {
                    "basic_vector": basic_vector,
                    "basic_counts": dict(bag_basic_counts),
                    "basic_items": components_in_bag,
                    "completed_items": completed_in_bag,
                    "tools": {"czbs": wrench_slot, "yjl": furnace_slot},
                    "free_bag_slots": free_bag_slots,
                },
                "core_open_pool": core_open_pool,
                "recoverable_temp_pool": recoverable_temp_pool,
            },
            "actions": actions,
            "top_action": top_action,
            "decision": top_decision,
            "total_utility": float(sum(a.get("utility", 0.0) for a in actions)),
        }

    def _find_tool_slot(self, bag_items: List[Dict[str, Any]], match_set: Set[str]) -> Optional[int]:
        for idx, it in enumerate(bag_items):
            name = str(it.get("item_name", it.get("name", ""))).strip().lower()
            if any(k in name for k in match_set):
                return int(it.get("slot_id", idx))
        return None

    def _is_tool_item(self, name: str) -> bool:
        low = name.lower()
        return any(k in low for k in (self.WRENCH_IDENTIFIERS | self.FURNACE_IDENTIFIERS))


__all__ = [
    "ReforgeActionType",
    "ReforgeDecision",
    "SynthesisMatrixCompiler",
    "EquipmentReforgeEngine",
]
