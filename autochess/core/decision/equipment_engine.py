# -*- coding: utf-8 -*-
"""
core/decision/equipment_engine.py - 右侧背包限定 + 角色最优进阶装备定制 + 散件合成优先 + 防弹回自适应装备引擎门面

图鉴索引与持件追踪已下沉至 `core.decision.mechanics.equipment_catalog` 与 `equipment_tracker`（全面接入 DataRepository），
本文件保留 `EquipmentManager` 及全部公开查询/规划接口 100% 向后兼容。
"""
from __future__ import annotations

import collections
import logging
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

from core.decision.board_ledger import BoardLedger, FieldSlotState
from core.decision.equipment_reforge_engine import is_support_only_non_carry_item
from core.decision.mechanics.equip_transfer_reservation import EquipTransferLedger
from core.decision.mechanics.equipment_catalog import (
    EquipmentCatalog,
    get_consumable_constraints,
    get_equipment_role_constraints,
    get_item_kind,
    is_basic_equipment,
    is_clickable_special_item,
    is_consumable_item,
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

# 本局唯一指定主 C 的成装集中优先权（满 3 件前生效，避免被无关副 C / 凑数挂件抢走）
PRIMARY_CARRY_EQUIP_PRIORITY_BONUS: float = 60000.0
# 神装定向转移预留：被拆装扳手剥离的神装优先分配给目标主 C 的额外权重
EQUIP_TRANSFER_TARGET_BONUS: float = 120000.0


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
        # 神装定向转移预留台账（优先复用策略引擎共享实例，缺失时惰性创建）
        self._equip_transfer_ledger: Optional[EquipTransferLedger] = None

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

    def reconcile_visual_slots(
        self,
        slots: Sequence[Any],
        policy: Optional[Any] = None,
    ) -> None:
        """将未遮挡槽位视觉装备状态同步到追踪器与多帧共识滤波器"""
        self._tracker.reconcile_visual_slots(
            slots,
            self._catalog,
            policy=policy or self.policy_engine,
        )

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

    def _resolve_equip_transfer_ledger(self, policy: Optional[Any] = None) -> EquipTransferLedger:
        """获取与拆装扳手共享的神装定向转移预留台账，并同步角色归一化函数。"""
        pe = policy or self.policy_engine
        ledger = getattr(pe, "equip_transfer_ledger", None) if pe is not None else None
        if ledger is None:
            ledger = self._equip_transfer_ledger
        if ledger is None:
            ledger = EquipTransferLedger()
            self._equip_transfer_ledger = ledger
        resolver = getattr(pe, "resolve_role_name", None) if pe is not None else None
        if callable(resolver) and hasattr(ledger, "set_role_resolver"):
            try:
                ledger.set_role_resolver(resolver)
            except Exception:
                pass
        return ledger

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

    def _is_item_undroppable(self, item_name: str) -> bool:
        """装备是否命中统一规则总线的「不可脱改件」集合（零硬编码规则名）。"""
        if not self._rule_undroppable_items:
            return False
        raw = str(item_name or "").strip()
        if not raw:
            return False
        if raw in self._rule_undroppable_items:
            return True
        resolved = self.resolve_equipment_name(raw)
        return bool(resolved and resolved in self._rule_undroppable_items)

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
        base_opts = list(self._catalog.get_character_optimal_equipments(role_name, policy=self.policy_engine) or [])
        pe = self.policy_engine
        scorer = getattr(pe, "lineup_model_scorer", None) if pe is not None else None
        if scorer is not None and getattr(scorer, "has_guides", False) and hasattr(scorer, "get_guide_equipment_priorities"):
            try:
                from core.decision.lineup_model_scorer import collect_live_match_context

                std_r = self.resolve_character_name(role_name) or str(role_name or "").strip()
                mctx = collect_live_match_context(pe)
                prio = scorer.get_guide_equipment_priorities(
                    stage_plane=mctx["stage_plane"],
                    environment=mctx["environment"],
                    strategies=mctx["strategies"],
                    items=mctx["items"],
                    main_bond=mctx["main_bond"],
                    top_k=3,
                )
                guide_eqs = (prio.get("role_equips") or {}).get(std_r) or []
                if guide_eqs:
                    merged: List[str] = []
                    for eq in guide_eqs:
                        std_eq = self.resolve_equipment_name(eq) or eq
                        if std_eq and std_eq not in merged:
                            merged.append(std_eq)
                    for eq in base_opts:
                        if eq and eq not in merged:
                            merged.append(eq)
                    return merged
            except Exception:
                pass
        return base_opts

    def get_official_recommended_roles(self, item_name: str) -> List[str]:
        return self._catalog.get_official_recommended_roles(item_name)

    def get_official_recommended_items(self, role_name: str) -> List[str]:
        return self._catalog.get_official_recommended_items(role_name, policy=self.policy_engine)

    def is_official_recommended_for(self, item_name: str, role_name: str) -> bool:
        return self._catalog.is_official_recommended_for(item_name, role_name, policy=self.policy_engine)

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

    def get_item_kind(self, item_name: str) -> str:
        return get_item_kind(item_name)

    def is_consumable_item(self, item_name: str) -> bool:
        return is_consumable_item(item_name)

    def get_consumable_constraints(self, item_name: str) -> Optional[Dict[str, Any]]:
        return get_consumable_constraints(item_name)

    def is_wearable_equipment(self, item_name: str) -> bool:
        return is_wearable_equipment(item_name)

    def is_basic_equipment(self, item_name: str) -> bool:
        return self.is_basic_item(item_name)

    def is_non_basic_equipment(self, item_name: str) -> bool:
        return is_non_basic_equipment(item_name)

    def _get_role_cost(self, role_name: str, policy: Optional[Any] = None) -> int:
        pe = policy or self.policy_engine
        std_name = self.resolve_character_name(role_name) or str(role_name or "").strip()
        if pe is not None:
            if hasattr(pe, "resolve_role_name"):
                resolved = pe.resolve_role_name(role_name) or std_name
                if resolved:
                    std_name = resolved
            costs = getattr(pe, "_char_costs", None)
            if isinstance(costs, dict):
                c = costs.get(std_name) or costs.get(str(role_name or "").strip())
                if c is not None and int(c) > 0:
                    return int(c)
        try:
            from core.season.manager import get_season_manager

            mgr = get_season_manager()
            ch = mgr.get_character(std_name) or mgr.get_character(role_name) if mgr else None
            if ch is not None and getattr(ch, "cost", 0):
                return int(ch.cost)
        except Exception:
            pass
        return 0

    def _get_role_bonds(self, role_name: str, policy: Optional[Any] = None) -> List[str]:
        pe = policy or self.policy_engine
        std_name = self.resolve_character_name(role_name) or str(role_name or "").strip()
        if pe is not None:
            if hasattr(pe, "_get_effective_role_bonds"):
                try:
                    return list(pe._get_effective_role_bonds(std_name, raw_input=str(role_name or "")))
                except Exception:
                    pass
            if hasattr(pe, "get_character_bonds"):
                try:
                    return list(pe.get_character_bonds(std_name))
                except Exception:
                    pass
        try:
            from core.season.manager import get_season_manager

            mgr = get_season_manager()
            ch = mgr.get_character(std_name) or mgr.get_character(role_name) if mgr else None
            if ch is not None:
                return list(getattr(ch, "all_bonds", None) or getattr(ch, "multi_bonds", ()) or ())
        except Exception:
            pass
        return []

    @staticmethod
    def requires_empty_equipment_slots(item_name: str) -> bool:
        """查询该装备是否要求目标角色必须完全空装备栏（如随便骰子 / 随便骰子·特权）。"""
        constraints = get_equipment_role_constraints(item_name)
        return bool(constraints and constraints.get("require_empty_equipment_slots", False))

    @staticmethod
    def slot_has_all_slot_item(equipped_items: Optional[Sequence[str]]) -> bool:
        """检查目标角色是否已穿戴占满全部装备栏的特殊装备（如随便骰子）。"""
        if not equipped_items:
            return False
        for eq in equipped_items:
            c = get_equipment_role_constraints(str(eq or ""))
            if c and c.get("occupies_all_slots", False):
                return True
        return False

    def can_equip_item_on_role(
        self,
        item_name: str,
        role_name: str,
        policy_engine: Optional[Any] = None,
        equipped_items: Optional[Sequence[str]] = None,
    ) -> bool:
        """校验穿戴装备的角色限定与装备栏约束（如专属模块、随便骰子空装备栏硬约束）。"""
        if self._is_item_undroppable(item_name):
            # 不可脱改件（主角光环/伙伴声明）不得被普通装备引擎拖走换装
            return False
        if equipped_items is not None:
            if self.slot_has_all_slot_item(equipped_items):
                return False
            if self.requires_empty_equipment_slots(item_name) and len(equipped_items) > 0:
                return False
        constraints = get_equipment_role_constraints(item_name)
        if not constraints:
            return True
        allowed = constraints.get("allowed_roles") or ()
        if not allowed:
            return True
        pe = policy_engine or self.policy_engine
        std_role = (
            (pe.resolve_role_name(role_name) if pe and hasattr(pe, "resolve_role_name") else "")
            or self.resolve_character_name(role_name)
            or str(role_name or "").strip()
        )
        norm_role = _normalize_name(std_role)
        for ar in allowed:
            ars = str(ar or "").strip()
            if not ars:
                continue
            if std_role == ars or (norm_role and norm_role == _normalize_name(ars)):
                return True
        return False

    def can_use_consumable_on_role(
        self,
        item_name: str,
        role_name: str,
        policy_engine: Optional[Any] = None,
        slot: Optional[Any] = None,
    ) -> bool:
        """严格校验消耗品是否可用于指定目标角色（费用上限、羁绊限定、特殊实体排斥、主角光环防覆盖）。"""
        constraints = self.get_consumable_constraints(item_name)
        if not constraints:
            return False
        if constraints.get("target_type") == "widget":
            return False

        pe = policy_engine or self.policy_engine
        raw_role = str(role_name or "").strip()
        if not raw_role or raw_role.lower() == "empty":
            return False
        std_role = (
            (pe.resolve_role_name(raw_role) if pe and hasattr(pe, "resolve_role_name") else "")
            or self.resolve_character_name(raw_role)
            or raw_role
        )

        # 排斥星神★阿哈等不可复制/不可作用于普通规则的特殊实体
        if constraints.get("exclude_special_entity", True):
            if slot is not None and getattr(slot, "is_special_entity", False):
                return False
            try:
                from core.decision.mechanics.traits import get_trait_registry

                if get_trait_registry().is_protected_from_sell(std_role) or get_trait_registry().is_protected_from_sell(raw_role):
                    return False
            except Exception:
                pass

        # 费用上限约束（例如员工投影仪 <= 3 费，实习生投影仪 <= 1 费）
        max_cost = constraints.get("max_cost")
        if max_cost is not None:
            try:
                max_cost_i = int(max_cost)
            except (TypeError, ValueError):
                max_cost_i = 5
            role_cost = self._get_role_cost(std_role, policy=pe)
            if role_cost <= 0:
                # 未知费用角色在存在费用上限 (<5) 时严禁盲拖
                if max_cost_i < 5:
                    return False
            elif role_cost > max_cost_i:
                return False

        # 羁绊限定约束（例如开拓·员工投影仪仅限开拓银轨角色）
        req_bond = str(constraints.get("required_bond") or "").strip()
        if req_bond:
            role_bonds = self._get_role_bonds(std_role, policy=pe)
            if req_bond not in role_bonds:
                return False

        # 主角光环消耗品禁止覆盖已持有主角光环的角色
        if constraints.get("action") == "protagonist_aura":
            try:
                from core.state_machine.match_state import GLOBAL_MATCH_STATE

                selected = getattr(GLOBAL_MATCH_STATE, "selected_protagonist_roles", ()) or ()
                if selected:
                    norm_role = _normalize_name(std_role)
                    for sr in selected:
                        srs = str(sr or "").strip()
                        if srs and (srs == std_role or (norm_role and norm_role == _normalize_name(srs))):
                            return False
            except Exception:
                pass

        return True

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

    def _get_locked_primary_carry(self, policy: Optional[Any] = None) -> str:
        """读取策略引擎上的本局唯一指定主 C（未锁定时为空串）。"""
        pe = policy or self.policy_engine
        getter = getattr(pe, "get_locked_primary_carry", None) if pe is not None else None
        if not callable(getter):
            return ""
        try:
            return str(getter() or "").strip()
        except Exception:
            return ""

    def get_primary_carry_equip_bonus(
        self,
        role_name: str,
        *,
        total_items: int = 0,
        policy: Optional[Any] = None,
    ) -> float:
        """核心输出成装向唯一主 C 集中的加权（满 3 件前生效，其余角色恒为 0.0）。"""
        pe = policy or self.policy_engine
        if pe is None:
            return 0.0
        max_non_basic = int(GLOBAL_SETTINGS.equipment.max_non_basic_per_hero)
        if int(total_items) >= max_non_basic:
            return 0.0
        primary = self._get_locked_primary_carry(pe)
        if not primary:
            return 0.0
        raw = str(role_name or "").strip()
        if not raw:
            return 0.0
        same_fn = getattr(pe, "is_same_character", None)
        is_primary = False
        if callable(same_fn):
            try:
                is_primary = bool(same_fn(raw, primary))
            except Exception:
                is_primary = False
        if not is_primary:
            resolve_fn = getattr(pe, "resolve_role_name", None)
            std_raw = str(resolve_fn(raw) or raw) if callable(resolve_fn) else raw
            is_primary = std_raw == primary
        return PRIMARY_CARRY_EQUIP_PRIORITY_BONUS if is_primary else 0.0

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

        valid_candidates = [
            s
            for s in candidates
            if not self.is_slot_full_non_basic(s)
            and self.can_equip_item_on_role(
                item_name,
                s.role_name,
                policy_engine=pe,
                equipped_items=self.get_hero_equipped_items(s),
            )
        ]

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
        try:
            cur_round_int = int(cur_round)
        except (TypeError, ValueError):
            cur_round_int = -1
        transfer_ledger = self._resolve_equip_transfer_ledger(pe)
        try:
            transfer_ledger.on_round_change(cur_round_int)
            # 目标主 C 已实际穿上预留神装 -> 预留完成自动清除
            for s in list(ledger.field_slots) + list(ledger.bench_slots):
                if not getattr(s, "is_occupied", False) or not getattr(s, "role_name", ""):
                    continue
                for eq in self.get_hero_equipped_items(s):
                    transfer_ledger.on_target_equipped(eq, s.role_name)
        except Exception as exc:
            logger.debug("同步神装定向转移预留失败: %s", exc)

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

        # 消耗品作用候选角色池：不受 3 件装备槽上限限制（例如已满装的 3 费主 C 依然可以被员工投影仪复制）
        consumable_field_candidates = [
            s for s in ledger.field_slots
            if s.is_occupied and s.role_name and s.center != (0, 0)
            and not getattr(s, "is_placeholder", False)
            and self.is_known_character(s.role_name, policy=pe)
        ]
        consumable_bench_candidates = [
            b for b in ledger.bench_slots
            if b.is_occupied and b.role_name and b.center != (0, 0)
            and not getattr(b, "is_placeholder", False)
            and not is_functional_item(b.role_name)
            and not is_clickable_special_item(b.role_name)
            and self.is_known_character(b.role_name, policy=pe)
        ]
        consumable_candidates: List[Tuple[Any, bool]] = (
            [(s, True) for s in consumable_field_candidates]
            + [(b, False) for b in consumable_bench_candidates]
        )

        for it in actionable_items:
            name, center = it.item_name, it.center
            cell_key = _center_grid(center)
            if is_clickable_special_item(name):
                if self._tracker.mark_click_tried(cell_key):
                    delta = GLOBAL_SETTINGS.equipment.click_box_half_size
                    it_box = getattr(it, "box", [center[0] - delta, center[1] - delta, center[0] + delta, center[1] + delta])
                    return [_make_click_action(center, it_box, name, "装备栏特殊物品")]

        if not eval_candidates and not consumable_candidates:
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
            raw_iname = getattr(it, "item_name", "")
            iname = self.resolve_equipment_name(raw_iname) or raw_iname
            if iname and self.is_basic_item(iname):
                backpack_basic_counts[iname] = backpack_basic_counts.get(iname, 0) + 1

        # 统计场上+备战席同名角色数量，供投影仪优先选择 2 张听牌角色升星
        role_copy_counts: Dict[str, int] = {}
        for c_slot, _ in consumable_candidates:
            rn = getattr(c_slot, "role_name", "")
            std_rn = (
                (pe.resolve_role_name(rn) if pe and hasattr(pe, "resolve_role_name") else "")
                or self.resolve_character_name(rn)
                or rn
            )
            if std_rn:
                role_copy_counts[std_rn] = role_copy_counts.get(std_rn, 0) + 1

        # 判断备战席是否还有空位（投影仪复制角色需要备战席空位）
        bench_slots_list = list(getattr(ledger, "bench_slots", []) or [])
        if bench_slots_list:
            occupied_bench_n = sum(
                1 for b in bench_slots_list
                if getattr(b, "is_occupied", False)
                and (getattr(b, "role_name", "") or "").strip().lower() not in ("", "empty")
            )
            bench_cap_n = max(len(bench_slots_list), int(getattr(GLOBAL_SETTINGS.bench, "default_capacity", 8) or 8))
            has_bench_space = occupied_bench_n < len(bench_slots_list) or (
                len(bench_slots_list) < bench_cap_n and any(not getattr(b, "is_occupied", False) for b in bench_slots_list)
            )
            if occupied_bench_n >= len(bench_slots_list):
                has_bench_space = False
        else:
            has_bench_space = True

        opt_map: Dict[str, List[str]] = {
            s.role_name: [
                self.resolve_equipment_name(eq) or eq
                for eq in self.get_character_optimal_equipments(s.role_name)
                if eq
            ]
            for s, _ in eval_candidates
        }
        equipped_cache: Dict[int, List[str]] = {
            id(s): self.get_hero_equipped_items(s) for s, _ in eval_candidates
        }
        comps_cache: Dict[str, Optional[Tuple[str, str]]] = {}

        def _comps_of(adv_name: str) -> Optional[Tuple[str, str]]:
            if adv_name not in comps_cache:
                raw_c = self.get_advanced_item_components(adv_name)
                if raw_c and len(raw_c) == 2:
                    c0 = self.resolve_equipment_name(raw_c[0]) or raw_c[0]
                    c1 = self.resolve_equipment_name(raw_c[1]) or raw_c[1]
                    comps_cache[adv_name] = (c0, c1)
                else:
                    comps_cache[adv_name] = raw_c
            return comps_cache[adv_name]

        # 主 C 装备保留与集中策略（Carry-First Equipment Reserve）：
        # 当本局唯一主 C 尚未满 3 件（或尚未搜到上场）且背包未濒临溢出时，
        # 严禁为了清空背包把主 C 核心成装/散件随手丢给纯辅助/生存位。
        primary_carry_name = self._get_locked_primary_carry(pe)
        if not primary_carry_name and pe is not None and hasattr(pe, "get_character_role_types"):
            carry_field_cands: List[Tuple[float, str]] = []
            for s, is_f in eval_candidates:
                if not is_f:
                    continue
                try:
                    rtypes = set(pe.get_character_role_types(s.role_name) or ())
                except Exception:
                    rtypes = set()
                if "主c" in rtypes:
                    carry_field_cands.append((self._get_hero_score(s.role_name, policy=pe), s.role_name))
            if carry_field_cands:
                carry_field_cands.sort(key=lambda x: x[0], reverse=True)
                primary_carry_name = carry_field_cands[0][1]

        def _is_same_hero(a: str, b: str) -> bool:
            if not a or not b:
                return False
            if pe is not None and hasattr(pe, "is_same_character"):
                try:
                    if pe.is_same_character(a, b):
                        return True
                except Exception:
                    pass
            ra = (pe.resolve_role_name(a) if pe and hasattr(pe, "resolve_role_name") else "") or self.resolve_character_name(a) or a
            rb = (pe.resolve_role_name(b) if pe and hasattr(pe, "resolve_role_name") else "") or self.resolve_character_name(b) or b
            return ra == rb

        primary_carry_full = False
        if primary_carry_name:
            for s in list(ledger.field_slots) + list(ledger.bench_slots):
                if not getattr(s, "is_occupied", False) or not getattr(s, "role_name", ""):
                    continue
                if _is_same_hero(s.role_name, primary_carry_name):
                    eqs_p = self.get_hero_equipped_items(s)
                    non_basic_p = sum(1 for x in eqs_p if not self.is_basic_item(x))
                    if non_basic_p >= GLOBAL_SETTINGS.equipment.max_non_basic_per_hero:
                        primary_carry_full = True
                        break

        carry_opt_advs: Set[str] = set()
        carry_needed_basics: Set[str] = set()
        if primary_carry_name and not primary_carry_full:
            raw_carry_opts = [
                self.resolve_equipment_name(eq) or eq
                for eq in self.get_character_optimal_equipments(primary_carry_name)
                if eq
            ]
            carry_opt_advs = set(raw_carry_opts)
            for adv in raw_carry_opts[:4]:
                comps = _comps_of(adv)
                if comps and len(comps) == 2:
                    carry_needed_basics.add(comps[0])
                    carry_needed_basics.add(comps[1])

        wearable_bag_count = sum(
            1
            for it in planning_items
            if is_wearable_equipment(
                self.resolve_equipment_name(getattr(it, "item_name", "")) or getattr(it, "item_name", "")
            )
        )
        bag_near_overflow = wearable_bag_count >= 6
        carry_reserve_active = bool(primary_carry_name and not primary_carry_full and not bag_near_overflow)

        def _is_pure_support_or_sustain(hero_n: str) -> bool:
            if not hero_n or (primary_carry_name and _is_same_hero(hero_n, primary_carry_name)):
                return False
            if pe is None or not hasattr(pe, "get_character_role_types"):
                return False
            try:
                rtypes = set(pe.get_character_role_types(hero_n) or ())
            except Exception:
                rtypes = set()
            if not rtypes:
                return False
            return ("主c" not in rtypes) and bool({"辅助", "生存"} & rtypes)

        def _is_emblem_gear(item_n: str) -> bool:
            if not item_n:
                return False
            if "星徽" in item_n:
                return True
            try:
                from core.season.manager import get_season_manager

                mgr_e = get_season_manager()
                if mgr_e and mgr_e.get_emblem_bond(item_n):
                    return True
            except Exception:
                pass
            return False

        for it_idx, it in enumerate(planning_items):
            raw_it_name = getattr(it, "item_name", "")
            it_name = self.resolve_equipment_name(raw_it_name) or raw_it_name
            if not it_name or is_clickable_special_item(it_name):
                continue

            # 分支 A：消耗品（投影仪/好运令牌/主角光环等）—— 严格按目标角色约束筛选，绝不按普通穿戴装备处理
            if is_consumable_item(it_name):
                constraints = self.get_consumable_constraints(it_name)
                if not constraints or constraints.get("target_type") == "widget":
                    continue
                if constraints.get("require_bench_space") and not has_bench_space:
                    continue
                c_action = str(constraints.get("action") or "consumable")
                std_it_name = str(constraints.get("canonical_name") or self.resolve_equipment_name(it_name) or it_name)
                for target_slot, is_field in consumable_candidates:
                    target_grid = _center_grid(target_slot.center)
                    if (it_name, target_grid) in self._tried_equip_pairs:
                        continue
                    hero_name = target_slot.role_name
                    if not self.can_use_consumable_on_role(it_name, hero_name, policy_engine=pe, slot=target_slot):
                        continue
                    role_cost = self._get_role_cost(hero_name, policy=pe)
                    hero_score = self._get_hero_score(hero_name, policy=pe)
                    std_hero = (
                        (pe.resolve_role_name(hero_name) if pe and hasattr(pe, "resolve_role_name") else "")
                        or self.resolve_character_name(hero_name)
                        or hero_name
                    )
                    copy_cnt = role_copy_counts.get(std_hero, 1)
                    pair_bonus = 3000.0 if (c_action == "copy_unit" and copy_cnt % 3 == 2) else 0.0
                    field_bonus = 500.0 if is_field else 0.0
                    carry_bonus = (
                        4000.0
                        if (pe is not None and hasattr(pe, "is_main_bond_carry") and pe.is_main_bond_carry(hero_name))
                        else 0.0
                    )
                    score = 45000.0 + role_cost * 2000.0 + carry_bonus + pair_bonus + field_bonus + hero_score
                    candidate_moves.append({
                        "score": score,
                        "it_idx": it_idx,
                        "hero_score": hero_score,
                        "item": it,
                        "slot": target_slot,
                        "target_grid": target_grid,
                        "is_consumable": True,
                        "consumable_action": c_action,
                        "reason": f"使用消耗品【{std_it_name}】作用于符合条件的角色【{hero_name}】({role_cost}费)",
                    })
                continue

            # 分支 B：真正的穿戴装备（基础散件 / 进阶装备 / 特权装备 / 星徽 / 改件 / 羁绊装备）
            if not is_wearable_equipment(it_name):
                continue

            if self._is_item_undroppable(it_name):
                # 不可脱改件：严禁通用装备引擎拖走覆盖/换装（改件由光环/伙伴规则自持）
                continue

            it_weight = self.get_equipment_weight(it_name)
            is_it_basic = self.is_basic_item(it_name)

            for target_slot, is_field in eval_candidates:
                target_grid = _center_grid(target_slot.center)
                if target_grid in self._suspect_full:
                    continue

                hero_name = target_slot.role_name
                # 神装定向转移预留：严禁把刚剥离的神装重新穿回 source_role（斩断拆装死循环）
                if transfer_ledger.is_source_excluded(it_name, hero_name, round_num=cur_round_int):
                    continue
                curr_equipped = equipped_cache[id(target_slot)]
                if not self.can_equip_item_on_role(
                    it_name, hero_name, policy_engine=pe, equipped_items=curr_equipped
                ):
                    continue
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
                # 本局唯一主 C：满 3 件前成装集中优先（避免被无关副 C/凑数挂件抢走）
                carry_equip_bonus = self.get_primary_carry_equip_bonus(
                    hero_name, total_items=total_items, policy=pe
                )
                optimal_advs = opt_map.get(hero_name)
                if optimal_advs is None:
                    optimal_advs = self.get_character_optimal_equipments(hero_name)
                    opt_map[hero_name] = optimal_advs

                is_pure_sup = carry_reserve_active and _is_pure_support_or_sustain(hero_name)

                if not is_it_basic:
                    if total_items >= 3:
                        continue
                    is_priv_variant = it_name.endswith("·特权")
                    base_it_name = it_name[:-3] if is_priv_variant else it_name
                    is_emblem_it = _is_emblem_gear(it_name)
                    if is_pure_sup and not is_emblem_it:
                        # 保留主 C 核心推荐成装：严禁在主 C 未满 3 件/未到场且背包未满时被纯辅助/生存抢穿
                        if it_name in carry_opt_advs or base_it_name in carry_opt_advs:
                            continue
                    matched_opt_name = (
                        it_name
                        if it_name in optimal_advs
                        else (base_it_name if base_it_name in optimal_advs else "")
                    )
                    if matched_opt_name:
                        rank = optimal_advs.index(matched_opt_name)
                        priv_bonus = 2500.0 if is_priv_variant else 0.0
                        score = 100000.0 + (6 - rank) * 10000.0 + priv_bonus + it_weight * 500.0 + hero_score + carry_equip_bonus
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

                    codex_recommended = self.is_official_recommended_for(it_name, hero_name)
                    is_carry_mismatch = bool(
                        carry_equip_bonus > 0.0
                        and not codex_recommended
                        and is_support_only_non_carry_item(it_name, optimal_advs)
                    )
                    if is_carry_mismatch:
                        # 主 C 严禁借着 +60000 主 C 集中加权把纯辅助/生存装（如信心注入器）抢到自己身上
                        has_other_field_ally = any(
                            is_f and not _is_same_hero(s_other.role_name, hero_name)
                            for s_other, is_f in eval_candidates
                        )
                        if has_other_field_ally:
                            continue
                    if is_pure_sup and not is_emblem_it and not codex_recommended and not is_support_only_non_carry_item(it_name, carry_opt_advs):
                        # 非辅助推荐的通用/输出向成装留给主 C 或后续输出位，不为了清背包随手塞给纯辅助
                        continue
                    codex_bonus = 25000.0 if codex_recommended else 0.0
                    emblem_bonus = 0.0
                    try:
                        from core.season.manager import get_season_manager

                        mgr = get_season_manager()
                        if mgr and pe and hasattr(pe, "get_character_bonds"):
                            ebond = mgr.get_emblem_bond(it_name)
                            if ebond:
                                hero_bonds = pe.get_character_bonds(hero_name)
                                if ebond not in hero_bonds:
                                    emblem_bonus = 5000.0
                                else:
                                    emblem_bonus = -5000.0
                    except Exception:
                        pass

                    eff_carry_bonus = 0.0 if is_carry_mismatch else carry_equip_bonus
                    score = 10000.0 + codex_bonus + emblem_bonus + it_weight * 100.0 + hero_score + eff_carry_bonus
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
                        # 合成产物若要求空装备栏（如 幸运星+幸运星 -> 随便骰子），除该散件外不可持有任何其他装备
                        if self.requires_empty_equipment_slots(synthesized_adv) and total_items > 1:
                            continue
                        if is_pure_sup and (
                            synthesized_adv in carry_opt_advs
                            or (it_name in carry_needed_basics and synthesized_adv not in optimal_advs)
                        ):
                            continue
                        adv_weight = self.get_equipment_weight(synthesized_adv)
                        if synthesized_adv in optimal_advs:
                            rank = optimal_advs.index(synthesized_adv)
                            score = 90000.0 + (6 - rank) * 10000.0 + adv_weight * 500.0 + it_weight * 100.0 + hero_score + carry_equip_bonus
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
                        if is_pure_sup:
                            continue
                        # 防止主 C 兜底把两件散件合成为不适配的纯辅助/生存装（如 折叠小刀+量产型装甲 -> 信心注入器）
                        if carry_equip_bonus > 0.0 and is_support_only_non_carry_item(synthesized_adv, optimal_advs):
                            continue
                        score = 20000.0 + adv_weight * 200.0 + it_weight * 50.0 + hero_score + carry_equip_bonus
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

                # 主 C 所需核心散件留给主 C：背包未濒临溢出时，禁止预装到纯辅助/生存位身上
                if is_pure_sup and it_name in carry_needed_basics:
                    continue

                remaining_slots = GLOBAL_SETTINGS.equipment.max_non_basic_per_hero - total_items
                matched_ranks: List[Tuple[int, str, str]] = []
                for r, adv_name in enumerate(optimal_advs):
                    if is_pure_sup and adv_name in carry_opt_advs:
                        continue
                    # 随便骰子零装备铁律：目标成装要求角色装备槽为空时，已有任意装备的角色严禁预装散件
                    if total_items > 0 and self.requires_empty_equipment_slots(adv_name):
                        continue
                    comps = _comps_of(adv_name)
                    if comps and (it_name == comps[0] or it_name == comps[1]):
                        other_c = comps[1] if it_name == comps[0] else comps[0]
                        if is_pure_sup and other_c in carry_needed_basics:
                            continue
                        matched_ranks.append((r, adv_name, other_c))

                if matched_ranks:
                    best_rank, target_adv, other_comp = matched_ranks[0]
                    adv_weight = self.get_equipment_weight(target_adv)
                    if other_comp == it_name:
                        has_both = backpack_basic_counts.get(it_name, 0) >= 2
                    else:
                        has_both = backpack_basic_counts.get(other_comp, 0) >= 1

                    if has_both:
                        score = 70000.0 + (6 - best_rank) * 8000.0 + adv_weight * 500.0 + it_weight * 100.0 + hero_score + carry_equip_bonus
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
                        score = 5000.0 + (6 - best_rank) * 500.0 + adv_weight * 100.0 + it_weight * 20.0 + hero_score + carry_equip_bonus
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

                # 纯辅助/生存位在背包未濒临溢出时，不做「为了清背包而盲塞无推荐基础散件」的兜底穿戴
                if is_pure_sup:
                    continue

                if not optimal_advs and remaining_slots >= 2:
                    score = 1000.0 + it_weight * 10.0 + hero_score + carry_equip_bonus
                    candidate_moves.append({
                        "score": score,
                        "it_idx": it_idx,
                        "hero_score": hero_score,
                        "item": it,
                        "slot": target_slot,
                        "target_grid": target_grid,
                        "reason": f"为【{hero_name}】穿戴基础散件【{it_name}】(权重{it_weight})",
                    })
                elif remaining_slots >= 2:
                    # 兜底主动穿装：背包已有 >= 2 件基础散件且可合成进阶成装时，不再把散件闲置在背包，主动预装合成
                    total_bag_basics = sum(backpack_basic_counts.values())
                    if total_bag_basics >= 2:
                        best_any_adv = ""
                        best_any_w = -1.0
                        for other_b, cnt_b in backpack_basic_counts.items():
                            if other_b == it_name and cnt_b < 2:
                                continue
                            syn = self.synthesize_items(it_name, other_b)
                            if syn:
                                if total_items > 0 and self.requires_empty_equipment_slots(syn):
                                    continue
                                if carry_equip_bonus > 0.0 and is_support_only_non_carry_item(syn, optimal_advs):
                                    continue
                                sw = self.get_equipment_weight(syn)
                                if sw > best_any_w:
                                    best_any_w = sw
                                    best_any_adv = syn
                        if best_any_adv:
                            score = 2500.0 + best_any_w * 50.0 + it_weight * 10.0 + hero_score + carry_equip_bonus
                            candidate_moves.append({
                                "score": score,
                                "it_idx": it_idx,
                                "hero_score": hero_score,
                                "item": it,
                                "slot": target_slot,
                                "target_grid": target_grid,
                                "reason": f"背包散件可合成【{best_any_adv}】，为【{hero_name}】主动预装【{it_name}】提升战力",
                            })

        if not candidate_moves:
            return None

        # 神装定向转移预留：被剥离神装优先分配给目标主 C（大幅加权，压过普通最优推荐分）
        for move in candidate_moves:
            if move.get("is_consumable"):
                continue
            try:
                raw_m_item = getattr(move.get("item"), "item_name", "")
                canon_m_item = self.resolve_equipment_name(raw_m_item) or raw_m_item
                if transfer_ledger.is_target(
                    canon_m_item, getattr(move.get("slot"), "role_name", ""), round_num=cur_round_int
                ):
                    move["score"] = float(move["score"]) + EQUIP_TRANSFER_TARGET_BONUS
                    move["reason"] = str(move.get("reason", "")) + "（神装定向转移预留 -> 目标主 C 优先）"
            except Exception:
                continue

        candidate_moves.sort(key=lambda m: (m["score"], -m["it_idx"], m["hero_score"]), reverse=True)
        best = candidate_moves[0]

        chosen_it = best["item"]
        target_slot = best["slot"]
        target_grid = best["target_grid"]
        raw_chosen_name = getattr(chosen_it, "item_name", "")
        it_name = self.resolve_equipment_name(raw_chosen_name) or raw_chosen_name

        is_consumable_move = bool(best.get("is_consumable", False))
        if is_consumable_move:
            # 消耗品不占角色装备栏位，仅登记已尝试对防止异常弹回死循环
            self._tried_equip_pairs.add((it_name, target_grid))
        else:
            self._tracker.record_pending_equip(
                it_name,
                target_grid,
                getattr(target_slot, "role_name", ""),
                actionable_count,
            )

        action_payload: Dict[str, Any] = {
            "from_pos": chosen_it.center,
            "drag_from": chosen_it.center,
            "to_pos": target_slot.center,
            "drag_to": target_slot.center,
            "item_name": it_name,
            "item_kind": "consumable" if is_consumable_move else "equipment",
            "target_role": target_slot.role_name,
            "hero_name": target_slot.role_name,
            "target_slot_id": target_slot.slot_id,
            "action_type": "equip_item",
            "reason": best["reason"],
        }
        if is_consumable_move:
            action_payload["consumable_action"] = best.get("consumable_action", "consumable")
        return [action_payload]

    def save_character_preferences(self, data: Dict[str, Any]) -> bool:
        return self._catalog.save_character_preferences(data)

    def save_equipment_weights(self, weights: Dict[str, float]) -> bool:
        return self._catalog.save_equipment_weights(weights)


__all__ = [
    "EquipmentManager",
    "get_item_kind",
    "is_functional_item",
    "is_clickable_special_item",
    "is_consumable_item",
    "get_consumable_constraints",
    "get_equipment_role_constraints",
    "is_wearable_equipment",
    "is_basic_equipment",
    "is_non_basic_equipment",
    "BASIC_EQUIPMENT_NAMES",
]
