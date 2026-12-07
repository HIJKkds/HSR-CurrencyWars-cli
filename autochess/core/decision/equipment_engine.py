# -*- coding: utf-8 -*-; """core/decision/equipment_engine.py - 背包装备穿戴/合成/神装转移规划门面（EquipmentManager + PlanningSnapshot）。"""
from __future__ import annotations
import logging; from dataclasses import dataclass, field; from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Sequence, Set, Tuple; from core.decision._duck import _get, _int
from core.decision.board_ledger import BoardLedger, FieldSlotState; from core.decision.equipment_reforge_engine import is_support_only_non_carry_item
from core.decision.mechanics.equip_transfer_reservation import EquipTransferLedger
from core.decision.mechanics.equipment_catalog import ( EquipmentCatalog, get_consumable_constraints, get_equipment_role_constraints, get_item_kind, is_basic_equipment, is_clickable_special_item,
    is_consumable_item, is_functional_item, is_non_basic_equipment, is_wearable_equipment, normalize_equip_name as _normalize_name)
from core.decision.mechanics.equipment_tracker import EquipmentTracker, center_grid as _center_grid; from core.settings import GLOBAL_SETTINGS; logger = logging.getLogger("EquipmentEngine")
BASIC_EQUIPMENT_NAMES: FrozenSet[str] = GLOBAL_SETTINGS.equipment.basic_equipment_names; PRIMARY_CARRY_EQUIP_PRIORITY_BONUS: float = 60000.0; EQUIP_TRANSFER_TARGET_BONUS: float = 120000.0
_CATALOG_ALIASES = ( "character_preferences", "norm_char_preferences", "alias_map", "equipment_weights", "norm_eq_weights", "basic_items", "norm_basic_items", "advanced_items",
    "norm_advanced_items", "synthesis_recipes", "norm_synth_recipes", "advanced_to_components", "norm_adv_to_components", "norm_canon_items", "resolve_equip_cache", "resolve_char_cache")
_TRACKER_ALIASES = ( "tried_click_cells", "tried_equip_pairs", "suspect_full", "fail_strikes", "hero_equipped_items", "hero_equipped_items_by_role")

def _max_non_basic_per_hero() -> int:
    """Per-hero non-basic equipment cap from settings (never a hardcoded 3)."""
    raw = getattr(GLOBAL_SETTINGS.equipment, "max_non_basic_per_hero", 3)
    return 3 if raw is None else int(raw)

def _make_click_action(center: Tuple[int, int], box: List[int], name: str, desc: str) -> Dict[str, Any]:
    return {"action_type": "click_item", "from_pos": center, "target": {"center": center, "box": box}, "center": center, "box": box, "item_name": name, "reason": f"点击打开{desc}【{name}】"}

def _slot_box(slot: Any, center: Tuple[int, int]) -> List[int]:
    delta = GLOBAL_SETTINGS.equipment.click_box_half_size; return getattr(slot, "box", [center[0] - delta, center[1] - delta, center[0] + delta, center[1] + delta])

def _clean_set(values: Optional[Any]) -> Set[str]: return {str(v).strip() for v in (values or ()) if str(v).strip()}

def _clean_weights(bonuses: Optional[Dict[str, float]]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for k, v in (bonuses or {}).items():
        ks = str(k or "").strip()
        if not ks: continue
        try:
            out[ks] = float(v)
        except (TypeError, ValueError): continue
    return out

def _season_char(name: str, raw: Any = "") -> Any:
    """Season-manager character lookup, never raising (lazy import keeps cycle safety)."""
    try:
        from core.season.manager import get_season_manager; mgr = get_season_manager(); return (mgr.get_character(name) or mgr.get_character(raw)) if mgr else None
    except Exception: return None

def _tracker_prop(attr: str, cast: Optional[Any] = None) -> property:
    def getter(self: Any) -> Any: return getattr(self._tracker, attr)
    def setter(self: Any, value: Any) -> None: setattr(self._tracker, attr, cast(value) if cast else value)
    return property(getter, setter)

@dataclass(frozen=True)

class PlanningSnapshot:
    """One-frame read-only planning snapshot: every per-hero lookup resolved exactly once."""; hero_scores: Mapping[str, float] = field(default_factory=dict)
    optimal_equipments: Mapping[str, Tuple[str, ...]] = field(default_factory=dict); equipped_items: Mapping[int, Tuple[str, ...]] = field(default_factory=dict)
    role_types: Mapping[str, FrozenSet[str]] = field(default_factory=dict); role_costs: Mapping[str, int] = field(default_factory=dict)
    def hero_score(self, role_name: str, default: float = 0.0) -> float: return float(self.hero_scores.get(str(role_name or ""), default))
    def optimal_for(self, role_name: str) -> Tuple[str, ...]: return tuple(self.optimal_equipments.get(str(role_name or ""), ()))
    def equipped_for(self, slot: Any) -> Tuple[str, ...]: return tuple(self.equipped_items.get(id(slot), ()))
    def role_types_of(self, role_name: str) -> FrozenSet[str]: return self.role_types.get(str(role_name or ""), frozenset())
    def role_cost(self, role_name: str, default: int = 1) -> int: return int(self.role_costs.get(str(role_name or ""), default))

class EquipmentManager:
    """装备穿戴管理器门面：委托 `EquipmentCatalog` 与 `EquipmentTracker`。"""; _last_round_num = _tracker_prop("last_round_num", int); _last_unassigned_count = _tracker_prop("last_unassigned_count", int)
    _pending_pair = _tracker_prop("pending_pair"); _pending_unassigned = _tracker_prop("pending_unassigned", int); _prev_frame_bag_names = _tracker_prop("prev_frame_bag_names")
    _has_prev_frame_bag = _tracker_prop("has_prev_frame_bag", bool)
    def __init__(self, data_path: Optional[str] = None, policy_engine: Optional[Any] = None, *args: Any, **kwargs: Any) -> None:
        self.data_path, self.policy_engine = data_path, policy_engine; self._catalog = EquipmentCatalog(data_path=data_path); self._tracker = EquipmentTracker()
        for src, names in ((self._tracker, _TRACKER_ALIASES), (self._catalog, _CATALOG_ALIASES)):
            for n in names: setattr(self, "_" + n, getattr(src, n))
        self._rule_locked_equip_roles: Set[str] = set(); self._rule_undroppable_items: Set[str] = set(); self._rule_item_weight_bonuses: Dict[str, float] = {}
        self._equip_transfer_ledger: Optional[EquipTransferLedger] = None
    @property
    def _sorted_char_names(self) -> List[str]: return self._catalog.sorted_char_names
    @_sorted_char_names.setter
    def _sorted_char_names(self, value: List[str]) -> None: self._catalog.sorted_char_names = value
    def reload_data(self) -> None:
        """热重载全部装备与角色偏好配置"""; self._catalog.reload()
    def reset_for_new_match(self) -> None:
        """跨局清空英雄已穿戴装备记忆、弹回黑名单与规则覆盖"""; self._tracker.reset_for_new_match(); self._rule_locked_equip_roles.clear(); self._rule_undroppable_items.clear(); self._rule_item_weight_bonuses.clear()
    def clear_role_equipment_memory(self, role_name: str, center: Optional[Any] = None, policy: Optional[Any] = None) -> None:
        self._tracker.clear_role_equipment_memory(role_name, center=center, catalog=self._catalog, policy=policy or self.policy_engine)
    def reconcile_visual_slots(self, slots: Sequence[Any], policy: Optional[Any] = None) -> None: self._tracker.reconcile_visual_slots(slots, self._catalog, policy=policy or self.policy_engine)
    def set_rule_overrides(self, *, locked_equip_roles: Optional[Any] = None, undroppable_items: Optional[Any] = None, item_weight_bonuses: Optional[Dict[str, float]] = None) -> None:
        """同步统一规则总线的装备锁、不可脱改件与散件/成装权重加成（零硬编码规则名）。"""; self._rule_locked_equip_roles = _clean_set(locked_equip_roles); self._rule_undroppable_items = _clean_set(undroppable_items)
        self._rule_item_weight_bonuses = _clean_weights(item_weight_bonuses)
    def _resolve_equip_transfer_ledger(self, policy: Optional[Any] = None) -> EquipTransferLedger:
        """获取与拆装扳手共享的神装定向转移预留台账，并同步角色归一化函数。"""; pe = policy or self.policy_engine; ledger = getattr(pe, "equip_transfer_ledger", None) if pe is not None else None
        if ledger is None: ledger = self._equip_transfer_ledger
        if ledger is None:
            ledger = EquipTransferLedger(); self._equip_transfer_ledger = ledger
        resolver = getattr(pe, "resolve_role_name", None) if pe is not None else None
        if callable(resolver) and hasattr(ledger, "set_role_resolver"):
            try:
                ledger.set_role_resolver(resolver)
            except Exception: pass
        return ledger
    def _rule_hit(self, raw: str, rule_set: Set[str], resolver: Any) -> bool:
        if not rule_set: return False
        name = str(raw or "").strip()
        if not name: return False
        if name in rule_set: return True
        resolved = resolver(name); return bool(resolved and resolved in rule_set)
    def _is_role_equip_locked(self, role_name: str) -> bool: return self._rule_hit(role_name, self._rule_locked_equip_roles, self.resolve_character_name)
    def _is_item_undroppable(self, item_name: str) -> bool: return self._rule_hit(item_name, self._rule_undroppable_items, self.resolve_equipment_name)
    def _get_rule_item_weight_mult(self, item_name: str) -> float:
        if not self._rule_item_weight_bonuses: return 1.0
        raw = str(item_name or "").strip()
        if not raw: return 1.0
        if raw in self._rule_item_weight_bonuses: return float(self._rule_item_weight_bonuses[raw])
        resolved = self.resolve_equipment_name(raw)
        if resolved and resolved in self._rule_item_weight_bonuses: return float(self._rule_item_weight_bonuses[resolved])
        return 1.0
    def apply_character_equipment_overrides(self, overrides: Dict[str, List[str]], merge: bool = True) -> None: self._catalog.apply_character_equipment_overrides(overrides, merge=merge)
    def verify_bag_item_stability(self, current_items: List[Any], require_two_frame_confirm: bool = False) -> List[Any]:
        return self._tracker.verify_bag_item_stability(current_items, self._catalog, require_two_frame_confirm=require_two_frame_confirm)
    def resolve_equipment_name(self, item_name: str = "", *, raw_label_or_text: Optional[str] = None) -> str:
        return self._catalog.resolve_equipment_name(item_name, raw_label_or_text=raw_label_or_text)
    def match_known_equipment(self, text: str = "") -> str:
        return self._catalog.match_known_equipment(text)
    def resolve_character_name(self, role_name: str = "", policy: Optional[Any] = None, *, raw_label_or_text: Optional[str] = None) -> str:
        return self._catalog.resolve_character_name(role_name, policy=policy, raw_label_or_text=raw_label_or_text, default_policy=self.policy_engine)
    def get_official_recommended_roles(self, item_name: str) -> List[str]: return self._catalog.get_official_recommended_roles(item_name)
    def get_official_recommended_items(self, role_name: str) -> List[str]: return self._catalog.get_official_recommended_items(role_name, policy=self.policy_engine)
    def is_official_recommended_for(self, item_name: str, role_name: str) -> bool: return self._catalog.is_official_recommended_for(item_name, role_name, policy=self.policy_engine)
    def get_equipment_weight(self, item_name: str) -> float: return self._catalog.get_equipment_weight(item_name) * self._get_rule_item_weight_mult(item_name)
    def is_basic_item(self, item_name: str) -> bool: return self._catalog.is_basic_item(item_name)
    def is_advanced_equipment(self, item_name: str) -> bool: return self._catalog.is_advanced_equipment(item_name)
    def get_advanced_item_components(self, adv_name: str) -> Optional[Tuple[str, str]]: return self._catalog.get_advanced_item_components(adv_name)
    def synthesize_items(self, comp1: str, comp2: str) -> Optional[str]: return self._catalog.synthesize_items(comp1, comp2)
    def get_hero_equipped_items(self, slot: Any) -> List[str]: return self._tracker.get_hero_equipped_items(slot, self._catalog, policy=self.policy_engine)
    def is_functional_item(self, item_name: str) -> bool: return is_functional_item(item_name)
    def get_item_kind(self, item_name: str) -> str: return get_item_kind(item_name)
    def is_consumable_item(self, item_name: str) -> bool: return is_consumable_item(item_name)
    def get_consumable_constraints(self, item_name: str) -> Optional[Dict[str, Any]]: return get_consumable_constraints(item_name)
    def is_wearable_equipment(self, item_name: str) -> bool: return is_wearable_equipment(item_name)
    def is_basic_equipment(self, item_name: str) -> bool: return self.is_basic_item(item_name)
    def is_non_basic_equipment(self, item_name: str) -> bool: return is_non_basic_equipment(item_name)
    def calculate_item_score(self, item_name: str) -> float: return self._catalog.calculate_item_score(item_name) * self._get_rule_item_weight_mult(item_name)
    def save_character_preferences(self, data: Dict[str, Any]) -> bool: return self._catalog.save_character_preferences(data)
    def save_equipment_weights(self, weights: Dict[str, float]) -> bool: return self._catalog.save_equipment_weights(weights)
    def is_known_character(self, role_name: str, policy: Optional[Any] = None) -> bool:
        if not role_name or role_name in ("empty", "unknown"): return False
        pe = policy or self.policy_engine
        if pe and hasattr(pe, "is_known_character"): return bool(pe.is_known_character(role_name))
        mgr_char = _season_char(role_name); return bool(mgr_char)
    def _get_role_cost(self, role_name: str, policy: Optional[Any] = None) -> int:
        pe = policy or self.policy_engine; std_name = self.resolve_character_name(role_name) or str(role_name or "").strip()
        if pe is not None:
            if hasattr(pe, "resolve_role_name"):
                resolved = pe.resolve_role_name(role_name) or std_name
                if resolved: std_name = resolved
            costs = getattr(pe, "_char_costs", None)
            if isinstance(costs, dict):
                c = costs.get(std_name) or costs.get(str(role_name or "").strip())
                if c is not None and int(c) > 0: return int(c)
        ch = _season_char(std_name, role_name); return int(ch.cost) if ch is not None and getattr(ch, "cost", 0) else 0
    def _get_role_bonds(self, role_name: str, policy: Optional[Any] = None) -> List[str]:
        pe = policy or self.policy_engine; std_name = self.resolve_character_name(role_name) or str(role_name or "").strip()
        if pe is not None:
            if hasattr(pe, "_get_effective_role_bonds"):
                try:
                    return list(pe._get_effective_role_bonds(std_name, raw_input=str(role_name or "")))
                except Exception: pass
            if hasattr(pe, "get_character_bonds"):
                try:
                    return list(pe.get_character_bonds(std_name))
                except Exception: pass
        ch = _season_char(std_name, role_name); return list(getattr(ch, "all_bonds", None) or getattr(ch, "multi_bonds", ()) or ()) if ch is not None else []
    @staticmethod
    def requires_empty_equipment_slots(item_name: str) -> bool:
        """查询该装备是否要求目标角色必须完全空装备栏（如随便骰子 / 随便骰子·特权）。"""; constraints = get_equipment_role_constraints(item_name)
        return bool(constraints and constraints.get("require_empty_equipment_slots", False))
    @staticmethod
    def slot_has_all_slot_item(equipped_items: Optional[Sequence[str]]) -> bool:
        """检查目标角色是否已穿戴占满全部装备栏的特殊装备（如随便骰子）。"""
        if not equipped_items: return False
        return any((get_equipment_role_constraints(str(eq or "")) or {}).get("occupies_all_slots", False) for eq in equipped_items)
    @staticmethod
    def _equip_rule_tokens() -> Dict[str, Any]:
        try:
            from core.season.repository import get_data_repository
            cfg = (get_data_repository().get_yaml("season_rules.yaml", default={}) or {}).get("equipment_restriction_tokens") or {}
            return cfg if isinstance(cfg, dict) else {}
        except Exception:
            return {}
    @classmethod
    def _base_equip_name(cls, name: Any) -> str:
        s = str(name or "").strip()
        for suf in (cls._equip_rule_tokens().get("privilege_suffixes") or ()):
            if s.endswith(suf):
                s = s[:-len(suf)].strip()
        return s


    def can_equip_item_on_role(self, item_name: str, role_name: str, policy_engine: Optional[Any] = None, equipped_items: Optional[Sequence[str]] = None) -> bool:
        """校验穿戴装备的角色限定、羁绊限定、唯一性约束与装备栏约束（如骇客改件、黄金大饭店菜品、帕姆王模块、唯一装备、随便骰子）。"""
        if self._is_item_undroppable(item_name): return False
        try:
            from core.decision.mechanics.traits import get_trait_registry
            _treg = get_trait_registry()
            _raw_r = str(role_name or "").strip()
            if _raw_r and _treg.is_equipment_locked(_raw_r):
                return False
        except Exception:
            pass
        constraints = get_equipment_role_constraints(item_name) or {}
        if equipped_items is not None:
            if self.slot_has_all_slot_item(equipped_items): return False
            if self.requires_empty_equipment_slots(item_name) and len(equipped_items) > 0: return False
            if constraints.get("unique_per_unit", False):
                target_base = self._base_equip_name(item_name)
                if target_base and any(self._base_equip_name(eq) == target_base for eq in equipped_items if eq):
                    return False
        pe = policy_engine or self.policy_engine
        std_role = ((pe.resolve_role_name(role_name) if pe and hasattr(pe, "resolve_role_name") else "") or self.resolve_character_name(role_name) or str(role_name or "").strip())
        allowed = constraints.get("allowed_roles") or ()
        if allowed:
            norm_role = _normalize_name(std_role)
            if not any(std_role == ars or (norm_role and norm_role == _normalize_name(ars)) for ars in (str(ar or "").strip() for ar in allowed) if ars):
                return False
        allowed_bonds = [str(b or "").strip() for b in (constraints.get("allowed_bonds") or ()) if str(b or "").strip()]
        if allowed_bonds:
            role_bonds = set(self._get_role_bonds(std_role, policy=pe))
            for eq in (equipped_items or ()):
                eq_s = str(eq or "").strip()
                emblem_sfx = str(self._equip_rule_tokens().get("emblem_suffix") or "")
                if emblem_sfx and eq_s.endswith(emblem_sfx) and len(eq_s) > len(emblem_sfx):
                    role_bonds.add(eq_s[:-len(emblem_sfx)].strip())
            if not any(ab in role_bonds for ab in allowed_bonds):
                return False
        # 羁绊星徽硬约束：同角色不能重复穿戴相同星徽，且不能穿戴自身原生已拥有的羁绊星徽
        clean_it = str(item_name or "").strip()
        emblem_sfx = str(self._equip_rule_tokens().get("emblem_suffix") or "")
        if emblem_sfx and clean_it.endswith(emblem_sfx) and len(clean_it) > len(emblem_sfx):
            emb_bond = clean_it[:-len(emblem_sfx)].strip()
            if equipped_items and any(str(eq or "").strip() == clean_it for eq in equipped_items):
                return False
            if emb_bond and emb_bond in set(self._get_role_bonds(std_role, policy=pe)):
                return False
        return True
    def can_use_consumable_on_role(self, item_name: str, role_name: str, policy_engine: Optional[Any] = None, slot: Optional[Any] = None) -> bool:
        """严格校验消耗品是否可用于指定目标角色（费用上限、羁绊限定、特殊实体排斥、主角光环防覆盖）。"""; constraints = self.get_consumable_constraints(item_name)
        if not constraints or constraints.get("target_type") == "widget": return False
        pe = policy_engine or self.policy_engine; raw_role = str(role_name or "").strip()
        if not raw_role or raw_role.lower() == "empty": return False
        std_role = ((pe.resolve_role_name(raw_role) if pe and hasattr(pe, "resolve_role_name") else "") or self.resolve_character_name(raw_role) or raw_role)
        try:
            from core.decision.mechanics.traits import get_trait_registry; registry = get_trait_registry()
            if (registry.is_equipment_locked(std_role) or registry.is_equipment_locked(raw_role)
                    or (constraints.get("exclude_special_entity", True) and (registry.is_protected_from_sell(std_role) or registry.is_protected_from_sell(raw_role)))):
                return False
        except Exception: pass
        if not self.is_known_character(raw_role, policy=pe): return False
        max_cost = constraints.get("max_cost")
        if max_cost is not None:
            max_cost_i = _int(max_cost, 5); role_cost = self._get_role_cost(std_role, policy=pe)
            if role_cost <= 0:
                if max_cost_i < 5: return False
            elif role_cost > max_cost_i: return False
        req_bond = str(constraints.get("required_bond") or "").strip()
        if req_bond and req_bond not in self._get_role_bonds(std_role, policy=pe): return False
        if constraints.get("action") == "protagonist_aura":
            try:
                from core.state_machine.match_state import GLOBAL_MATCH_STATE; selected = getattr(GLOBAL_MATCH_STATE, "selected_protagonist_roles", ()) or ()
                norm_role = _normalize_name(std_role)
                if any(srs and (srs == std_role or (norm_role and norm_role == _normalize_name(srs))) for srs in (str(sr or "").strip() for sr in selected)): return False
            except Exception: pass
        return True
    def is_slot_full_non_basic(self, slot: FieldSlotState) -> bool:
        if self._is_role_equip_locked(str(_get(slot, "role_name", "") or "")): return True
        return self._tracker.is_slot_full_non_basic(slot, self._catalog, policy=self.policy_engine)
    def _get_hero_score(self, role_name: str, policy: Optional[Any] = None) -> float:
        pe = policy or self.policy_engine
        if pe and hasattr(pe, "calculate_role_score"):
            try:
                return float(pe.calculate_role_score(role_name))
            except Exception: pass
        return GLOBAL_SETTINGS.equipment.default_fallback_score
    def _get_locked_primary_carry(self, policy: Optional[Any] = None) -> str:
        """读取策略引擎上的本局唯一指定主 C（未锁定时为空串）。"""; pe = policy or self.policy_engine; getter = getattr(pe, "get_locked_primary_carry", None) if pe is not None else None
        if not callable(getter): return ""
        try:
            return str(getter() or "").strip()
        except Exception: return ""
    def get_primary_carry_equip_bonus(self, role_name: str, *, total_items: int = 0, policy: Optional[Any] = None) -> float:
        """核心输出成装向唯一主 C 集中的加权（满 3 件前生效，其余角色恒为 0.0）。"""; pe = policy or self.policy_engine
        if pe is None: return 0.0
        max_non_basic = int(GLOBAL_SETTINGS.equipment.max_non_basic_per_hero)
        if int(total_items) >= max_non_basic: return 0.0
        primary = self._get_locked_primary_carry(pe)
        if not primary: return 0.0
        raw = str(role_name or "").strip()
        if not raw: return 0.0
        same_fn = getattr(pe, "is_same_character", None); is_primary = False
        if callable(same_fn):
            try:
                is_primary = bool(same_fn(raw, primary))
            except Exception: is_primary = False
        if not is_primary:
            resolve_fn = getattr(pe, "resolve_role_name", None); std_raw = str(resolve_fn(raw) or raw) if callable(resolve_fn) else raw; is_primary = std_raw == primary
        return PRIMARY_CARRY_EQUIP_PRIORITY_BONUS if is_primary else 0.0
    def build_planning_snapshot(self, candidates: Sequence[Tuple[Any, bool]], *, policy: Optional[Any] = None) -> PlanningSnapshot:
        """Resolve every per-hero planning input exactly once for this frame."""; pe = policy or self.policy_engine; hero_scores: Dict[str, float] = {}; optimal: Dict[str, Tuple[str, ...]] = {}
        equipped: Dict[int, Tuple[str, ...]] = {}; role_types: Dict[str, FrozenSet[str]] = {}; role_costs: Dict[str, int] = {}
        for slot, _is_field in candidates or ():
            role_name = str(getattr(slot, "role_name", "") or "")
            if role_name not in hero_scores: hero_scores[role_name] = float(self._get_hero_score(role_name, policy=pe))
            if role_name not in optimal: optimal[role_name] = tuple(self.resolve_equipment_name(eq) or eq for eq in self.get_character_optimal_equipments(role_name) if eq)
            equipped[id(slot)] = tuple(self.get_hero_equipped_items(slot))
            if role_name not in role_types:
                rts: FrozenSet[str] = frozenset()
                if pe is not None and hasattr(pe, "get_character_role_types"):
                    try:
                        rts = frozenset(pe.get_character_role_types(role_name) or ())
                    except Exception: rts = frozenset()
                role_types[role_name] = rts
            if role_name not in role_costs: role_costs[role_name] = int(self._get_role_cost(role_name, policy=pe) or 1)
        return PlanningSnapshot(hero_scores=hero_scores, optimal_equipments=optimal, equipped_items=equipped, role_types=role_types, role_costs=role_costs)
    def get_character_optimal_equipments(self, role_name: str) -> List[str]:
        base_opts = list(self._catalog.get_character_optimal_equipments(role_name, policy=self.policy_engine) or []); pe = self.policy_engine
        scorer = getattr(pe, "lineup_model_scorer", None) if pe is not None else None
        if not (scorer is not None and getattr(scorer, "has_guides", False) and hasattr(scorer, "get_guide_equipment_priorities")): return base_opts
        try:
            from core.decision.lineup_model_scorer import collect_live_match_context; std_r = self.resolve_character_name(role_name) or str(role_name or "").strip()
            mctx = collect_live_match_context(pe)
            prio = scorer.get_guide_equipment_priorities( stage_plane=mctx["stage_plane"], environment=mctx["environment"], strategies=mctx["strategies"], items=mctx["items"],
                main_bond=mctx["main_bond"], top_k=3)
            guide_eqs = (prio.get("role_equips") or {}).get(std_r) or []
            if guide_eqs:
                merged: List[str] = []
                for eq in guide_eqs:
                    std_eq = self.resolve_equipment_name(eq) or eq
                    if std_eq and std_eq not in merged: merged.append(std_eq)
                merged.extend(eq for eq in base_opts if eq and eq not in merged); return merged
        except Exception: pass
        return base_opts
    def plan_equipment_actions(self, ledger: BoardLedger, policy_engine: Optional[Any] = None, require_two_frame_confirm: bool = False) -> Optional[List[Dict[str, Any]]]:
        """本帧装备规划：返回至多一个 equip_item / click_item 动作。"""
        if not ledger: return None
        active_roles: Set[str] = set()
        for s in (list(ledger.field_slots) + list(ledger.bench_slots)):
            rn = (getattr(s, "role_name", "") or "").strip()
            if rn and rn.lower() != "empty":
                active_roles.add(rn)
                if (res_rn := self.resolve_character_name(rn)): active_roles.add(res_rn)
        cur_round = getattr(ledger, "round_num", 1); self._tracker.reset_for_round(cur_round, active_roles, reset_two_frame_bag=require_two_frame_confirm)
        self._tracker.prune_inactive_roles(active_roles)
        actionable_items = [it for it in ledger.unassigned_items if getattr(it, "item_name", "") and getattr(it, "item_name", "") != "empty" and getattr(it, "center", (0, 0)) != (0, 0) and not
                            is_functional_item(it.item_name)]
        actionable_count = len(actionable_items); self._tracker.reconcile_pending_equip(actionable_count, self._catalog)
        for b in ledger.bench_slots:
            if not getattr(b, "is_occupied", False) or not getattr(b, "role_name", "") or getattr(b, "low_confidence", False): continue
            b_name = b.role_name.strip()
            if is_functional_item(b_name) or not is_clickable_special_item(b_name): continue
            b_center = getattr(b, "center", (0, 0))
            if b_center != (0, 0) and self._tracker.mark_click_tried(_center_grid(b_center)): return [_make_click_action(b_center, _slot_box(b, b_center), b_name, "备战席特殊物品")]
        if not actionable_items:
            self._tracker.last_unassigned_count = 0; return None
        self._tracker.update_unassigned_count(actionable_count); pe = policy_engine or self.policy_engine; cur_round_int = _int(cur_round, -1)
        max_nb_raw = GLOBAL_SETTINGS.equipment.max_non_basic_per_hero; max_nb = _max_non_basic_per_hero()
        def _std_role(name: str) -> str: return ((pe.resolve_role_name(name) if pe and hasattr(pe, "resolve_role_name") else "") or self.resolve_character_name(name) or name)
        transfer_ledger = self._resolve_equip_transfer_ledger(pe)
        try:
            transfer_ledger.on_round_change(cur_round_int)
            for s in list(ledger.field_slots) + list(ledger.bench_slots):
                if not getattr(s, "is_occupied", False) or not getattr(s, "role_name", ""): continue
                for eq in self.get_hero_equipped_items(s): transfer_ledger.on_target_equipped(eq, s.role_name)
        except Exception as exc: logger.debug("同步神装定向转移预留失败: %s", exc)
        def _is_equip_locked(slot_obj: Any) -> bool:
            if getattr(slot_obj, "is_special_entity", False) or getattr(slot_obj, "low_confidence", False):
                return True
            try:
                from core.decision.mechanics.traits import get_trait_registry
                return bool(get_trait_registry().is_equipment_locked(str(getattr(slot_obj, "role_name", "") or "").strip()))
            except Exception:
                return False
        raw_candidates = [s for s in ledger.field_slots if s.is_occupied and s.role_name and s.center != (0, 0) and not getattr(s, "is_placeholder", False) and not _is_equip_locked(s) and
                          self.is_known_character(s.role_name, policy=pe) and not self.is_slot_full_non_basic(s) and _center_grid(s.center) not in self._suspect_full]
        eval_candidates: List[Tuple[Any, bool]] = [(s, True) for s in raw_candidates]
        consumable_candidates: List[Tuple[Any, bool]] = ( [(s, True) for s in ledger.field_slots if s.is_occupied and s.role_name and s.center != (0, 0) and not getattr(s, "is_placeholder",
            False) and not _is_equip_locked(s) and self.is_known_character(s.role_name, policy=pe)] + [(b, False) for b in ledger.bench_slots if b.is_occupied and b.role_name and b.center != (0, 0) and not getattr(b, "is_placeholder",
            False) and not _is_equip_locked(b) and not is_functional_item(b.role_name) and not is_clickable_special_item(b.role_name) and self.is_known_character(b.role_name, policy=pe)])
        for it in actionable_items:
            if is_clickable_special_item(it.item_name) and self._tracker.mark_click_tried(_center_grid(it.center)):
                return [_make_click_action(it.center, _slot_box(it, it.center), it.item_name, "装备栏特殊物品")]
        if not eval_candidates and not consumable_candidates: return None
        planning_items = (self.verify_bag_item_stability(actionable_items, require_two_frame_confirm=True) if require_two_frame_confirm else actionable_items)
        if not planning_items: return None
        candidate_moves: List[Dict[str, Any]] = []; backpack_basic_counts: Dict[str, int] = {}
        for it in planning_items:
            raw_iname = getattr(it, "item_name", ""); iname = self.resolve_equipment_name(raw_iname) or raw_iname
            if iname and self.is_basic_item(iname): backpack_basic_counts[iname] = backpack_basic_counts.get(iname, 0) + 1
        bag_basics_total = sum(backpack_basic_counts.values()); role_copy_counts: Dict[str, int] = {}
        for c_slot, _ in consumable_candidates:
            std_rn = _std_role(c_slot.role_name)
            if std_rn: role_copy_counts[std_rn] = role_copy_counts.get(std_rn, 0) + 1
        bench_slots_list = list(getattr(ledger, "bench_slots", []) or [])
        if bench_slots_list:
            occupied_bench_n = sum(1 for b in bench_slots_list if getattr(b, "is_occupied", False) and (getattr(b, "role_name", "") or "").strip().lower() not in ("", "empty"))
            bench_cap_n = max(len(bench_slots_list), int(getattr(GLOBAL_SETTINGS.bench, "default_capacity", 8) or 8))
            has_bench_space = occupied_bench_n < len(bench_slots_list) or ( len(bench_slots_list) < bench_cap_n and any(not getattr(b, "is_occupied", False) for b in bench_slots_list))
            if occupied_bench_n >= len(bench_slots_list): has_bench_space = False
        else: has_bench_space = True
        snapshot = self.build_planning_snapshot(eval_candidates, policy=pe); opt_map: Dict[str, List[str]] = {n: list(o) for n, o in snapshot.optimal_equipments.items()}
        equipped_cache: Dict[int, Tuple[str, ...]] = dict(snapshot.equipped_items); comps_cache: Dict[str, Optional[Tuple[str, str]]] = {}
        def _optimal_for(hero: str) -> List[str]:
            if opt_map.get(hero) is None: opt_map[hero] = [self.resolve_equipment_name(eq) or eq for eq in self.get_character_optimal_equipments(hero) if eq]
            return opt_map[hero]
        def _equipped_of(slot_obj: Any) -> Tuple[str, ...]:
            if equipped_cache.get(id(slot_obj)) is None: equipped_cache[id(slot_obj)] = tuple(self.get_hero_equipped_items(slot_obj))
            return equipped_cache[id(slot_obj)]
        def _hero_score_of(hero: str) -> float: return (snapshot.hero_score(hero) if hero in snapshot.hero_scores else float(self._get_hero_score(hero, policy=pe)))
        def _comps_of(adv_name: str) -> Optional[Tuple[str, str]]:
            if adv_name not in comps_cache:
                raw_c = self.get_advanced_item_components(adv_name)
                if raw_c and len(raw_c) == 2: comps_cache[adv_name] = (self.resolve_equipment_name(raw_c[0]) or raw_c[0], self.resolve_equipment_name(raw_c[1]) or raw_c[1])
                else: comps_cache[adv_name] = raw_c
            return comps_cache[adv_name]
        carry_priority_emblems: Set[str] = set()
        try:
            from core.season.repository import get_data_repository
            _sr_cfg = get_data_repository().get_yaml("season_rules.yaml", default={}) or {}
            _bsi = _sr_cfg.get("bond_special_interactions") or {}
            if isinstance(_bsi, dict):
                for _bmeta in _bsi.values():
                    if isinstance(_bmeta, dict):
                        _cpe = str(_bmeta.get("carry_priority_emblem") or "").strip()
                        if _cpe:
                            carry_priority_emblems.add(_cpe)
        except Exception:
            pass
        def _is_carry_priority_emblem(item_n: str) -> bool:
            if not carry_priority_emblems: return False
            s_it = str(item_n or "").strip()
            return bool(s_it in carry_priority_emblems or self._base_equip_name(s_it) in carry_priority_emblems)
        def _emblem_bonus(item_n: str, hero_n: str) -> float:
            try:
                from core.season.manager import get_season_manager; mgr = get_season_manager()
                if mgr and pe and hasattr(pe, "get_character_bonds"):
                    ebond = mgr.get_emblem_bond(item_n)
                    if ebond:
                        if ebond in pe.get_character_bonds(hero_n):
                            return -5000.0
                        if _is_carry_priority_emblem(item_n) and primary_carry_name and _is_same_hero(hero_n, primary_carry_name):
                            return 32000.0
                        return 5000.0
            except Exception: pass
            return 0.0
        def _is_same_hero(a: str, b: str) -> bool:
            if not a or not b: return False
            if pe is not None and hasattr(pe, "is_same_character"):
                try:
                    if pe.is_same_character(a, b): return True
                except Exception: pass
            return _std_role(a) == _std_role(b)
        def _is_emblem_gear(item_n: str) -> bool:
            if not item_n: return False
            if "星徽" in item_n: return True
            try:
                from core.season.manager import get_season_manager; mgr_e = get_season_manager()
                if mgr_e and mgr_e.get_emblem_bond(item_n): return True
            except Exception: pass
            return False
        primary_carry_name = self._get_locked_primary_carry(pe)
        if not primary_carry_name and pe is not None and hasattr(pe, "get_character_role_types"):
            carry_field_cands: List[Tuple[float, str]] = []
            for s, is_f in eval_candidates:
                if not is_f: continue
                try:
                    rtypes = set(pe.get_character_role_types(s.role_name) or ())
                except Exception: rtypes = set()
                if "主c" in rtypes: carry_field_cands.append((_hero_score_of(s.role_name), s.role_name))
            if carry_field_cands:
                carry_field_cands.sort(key=lambda x: x[0], reverse=True); primary_carry_name = carry_field_cands[0][1]
        primary_carry_full = False
        if primary_carry_name:
            for s in list(ledger.field_slots) + list(ledger.bench_slots):
                if not getattr(s, "is_occupied", False) or not getattr(s, "role_name", ""): continue
                if _is_same_hero(s.role_name, primary_carry_name) and sum( 1 for x in _equipped_of(s) if not self.is_basic_item(x)) >= max_nb_raw:
                    primary_carry_full = True; break
        carry_opt_advs: Set[str] = set(); carry_needed_basics: Set[str] = set()
        if primary_carry_name and not primary_carry_full:
            raw_carry_opts = _optimal_for(primary_carry_name); carry_opt_advs = set(raw_carry_opts)
            for adv in raw_carry_opts[:4]:
                comps = _comps_of(adv)
                if comps and len(comps) == 2:
                    carry_needed_basics.add(comps[0]); carry_needed_basics.add(comps[1])
        bag_near_overflow = sum(1 for it in planning_items if is_wearable_equipment(self.resolve_equipment_name(getattr(it, "item_name", "")) or getattr(it, "item_name", ""))) >= 6
        carry_reserve_active = bool(primary_carry_name and not primary_carry_full and not bag_near_overflow)
        def _is_pure_support_or_sustain(hero_n: str) -> bool:
            if not hero_n or (primary_carry_name and _is_same_hero(hero_n, primary_carry_name)): return False
            if pe is None or not hasattr(pe, "get_character_role_types"): return False
            rtypes = set(snapshot.role_types_of(hero_n)); return bool(rtypes) and ("主c" not in rtypes) and bool({"辅助", "生存"} & rtypes)
        def add(score: float, it_idx: int, it: Any, slot: Any, grid: Any, hs: float, reason: str, **extra: Any) -> None:
            candidate_moves.append({"score": score, "it_idx": it_idx, "hero_score": hs, "item": it, "slot": slot, "target_grid": grid, "reason": reason, **extra})
        for it_idx, it in enumerate(planning_items):
            raw_it_name = getattr(it, "item_name", ""); it_name = self.resolve_equipment_name(raw_it_name) or raw_it_name
            if not it_name or is_clickable_special_item(it_name): continue
            if is_consumable_item(it_name):
                constraints = self.get_consumable_constraints(it_name)
                if not constraints or constraints.get("target_type") == "widget": continue
                if constraints.get("require_bench_space") and not has_bench_space: continue
                c_action = str(constraints.get("action") or "consumable"); std_it_name = str(constraints.get("canonical_name") or self.resolve_equipment_name(it_name) or it_name)
                for target_slot, is_field in consumable_candidates:
                    grid = _center_grid(target_slot.center)
                    if (it_name, grid) in self._tried_equip_pairs: continue
                    hero_name = target_slot.role_name
                    if not self.can_use_consumable_on_role(it_name, hero_name, policy_engine=pe, slot=target_slot): continue
                    role_cost = snapshot.role_costs.get(hero_name)
                    if role_cost is None:
                        role_cost = int(self._get_role_cost(hero_name, policy=pe) or 1)
                    hero_score = _hero_score_of(hero_name)
                    pair_bonus = 3000.0 if (c_action == "copy_unit" and role_copy_counts.get(_std_role(hero_name), 1) % 3 == 2) else 0.0; field_bonus = 500.0 if is_field else 0.0
                    carry_bonus = 4000.0 if (pe is not None and hasattr(pe, "is_main_bond_carry") and pe.is_main_bond_carry(hero_name)) else 0.0
                    score = 45000.0 + role_cost * 2000.0 + carry_bonus + pair_bonus + field_bonus + hero_score
                    add(score, it_idx, it, target_slot, grid, hero_score, f"使用消耗品【{std_it_name}】作用于符合条件的角色【{hero_name}】({role_cost}费)", is_consumable=True, consumable_action=c_action)
                continue
            if not is_wearable_equipment(it_name) or self._is_item_undroppable(it_name): continue
            it_weight = self.get_equipment_weight(it_name); is_it_basic = self.is_basic_item(it_name); is_priv = it_name.endswith("·特权"); base_it = it_name[:-3] if is_priv else it_name
            for target_slot, is_field in eval_candidates:
                grid = _center_grid(target_slot.center)
                if grid in self._suspect_full: continue
                hero_name = target_slot.role_name
                if transfer_ledger.is_source_excluded(it_name, hero_name, round_num=cur_round_int): continue
                curr = _equipped_of(target_slot)
                if not self.can_equip_item_on_role(it_name, hero_name, policy_engine=pe, equipped_items=curr): continue
                basics_held = [x for x in curr if self.is_basic_item(x)]; total_items = len(curr)
                if sum(1 for x in curr if not self.is_basic_item(x)) >= max_nb_raw: continue
                if not is_field: continue
                if (it_name, grid) in self._tried_equip_pairs and not ( is_it_basic and basics_held and any(self.synthesize_items(b, it_name) for b in basics_held)): continue
                hero_score = _hero_score_of(hero_name); carry_equip_bonus = self.get_primary_carry_equip_bonus(hero_name, total_items=total_items, policy=pe)
                optimal_advs = _optimal_for(hero_name); is_pure_sup = carry_reserve_active and _is_pure_support_or_sustain(hero_name)
                if not is_it_basic:
                    if total_items >= max_nb: continue
                    is_emblem_it = _is_emblem_gear(it_name)
                    if is_pure_sup and _is_carry_priority_emblem(it_name) and primary_carry_name and not primary_carry_full:
                        # 绝对主 C 未满装时，保留梦境交织星徽这类主 C 质变星徽不给辅助抢戴
                        if any(is_f and _is_same_hero(o.role_name, primary_carry_name) and self.can_equip_item_on_role(it_name, o.role_name, policy_engine=pe, equipped_items=_equipped_of(o)) for o, is_f in eval_candidates):
                            continue
                    if is_pure_sup and not is_emblem_it and (it_name in carry_opt_advs or base_it in carry_opt_advs): continue
                    matched = it_name if it_name in optimal_advs else ( base_it if base_it in optimal_advs else "")
                    if matched:
                        rank = optimal_advs.index(matched)
                        add(100000.0 + (6 - rank) * 10000.0 + (2500.0 if is_priv else 0.0) + it_weight * 500.0 + hero_score + carry_equip_bonus, it_idx, it, target_slot, grid, hero_score,
                            f"为【{hero_name}】直接穿戴最优第{rank + 1}顺位进阶装备【{it_name}】(权重{it_weight})")
                        continue
                    codex = self.is_official_recommended_for(it_name, hero_name)
                    is_mismatch = bool(carry_equip_bonus > 0.0 and not codex and is_support_only_non_carry_item(it_name, optimal_advs))
                    if is_mismatch and any(is_f and not _is_same_hero(o.role_name, hero_name) for o, is_f in eval_candidates): continue
                    if (is_pure_sup and not is_emblem_it and not codex and not is_support_only_non_carry_item(it_name, carry_opt_advs)): continue
                    add(10000.0 + (25000.0 if codex else 0.0) + _emblem_bonus(it_name, hero_name) + it_weight * 100.0 + hero_score + (0.0 if is_mismatch else carry_equip_bonus), it_idx, it,
                        target_slot, grid, hero_score, f"为【{hero_name}】穿戴进阶装备/星徽【{it_name}】(权重{it_weight})")
                    continue
                if basics_held:
                    held = basics_held[0]; syn = self.synthesize_items(held, it_name)
                    if not syn: continue
                    if self.requires_empty_equipment_slots(syn) and total_items > 1: continue
                    if is_pure_sup and (syn in carry_opt_advs or (it_name in carry_needed_basics and syn not in optimal_advs)): continue
                    adv_weight = self.get_equipment_weight(syn)
                    if syn in optimal_advs:
                        rank = optimal_advs.index(syn)
                        add(90000.0 + (6 - rank) * 10000.0 + adv_weight * 500.0 + it_weight * 100.0 + hero_score + carry_equip_bonus, it_idx, it, target_slot, grid, hero_score,
                            f"使用【{it_name}】与持有【{held}】立即合成【{hero_name}】最优第{rank + 1}顺位【{syn}】")
                        continue
                    if is_pure_sup: continue
                    if carry_equip_bonus > 0.0 and is_support_only_non_carry_item(syn, optimal_advs): continue
                    add(20000.0 + adv_weight * 200.0 + it_weight * 50.0 + hero_score + carry_equip_bonus, it_idx, it, target_slot, grid, hero_score, f"使用【{it_name}】与持有【{held}】为【{hero_name}】合成为进阶装备【{syn}】")
                    continue
                if total_items >= max_nb: continue
                if is_pure_sup and it_name in carry_needed_basics: continue
                remaining_slots = max_nb_raw - total_items; matched_ranks: List[Tuple[int, str, str]] = []
                for r, adv_name in enumerate(optimal_advs):
                    if is_pure_sup and adv_name in carry_opt_advs: continue
                    if total_items > 0 and self.requires_empty_equipment_slots(adv_name): continue
                    comps = _comps_of(adv_name)
                    if comps and it_name in comps:
                        other_c = comps[1] if it_name == comps[0] else comps[0]
                        if is_pure_sup and other_c in carry_needed_basics: continue
                        matched_ranks.append((r, adv_name, other_c))
                if matched_ranks:
                    best_rank, target_adv, other_comp = matched_ranks[0]; adv_weight = self.get_equipment_weight(target_adv)
                    has_both = (backpack_basic_counts.get(it_name, 0) >= 2 if other_comp == it_name else backpack_basic_counts.get(other_comp, 0) >= 1)
                    if has_both:
                        add(70000.0 + (6 - best_rank) * 8000.0 + adv_weight * 500.0 + it_weight * 100.0 + hero_score + carry_equip_bonus, it_idx, it, target_slot, grid, hero_score,
                            f"背包原料齐备，为【{hero_name}】预装【{it_name}】以合成最优第{best_rank + 1}顺位【{target_adv}】")
                    elif remaining_slots >= 2:
                        add(5000.0 + (6 - best_rank) * 500.0 + adv_weight * 100.0 + it_weight * 20.0 + hero_score + carry_equip_bonus, it_idx, it, target_slot, grid, hero_score,
                            f"为【{hero_name}】预装散件【{it_name}】以备合成最优第{best_rank + 1}顺位【{target_adv}】")
                    continue
                if is_pure_sup: continue
                if not optimal_advs and remaining_slots >= 2:
                    add(1000.0 + it_weight * 10.0 + hero_score + carry_equip_bonus, it_idx, it, target_slot, grid, hero_score, f"为【{hero_name}】穿戴基础散件【{it_name}】(权重{it_weight})")
                elif remaining_slots >= 2 and bag_basics_total >= 2:
                    best_adv, best_w = "", -1.0
                    for other_b, cnt_b in backpack_basic_counts.items():
                        if other_b == it_name and cnt_b < 2: continue
                        syn2 = self.synthesize_items(it_name, other_b)
                        if not syn2: continue
                        if total_items > 0 and self.requires_empty_equipment_slots(syn2): continue
                        if carry_equip_bonus > 0.0 and is_support_only_non_carry_item(syn2, optimal_advs): continue
                        syn_w = self.get_equipment_weight(syn2)
                        if syn_w > best_w: best_w, best_adv = syn_w, syn2
                    if best_adv:
                        add(2500.0 + best_w * 50.0 + it_weight * 10.0 + hero_score + carry_equip_bonus, it_idx, it, target_slot, grid, hero_score, f"背包散件可合成【{best_adv}】，为【{hero_name}】主动预装【{it_name}】提升战力")
        if not candidate_moves: return None
        for move in candidate_moves:
            if move.get("is_consumable"): continue
            try:
                raw_m_item = getattr(move.get("item"), "item_name", "")
                if transfer_ledger.is_target(self.resolve_equipment_name(raw_m_item) or raw_m_item, getattr(move.get("slot"), "role_name", ""), round_num=cur_round_int):
                    move["score"] = float(move["score"]) + EQUIP_TRANSFER_TARGET_BONUS; move["reason"] = str(move.get("reason", "")) + "（神装定向转移预留 -> 目标主 C 优先）"
            except Exception: continue
        candidate_moves.sort(key=lambda m: (m["score"], -m["it_idx"], m["hero_score"]), reverse=True); best = candidate_moves[0]
        chosen_it, target_slot, target_grid = best["item"], best["slot"], best["target_grid"]; raw_chosen_name = getattr(chosen_it, "item_name", "")
        it_name = self.resolve_equipment_name(raw_chosen_name) or raw_chosen_name; is_consumable_move = bool(best.get("is_consumable", False))
        if is_consumable_move: self._tried_equip_pairs.add((it_name, target_grid))
        else: self._tracker.record_pending_equip(it_name, target_grid, getattr(target_slot, "role_name", ""), actionable_count)
        action_payload: Dict[str, Any] = { "from_pos": chosen_it.center, "drag_from": chosen_it.center, "to_pos": target_slot.center, "drag_to": target_slot.center, "item_name": it_name,
            "item_kind": "consumable" if is_consumable_move else "equipment", "target_role": target_slot.role_name, "hero_name": target_slot.role_name, "target_slot_id": target_slot.slot_id, "action_type":
            "equip_item", "reason": best["reason"], }
        if is_consumable_move: action_payload["consumable_action"] = best.get("consumable_action", "consumable")
        return [action_payload]
__all__ = [ "EquipmentManager", "get_item_kind", "is_functional_item", "is_clickable_special_item", "is_consumable_item", "get_consumable_constraints", "get_equipment_role_constraints",
    "is_wearable_equipment", "is_basic_equipment", "is_non_basic_equipment", "BASIC_EQUIPMENT_NAMES", ]
