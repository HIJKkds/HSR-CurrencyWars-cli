# -*- coding: utf-8 -*-
"""
core/decision/currency_war_policy.py - 货币战争经济决策、动态主羁绊推算与动作竞价引擎门面

业务规则与通用机制已分别下沉至 `core.decision.rules` 与 `core.decision.mechanics`；
本文件保留 `CurrencyWarPolicyEngine` 及全部既有公开/兼容方法与属性签名 100% 向后兼容。
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from core.decision.board_ledger import BoardLedger
from core.decision.equipment_reforge_engine import EquipmentReforgeEngine
from core.decision.mechanics.bid_scheduler import ActionCooldownTracker
from core.decision.mechanics.equip_transfer_reservation import EquipTransferLedger
from core.decision.mechanics.lineup_commitment import LineupCommitmentManager
from core.decision.rules.combat_bid_rules import CombatBidRules
from core.decision.rules.shop_rules import ShopRules
from core.decision.rules.supply_rules import SupplyRules
from core.decision.rules.synergy_and_role_rules import (
    SynergyAndRoleRules,
    get_effective_role_bonds,
    is_special_protected_unit as _is_special_protected_unit,
    normalize_name_key as _normalize_name_key,
)
from core.settings import GLOBAL_SETTINGS, extract_slot_role_name

logger = logging.getLogger("CurrencyWarPolicyEngine")


def _load_same_hero_equiv_groups() -> Tuple[frozenset[str], ...]:
    """从 TraitRegistry / SeasonAssetManager 动态加载同名/同英雄跨形态等价集合"""
    return SynergyAndRoleRules.load_same_hero_equiv_groups()


_SAME_HERO_EQUIV_GROUPS: Tuple[frozenset[str], ...] = _load_same_hero_equiv_groups()


class CurrencyWarPolicyEngine:
    """货币战争决策策略引擎门面：委托 mechanics/ 与 rules/，保持全部向后兼容接口"""

    LOW_SCORE_SELL_THRESHOLD: float = GLOBAL_SETTINGS.bench.low_score_sell_threshold

    def __init__(self, data_path: Optional[str] = None, *args: Any, **kwargs: Any) -> None:
        self.data_path = data_path
        self.LOW_SCORE_SELL_THRESHOLD: float = float(GLOBAL_SETTINGS.bench.low_score_sell_threshold)
        # 神装定向转移预留台账：拆装扳手（写入）与装备引擎（消费）共享同一真源
        self.equip_transfer_ledger: EquipTransferLedger = EquipTransferLedger(
            role_resolver=self.resolve_role_name
        )
        self.reforge_engine: EquipmentReforgeEngine = EquipmentReforgeEngine(
            transfer_ledger=self.equip_transfer_ledger
        )
        self.main_bond: str = ""
        self.support_bond: str = ""
        self.support_bonds: List[str] = []
        self.secondary_bonds: List[str] = []
        self.active_guide_summary: Dict[str, Any] = {}
        self.last_breakdown: Dict[str, Any] = {}
        # 单主 C + 攻略阵容强锁定（SSOT：商店/装备/站位/主角光环共用同一份锁定状态）
        self.lineup_commitment: LineupCommitmentManager = LineupCommitmentManager()
        self._main_bond_roles_cache: Dict[str, Tuple[str, ...]] = {}

        self.client_override_characters: Set[str] = set()
        self.client_override_bonds: Set[str] = set()
        self.client_override_strategies: Set[str] = set()
        self.client_override_environments: Set[str] = set()
        self.coach_preferred_roles: Set[str] = set()
        self.coach_forbidden_roles: Set[str] = set()
        self.coach_priority_items: List[str] = []
        self.coach_avoid_items: List[str] = []
        self.coach_guidance_meta: Dict[str, Any] = {}

        self._alias_map: Dict[str, str] = {}
        self._char_base_scores: Dict[str, float] = {}
        self._char_costs: Dict[str, int] = {}
        self._char_bonds: Dict[str, List[str]] = {}
        self._char_positions: Dict[str, str] = {}
        self._char_tags: Dict[str, List[str]] = {}
        self._char_role_types: Dict[str, Tuple[str, ...]] = {}
        self._bond_types: Dict[str, Tuple[str, ...]] = {}
        self._bond_members: Dict[str, frozenset[str]] = {}
        self._bond_base_weights: Dict[str, float] = {}
        self._norm_char_map: Dict[str, str] = {}
        self._resolve_cache: Dict[str, str] = {}
        self._same_char_keys_cache: Dict[str, frozenset[str]] = {}
        self._known_char_cache: Dict[str, bool] = {}
        self._char_bonds_set: Dict[str, frozenset[str]] = {}

        self.max_support_units: int = GLOBAL_SETTINGS.bench.max_support_units
        self.economy_style: str = "balanced"
        self.runtime_modifiers: Optional[Any] = None
        self.account_profile: Optional[Any] = None
        self.special_overrides: Optional[Any] = None
        self.active_match_rules: Optional[Any] = None
        self.lineup_model_scorer: Optional[Any] = None
        self._empowered_synergy_roles: Dict[str, Set[str]] = {}
        self.tempo_mode: str = "auto"
        self.high_cost_support_roles: Set[str] = self._load_default_high_cost_support_roles()
        self._active_synergies: Dict[str, Any] = {}
        self._same_hero_equiv_groups: Tuple[frozenset[str], ...] = _SAME_HERO_EQUIV_GROUPS

        self._cooldown_tracker = ActionCooldownTracker()
        self._clicked_cells = self._cooldown_tracker.clicked_cells
        self._unknown_clicked_cells = self._cooldown_tracker.unknown_clicked_cells
        self._click_Key_counts = self._cooldown_tracker.click_key_counts
        self._click_Key_ts = self._cooldown_tracker.click_key_ts
        self._drag_attempt_counts = self._cooldown_tracker.drag_attempt_counts
        self._drag_attempt_ts = self._cooldown_tracker.drag_attempt_ts

        self._load_data_weights()
        self._auto_load_account_profile(only_if_unset=False)
        self.lineup_model_scorer: Optional[Any] = None
        if bool(getattr(GLOBAL_SETTINGS.bench, "use_lineup_model", True)):
            try:
                from core.decision.lineup_model_scorer import LineupModelScorer

                self.lineup_model_scorer = LineupModelScorer(
                    policy_engine=self,
                    max_pos_bonus=float(GLOBAL_SETTINGS.bench.lineup_model_max_bonus),
                    max_neg_penalty=float(GLOBAL_SETTINGS.bench.lineup_model_max_penalty),
                    enabled=True,
                )
            except Exception:
                self.lineup_model_scorer = None

    @property
    def _click_round(self) -> int:
        return self._cooldown_tracker.click_round

    @_click_round.setter
    def _click_round(self, value: int) -> None:
        self._cooldown_tracker.click_round = int(value)

    def _auto_load_account_profile(self, *, only_if_unset: bool = False) -> None:
        if only_if_unset and self.account_profile is not None:
            return
        try:
            from core.season.lineup_codec import UserAccountProfile

            self.account_profile = UserAccountProfile.load()
        except Exception:
            pass

    @staticmethod
    def _load_default_high_cost_support_roles() -> Set[str]:
        return SynergyAndRoleRules.load_default_high_cost_support_roles(settings=GLOBAL_SETTINGS)

    def _load_data_weights(self) -> None:
        global _SAME_HERO_EQUIV_GROUPS
        SynergyAndRoleRules.load_data_weights(self, settings=GLOBAL_SETTINGS)
        if self._same_hero_equiv_groups:
            _SAME_HERO_EQUIV_GROUPS = self._same_hero_equiv_groups

    def reload_weights(self) -> None:
        self._resolve_cache.clear()
        self._same_char_keys_cache.clear()
        self._known_char_cache.clear()
        self._char_bonds_set.clear()
        try:
            from core.season.manager import get_season_manager

            get_season_manager().load()
        except Exception:
            pass
        self._load_data_weights()
        self._auto_load_account_profile(only_if_unset=False)
        self.lineup_model_scorer: Optional[Any] = None
        if bool(getattr(GLOBAL_SETTINGS.bench, "use_lineup_model", True)):
            try:
                from core.decision.lineup_model_scorer import LineupModelScorer

                self.lineup_model_scorer = LineupModelScorer(
                    policy_engine=self,
                    max_pos_bonus=float(GLOBAL_SETTINGS.bench.lineup_model_max_bonus),
                    max_neg_penalty=float(GLOBAL_SETTINGS.bench.lineup_model_max_penalty),
                    enabled=True,
                )
            except Exception:
                self.lineup_model_scorer = None

    def reset_for_new_match(self) -> None:
        """跨局重置：清空主攻羁绊、搭配辅助羁绊、临时赋能羁绊、实时激活态、锁定阵容、规则快照及点击/拖拽冷却"""
        self.main_bond = ""
        self.support_bond = ""
        self.support_bonds = []
        self.secondary_bonds = []
        self.active_guide_summary = {}
        self._main_bond_roles_cache.clear()
        self.lineup_commitment.reset()
        self.active_match_rules = None
        self.special_overrides = None
        self.coach_preferred_roles.clear()
        self.coach_forbidden_roles.clear()
        self.coach_priority_items = []
        self.coach_avoid_items = []
        self.coach_guidance_meta = {}
        if hasattr(self.reforge_engine, "set_rule_overrides"):
            self.reforge_engine.set_rule_overrides()
        self.equip_transfer_ledger.clear("new_match")
        self._empowered_synergy_roles.clear()
        self._active_synergies.clear()
        self._cooldown_tracker.reset_for_round(-999999)
        self._cooldown_tracker.click_round = -1

    def resolve_role_name(self, role_name: str = "", *, name: Optional[str] = None) -> str:
        """将拼音代号、别名或带分隔符名字解析为标准中文角色名"""
        raw_input = name if name is not None else role_name
        return SynergyAndRoleRules.resolve_role_name(self, raw_input)

    def _resolve_role_name_uncached(self, clean: str) -> str:
        return SynergyAndRoleRules.resolve_role_name_uncached(self, clean)

    @staticmethod
    def _is_non_character_label(name: Any) -> bool:
        return SynergyAndRoleRules.is_non_character_label(name)

    def _get_same_character_keys(self, name: Any) -> Set[str]:
        return SynergyAndRoleRules.get_same_character_keys(self, name)

    def is_same_character(self, name_a: Any, name_b: Any) -> bool:
        keys_a = self._get_same_character_keys(name_a)
        if not keys_a:
            return False
        return bool(keys_a & self._get_same_character_keys(name_b))

    @staticmethod
    def _extract_unit_raw_name(unit: Any) -> str:
        return extract_slot_role_name(unit)

    @staticmethod
    def _cell_grid(center: Tuple[int, int], divisor: int = 40) -> Tuple[int, int]:
        return ActionCooldownTracker.cell_grid(center, divisor=divisor)

    def _reset_click_tracking(self, round_num: Any) -> None:
        self._cooldown_tracker.reset_for_round(round_num)

    def _click_allowed(self, center: Tuple[int, int], whitelist: bool, cooldown_s: float = 1.0) -> bool:
        return self._cooldown_tracker.click_allowed(center, whitelist=whitelist, cooldown_s=cooldown_s)

    def _is_click_on_cooldown(
        self,
        pos: Tuple[int, int],
        whitelist: bool = False,
        cooldown_s: Optional[float] = None,
    ) -> bool:
        cd = cooldown_s if cooldown_s is not None else GLOBAL_SETTINGS.equipment.click_cooldown_s
        max_clicks = (
            GLOBAL_SETTINGS.equipment.whitelist_max_clicks
            if whitelist
            else GLOBAL_SETTINGS.equipment.unknown_item_max_clicks
        )
        return self._cooldown_tracker.is_click_on_cooldown(
            pos,
            whitelist=whitelist,
            cooldown_s=cd,
            max_clicks=max_clicks,
        )

    def _drag_allowed(
        self,
        action_tag: str,
        role_name: str,
        from_pos: Tuple[int, int],
        to_pos: Tuple[int, int],
        max_attempts: int = 2,
        cooldown_s: float = 8.0,
    ) -> bool:
        std_r = self.resolve_role_name(role_name) or str(role_name or "")
        return self._cooldown_tracker.drag_allowed(
            action_tag,
            std_r,
            from_pos,
            to_pos,
            max_attempts=max_attempts,
            cooldown_s=cooldown_s,
        )

    def is_known_character(self, name: str) -> bool:
        return SynergyAndRoleRules.is_known_character(self, name)

    def is_placeholder_unit(self, unit: Any) -> bool:
        return SynergyAndRoleRules.is_placeholder_unit(self, unit)

    def get_bond_base_weight(self, bond_name: str) -> float:
        if not bond_name:
            return 0.0
        return float(self._bond_base_weights.get(bond_name, 1.0))

    def roll_main_bond(self, candidates: Optional[Sequence[str]] = None) -> str:
        return SynergyAndRoleRules.roll_main_bond(self, candidates=candidates, settings=GLOBAL_SETTINGS)

    def sync_active_synergies(self, active_synergies: Optional[Dict[str, Any]]) -> None:
        self._active_synergies = dict(active_synergies) if isinstance(active_synergies, dict) else {}

    def derive_main_bond(
        self,
        field_units: Optional[Sequence[Any]] = None,
        bench_units: Optional[Sequence[Any]] = None,
    ) -> str:
        return SynergyAndRoleRules.derive_main_bond(
            self,
            field_units=field_units,
            bench_units=bench_units,
            settings=GLOBAL_SETTINGS,
        )

    def get_active_support_bonds(self) -> Tuple[str, ...]:
        return SynergyAndRoleRules.get_active_support_bonds(self)

    def derive_support_bonds(
        self,
        field_characters: Sequence[Any] = (),
        bench_characters: Sequence[Any] = (),
        auto_commit: bool = True,
    ) -> List[str]:
        return SynergyAndRoleRules.derive_support_bonds(
            self,
            field_characters=field_characters,
            bench_characters=bench_characters,
            auto_commit=auto_commit,
        )

    def roll_secondary_bond(
        self,
        field_characters: Sequence[Any] = (),
        auto_commit: bool = True,
    ) -> List[str]:
        return SynergyAndRoleRules.roll_secondary_bond(
            self,
            field_characters=field_characters,
            auto_commit=auto_commit,
        )

    @staticmethod
    def calculate_interest_tier(gold: int, interest_cap: int = 50) -> int:
        cap_tiers = max(0, int(interest_cap) // 10)
        return max(0, min(cap_tiers, int(gold) // 10))

    def get_interest_tier(self, gold: int) -> int:
        return self.calculate_interest_tier(gold, interest_cap=self.get_effective_interest_cap())

    def get_effective_interest_cap(self) -> int:
        ov = self.special_overrides
        if ov is not None and getattr(ov, "interest_cap_override", None) is not None:
            return max(0, int(ov.interest_cap_override))
        rm = self.runtime_modifiers
        if rm is not None and getattr(rm, "interest_cap", None) is not None:
            return max(0, int(rm.interest_cap))
        return 50

    def get_effective_gold_floor(self) -> Optional[int]:
        ov = self.special_overrides
        if ov is not None and getattr(ov, "gold_floor_override", None) is not None:
            return max(0, int(ov.gold_floor_override))
        rm = self.runtime_modifiers
        if rm is not None and getattr(rm, "min_spend_gold_floor", None) is not None:
            return max(0, int(rm.min_spend_gold_floor))
        return None

    def get_effective_reroll_cost(self) -> int:
        ov = self.special_overrides
        if ov is not None and getattr(ov, "reroll_cost_override", None) is not None:
            return max(0, int(ov.reroll_cost_override))
        rm = self.runtime_modifiers
        if rm is not None and getattr(rm, "reroll_cost_effective", None) is not None:
            return max(0, int(rm.reroll_cost_effective))
        return 2

    def get_effective_buy_exp_mult(self) -> float:
        mult = 1.0
        rm = self.runtime_modifiers
        if rm is not None and getattr(rm, "buy_exp_weight_mult", None) is not None:
            mult *= float(rm.buy_exp_weight_mult)
        ov = self.special_overrides
        if ov is not None and getattr(ov, "buy_exp_weight_mult", None) is not None:
            mult *= float(ov.buy_exp_weight_mult)
        return max(0.0, float(mult))

    def get_effective_roll_weight_mult(self) -> float:
        amr = self.active_match_rules
        if amr is not None and getattr(amr, "roll_weight_mult", None) is not None:
            try:
                return max(0.0, float(amr.roll_weight_mult))
            except (TypeError, ValueError):
                pass
        return 1.0

    def _is_role_forbidden_override(self, raw_name: str, std_name: Optional[str] = None) -> bool:
        s_raw = str(raw_name or "").strip()
        s_std = std_name if std_name is not None else (self.resolve_role_name(s_raw) or s_raw)
        if self.coach_forbidden_roles and ((s_raw in self.coach_forbidden_roles) or (bool(s_std) and s_std in self.coach_forbidden_roles)):
            return True
        ov = self.special_overrides
        if ov is None:
            return False
        forb = getattr(ov, "forbidden_roles", None) or ()
        if not forb:
            return False
        return (s_raw in forb) or (bool(s_std) and s_std in forb)

    def _is_role_preferred_override(self, raw_name: str, std_name: Optional[str] = None) -> bool:
        s_raw = str(raw_name or "").strip()
        s_std = std_name if std_name is not None else (self.resolve_role_name(s_raw) or s_raw)
        if self.coach_preferred_roles and ((s_raw in self.coach_preferred_roles) or (bool(s_std) and s_std in self.coach_preferred_roles)):
            return True
        ov = self.special_overrides
        if ov is None:
            return False
        pref = getattr(ov, "preferred_roles", None) or ()
        if not pref:
            return False
        return (s_raw in pref) or (bool(s_std) and s_std in pref)

    def get_effective_bond_weight(self, bond_name: str) -> float:
        return SynergyAndRoleRules.get_effective_bond_weight(self, bond_name, settings=GLOBAL_SETTINGS)

    def get_character_role_types(self, role_name: str) -> Tuple[str, ...]:
        return SynergyAndRoleRules.get_character_role_types(self, role_name)

    def get_missing_lineup_role_types(self, units: Sequence[Any]) -> Tuple[str, ...]:
        return SynergyAndRoleRules.get_missing_lineup_role_types(self, units, settings=GLOBAL_SETTINGS)

    def get_bond_types(self, bond_name: str) -> Tuple[str, ...]:
        return SynergyAndRoleRules.get_bond_types(self, bond_name)

    def is_trap_bond(self, bond_name: str) -> bool:
        return SynergyAndRoleRules.is_trap_bond(self, bond_name)

    def get_offensive_bonds(self) -> List[str]:
        return SynergyAndRoleRules.get_offensive_bonds(self, settings=GLOBAL_SETTINGS)

    def get_overlapping_support_bonds(self, main_bond: Optional[str] = None) -> List[str]:
        return SynergyAndRoleRules.get_overlapping_support_bonds(self, main_bond=main_bond)

    def derive_support_bond(
        self,
        field_characters: Sequence[Any] = (),
        auto_commit: bool = True,
    ) -> str:
        return SynergyAndRoleRules.derive_support_bond(
            self,
            field_characters=field_characters,
            auto_commit=auto_commit,
        )

    def get_main_bond_carries(self, bond_name: Optional[str] = None) -> Tuple[str, ...]:
        return SynergyAndRoleRules.get_main_bond_carries(self, bond_name=bond_name, settings=GLOBAL_SETTINGS)

    def is_main_bond_carry(self, role_name: str) -> bool:
        return SynergyAndRoleRules.is_main_bond_carry(self, role_name, settings=GLOBAL_SETTINGS)

    # ------------------------------------------------------------------
    # 单主 C + 攻略阵容强锁定：统一查询契约（SSOT，供商店/装备/站位/主角光环复用）
    # ------------------------------------------------------------------
    def _get_main_bond_roles_cached(self, bond_name: Optional[str] = None) -> Tuple[str, ...]:
        """按主羁绊缓存其核心主 C 列表，避免高频决策路径重复推导。"""
        bond = str(bond_name if bond_name is not None else self.main_bond or "").strip()
        if not bond:
            return ()
        cached = self._main_bond_roles_cache.get(bond)
        if cached is not None:
            return cached
        try:
            roles = tuple(self.get_main_bond_carries(bond))
        except Exception:
            roles = ()
        if len(self._main_bond_roles_cache) >= 32:
            self._main_bond_roles_cache.clear()
        self._main_bond_roles_cache[bond] = roles
        return roles

    def get_locked_primary_carry(self) -> str:
        """返回本局唯一指定主 C（未锁定时为空串）。"""
        try:
            return str(self.lineup_commitment.get_locked_primary_carry() or "").strip()
        except Exception:
            return ""

    def is_locked_primary_carry(self, role_name: str) -> bool:
        """判断角色是否为本局唯一指定主 C。"""
        primary = self.get_locked_primary_carry()
        if not primary:
            return False
        raw = str(role_name or "").strip()
        if not raw or raw == "empty":
            return False
        resolved = self.resolve_role_name(raw) or raw
        if resolved == primary or raw == primary:
            return True
        key = _normalize_name_key(resolved)
        return bool(key) and key == _normalize_name_key(primary)

    def get_core_lineup_roles(
        self,
        main_bond_roles: Optional[Iterable[str]] = None,
        wishlist_roles: Optional[Iterable[str]] = None,
    ) -> Set[str]:
        """返回目标核心阵容角色集合（终局核心 + 当前阶段 + 唯一主 C + 主羁绊角色 + 心愿单）。"""
        if main_bond_roles is None:
            main_bond_roles = self._get_main_bond_roles_cached()
        if wishlist_roles is None:
            wishlist_roles = set(self.client_override_characters or ())
        try:
            return self.lineup_commitment.get_core_lineup_roles(main_bond_roles, wishlist_roles)
        except Exception:
            return set()

    def is_unrelated_external_carry(self, role_name: str) -> bool:
        """判断角色是否为「与唯一主 C 毫无羁绊关联的外部纯主 C」。

        注意业务口径：唯一指定主 C 不代表其他带主 C 定位的角色不能上；
        只要它属于目标核心阵容，或与唯一主 C / 主羁绊存在羁绊交集，就绝不判为无关主 C。
        """
        raw = str(role_name or "").strip()
        if not raw or raw == "empty":
            return False
        primary = self.get_locked_primary_carry()
        if not primary or self.is_locked_primary_carry(raw):
            return False
        resolved = self.resolve_role_name(raw) or raw
        try:
            role_types = tuple(self.get_character_role_types(resolved) or ())
        except Exception:
            role_types = ()
        if "主c" not in role_types:
            return False
        try:
            role_bonds = self._get_effective_role_bonds(resolved, raw_input=raw)
            primary_bonds = self._get_effective_role_bonds(primary)
        except Exception:
            role_bonds, primary_bonds = [], []
        return bool(
            self.lineup_commitment.is_unrelated_external_carry(
                resolved,
                is_carry_role=True,
                role_bonds=role_bonds,
                primary_carry_bonds=primary_bonds,
                main_bond=self.main_bond or self.lineup_commitment.get_locked_main_bond(),
                core_roles=self.get_core_lineup_roles(),
            )
        )

    def get_lineup_commitment_inertia(self, guide_id: str, stage_plane: int = 1) -> float:
        """返回攻略在当前位面的锁定惯性加分（未锁定或非锁定/兄弟攻略时为 0.0）。"""
        try:
            return float(self.lineup_commitment.inertia_bonus(guide_id, stage_plane))
        except Exception:
            return 0.0

    def get_lineup_commitment_snapshot(self) -> Dict[str, Any]:
        """返回只读锁定快照（供 Web 面板与其他节点查询，绝不暴露可变引用）。"""
        try:
            snapshot = dict(self.lineup_commitment.snapshot())
        except Exception:
            snapshot = {}
        snapshot["core_lineup_roles"] = sorted(self.get_core_lineup_roles())
        snapshot["locked_primary_carry"] = self.get_locked_primary_carry()
        snapshot["main_bond"] = str(self.main_bond or "")
        return snapshot

    def enable_lineup_model(
        self,
        *,
        model_path: Optional[Any] = None,
        meta_path: Optional[Any] = None,
        guides_path: Optional[Any] = None,
        max_pos_bonus: Optional[float] = None,
        max_neg_penalty: Optional[float] = None,
    ) -> bool:
        """按需挂载轻量 ONNX 阵容推理打分器；模型不存在或校验不通过时安全保持回退。"""
        try:
            from core.decision.lineup_model_scorer import LineupModelScorer

            pos_bonus = float(
                GLOBAL_SETTINGS.bench.lineup_model_max_bonus
                if max_pos_bonus is None
                else max_pos_bonus
            )
            neg_penalty = float(
                GLOBAL_SETTINGS.bench.lineup_model_max_penalty
                if max_neg_penalty is None
                else max_neg_penalty
            )
            scorer = LineupModelScorer(
                policy_engine=self,
                model_path=model_path,
                meta_path=meta_path,
                guides_path=guides_path,
                max_pos_bonus=pos_bonus,
                max_neg_penalty=neg_penalty,
                enabled=True,
            )
            if scorer.is_available:
                self.lineup_model_scorer = scorer
                return True
        except Exception as exc:
            logger.warning("启用 LineupModelScorer 失败，继续使用规则引擎: %s", exc)
        self.lineup_model_scorer = None
        return False

    def _get_effective_role_bonds(self, role_name: str, *, raw_input: str = "") -> List[str]:
        """统一获取角色原生羁绊与局内临时赋能羁绊（empowered_synergy_roles）合并集合"""
        std_name = self.resolve_role_name(role_name) or str(role_name or "").strip()
        return get_effective_role_bonds(
            std_name,
            base_bonds=self.get_character_bonds(std_name),
            empowered_synergy_roles=self._empowered_synergy_roles,
            raw_input=raw_input or str(role_name or "").strip(),
            resolve_role_fn=self.resolve_role_name,
        )

    def calculate_role_score(self, role_name: str) -> float:
        return SynergyAndRoleRules.calculate_role_score(self, role_name, settings=GLOBAL_SETTINGS)

    def apply_runtime_modifiers(self, modifiers: Any) -> None:
        self.runtime_modifiers = modifiers
        if modifiers is not None and self.tempo_mode == "auto":
            mod_tempo = getattr(modifiers, "tempo_mode", None)
            if mod_tempo:
                self.tempo_mode = str(mod_tempo).strip() or "auto"

    def apply_special_overrides(self, overrides: Any) -> None:
        if overrides is None:
            self.special_overrides = None
            return
        if isinstance(overrides, dict):
            from core.decision.special_overrides import ResolvedSpecialOverrides

            res = ResolvedSpecialOverrides()
            res.merge_patch(overrides)
            self.special_overrides = res
            return
        self.special_overrides = overrides

    def apply_active_match_rules(self, active_rules: Any) -> None:
        """接收统一规则总线编译的 ActiveMatchRules 不可变快照并下发至关联引擎。"""
        self.active_match_rules = active_rules
        if active_rules is None:
            self.special_overrides = None
            if hasattr(self.reforge_engine, "set_rule_overrides"):
                self.reforge_engine.set_rule_overrides()
            return
        ov_patch = getattr(active_rules, "override_patch", None)
        if ov_patch is not None:
            self.apply_special_overrides(ov_patch)
        if hasattr(self.reforge_engine, "set_rule_overrides"):
            self.reforge_engine.set_rule_overrides(
                locked_equip_roles=getattr(active_rules, "locked_equip_roles", ()),
                undroppable_items=getattr(active_rules, "undroppable_items", ()),
            )

    def sync_empowered_synergy_roles(self, empowered: Optional[Dict[str, Iterable[str]]]) -> None:
        cleaned: Dict[str, Set[str]] = {}
        if isinstance(empowered, dict):
            for b_name, roles in empowered.items():
                b = str(b_name or "").strip()
                if not b or not roles:
                    continue
                rset = {str(r).strip() for r in roles if str(r).strip()}
                if rset:
                    cleaned[b] = rset
        self._empowered_synergy_roles = cleaned

    def _score_role_effective(self, role_name: str, stage: str = "mid") -> float:
        return SynergyAndRoleRules.evaluate_unified_role_score(
            self, role_name, stage=stage, settings=GLOBAL_SETTINGS
        )

    def set_account_profile(self, profile: Any) -> None:
        self.account_profile = profile

    def set_tempo_mode(self, tempo_mode: str) -> None:
        clean = str(tempo_mode or "auto").strip()
        self.tempo_mode = clean or "auto"

    @property
    def tempo_tag(self) -> str:
        return self.tempo_mode

    @tempo_tag.setter
    def tempo_tag(self, value: str) -> None:
        self.set_tempo_mode(value)

    def set_high_cost_support_roles(self, roles: Iterable[str]) -> None:
        cleaned: Set[str] = set()
        for r in roles or ():
            s = str(r).strip()
            if s:
                cleaned.add(s)
        self.high_cost_support_roles = cleaned

    def is_designated_high_cost_support(self, role_name: str) -> bool:
        return SynergyAndRoleRules.is_designated_high_cost_support(
            self, role_name, settings=GLOBAL_SETTINGS
        )

    def evaluate_personalized_role_score(
        self,
        role_name: str,
        stage: str = "mid",
        is_transition_carry: bool = False,
    ) -> float:
        return SynergyAndRoleRules.evaluate_personalized_role_score(
            self,
            role_name,
            stage=stage,
            is_transition_carry=is_transition_carry,
            settings=GLOBAL_SETTINGS,
        )

    def is_qualified_support(self, role_name: str) -> bool:
        return SynergyAndRoleRules.is_qualified_support(self, role_name, settings=GLOBAL_SETTINGS)

    def get_protected_support_names(
        self,
        field_units: Sequence[Any],
        bench_units: Sequence[Any],
    ) -> Set[str]:
        return SynergyAndRoleRules.get_protected_support_names(self, field_units, bench_units)

    def get_character_bonds(self, name: str) -> List[str]:
        name = self.resolve_role_name(name)
        return list(self._char_bonds.get(name, [])) if name else []

    def get_role_position_type(self, role_name: str) -> str:
        return SynergyAndRoleRules.get_role_position_type(self, role_name)

    def is_front_row_role(self, role_name: str, front_row_has_vacancy: bool = True) -> bool:
        pos_type = self.get_role_position_type(role_name)
        if pos_type == "前排":
            return True
        if pos_type == "后排":
            return False
        return bool(front_row_has_vacancy)

    def _resolve_interest_cap_override_arg(self) -> Optional[int]:
        ov = self.special_overrides
        if ov is not None and getattr(ov, "interest_cap_override", None) is not None:
            return self.get_effective_interest_cap()
        if self.runtime_modifiers is not None:
            return self.get_effective_interest_cap()
        return None

    def get_spend_willingness(
        self,
        gold: int,
        field_units: Optional[Sequence[Any]] = None,
        *,
        extra_weight: float = 0.0,
        weight_multiplier: float = 1.0,
        min_gold_override: Optional[int] = None,
        interest_cap_override: Optional[int] = None,
        hp: Optional[int] = None,
        stage: Optional[str] = None,
        max_pop: Optional[int] = None,
        intent: str = "roll",
        stage_schedule: Optional[Dict[str, Any]] = None,
    ) -> float:
        return SynergyAndRoleRules.get_spend_willingness(
            self,
            gold,
            field_units=field_units,
            extra_weight=extra_weight,
            weight_multiplier=weight_multiplier,
            min_gold_override=min_gold_override,
            interest_cap_override=interest_cap_override,
            hp=hp,
            stage=stage,
            max_pop=max_pop,
            intent=intent,
            stage_schedule=stage_schedule,
        )

    def check_gold_intention(
        self,
        gold: int,
        field_units: Optional[Sequence[Any]] = None,
        *,
        extra_weight: float = 0.0,
        weight_multiplier: float = 1.0,
        min_gold_override: Optional[int] = None,
        interest_cap_override: Optional[int] = None,
        hp: Optional[int] = None,
        stage: Optional[str] = None,
        max_pop: Optional[int] = None,
        intent: str = "roll",
        stage_schedule: Optional[Dict[str, Any]] = None,
    ) -> bool:
        return SynergyAndRoleRules.check_gold_intention(
            self,
            gold,
            field_units=field_units,
            extra_weight=extra_weight,
            weight_multiplier=weight_multiplier,
            min_gold_override=min_gold_override,
            interest_cap_override=interest_cap_override,
            hp=hp,
            stage=stage,
            max_pop=max_pop,
            intent=intent,
            stage_schedule=stage_schedule,
        )

    def plan_shop_decision(
        self,
        bench_units: Optional[Sequence[Any]] = None,
        gold: int = 0,
        shop_cards: Optional[Sequence[Any]] = None,
        field_units: Optional[Sequence[Any]] = None,
        current_gold: Optional[int] = None,
        current_pop: Optional[int] = None,
        max_pop: Optional[int] = None,
        ctx: Optional[Any] = None,
        round_num: Optional[int] = None,
        *args: Any,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        return ShopRules.plan_shop_decision(
            self,
            bench_units=bench_units,
            gold=gold,
            shop_cards=shop_cards,
            field_units=field_units,
            current_gold=current_gold,
            current_pop=current_pop,
            max_pop=max_pop,
            ctx=ctx,
            round_num=round_num,
            settings=GLOBAL_SETTINGS,
            *args,
            **kwargs,
        )

    def get_character_cost(self, role_name: str) -> int:
        if not role_name:
            return 0
        resolved = self.resolve_role_name(role_name) or str(role_name).strip()
        return int(self._char_costs.get(resolved, 0) or 0)

    def _score_supply_item(
        self,
        item_det: Dict[str, Any],
        eq_mgr: Any,
        field_optimal_advs: List[Tuple[str, List[str]]],
    ) -> Tuple[float, str, bool]:
        return SupplyRules.score_supply_item(self, item_det, eq_mgr, field_optimal_advs)

    def plan_supply_decision(
        self,
        ctx: Any,
        field_units: Optional[Sequence[Any]] = None,
        bench_units: Optional[Sequence[Any]] = None,
        has_refreshed: bool = False,
        *,
        equipment_mgr: Optional[Any] = None,
        role_refresh_threshold: float = 150.0,
        item_score_weight: float = 1.0,
    ) -> Dict[str, Any]:
        return SupplyRules.plan_supply_decision(
            self,
            ctx,
            field_units=field_units,
            bench_units=bench_units,
            has_refreshed=has_refreshed,
            equipment_mgr=equipment_mgr,
            role_refresh_threshold=role_refresh_threshold,
            item_score_weight=item_score_weight,
        )

    def is_bench_full(self, ledger_or_bench: Any) -> bool:
        return CombatBidRules.is_bench_full(self, ledger_or_bench, settings=GLOBAL_SETTINGS)

    def get_eviction_candidate(
        self,
        ledger_or_bench: Any,
        *args: Any,
        **kwargs: Any,
    ) -> Optional[Any]:
        return CombatBidRules.get_eviction_candidate(
            self, ledger_or_bench, settings=GLOBAL_SETTINGS, *args, **kwargs
        )

    def evaluate_combat_action_bidding(
        self,
        ledger: BoardLedger,
        ctx: Any,
        equipment_mgr: Optional[Any] = None,
    ) -> Dict[str, Any]:
        return CombatBidRules.evaluate_combat_action_bidding(
            self,
            ledger,
            ctx,
            equipment_mgr=equipment_mgr,
            settings=GLOBAL_SETTINGS,
        )


__all__ = [
    "CurrencyWarPolicyEngine",
]
