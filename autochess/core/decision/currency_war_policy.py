# -*- coding: utf-8 -*-
"""core/decision/currency_war_policy.py - 货币战争经济决策、动态主羁绊推算与动作竞价引擎门面。"""
from __future__ import annotations

import logging
import os
import threading
from contextlib import contextmanager
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple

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
    normalize_name_key as _normalize_name_key,
)
from core.settings import GLOBAL_SETTINGS, extract_slot_role_name

logger = logging.getLogger("CurrencyWarPolicyEngine")

# D6：账号练度档案默认关闭（不静默加载 user_account_profile.json），仅显式参数或环境变量开启
ACCOUNT_PROFILE_ENV: str = "CW_ENABLE_ACCOUNT_PROFILE"

_SAME_HERO_EQUIV_GROUPS: Tuple[frozenset[str], ...] = SynergyAndRoleRules.load_same_hero_equiv_groups()

# __init__ 里成组初始化的容器属性（保持与历史实现完全一致的属性集合）
_DICT_ATTRS = ("active_guide_summary", "last_breakdown", "coach_guidance_meta", "_main_bond_roles_cache", "_alias_map",
               "_char_base_scores", "_char_costs", "_char_bonds", "_char_positions", "_char_tags", "_char_role_types",
               "_bond_types", "_bond_members", "_bond_base_weights", "_norm_char_map", "_name_token_index", "_resolve_cache",
               "_same_char_keys_cache", "_known_char_cache", "_char_bonds_set", "_live_field_bond_counts",
               "_empowered_synergy_roles", "_active_synergies")
_SET_ATTRS = ("client_override_characters", "client_override_bonds", "client_override_strategies",
              "client_override_environments", "coach_preferred_roles", "coach_forbidden_roles")
_LIST_ATTRS = ("support_bonds", "secondary_bonds", "coach_priority_items", "coach_avoid_items",
               "_probe_drag_records", "_probe_click_records")


class CurrencyWarPolicyEngine:
    """货币战争决策策略引擎门面：委托 mechanics/ 与 rules/，保持全部向后兼容接口"""

    LOW_SCORE_SELL_THRESHOLD: float = GLOBAL_SETTINGS.bench.low_score_sell_threshold

    def __init__(self, data_path: Optional[str] = None, *args: Any, enable_account_profile: bool = False, **kwargs: Any) -> None:
        self.data_path = data_path
        # D6：仅当构造参数 enable_account_profile=True 或环境变量 CW_ENABLE_ACCOUNT_PROFILE=1 时才启用账号练度乘区
        self.enable_account_profile: bool = bool(enable_account_profile) or str(
            os.environ.get(ACCOUNT_PROFILE_ENV, "") or ""
        ).strip().lower() in ("1", "true", "yes", "on", "enable", "enabled")
        # 出售评估作用域按线程隔离：同进程内并发的买/卖评估不会互相污染 for_sell 语义
        self._sell_local = threading.local()
        # 策略引擎缓存（解析缓存/主羁绊缓存等）的写保护锁
        self._cache_lock = threading.RLock()
        self._probe_lock = threading.RLock()
        self._sell_eval_depth = 0
        self.LOW_SCORE_SELL_THRESHOLD: float = float(GLOBAL_SETTINGS.bench.low_score_sell_threshold)
        self.equip_transfer_ledger: EquipTransferLedger = EquipTransferLedger(role_resolver=self.resolve_role_name)
        self.reforge_engine: EquipmentReforgeEngine = EquipmentReforgeEngine(transfer_ledger=self.equip_transfer_ledger)
        self.main_bond: str = ""
        self.support_bond: str = ""
        self.lineup_commitment: LineupCommitmentManager = LineupCommitmentManager()
        for _name in _DICT_ATTRS: setattr(self, _name, {})
        for _name in _SET_ATTRS: setattr(self, _name, set())
        for _name in _LIST_ATTRS: setattr(self, _name, [])
        self.max_support_units: int = GLOBAL_SETTINGS.bench.max_support_units
        self.economy_style: str = "balanced"
        self.runtime_modifiers: Optional[Any] = None
        self.account_profile: Optional[Any] = None
        self.special_overrides: Optional[Any] = None
        self.active_match_rules: Optional[Any] = None
        self.lineup_model_scorer: Optional[Any] = None
        self.tempo_mode: str = "auto"
        self.high_cost_support_roles: Set[str] = self._load_default_high_cost_support_roles()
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
        self._install_lineup_model()

    @property
    def _click_round(self) -> int:
        return self._cooldown_tracker.click_round

    @_click_round.setter
    def _click_round(self, value: int) -> None:
        self._cooldown_tracker.click_round = int(value)

    @property
    def _sell_eval_depth(self) -> int:
        """当前线程的出售评估嵌套深度（threading.local 隔离，避免跨线程串味）。"""
        try:
            return int(getattr(self._sell_local, "depth", 0) or 0)
        except (AttributeError, TypeError, ValueError):
            return 0

    @_sell_eval_depth.setter
    def _sell_eval_depth(self, value: Any) -> None:
        try:
            depth = max(0, int(value))
        except (TypeError, ValueError):
            depth = 0
        try:
            self._sell_local.depth = depth
        except AttributeError:
            self._sell_local = threading.local()
            self._sell_local.depth = depth

    def _auto_load_account_profile(self, *, only_if_unset: bool = False) -> None:
        """按需加载账号练度档案：当显式启用或用户已在前端填写有效角色星魂/奇缘配置时自动激活。"""
        if only_if_unset and self.account_profile is not None: return
        try:
            from core.season.lineup_codec import UserAccountProfile
            prof = UserAccountProfile.load()
            if self.enable_account_profile or prof.has_active_overrides():
                self.account_profile = prof
                self.enable_account_profile = bool(prof.enabled)
            else:
                self.account_profile = None
        except Exception:
            pass

    def get_agent_account_context(self) -> str:
        """返回供 Agent 模式直接注入提示词的用户账号星魂与奇缘星魂摘要。"""
        if self.account_profile is not None and hasattr(self.account_profile, "build_agent_prompt_summary"):
            return str(self.account_profile.build_agent_prompt_summary())
        return "Default all-trial account profile (no eidolon or qiyuan overrides)."

    @staticmethod
    def _load_default_high_cost_support_roles() -> Set[str]:
        return SynergyAndRoleRules.load_default_high_cost_support_roles(settings=GLOBAL_SETTINGS)

    def _load_data_weights(self) -> None:
        global _SAME_HERO_EQUIV_GROUPS
        SynergyAndRoleRules.load_data_weights(self, settings=GLOBAL_SETTINGS)
        if self._same_hero_equiv_groups: _SAME_HERO_EQUIV_GROUPS = self._same_hero_equiv_groups

    def _install_lineup_model(self) -> None:
        self.lineup_model_scorer = None
        if not bool(getattr(GLOBAL_SETTINGS.bench, "use_lineup_model", True)): return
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

    def reload_weights(self) -> None:
        with self._cache_lock:
            for _cache in (self._resolve_cache, self._same_char_keys_cache, self._known_char_cache, self._char_bonds_set): _cache.clear()
        try:
            from core.season.manager import get_season_manager
            get_season_manager().load()
        except Exception:
            pass
        self._load_data_weights()
        self._auto_load_account_profile(only_if_unset=False)
        self._install_lineup_model()

    def reset_for_new_match(self) -> None:
        """跨局重置：清空主攻羁绊/辅助羁绊/赋能羁绊/激活态/锁定阵容/规则快照及点击与拖拽冷却"""
        self.main_bond = ""
        self.support_bond = ""
        self.support_bonds = []
        self.secondary_bonds = []
        self.active_guide_summary = {}
        with self._cache_lock:
            self._main_bond_roles_cache.clear()
        self.lineup_commitment.reset()
        self.active_match_rules = None
        self.special_overrides = None
        self.runtime_modifiers = None
        self.tempo_mode = "auto"
        self.coach_preferred_roles.clear()
        self.coach_forbidden_roles.clear()
        self.coach_priority_items = []
        self.coach_avoid_items = []
        self.coach_guidance_meta = {}
        self._apply_reforge_rules()
        self.equip_transfer_ledger.clear("new_match")
        self._empowered_synergy_roles.clear()
        self._active_synergies.clear()
        self._live_field_bond_counts.clear()
        self._sell_eval_depth = 0
        self._cooldown_tracker.reset_for_round(-999999)
        self._cooldown_tracker.click_round = -1

    def resolve_role_name(self, role_name: str = "", *, name: Optional[str] = None) -> str:
        """将拼音代号、别名或带分隔符名字解析为标准中文角色名"""
        return SynergyAndRoleRules.resolve_role_name(self, name if name is not None else role_name)

    def _resolve_role_name_uncached(self, clean: str) -> str:
        return SynergyAndRoleRules.resolve_role_name_uncached(self, clean)

    @staticmethod
    def _is_non_character_label(name: Any) -> bool:
        return SynergyAndRoleRules.is_non_character_label(name)

    def _get_same_character_keys(self, name: Any) -> Set[str]:
        return SynergyAndRoleRules.get_same_character_keys(self, name)

    def is_same_character(self, name_a: Any, name_b: Any) -> bool:
        keys_a = self._get_same_character_keys(name_a)
        if not keys_a: return False
        return bool(keys_a & self._get_same_character_keys(name_b))

    @staticmethod
    def _extract_unit_raw_name(unit: Any) -> str:
        return extract_slot_role_name(unit)

    @staticmethod
    def _cell_grid(center: Tuple[int, int], divisor: int = 40) -> Tuple[int, int]:
        return ActionCooldownTracker.cell_grid(center, divisor=divisor)

    def _reset_click_tracking(self, round_num: Any) -> None:
        self._cooldown_tracker.reset_for_round(round_num)

    def reset_action_probe_records(self) -> None:
        """Start a fresh evaluation pass: clear the read-only probe journal."""
        with self._probe_lock:
            self._probe_drag_records.clear()
            self._probe_click_records.clear()

    @staticmethod
    def _max_clicks(whitelist: bool) -> Any:
        return GLOBAL_SETTINGS.equipment.whitelist_max_clicks if whitelist else GLOBAL_SETTINGS.equipment.unknown_item_max_clicks

    @staticmethod
    def _coord(raw: Any) -> Optional[Tuple[int, int]]:
        try:
            return (int(raw[0]), int(raw[1]))
        except (TypeError, ValueError, IndexError):
            return None

    def _click_allowed(self, center: Tuple[int, int], whitelist: bool, cooldown_s: float = 1.0, *, probe: bool = False) -> bool:
        """Click budget check（probe=True 只读，赢家通过 commit_click 精确扣减一次）。"""
        max_clicks = self._max_clicks(whitelist)
        allowed = self._cooldown_tracker.click_allowed(center, whitelist=whitelist, cooldown_s=cooldown_s, probe=probe, max_clicks=max_clicks)
        if probe and allowed:
            with self._probe_lock:
                self._probe_click_records.append({
                    "center": (int(center[0]), int(center[1])),
                    "whitelist": bool(whitelist),
                    "cooldown_s": float(cooldown_s),
                    "max_clicks": int(max_clicks),
                })
        return allowed

    def commit_click(self, center: Tuple[int, int], *, whitelist: bool = True, cooldown_s: float = 1.0) -> bool:
        """Charge one click to the ledger for the selected (dispatched) action."""
        return self._cooldown_tracker.commit_click(center, whitelist=whitelist, cooldown_s=cooldown_s, max_clicks=self._max_clicks(whitelist))

    def commit_probed_action(self, action_type: str, payload: Optional[Dict[str, Any]] = None) -> bool:
        """Charge the winning bid against the ledger using this pass probe journal.

        只有竞价真正胜出并被提交（probe 账本扣减成功）之后，重铸/拆卸计划的预留意图才会落账。
        """
        body: Dict[str, Any] = payload if isinstance(payload, dict) else {}
        charged = self._charge_probed_action_locked(body)
        if charged: self._commit_reforge_reservations(body)
        return charged

    def _charge_probed_action_locked(self, body: Dict[str, Any]) -> bool:
        from_pos = body.get("from_pos") or body.get("drag_from")
        to_pos = body.get("to_pos") or body.get("drag_to")
        if from_pos is not None and to_pos is not None:
            target_from, target_to = self._coord(from_pos), self._coord(to_pos)
            if target_from is None or target_to is None: return False
            matched_drag = None
            with self._probe_lock:
                for rec in reversed(self._probe_drag_records):
                    if rec["from_pos"] == target_from and rec["to_pos"] == target_to:
                        matched_drag = dict(rec)
                        break
            if matched_drag is not None:
                return self._cooldown_tracker.commit_drag(
                    str(matched_drag["action_tag"]), str(matched_drag["role_name"]), matched_drag["from_pos"], matched_drag["to_pos"],
                    max_attempts=int(matched_drag["max_attempts"]), cooldown_s=float(matched_drag["cooldown_s"]))
            return False
        center = body.get("center") or from_pos
        if center is not None:
            target_center = self._coord(center)
            if target_center is None: return False
            matched_click = None
            with self._probe_lock:
                for rec in reversed(self._probe_click_records):
                    if rec["center"] == target_center:
                        matched_click = dict(rec)
                        break
            if matched_click is not None:
                return self._cooldown_tracker.commit_click(
                    matched_click["center"], whitelist=bool(matched_click["whitelist"]),
                    cooldown_s=float(matched_click["cooldown_s"]), max_clicks=int(matched_click["max_clicks"]))
        return False

    def _commit_reforge_reservations(self, body: Dict[str, Any]) -> None:
        """竞价真正胜出提交时才把重铸/拆卸计划里的预留意图落到 transfer_ledger。"""
        intents = body.get("reforge_reservations")
        if not intents: return
        reforge_engine = getattr(self, "reforge_engine", None)
        commit = getattr(reforge_engine, "commit_reservations", None)
        if not callable(commit): return
        try:
            commit(intents, round_num=body.get("reforge_round"))
        except Exception as exc:
            logger.warning("提交装备转移预留失败，已跳过本次保留: %s", exc)

    def _is_click_on_cooldown(self, pos: Tuple[int, int], whitelist: bool = False, cooldown_s: Optional[float] = None) -> bool:
        cd = cooldown_s if cooldown_s is not None else GLOBAL_SETTINGS.equipment.click_cooldown_s
        return self._cooldown_tracker.is_click_on_cooldown(pos, whitelist=whitelist, cooldown_s=cd, max_clicks=self._max_clicks(whitelist))

    def _drag_allowed(self, action_tag: str, role_name: str, from_pos: Tuple[int, int], to_pos: Tuple[int, int],
                      max_attempts: int = 2, cooldown_s: float = 8.0, *, probe: bool = False) -> bool:
        """Drag budget check（probe=True 只读，赢家通过 commit_drag 精确扣减一次）。"""
        std_r = self.resolve_role_name(role_name) or str(role_name or "")
        allowed = self._cooldown_tracker.drag_allowed(
            action_tag, std_r, from_pos, to_pos, max_attempts=max_attempts, cooldown_s=cooldown_s, probe=probe)
        if probe and allowed:
            with self._probe_lock:
                self._probe_drag_records.append({
                    "action_tag": str(action_tag or ""),
                    "role_name": std_r,
                    "from_pos": (int(from_pos[0]), int(from_pos[1])),
                    "to_pos": (int(to_pos[0]), int(to_pos[1])),
                    "max_attempts": int(max_attempts),
                    "cooldown_s": float(cooldown_s),
                })
        return allowed

    def commit_drag(self, action_tag: str, *, from_pos: Optional[Tuple[int, int]] = None, to_pos: Optional[Tuple[int, int]] = None,
                    role_name: Optional[str] = None, max_attempts: int = 2, cooldown_s: float = 8.0) -> bool:
        """Charge one drag attempt for the selected bid（优先复用本轮已被探测的账本键）。"""
        record: Optional[Dict[str, Any]] = None
        with self._probe_lock:
            for rec in reversed(self._probe_drag_records):
                if str(rec.get("action_tag") or "") != str(action_tag or ""): continue
                if role_name and str(rec.get("role_name") or "") != (self.resolve_role_name(role_name) or str(role_name or "")): continue
                record = dict(rec)
                break
        if record is not None:
            return self._cooldown_tracker.commit_drag(
                str(record["action_tag"]), str(record["role_name"]), record["from_pos"], record["to_pos"],
                max_attempts=int(record["max_attempts"]), cooldown_s=float(record["cooldown_s"]))
        std_r = self.resolve_role_name(role_name or "") or str(role_name or "")
        return self._cooldown_tracker.commit_drag(
            action_tag, std_r, from_pos or (0, 0), to_pos or (0, 0), max_attempts=max_attempts, cooldown_s=cooldown_s)

    # ---------------- rules/synergy 委托（保持签名与参数名逐一对应） ----------------
    def is_known_character(self, name: str) -> bool: return SynergyAndRoleRules.is_known_character(self, name)
    def is_placeholder_unit(self, unit: Any) -> bool: return SynergyAndRoleRules.is_placeholder_unit(self, unit)

    def get_bond_base_weight(self, bond_name: str) -> float:
        if not bond_name: return 0.0
        return float(self._bond_base_weights.get(bond_name, 1.0))

    def roll_main_bond(self, candidates: Optional[Sequence[str]] = None) -> str:
        return SynergyAndRoleRules.roll_main_bond(self, candidates=candidates, settings=GLOBAL_SETTINGS)

    def sync_active_synergies(self, active_synergies: Optional[Dict[str, Any]]) -> None:
        self._active_synergies = dict(active_synergies) if isinstance(active_synergies, dict) else {}

    def derive_main_bond(self, field_units: Optional[Sequence[Any]] = None, bench_units: Optional[Sequence[Any]] = None) -> str:
        return SynergyAndRoleRules.derive_main_bond(self, field_units=field_units, bench_units=bench_units, settings=GLOBAL_SETTINGS)

    def get_active_support_bonds(self) -> Tuple[str, ...]: return SynergyAndRoleRules.get_active_support_bonds(self)

    def derive_support_bonds(self, field_characters: Sequence[Any] = (), bench_characters: Sequence[Any] = (),
                             auto_commit: bool = True) -> List[str]:
        return SynergyAndRoleRules.derive_support_bonds(
            self, field_characters=field_characters, bench_characters=bench_characters, auto_commit=auto_commit)

    def roll_secondary_bond(self, field_characters: Sequence[Any] = (), auto_commit: bool = True) -> List[str]:
        return SynergyAndRoleRules.roll_secondary_bond(self, field_characters=field_characters, auto_commit=auto_commit)

    @staticmethod
    def calculate_interest_tier(gold: int, interest_cap: int = 50) -> int:
        cap_tiers = max(0, int(interest_cap) // 10)
        return max(0, min(cap_tiers, int(gold) // 10))

    def get_interest_tier(self, gold: int) -> int:
        return self.calculate_interest_tier(gold, interest_cap=self.get_effective_interest_cap())

    def _override_first(self, ov_attr: str, rm_attr: str, default: Any) -> Any:
        for _obj, _attr in ((self.special_overrides, ov_attr), (self.runtime_modifiers, rm_attr)):
            _val = getattr(_obj, _attr, None) if _obj is not None else None
            if _val is not None: return max(0, int(_val))
        return default

    def get_effective_interest_cap(self) -> int:
        return self._override_first("interest_cap_override", "interest_cap", 50)

    def get_effective_gold_floor(self) -> Optional[int]:
        return self._override_first("gold_floor_override", "min_spend_gold_floor", None)

    def get_effective_reroll_cost(self) -> int:
        return self._override_first("reroll_cost_override", "reroll_cost_effective", 2)

    def get_effective_buy_exp_mult(self) -> float:
        mult = 1.0
        rm_val = getattr(self.runtime_modifiers, "buy_exp_weight_mult", None)
        if rm_val is not None: mult *= float(rm_val)
        ov_val = getattr(self.special_overrides, "buy_exp_weight_mult", None)
        if ov_val is not None: mult *= float(ov_val)
        return max(0.0, float(mult))

    def get_effective_roll_weight_mult(self) -> float:
        amr = self.active_match_rules
        if amr is not None and getattr(amr, "roll_weight_mult", None) is not None:
            try: return max(0.0, float(amr.roll_weight_mult))
            except (TypeError, ValueError): pass
        return 1.0

    def _role_override_hit(self, raw_name: str, std_name: Optional[str], coach_set: Set[str], ov_attr: str) -> bool:
        s_raw = str(raw_name or "").strip()
        s_std = std_name if std_name is not None else (self.resolve_role_name(s_raw) or s_raw)
        if coach_set and (s_raw in coach_set or (bool(s_std) and s_std in coach_set)): return True
        ov = self.special_overrides
        if ov is None: return False
        vals = getattr(ov, ov_attr, None) or ()
        if not vals: return False
        return (s_raw in vals) or (bool(s_std) and s_std in vals)

    def _is_role_forbidden_override(self, raw_name: str, std_name: Optional[str] = None) -> bool:
        return self._role_override_hit(raw_name, std_name, self.coach_forbidden_roles, "forbidden_roles")

    def _is_role_preferred_override(self, raw_name: str, std_name: Optional[str] = None) -> bool:
        return self._role_override_hit(raw_name, std_name, self.coach_preferred_roles, "preferred_roles")

    def get_effective_bond_weight(self, bond_name: str) -> float:
        return SynergyAndRoleRules.get_effective_bond_weight(self, bond_name, settings=GLOBAL_SETTINGS)

    def get_character_role_types(self, role_name: str) -> Tuple[str, ...]:
        return SynergyAndRoleRules.get_character_role_types(self, role_name)

    def get_missing_lineup_role_types(self, units: Sequence[Any]) -> Tuple[str, ...]:
        return SynergyAndRoleRules.get_missing_lineup_role_types(self, units, settings=GLOBAL_SETTINGS)

    def get_bond_types(self, bond_name: str) -> Tuple[str, ...]: return SynergyAndRoleRules.get_bond_types(self, bond_name)
    def is_trap_bond(self, bond_name: str) -> bool: return SynergyAndRoleRules.is_trap_bond(self, bond_name)
    def get_offensive_bonds(self) -> List[str]: return SynergyAndRoleRules.get_offensive_bonds(self, settings=GLOBAL_SETTINGS)

    def get_overlapping_support_bonds(self, main_bond: Optional[str] = None) -> List[str]:
        return SynergyAndRoleRules.get_overlapping_support_bonds(self, main_bond=main_bond)

    def derive_support_bond(self, field_characters: Sequence[Any] = (), auto_commit: bool = True) -> str:
        return SynergyAndRoleRules.derive_support_bond(self, field_characters=field_characters, auto_commit=auto_commit)

    def get_main_bond_carries(self, bond_name: Optional[str] = None) -> Tuple[str, ...]:
        return SynergyAndRoleRules.get_main_bond_carries(self, bond_name=bond_name, settings=GLOBAL_SETTINGS)

    def is_main_bond_carry(self, role_name: str) -> bool:
        return SynergyAndRoleRules.is_main_bond_carry(self, role_name, settings=GLOBAL_SETTINGS)

    def _get_main_bond_roles_cached(self, bond_name: Optional[str] = None) -> Tuple[str, ...]:
        """按主羁绊缓存其核心主 C 列表，避免高频决策路径重复推导（写缓存持引擎缓存锁）。"""
        bond = str(bond_name if bond_name is not None else self.main_bond or "").strip()
        if not bond: return ()
        cached = self._main_bond_roles_cache.get(bond)
        if cached is not None: return cached
        try: roles = tuple(self.get_main_bond_carries(bond))
        except Exception: roles = ()
        with self._cache_lock:
            if len(self._main_bond_roles_cache) >= 32: self._main_bond_roles_cache.clear()
            self._main_bond_roles_cache[bond] = roles
        return roles

    def get_locked_primary_carry(self) -> str:
        """返回本局唯一指定主 C（未锁定时为空串）。"""
        try: return str(self.lineup_commitment.get_locked_primary_carry() or "").strip()
        except Exception: return ""

    def is_locked_primary_carry(self, role_name: str) -> bool:
        """判断角色是否为本局唯一指定主 C。"""
        primary = self.get_locked_primary_carry()
        if not primary: return False
        raw = str(role_name or "").strip()
        if not raw or raw == "empty": return False
        resolved = self.resolve_role_name(raw) or raw
        if resolved == primary or raw == primary: return True
        key = _normalize_name_key(resolved)
        return bool(key) and key == _normalize_name_key(primary)

    def get_core_lineup_roles(self, main_bond_roles: Optional[Iterable[str]] = None,
                              wishlist_roles: Optional[Iterable[str]] = None) -> Set[str]:
        """返回目标核心阵容角色集合（终局核心 + 当前阶段 + 唯一主 C + 主羁绊角色 + 心愿单）。"""
        if main_bond_roles is None: main_bond_roles = self._get_main_bond_roles_cached()
        if wishlist_roles is None: wishlist_roles = set(self.client_override_characters or ())
        try: return self.lineup_commitment.get_core_lineup_roles(main_bond_roles, wishlist_roles)
        except Exception: return set()

    def is_unrelated_external_carry(self, role_name: str) -> bool:
        """判断角色是否为「与唯一主 C 毫无羁绊关联的外部纯主 C」。"""
        raw = str(role_name or "").strip()
        if not raw or raw == "empty": return False
        primary = self.get_locked_primary_carry()
        if not primary or self.is_locked_primary_carry(raw): return False
        resolved = self.resolve_role_name(raw) or raw
        try: role_types = tuple(self.get_character_role_types(resolved) or ())
        except Exception: role_types = ()
        if "主c" not in role_types: return False
        try:
            role_bonds = self._get_effective_role_bonds(resolved, raw_input=raw)
            primary_bonds = self._get_effective_role_bonds(primary)
        except Exception:
            role_bonds, primary_bonds = [], []
        return bool(self.lineup_commitment.is_unrelated_external_carry(
            resolved, is_carry_role=True, role_bonds=role_bonds, primary_carry_bonds=primary_bonds,
            main_bond=self.main_bond or self.lineup_commitment.get_locked_main_bond(),
            core_roles=self.get_core_lineup_roles()))

    def get_lineup_commitment_inertia(self, guide_id: str, stage_plane: int = 1) -> float:
        """返回攻略在当前位面的锁定惯性加分（未锁定或非锁定/兄弟攻略时为 0.0）。"""
        try: return float(self.lineup_commitment.inertia_bonus(guide_id, stage_plane))
        except Exception: return 0.0

    def get_lineup_commitment_snapshot(self) -> Dict[str, Any]:
        """返回只读锁定快照（供 Web 面板与其他节点查询，绝不暴露可变引用）。"""
        try: snapshot = dict(self.lineup_commitment.snapshot())
        except Exception: snapshot = {}
        snapshot["core_lineup_roles"] = sorted(self.get_core_lineup_roles())
        snapshot["locked_primary_carry"] = self.get_locked_primary_carry()
        snapshot["main_bond"] = str(self.main_bond or "")
        return snapshot

    def enable_lineup_model(self, *, model_path: Optional[Any] = None, meta_path: Optional[Any] = None,
                            guides_path: Optional[Any] = None, max_pos_bonus: Optional[float] = None,
                            max_neg_penalty: Optional[float] = None) -> bool:
        """按需挂载轻量 ONNX 阵容推理打分器；模型不存在或校验不通过时安全保持回退。"""
        try:
            from core.decision.lineup_model_scorer import LineupModelScorer
            scorer = LineupModelScorer(
                policy_engine=self, model_path=model_path, meta_path=meta_path, guides_path=guides_path,
                max_pos_bonus=float(GLOBAL_SETTINGS.bench.lineup_model_max_bonus if max_pos_bonus is None else max_pos_bonus),
                max_neg_penalty=float(GLOBAL_SETTINGS.bench.lineup_model_max_penalty if max_neg_penalty is None else max_neg_penalty),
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
            std_name, base_bonds=self.get_character_bonds(std_name),
            empowered_synergy_roles=self._empowered_synergy_roles,
            raw_input=raw_input or str(role_name or "").strip(), resolve_role_fn=self.resolve_role_name)

    def calculate_role_score(self, role_name: str) -> float:
        return SynergyAndRoleRules.calculate_role_score(self, role_name, settings=GLOBAL_SETTINGS)

    def apply_runtime_modifiers(self, modifiers: Any) -> None:
        self.runtime_modifiers = modifiers
        if modifiers is not None and self.tempo_mode == "auto":
            mod_tempo = getattr(modifiers, "tempo_mode", None)
            if mod_tempo: self.tempo_mode = str(mod_tempo).strip() or "auto"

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

    def _apply_reforge_rules(self, **kwargs: Any) -> None:
        if hasattr(self.reforge_engine, "set_rule_overrides"): self.reforge_engine.set_rule_overrides(**kwargs)

    def apply_active_match_rules(self, active_rules: Any) -> None:
        """接收统一规则总线编译的 ActiveMatchRules 不可变快照并下发至关联引擎。"""
        self.active_match_rules = active_rules
        if active_rules is None:
            self.special_overrides = None
            self._apply_reforge_rules()
            return
        ov_patch = getattr(active_rules, "override_patch", None)
        if ov_patch is not None: self.apply_special_overrides(ov_patch)
        else: self.special_overrides = None
        self._apply_reforge_rules(
            locked_equip_roles=getattr(active_rules, "locked_equip_roles", ()),
            undroppable_items=getattr(active_rules, "undroppable_items", ()),
        )

    def sync_empowered_synergy_roles(self, empowered: Optional[Dict[str, Iterable[str]]]) -> None:
        cleaned: Dict[str, Set[str]] = {}
        for b_name, roles in (empowered or {}).items() if isinstance(empowered, dict) else ():
            b = str(b_name or "").strip()
            rset = {str(r).strip() for r in roles or () if str(r).strip()}
            if b and rset: cleaned[b] = rset
        self._empowered_synergy_roles = cleaned

    @contextmanager
    def sell_evaluation_scope(self) -> Iterator[None]:
        """标记「出售/淘汰评估」作用域（D6）：作用域内账号练度乘区一律不参与。"""
        self._sell_eval_depth = int(getattr(self, "_sell_eval_depth", 0) or 0) + 1
        try:
            yield
        finally:
            self._sell_eval_depth = max(0, int(getattr(self, "_sell_eval_depth", 1) or 1) - 1)

    def is_sell_evaluation_active(self) -> bool:
        """当前是否处于出售/淘汰评估作用域内。"""
        return int(getattr(self, "_sell_eval_depth", 0) or 0) > 0

    def _score_role_effective(self, role_name: str, stage: str = "mid", *, for_sell: bool = False) -> float:
        return SynergyAndRoleRules.evaluate_unified_role_score(
            self, role_name, stage=stage, settings=GLOBAL_SETTINGS,
            for_sell=bool(for_sell) or self.is_sell_evaluation_active())

    def evaluate_role_sell_score(self, role_name: str, stage: str = "mid") -> float:
        """卖出/淘汰专用评分（强制 for_sell=True，账号练度乘区不参与）。"""
        return self._score_role_effective(role_name, stage=stage, for_sell=True)

    def set_account_profile(self, profile: Any) -> None:
        self.account_profile = profile
        if profile is not None: self.enable_account_profile = True

    def set_tempo_mode(self, tempo_mode: str) -> None:
        self.tempo_mode = str(tempo_mode or "auto").strip() or "auto"

    @property
    def tempo_tag(self) -> str: return self.tempo_mode

    @tempo_tag.setter
    def tempo_tag(self, value: str) -> None: self.set_tempo_mode(value)

    def set_high_cost_support_roles(self, roles: Iterable[str]) -> None:
        cleaned: Set[str] = set()
        for r in roles or ():
            s = str(r).strip()
            if s: cleaned.add(s)
        self.high_cost_support_roles = cleaned

    def is_designated_high_cost_support(self, role_name: str) -> bool:
        return SynergyAndRoleRules.is_designated_high_cost_support(self, role_name, settings=GLOBAL_SETTINGS)

    def evaluate_personalized_role_score(self, role_name: str, stage: str = "mid", is_transition_carry: bool = False,
                                         *, for_sell: bool = False) -> float:
        """买入/卖出统一个性化评分入口（D6）：for_sell 或评估作用域内账号乘区不参与。"""
        return SynergyAndRoleRules.evaluate_personalized_role_score(
            self, role_name, stage=stage, is_transition_carry=is_transition_carry,
            settings=GLOBAL_SETTINGS, for_sell=bool(for_sell) or self.is_sell_evaluation_active())

    def is_qualified_support(self, role_name: str) -> bool:
        return SynergyAndRoleRules.is_qualified_support(self, role_name, settings=GLOBAL_SETTINGS)

    def get_protected_support_names(self, field_units: Sequence[Any], bench_units: Sequence[Any]) -> Set[str]:
        return SynergyAndRoleRules.get_protected_support_names(self, field_units, bench_units)

    def get_character_bonds(self, name: str) -> List[str]:
        name = self.resolve_role_name(name)
        return list(self._char_bonds.get(name, [])) if name else []

    def get_role_position_type(self, role_name: str) -> str:
        return SynergyAndRoleRules.get_role_position_type(self, role_name)

    def is_front_row_role(self, role_name: str, front_row_has_vacancy: bool = True, *, primary_carry: Optional[str] = None) -> bool:
        pos_type = self.get_role_position_type(role_name)
        if pos_type == "前排": return True
        if pos_type == "后排": return False
        if primary_carry:
            std_r = self.resolve_role_name(role_name) or str(role_name or "").strip()
            std_pc = self.resolve_role_name(primary_carry) or str(primary_carry or "").strip()
            if std_r and std_pc and std_r != std_pc:
                req = self.get_missing_lineup_role_types(()) if hasattr(self, "get_missing_lineup_role_types") else ()
                rtypes = set(self.get_character_role_types(std_r)) if hasattr(self, "get_character_role_types") else set()
                if len(req) >= 3 and req[0] in rtypes and req[1] not in rtypes and req[2] not in rtypes: return False
        return bool(front_row_has_vacancy)

    def _resolve_interest_cap_override_arg(self) -> Optional[int]:
        ov = self.special_overrides
        if ov is not None and getattr(ov, "interest_cap_override", None) is not None: return self.get_effective_interest_cap()
        if self.runtime_modifiers is not None: return self.get_effective_interest_cap()
        return None

    def get_spend_willingness(self, gold: int, field_units: Optional[Sequence[Any]] = None, *, extra_weight: float = 0.0,
                              weight_multiplier: float = 1.0, min_gold_override: Optional[int] = None,
                              interest_cap_override: Optional[int] = None, hp: Optional[int] = None, stage: Optional[str] = None,
                              max_pop: Optional[int] = None, intent: str = "roll",
                              stage_schedule: Optional[Dict[str, Any]] = None) -> float:
        return SynergyAndRoleRules.get_spend_willingness(
            self, gold, field_units=field_units, extra_weight=extra_weight, weight_multiplier=weight_multiplier,
            min_gold_override=min_gold_override, interest_cap_override=interest_cap_override, hp=hp, stage=stage,
            max_pop=max_pop, intent=intent, stage_schedule=stage_schedule)

    def check_gold_intention(self, gold: int, field_units: Optional[Sequence[Any]] = None, *, extra_weight: float = 0.0,
                             weight_multiplier: float = 1.0, min_gold_override: Optional[int] = None,
                             interest_cap_override: Optional[int] = None, hp: Optional[int] = None, stage: Optional[str] = None,
                             max_pop: Optional[int] = None, intent: str = "roll",
                             stage_schedule: Optional[Dict[str, Any]] = None) -> bool:
        return SynergyAndRoleRules.check_gold_intention(
            self, gold, field_units=field_units, extra_weight=extra_weight, weight_multiplier=weight_multiplier,
            min_gold_override=min_gold_override, interest_cap_override=interest_cap_override, hp=hp, stage=stage,
            max_pop=max_pop, intent=intent, stage_schedule=stage_schedule)

    def plan_shop_decision(self, bench_units: Optional[Sequence[Any]] = None, gold: int = 0,
                           shop_cards: Optional[Sequence[Any]] = None, field_units: Optional[Sequence[Any]] = None,
                           current_gold: Optional[int] = None, current_pop: Optional[int] = None, max_pop: Optional[int] = None,
                           ctx: Optional[Any] = None, round_num: Optional[int] = None,
                           *args: Any, **kwargs: Any) -> Dict[str, Any]:
        return ShopRules.plan_shop_decision(
            self, bench_units=bench_units, gold=gold, shop_cards=shop_cards, field_units=field_units,
            current_gold=current_gold, current_pop=current_pop, max_pop=max_pop, ctx=ctx, round_num=round_num,
            settings=GLOBAL_SETTINGS, *args, **kwargs)

    def get_character_cost(self, role_name: str) -> int:
        if not role_name: return 0
        resolved = self.resolve_role_name(role_name) or str(role_name).strip()
        return int(self._char_costs.get(resolved, 0) or 0)

    def _score_supply_item(self, item_det: Dict[str, Any], eq_mgr: Any,
                           field_optimal_advs: List[Tuple[str, List[str]]]) -> Tuple[float, str, bool]:
        return SupplyRules.score_supply_item(self, item_det, eq_mgr, field_optimal_advs)

    def plan_supply_decision(self, ctx: Any, field_units: Optional[Sequence[Any]] = None,
                             bench_units: Optional[Sequence[Any]] = None, has_refreshed: bool = False, *,
                             equipment_mgr: Optional[Any] = None, role_refresh_threshold: float = 150.0,
                             item_score_weight: float = 1.0) -> Dict[str, Any]:
        return SupplyRules.plan_supply_decision(
            self, ctx, field_units=field_units, bench_units=bench_units, has_refreshed=has_refreshed,
            equipment_mgr=equipment_mgr, role_refresh_threshold=role_refresh_threshold,
            item_score_weight=item_score_weight)

    def is_bench_full(self, ledger_or_bench: Any) -> bool:
        return CombatBidRules.is_bench_full(self, ledger_or_bench, settings=GLOBAL_SETTINGS)

    def get_eviction_candidate(self, ledger_or_bench: Any, *args: Any, **kwargs: Any) -> Optional[Any]:
        """选取「出售/淘汰」目标：整段评估置于 sell_evaluation_scope，账号练度乘区绝不参与（D6）。"""
        with self.sell_evaluation_scope():
            return CombatBidRules.get_eviction_candidate(self, ledger_or_bench, settings=GLOBAL_SETTINGS, *args, **kwargs)

    def evaluate_combat_action_bidding(self, ledger: BoardLedger, ctx: Any, equipment_mgr: Optional[Any] = None) -> Dict[str, Any]:
        return CombatBidRules.evaluate_combat_action_bidding(self, ledger, ctx, equipment_mgr=equipment_mgr, settings=GLOBAL_SETTINGS)


__all__ = [
    "CurrencyWarPolicyEngine",
]
