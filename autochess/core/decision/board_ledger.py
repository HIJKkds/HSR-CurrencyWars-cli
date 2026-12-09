# -*- coding: utf-8 -*-
"""core/decision/board_ledger.py - 棋盘全息槽位台账与状态一致性托管门面 (RLock 线程安全)."""
from __future__ import annotations

import logging; import math; import threading; import time; from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

from core.decision.mechanics.ledger_models import (
    BenchSlotState, DiscrepancyArbiter, FieldSlotState, ItemSlotState, SlotContainer,
    SpecialEntityTrait, StarLevel, count_effective_population,
    extract_name_and_center as _extract_name_and_center, is_special_role,
    match_slot_by_pos as _match_slot_by_pos, new_instance_id as _new_instance_id,
)
from core.decision.mechanics.ledger_snapshot import LedgerSnapshotSerializer; from core.decision.mechanics.ledger_sync import LedgerPerceptionSyncer
from core.decision.mechanics.traits import get_trait_registry; from core.settings import GLOBAL_SETTINGS

logger = logging.getLogger("BoardLedger")

# 同角色/同槽位连续卖牌防抖窗口：防止「中文名卖一次、拼音别名再卖一次」的重复出售
SELL_DUPLICATE_GUARD_S = 6.0
# 乐观买牌占位保护窗口（秒）：买牌动画落地前的短暂保护，避免同帧重复购买
OPTIMISTIC_BUY_HOLD_S = 1.0

def _wall_deadline(hold_s: float) -> float: """wall-clock 发布时间戳：ledger_sync 与战斗前新鲜度检查都按 time.time() 比较。"""; return time.time() + max(0.0, float(hold_s))

def _clock() -> float: """台账统一单调时钟，免受 NTP / 时区 / 手动改表跳变影响。"""; return time.monotonic()

def _is_aha_role(role_name: str) -> bool: return is_special_role(role_name)

def get_twin_unit_groups() -> Tuple[Tuple[str, ...], ...]: return get_trait_registry().get_twin_unit_groups()

TWIN_UNIT_GROUPS: Tuple[Tuple[str, ...], ...] = get_twin_unit_groups()

def _star_of(slot: Any) -> int: """槽位星级，缺失或 None 时按 1 处理。"""; star = getattr(slot, "star", 1); return int(1 if star is None else star)

def _vacate(slot: Any, *, star: bool = True, tier: bool = True) -> None:
    """清空槽位占用（卖牌 / 上阵来源 / 合成消耗三条路径共用）。"""; slot.role_name, slot.is_occupied = "", False
    if star: slot.star = 1
    if tier: slot.special_tier = 1
    slot.equipped_items, slot.instance_id, slot.is_special_entity = [], "", False

def _slot_tuple(slot: Any, role_name: str) -> Tuple[Any, ...]:
    """捕获槽位完整可迁移状态（场上换位的一次性快照）。"""
    return (role_name, bool(slot.is_occupied), _star_of(slot),
            list(getattr(slot, "equipped_items", []) or []), bool(getattr(slot, "is_placeholder", False)),
            getattr(slot, "instance_id", ""), bool(getattr(slot, "is_special_entity", False)),
            int(getattr(slot, "special_tier", 1) or 1))

def _load_slot_tuple(slot: Any, state: Tuple[Any, ...]) -> None:
    slot.role_name, slot.is_occupied = state[0], state[1]; slot.star, slot.equipped_items, slot.is_placeholder = state[2], state[3], state[4]
    slot.instance_id, slot.is_special_entity, slot.special_tier = state[5], state[6], state[7]

class BoardLedger:
    """内存棋盘台账：战场 / 备战席 / 背包 / 人口金币，写操作统一由 RLock 保护。"""
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._lock = threading.RLock(); self.field_slots, self.bench_slots, self.item_slots = SlotContainer(), SlotContainer(), SlotContainer(); self.unassigned_items: List[ItemSlotState] = []
        self.current_gold, self.current_pop, self.max_capacity = 0, 0, 5; self._max_capacity_observed = False; self.round_shop_opened, self.underpop_shop_reopens = False, 0
        self.last_shop_exit_gold: int = -1; self.model_shop_reopens: int = 0
        self.shop_visited_stages: Set[str] = set(); self.last_shop_visited_stage = ""
        self.last_known_stage = ""  # 最近一次已迁移到的真实阶段码（on_stage_advanced 幂等判定）
        self.last_shop_open_ts = 0.0; self.last_combat_started_stage, self.last_combat_started_ts = "", 0.0; self.round_num = 1; self.policy_engine = kwargs.get("policy_engine", None)
        self.equipment_mgr = kwargs.get("equipment_mgr", None); self.max_bench_capacity = int(GLOBAL_SETTINGS.bench.default_capacity); self._bench_miss_frames = 0
        self.blocked_deploy_roles: Set[str] = set(); self.rule_unit_pop_costs: Dict[str, int] = {}; self.rule_locked_bench_roles: Set[str] = set(); self.rule_blocked_deploy_roles: Set[str] = set()
        self._last_deploy_attempt: Optional[Tuple[str, Tuple[int, int], Tuple[int, int], str, bool]] = None; self.shop_open_attempts, self.needs_recheck_before_battle = 0, False
        self._optimistic_buy_until = 0.0; self._combat_dispatched_in_round = False
        self._train_shop_close_streak = 0  # 列车商店弹窗「专用关闭」策略轮换水位
        self._settlement_advanced_in_round = False
        # 最近卖牌尝试：(角色标准名, 槽位网格, 时间戳, 原始名)；用于同卡重复出售防抖
        self._recent_sell_attempts: List[Tuple[str, Tuple[int, int], float, str]] = []; self.aha_present, self.aha_tier = False, 4; self.aha_props_inventory: List[str] = []
        self.empowered_synergy_roles: Dict[str, Set[str]] = {}; self._listeners: List[Any] = []; self.arbiter = DiscrepancyArbiter(k_consecutive=3, conf_thresh=0.85)
        self._syncer, self._serializer = LedgerPerceptionSyncer(), LedgerSnapshotSerializer()
    def set_rule_overrides(self, *, unit_pop_costs: Optional[Dict[str, int]] = None, locked_bench_roles: Optional[Sequence[str]] = None, blocked_deploy_roles: Optional[Sequence[str]] = None) -> None:
        """同步统一规则总线的人口占用、备战席禁卖与禁上阵角色覆盖（零硬编码规则名）。"""
        with self._lock:
            self.rule_unit_pop_costs = {str(k).strip(): max(1, int(v)) for k, v in (unit_pop_costs or {}).items() if str(k).strip()}
            self.rule_locked_bench_roles = {str(r).strip() for r in (locked_bench_roles or ()) if str(r).strip()}
            self.rule_blocked_deploy_roles = {str(r).strip() for r in (blocked_deploy_roles or ()) if str(r).strip()}
            if self.field_slots: self.current_pop = count_effective_population(self.field_slots, unit_pop_costs=self.rule_unit_pop_costs)
    def record_temporary_bond(self, role_name: str, bond_name: str) -> None:
        """记录局内事件赋予某角色的额外临时羁绊（如巡海游侠赋能），并即时触发台账同步"""; r, b = str(role_name or "").strip(), str(bond_name or "").strip()
        if not r or not b: return
        with self._lock:
            roles_set = self.empowered_synergy_roles.setdefault(b, set())
            if r in roles_set: return
            roles_set.add(r); self._notify_board_changed()
    def get_temporary_bond_roles(self, bond_name: str) -> Set[str]:
        with self._lock:
            return set(self.empowered_synergy_roles.get(str(bond_name or "").strip(), set()))
    def get_empowered_synergy_roles(self) -> Dict[str, Set[str]]:
        with self._lock:
            return {b: set(roles) for b, roles in self.empowered_synergy_roles.items() if roles}
    def get_roles_with_item_keyword(self, keywords: Sequence[str]) -> Set[str]:
        """查询当前场上与备战席中，装备栏佩戴了包含指定关键词装备的角色集合"""; kws = [str(k).strip() for k in (keywords or []) if str(k).strip()]; matched: Set[str] = set()
        if not kws: return matched
        with self._lock:
            for s in list(self.field_slots) + list(self.bench_slots):
                if not getattr(s, "is_occupied", False): continue
                r_name = str(getattr(s, "role_name", "") or "").strip()
                if not r_name or r_name.lower() in ("empty", "空", "unknown"): continue
                if any(kw in str(it or "").strip() for it in getattr(s, "equipped_items", []) or [] for kw in kws): matched.add(r_name)
        return matched
    def get_front_row_roles(self, exclude_roles: Optional[Sequence[str]] = None) -> List[str]:
        """获取当前局内记录的场上前排角色名列表（可排除特定角色）"""; excl = {str(x).strip() for x in (exclude_roles or []) if str(x).strip()}; roles: List[str] = []
        with self._lock:
            for s in self.field_slots:
                if not getattr(s, "is_occupied", False) or getattr(s, "is_placeholder", False): continue
                row = str(getattr(s, "row", "") or "").strip(); r_name = str(getattr(s, "role_name", "") or "").strip()
                if (row and row != "前排") or not r_name or r_name.lower() in ("empty", "空", "unknown") or r_name in excl: continue
                if r_name not in roles: roles.append(r_name)
        return roles
    def register_listener(self, callback: Any) -> None:
        with self._lock:
            if callback not in self._listeners: self._listeners.append(callback)
    def unregister_listener(self, callback: Any) -> None:
        with self._lock:
            if callback in self._listeners: self._listeners.remove(callback)
    @staticmethod
    def _sell_guard_grid(center: Any) -> Tuple[int, int]:
        try:
            return (int(center[0]) // 40, int(center[1]) // 40)
        except (TypeError, ValueError, IndexError):
            return (0, 0)
    def _canonical_role_for_guard(self, role_name: Any) -> str:
        raw = str(role_name or "").strip()
        if not raw: return ""
        pe = getattr(self, "policy_engine", None); resolver = getattr(pe, "resolve_role_name", None) if pe is not None else None
        if callable(resolver):
            try:
                resolved = str(resolver(raw) or "").strip()
                if resolved: return resolved
            except Exception:
                pass
        return raw
    def mark_sell_attempt(self, role_name: Any, center: Any, *, ts: Optional[float] = None) -> None:
        """记录一次卖牌尝试（供同卡重复出售防抖）。"""; canon, grid = self._canonical_role_for_guard(role_name), self._sell_guard_grid(center); now = float(ts if ts is not None else _clock())
        with self._lock:
            self._recent_sell_attempts.append((canon, grid, now, str(role_name or "")))
            if len(self._recent_sell_attempts) > 32: self._recent_sell_attempts = self._recent_sell_attempts[-32:]
    def is_sell_blocked(self, role_name: Any, center: Any, *, ts: Optional[float] = None, cooldown_s: float = SELL_DUPLICATE_GUARD_S) -> bool:
        """同一张卡（标准名 + 槽位网格）在冷却窗口内是否已尝试出售过。"""; canon, grid = self._canonical_role_for_guard(role_name), self._sell_guard_grid(center); now = float(ts if ts is not None else _clock())
        window = max(0.0, float(cooldown_s))
        with self._lock:
            for c_name, c_grid, c_ts, _raw in self._recent_sell_attempts:
                if (now - c_ts) > window or c_grid != grid: continue
                if c_name and canon:
                    if c_name == canon: return True
                else:
                    return True  # 角色名未知时退化为位置防抖
        return False
    def clear_sell_attempts(self) -> None:
        with self._lock:
            self._recent_sell_attempts.clear()
    def _notify_board_changed(self) -> None:
        try:
            from core.state_machine.match_state import GLOBAL_MATCH_STATE

            GLOBAL_MATCH_STATE.sync_from_ledger(self, equipment_mgr=getattr(self, "equipment_mgr", None))
        except Exception:
            pass
        snapshot = list(self.field_slots)
        for cb in list(self._listeners):
            try:
                cb(snapshot)
            except Exception:
                pass
    def get_total_team_stars(self) -> int:
        """计算场上除特殊实体外所有常规角色的总星级数"""
        with self._lock:
            return sum(max(1, int(c.star)) for c in self.field_slots if c.is_occupied and c.role_name and not c.is_special_entity and not c.is_placeholder and not _is_aha_role(c.role_name))
    def get_role_star_count(self, role_name: str) -> Dict[int, int]:
        """统计全盘 (战场+备战席) 该角色的各星级实例数量"""
        with self._lock:
            counts = {1: 0, 2: 0, 3: 0}
            for s in list(self.field_slots) + list(self.bench_slots):
                if s.is_occupied and s.role_name == role_name:
                    st = int(getattr(s, "star", 1) or 1)
                    if st in counts: counts[st] += 1
            return counts
    def _refresh_aha_state(self) -> None:
        """按全队总星级刷新含升费机制角色（如星神★阿哈）的位阶形态，其余完全按普通角色处理"""; reg = get_trait_registry()
        with self._lock:
            slots = list(self.field_slots) + list(self.bench_slots)
            def _upgrading(slot: Any) -> bool:
                if not getattr(slot, "is_occupied", False): return False
                spec = reg.get_trait(getattr(slot, "role_name", "")); return bool(spec is not None and spec.tier_thresholds)

            targets = [s for s in slots if _upgrading(s)]; aha_role_name = str(getattr(targets[0], "role_name", "") or "").strip() if targets else ""; self.aha_present = bool(aha_role_name)
            if not aha_role_name: return
            new_tier = SpecialEntityTrait.calculate_tier(self.get_total_team_stars(), role_name=aha_role_name); self.aha_tier = new_tier
            for s in targets: s.special_tier = new_tier
    def invalidate(self) -> None:
        """使当前跨帧瞬态缓存与占位记忆失效，强制下一感知帧重建精确台账"""
        with self._lock:
            self._bench_miss_frames, self._optimistic_buy_until = 0, 0.0; self._last_deploy_attempt = None; self._combat_dispatched_in_round = False; self.blocked_deploy_roles.clear()
            self.needs_recheck_before_battle = True; self.arbiter.clear(); self._notify_board_changed()
    def mark_shop_visited(self, stage: str = "") -> None:
        """明确记录当前回合（及对应真实阶段码）已经看过商店，防止同回合反复点击金币重进商店。"""; clean_stage = str(stage or "").strip()
        with self._lock:
            self.round_shop_opened, self.shop_open_attempts = True, 0
            if clean_stage: self.shop_visited_stages.add(clean_stage); self.last_shop_visited_stage = clean_stage
    def has_visited_shop_in_stage(self, stage: str = "") -> bool:
        """只读判断当前回合或当前真实阶段码是否已经看过商店（绝不改写状态）。"""; clean_stage = str(stage or "").strip()
        with self._lock:
            if clean_stage and clean_stage in self.shop_visited_stages: return True
            if not self.round_shop_opened: return False
            if clean_stage and self.last_shop_visited_stage and clean_stage != self.last_shop_visited_stage:
                return False  # 真实阶段码已推进：本阶段尚未看过商店（只读返回，不改写状态）
            return True
    def on_stage_advanced(self, stage: str = "") -> bool:
        """显式阶段迁移：真实阶段码推进时重置商店访问状态，返回是否发生了迁移。"""; clean_stage = str(stage or "").strip()
        with self._lock:
            if not clean_stage or clean_stage == self.last_known_stage: return False
            self.last_known_stage = clean_stage
            if not self.last_shop_visited_stage or clean_stage == self.last_shop_visited_stage: return False
            self.round_shop_opened, self.shop_open_attempts, self.underpop_shop_reopens = False, 0, 0; self.last_shop_exit_gold = -1; self.model_shop_reopens = 0; return True
    def record_shop_open_click(self) -> None:
        """记录一次点击金币展开商店的时间戳（用于动画防抖冷却，避免连点开→关）。"""
        with self._lock:
            self.last_shop_open_ts = _clock()
    def record_combat_started(self, stage: str = "") -> None:
        """记录点击出战时的真实阶段码与时间戳，防止出战动画期间同阶段抢跑再开商店。"""; clean_stage = str(stage or "").strip()
        with self._lock:
            self.last_combat_started_ts = _clock()
            if clean_stage: self.last_combat_started_stage = clean_stage; self.shop_visited_stages.add(clean_stage); self.last_shop_visited_stage = clean_stage
    def start_new_round(self) -> None:
        """回合更替状态重置：重置商店展开标志、清空上阵弹回黑名单与乐观买卡时间戳"""
        with self._lock:
            self.round_shop_opened, self.underpop_shop_reopens = False, 0; self.last_shop_exit_gold = -1; self.model_shop_reopens = 0; self.round_num += 1; self.blocked_deploy_roles.clear(); self._last_deploy_attempt = None
            self.shop_open_attempts, self.needs_recheck_before_battle = 0, False; self._bench_miss_frames, self._optimistic_buy_until = 0, 0.0; self._combat_dispatched_in_round = False
    def advance_round_on_combat(self) -> bool:
        """点击出战时的幂等回合推进门禁：防止动画延迟同回合重复累加或与战后结算双重累加"""
        with self._lock:
            if self._combat_dispatched_in_round: return False
            self.start_new_round(); self._combat_dispatched_in_round = True; self._settlement_advanced_in_round = False; return True
    def on_settlement_confirmed(self) -> bool:
        """战后结算点击确认时的幂等门禁"""
        with self._lock:
            self.last_combat_started_ts = 0.0
            if self._combat_dispatched_in_round: self._combat_dispatched_in_round = False; self._settlement_advanced_in_round = True; return False
            if self._settlement_advanced_in_round: return False
            self.start_new_round(); self._settlement_advanced_in_round = True; return True
    def _write_slot(self, cls: Any, container: SlotContainer, slot_id: int, role_name: str, star: int, is_occupied: bool, kwargs: Dict[str, Any], *, row: Optional[str] = None,
                    equipped_items: Optional[List[str]] = None, box: Optional[List[int]] = None,
                    center: Optional[Tuple[int, int]] = None) -> None:
        """战场 / 备战席槽位写入的唯一实现（实例 ID 继承 + 特殊实体规范化）。"""
        with self._lock:
            slot = container.get_by_id(slot_id)
            if slot is None: slot = cls(slot_id=slot_id); container.append(slot)
            prev_role = slot.role_name; slot.role_name, slot.star, slot.is_occupied = role_name, star, is_occupied
            if row is not None: slot.row = row
            if is_occupied and role_name:
                if not slot.instance_id or prev_role != role_name: slot.instance_id = str(kwargs.get("instance_id") or _new_instance_id(role_name))
                if _is_aha_role(role_name) or kwargs.get("is_special_entity"):
                    slot.is_special_entity = True; slot.star = int(StarLevel.NON_STAR); slot.special_tier = int(kwargs.get("special_tier") or self.aha_tier)
                else: slot.is_special_entity = False
            else: slot.instance_id = ""; slot.is_special_entity = False
            if equipped_items is not None: slot.equipped_items = list(equipped_items)
            if box is not None: slot.box = list(box)
            if center is not None: slot.center = center
            self._refresh_aha_state()
    def update_field_slot(self, slot_id: int, role_name: str = "", star: int = 1, is_occupied: bool = True, equipped_items: Optional[List[str]] = None, box: Optional[List[int]] = None,
                          center: Optional[Tuple[int, int]] = None, row: str = "前排",
                          *args: Any, **kwargs: Any) -> None:
        """更新战场槽位信息"""; self._write_slot(FieldSlotState, self.field_slots, slot_id, role_name, star, is_occupied, kwargs, row=row, equipped_items=equipped_items, box=box, center=center)
    def update_bench_slot(self, slot_id: int, role_name: str = "", star: int = 1, is_occupied: bool = True, box: Optional[List[int]] = None, center: Optional[Tuple[int, int]] = None,
                          *args: Any, **kwargs: Any) -> None:
        """更新备战席槽位信息"""; self._write_slot(BenchSlotState, self.bench_slots, slot_id, role_name, star, is_occupied, kwargs, box=box, center=center)
    def record_deploy(self, role_name: Union[str, Tuple[int, int]] = "", from_pos: Optional[Tuple[int, int]] = None, to_pos: Optional[Tuple[int, int]] = None, is_replacement: bool = False) -> bool:
        """记录单位上阵、替换或站位调整（兼容 (role_name, from_pos, to_pos) 与 (from_pos, to_pos) 两种签名）"""
        if isinstance(role_name, (tuple, list)) and len(role_name) >= 2 and to_pos is None:
            actual_to = tuple(from_pos) if isinstance(from_pos, (tuple, list)) else (0, 0); actual_from = (int(role_name[0]), int(role_name[1])); actual_role = ""
        else: actual_role = str(role_name or ""); actual_from = tuple(from_pos) if from_pos is not None else (0, 0); actual_to = tuple(to_pos) if to_pos is not None else (0, 0)
        with self._lock:
            self._combat_dispatched_in_round = False; tol = float(GLOBAL_SETTINGS.placement.cluster_tolerance); src = _match_slot_by_pos(self.bench_slots, actual_from, tol)
            src_field = _match_slot_by_pos(self.field_slots, actual_from, tol)
            if src is None and src_field is None and actual_role:
                hits = [b for b in self.bench_slots if getattr(b, "role_name", "") == actual_role]
                if len(hits) == 1: src = hits[0]
            dst = _match_slot_by_pos(self.field_slots, actual_to, tol)
            if src is None:
                if src_field is not None and dst is not None and src_field is not dst: self.record_field_swap(actual_from, actual_to, role_name=actual_role); return True
                return False
            if dst is None:
                return False
            eff_role = actual_role or src.role_name; prev_dst_role = getattr(dst, "role_name", "")
            if eff_role and actual_from != (0, 0) and actual_to != (0, 0): self._last_deploy_attempt = (eff_role, tuple(actual_from), tuple(actual_to), prev_dst_role, bool(is_replacement))
            src_star, src_tier = _star_of(src), int(getattr(src, "special_tier", 1) or 1); src_items = list(getattr(src, "equipped_items", []) or [])
            src_id = getattr(src, "instance_id", "") or _new_instance_id(eff_role); src_spec = bool(getattr(src, "is_special_entity", False)) or _is_aha_role(eff_role)
            dst_swap_state = None
            if is_replacement and getattr(dst, "is_occupied", False):
                dst_role = getattr(dst, "role_name", "") or ""
                dst_star = _star_of(dst)
                dst_items = list(getattr(dst, "equipped_items", []) or [])
                dst_id = getattr(dst, "instance_id", "") or _new_instance_id(dst_role)
                dst_spec = bool(getattr(dst, "is_special_entity", False)) or _is_aha_role(dst_role)
                dst_tier = int(getattr(dst, "special_tier", 1) or 1)
                dst_swap_state = (dst_role, dst_star, dst_items, dst_id, dst_spec, dst_tier)
            _vacate(src)
            dst.role_name, dst.is_occupied = eff_role, True; dst.star = int(StarLevel.NON_STAR) if src_spec else src_star; dst.equipped_items, dst.is_placeholder = src_items, False
            dst.instance_id, dst.is_special_entity, dst.special_tier = src_id, src_spec, src_tier
            if dst_swap_state is not None:
                dst_role, dst_star, dst_items, dst_id, dst_spec, dst_tier = dst_swap_state
                src.role_name, src.is_occupied = dst_role, True
                src.star = int(StarLevel.NON_STAR) if dst_spec else dst_star
                src.equipped_items = dst_items
                if hasattr(src, "is_placeholder"): src.is_placeholder = False
                src.instance_id, src.is_special_entity, src.special_tier = dst_id, dst_spec, dst_tier
            self.current_pop = count_effective_population(self.field_slots, unit_pop_costs=self.rule_unit_pop_costs)
            self._refresh_aha_state(); self._notify_board_changed(); return True
    def record_retract(self, role_name: str = "", from_pos: Optional[Tuple[int, int]] = None, to_pos: Optional[Tuple[int, int]] = None) -> bool:
        """记录将场上单位撤回备战席，避免下帧账本残留旧场上占位。"""
        actual_role = str(role_name or "")
        actual_from = tuple(from_pos) if from_pos is not None else (0, 0)
        actual_to = tuple(to_pos) if to_pos is not None else (0, 0)
        with self._lock:
            self._combat_dispatched_in_round = False
            tol = float(GLOBAL_SETTINGS.placement.cluster_tolerance)
            src = _match_slot_by_pos(self.field_slots, actual_from, tol)
            if src is None and actual_role:
                hits = [s for s in self.field_slots if getattr(s, "is_occupied", False) and getattr(s, "role_name", "") == actual_role]
                if len(hits) == 1:
                    src = hits[0]
            if src is None or not getattr(src, "is_occupied", False):
                return False
            dst = _match_slot_by_pos(self.bench_slots, actual_to, tol) if actual_to != (0, 0) else None
            if dst is None or getattr(dst, "is_occupied", False):
                dst = next((b for b in self.bench_slots if not getattr(b, "is_occupied", False)), None)
            if dst is None or getattr(dst, "is_occupied", False):
                return False
            eff_role = actual_role or getattr(src, "role_name", "")
            src_star = _star_of(src)
            src_tier = int(getattr(src, "special_tier", 1) or 1)
            src_items = list(getattr(src, "equipped_items", []) or [])
            src_id = getattr(src, "instance_id", "") or _new_instance_id(eff_role)
            src_spec = bool(getattr(src, "is_special_entity", False)) or _is_aha_role(eff_role)
            _vacate(src)
            if dst is not None and not getattr(dst, "is_occupied", False):
                dst.role_name, dst.is_occupied = eff_role, True
                dst.star = int(StarLevel.NON_STAR) if src_spec else src_star
                if hasattr(dst, "equipped_items"):
                    dst.equipped_items = src_items
                if hasattr(dst, "is_placeholder"):
                    dst.is_placeholder = False
                dst.instance_id, dst.is_special_entity, dst.special_tier = src_id, src_spec, src_tier
            self.current_pop = count_effective_population(self.field_slots, unit_pop_costs=self.rule_unit_pop_costs)
            self._refresh_aha_state(); self._notify_board_changed(); return True
    def record_field_swap(self, from_pos: Optional[Tuple[int, int]] = None, to_pos: Optional[Tuple[int, int]] = None, role_name: str = "", *, pos_a: Optional[Tuple[int, int]] = None,
                          pos_b: Optional[Tuple[int, int]] = None) -> None:
        """记录场上两位角色互换或场内站位调整"""; src_pt = from_pos if from_pos is not None else pos_a; dst_pt = to_pos if to_pos is not None else pos_b
        if src_pt is None or dst_pt is None: return
        with self._lock:
            self._combat_dispatched_in_round = False; tol = float(GLOBAL_SETTINGS.placement.cluster_tolerance); src = _match_slot_by_pos(self.field_slots, src_pt, tol)
            dst = _match_slot_by_pos(self.field_slots, dst_pt, tol)
            if src is not None and dst is not None and src is not dst:
                dst_state = _slot_tuple(dst, dst.role_name if dst.is_occupied else ""); _load_slot_tuple(dst, _slot_tuple(src, src.role_name or role_name)); _load_slot_tuple(src, dst_state)
                self._refresh_aha_state(); self._notify_board_changed(); return
            self.record_deploy(role_name, src_pt, dst_pt, is_replacement=True)
    def record_swap(self, from_pos: Optional[Tuple[int, int]] = None, to_pos: Optional[Tuple[int, int]] = None, role_name: str = "", *, pos_a: Optional[Tuple[int, int]] = None,
                    pos_b: Optional[Tuple[int, int]] = None) -> None:
        """统一换位接口别名（兼容 pos_a/pos_b 与 from_pos/to_pos）"""; self.record_field_swap(from_pos=from_pos, to_pos=to_pos, role_name=role_name, pos_a=pos_a, pos_b=pos_b)
    def record_shop_sell(self, role_name: Union[str, Tuple[int, int]] = "", from_pos: Optional[Union[Tuple[int, int], int]] = None, refund: Optional[int] = None, *args: Any, **kwargs: Any) -> bool:
        """记录出售角色：精确坐标优先、距离仲裁、装备返还，并对受保护特殊实体实施防误售硬拦截"""
        if isinstance(role_name, (tuple, list)) and len(role_name) >= 2:
            actual_pos = (int(role_name[0]), int(role_name[1])); actual_role = ""
            if refund is None and isinstance(from_pos, (int, float)): refund = int(from_pos)
        else: actual_role = str(role_name or ""); actual_pos = tuple(from_pos) if isinstance(from_pos, (tuple, list)) and len(from_pos) >= 2 else (0, 0)
        if refund is None: refund = GLOBAL_SETTINGS.economy.shop_sell_refund
        with self._lock:
            self._combat_dispatched_in_round = False; tol = float(GLOBAL_SETTINGS.placement.cluster_tolerance); field_hit = _match_slot_by_pos(self.field_slots, actual_pos, tol)
            bench_hit = _match_slot_by_pos(self.bench_slots, actual_pos, tol)
            if field_hit is not None and bench_hit is not None:
                f_dist = math.hypot(field_hit.center[0] - actual_pos[0], field_hit.center[1] - actual_pos[1])
                b_dist = math.hypot(bench_hit.center[0] - actual_pos[0], bench_hit.center[1] - actual_pos[1])
                if f_dist <= b_dist: bench_hit = None
                else: field_hit = None
            if field_hit is None and bench_hit is None and actual_role:
                f_hits = [s for s in self.field_slots if getattr(s, "role_name", "") == actual_role]; b_hits = [b for b in self.bench_slots if getattr(b, "role_name", "") == actual_role]
                if len(f_hits) == 1 and not b_hits: field_hit = f_hits[0]
                elif len(b_hits) == 1 and not f_hits: bench_hit = b_hits[0]
            if field_hit is None and bench_hit is None: return False
            target_hit = field_hit if field_hit is not None else bench_hit
            # 重复卖出空槽位（同一张卡中文名售出后又被拼音别名/延迟帧召回）绝不再次记账加金币
            if not (bool(getattr(target_hit, "role_name", "")) or bool(getattr(target_hit, "is_occupied", False))):
                logger.debug("重复卖出空槽位已拦截（角色已售出）: pos=%s role=%s", actual_pos, actual_role); return False
            hit_role = getattr(target_hit, "role_name", "") or actual_role
            # 卖牌动作记录：同一张卡的中文名/拼音别名共享同一标准名 + 槽位网格防抖
            guard_pos = actual_pos if tuple(actual_pos) != (0, 0) else tuple(getattr(target_hit, "center", (0, 0)) or (0, 0)); self.mark_sell_attempt(hit_role, guard_pos)
            is_protected_special = get_trait_registry().is_protected_from_sell( hit_role, is_special=bool(getattr(target_hit, "is_special_entity", False) and SpecialEntityTrait.PROTECTED_FROM_SELL))
            if is_protected_special: logger.error(f"【安全拦截】严禁售卖特殊神祇单位【{hit_role}】！操作已硬性熔断阻断。"); return False
            if hit_role and hit_role in self.rule_locked_bench_roles: logger.warning(f"【规则拦截】角色【{hit_role}】受当前局内规则锁定不可出售，已阻断。"); return False
            returned_items = list(getattr(target_hit, "equipped_items", []) or [])
            if field_hit is not None:
                sold_role = field_hit.role_name or actual_role
                if sold_role: self.blocked_deploy_roles.discard(sold_role)
                self._last_deploy_attempt = None
            _vacate(target_hit)
            if field_hit is not None: self.current_pop = count_effective_population(self.field_slots, unit_pop_costs=self.rule_unit_pop_costs)
            for it_name in returned_items:
                if it_name: self.unassigned_items.append(ItemSlotState(slot_id=len(self.unassigned_items), item_name=it_name))
            self.current_gold += int(refund); self._refresh_aha_state(); self._notify_board_changed(); return True
    def record_shop_buy(self, role_name: str, cost: int = 1, allow_merge: bool = False) -> bool:
        """记录商店买牌：**先确认能落位/合成，再扣金币**（无法落位时金币原样保留并返回 False）。"""
        with self._lock:
            self._combat_dispatched_in_round = False; eff_name = role_name or "新购角色"; is_aha = _is_aha_role(eff_name)
            if is_aha: eff_name = SpecialEntityTrait.ROLE_NAME or eff_name
            free_bench = next((b for b in self.bench_slots if not b.is_occupied or not b.role_name or b.role_name == "empty"), None); merge_state: Optional[Tuple[Any, List[Any]]] = None
            if free_bench is None and not is_aha and eff_name and eff_name != "新购角色":
                canon_target = self._canonical_role_for_guard(eff_name) or eff_name
                def _same_role(slot_obj: Any) -> bool:
                    rn = str(getattr(slot_obj, "role_name", "") or "").strip()
                    if not rn or rn == "empty": return False
                    if rn == eff_name: return True
                    return bool(canon_target) and (self._canonical_role_for_guard(rn) == canon_target)

                f1 = [f for f in self.field_slots if getattr(f, "is_occupied", False) and int(getattr(f, "star", 1) or 1) == 1 and _same_role(f)]
                b1 = [b for b in self.bench_slots if getattr(b, "is_occupied", False) and int(getattr(b, "star", 1) or 1) == 1 and _same_role(b)]
                if (len(f1) + len(b1)) >= 2:
                    # 优先升级场上 1★，否则升级首个备战席 1★，并清空被合成消耗的备战席槽位
                    merge_state = (f1[0], list((f1[1:] + b1)[:1])) if f1 else (b1[0], list(b1[1:2]))
            if free_bench is None and merge_state is None and not allow_merge:
                return False  # 无法落位：金币不扣、不写乐观占位，交由决策层等待下一帧真实感知
            self.current_gold = max(0, self.current_gold - max(0, int(cost)))
            if is_aha: self.aha_present = True; self.aha_tier = SpecialEntityTrait.calculate_aha_tier(self.get_total_team_stars())
            deadline = _wall_deadline(OPTIMISTIC_BUY_HOLD_S)
            if free_bench is not None:
                free_bench.role_name = eff_name; free_bench.star = int(StarLevel.NON_STAR) if is_aha else 1; free_bench.equipped_items = []; free_bench.is_occupied = True
                free_bench.instance_id = _new_instance_id(eff_name); free_bench.is_special_entity = is_aha; free_bench.special_tier = self.aha_tier if is_aha else 1
                free_bench.optimistic_buy_until = deadline
            elif merge_state is not None:
                target_slot, consumed = merge_state; target_slot.star = min(3, max(2, int(getattr(target_slot, "star", 1) or 1) + 1))
                consumed_field = False
                for c_slot in consumed:
                    self._reclaim_slot_items(c_slot, target_slot)
                    if c_slot in self.field_slots:
                        consumed_field = True
                    _vacate(c_slot); c_slot.optimistic_buy_until = 0.0
                if consumed_field:
                    self.current_pop = count_effective_population(self.field_slots, unit_pop_costs=self.rule_unit_pop_costs)
                if hasattr(target_slot, "optimistic_buy_until"): target_slot.optimistic_buy_until = deadline
            self._optimistic_buy_until = deadline; self._refresh_aha_state(); self._notify_board_changed(); return True
    def _reclaim_slot_items(self, source_slot: Any, target_slot: Optional[Any]) -> None:
        items = list(getattr(source_slot, "equipped_items", []) or [])
        for it_name in items:
            if not it_name:
                continue
            if target_slot is not None:
                t_items = getattr(target_slot, "equipped_items", None)
                if t_items is None:
                    target_slot.equipped_items = []
                    t_items = target_slot.equipped_items
                if isinstance(t_items, list) and len(t_items) < 3:
                    t_items.append(it_name)
                    continue
            self.unassigned_items.append(ItemSlotState(slot_id=len(self.unassigned_items), item_name=it_name))
    def record_star_upgrade(self, slot_id: int = 0, role_name: str = "", new_star: Optional[int] = None, consumed_pos: Optional[Sequence[Tuple[int, int]]] = None, *args: Any, **kwargs: Any) -> None:
        """记录角色升星并同步清理被合成消耗的同源槽位"""
        with self._lock:
            target = (self.field_slots.get_by_id(slot_id) or self.bench_slots.get_by_id(slot_id)) if slot_id else None
            if target is None and role_name:
                target = next((f for f in self.field_slots if f.is_occupied and f.role_name == role_name), None)
                if target is None: target = next((b for b in self.bench_slots if b.is_occupied and b.role_name == role_name), None)
            if target is not None: cur_star = int(getattr(target, "star", 1) or 1); target.star = max(1, min(3, int(new_star))) if new_star is not None else min(3, cur_star + 1)
            if consumed_pos:
                tol = float(GLOBAL_SETTINGS.placement.cluster_tolerance)
                consumed_field = False
                for pt in consumed_pos:
                    f_hit = _match_slot_by_pos(self.field_slots, tuple(pt), tol)
                    if f_hit is not None and f_hit is not target and f_hit.is_occupied:
                        self._reclaim_slot_items(f_hit, target)
                        _vacate(f_hit, star=False, tier=False)
                        consumed_field = True
                        continue
                    b_hit = _match_slot_by_pos(self.bench_slots, tuple(pt), tol)
                    if b_hit is not None and b_hit is not target and b_hit.is_occupied:
                        self._reclaim_slot_items(b_hit, target)
                        _vacate(b_hit, star=False, tier=False)
                if consumed_field:
                    self.current_pop = count_effective_population(self.field_slots, unit_pop_costs=self.rule_unit_pop_costs)
            self._refresh_aha_state()
    def add_unassigned_item(self, item: ItemSlotState) -> None:
        with self._lock:
            self.unassigned_items.append(item)
    def clear(self) -> None:
        """全量清空台账数据"""
        with self._lock:
            for container in (self.field_slots, self.bench_slots, self.item_slots, self.unassigned_items,
                              self.blocked_deploy_roles, self.rule_unit_pop_costs, self.rule_locked_bench_roles,
                              self.rule_blocked_deploy_roles, self.empowered_synergy_roles, self._recent_sell_attempts):
                container.clear()
            self._last_deploy_attempt = None; self.shop_open_attempts, self.needs_recheck_before_battle = 0, False; self._combat_dispatched_in_round = self._settlement_advanced_in_round = False
            self.aha_present, self.aha_tier = False, 4
    def reset_for_new_match(self) -> None:
        """跨局完整清空台账状态并恢复初始回合/经济/人口指标，广播变更通知"""
        with self._lock:
            self.clear(); self.current_gold, self.current_pop, self.max_capacity = 0, 0, 5; self._max_capacity_observed = False; self.round_shop_opened, self.underpop_shop_reopens = False, 0
            self.last_shop_exit_gold = -1; self.model_shop_reopens = 0
            self.shop_visited_stages.clear(); self.last_shop_visited_stage = self.last_combat_started_stage = ""; self.last_shop_open_ts = self.last_combat_started_ts = 0.0
            self.round_num, self._bench_miss_frames, self._optimistic_buy_until = 1, 0, 0.0; self.aha_props_inventory.clear(); self._recent_sell_attempts.clear(); self.arbiter.clear()
            self._notify_board_changed()
    def get_all_active_units(self) -> List[str]:
        """获取场上所有已激活角色的名称列表"""
        with self._lock:
            return [s.role_name for s in self.field_slots if s.is_occupied and s.role_name]
    def can_upgrade(self, role_name: str) -> bool:
        if not role_name: return False
        with self._lock:
            slots = [s for s in list(self.field_slots) + list(self.bench_slots) if s.is_occupied and s.role_name == role_name]
            return sum(1 for s in slots if s.star == 1) >= 3 or sum(1 for s in slots if s.star == 2) >= 3
    def sync_from_perception(self, ctx: Any, placement_mgr: Optional[Any] = None) -> None:
        """委托 LedgerPerceptionSyncer 从 PerceptionContext 同步棋盘槽位与人口数据"""; self._syncer.sync_from_perception(self, ctx, placement_mgr=placement_mgr)
    def to_snapshot_dict(self) -> Dict[str, Any]: """委托 LedgerSnapshotSerializer 导出可 JSON 序列化的棋盘台账快照字典"""; return self._serializer.to_snapshot_dict(self)
    def restore_from_snapshot(self, snapshot: Dict[str, Any]) -> bool: """委托 LedgerSnapshotSerializer 从快照字典恢复棋盘台账状态并广播变更"""; return self._serializer.restore_from_snapshot(self, snapshot)

__all__ = [
    "FieldSlotState", "BenchSlotState", "ItemSlotState", "SlotContainer", "BoardLedger",
    "StarLevel", "SpecialEntityTrait", "DiscrepancyArbiter", "TWIN_UNIT_GROUPS",
    "count_effective_population",
]
