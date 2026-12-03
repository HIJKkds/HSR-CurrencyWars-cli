# -*- coding: utf-8 -*-
"""
core/decision/board_ledger.py - 棋盘全息槽位台账与状态一致性托管门面 (RLock 线程安全)

结构模型、感知同步与快照序列化已下沉至 `core.decision.mechanics`；
本文件保留 `BoardLedger` 及槽位数据类、人口统计等全部既有公开 API 100% 向后兼容。
"""
from __future__ import annotations

import logging
import math
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

from core.decision.mechanics.ledger_models import (
    BenchSlotState,
    DiscrepancyArbiter,
    FieldSlotState,
    ItemSlotState,
    SlotContainer,
    SpecialEntityTrait,
    StarLevel,
    count_effective_population,
    extract_name_and_center as _extract_name_and_center,
    is_special_role,
    match_slot_by_pos as _match_slot_by_pos,
    new_instance_id as _new_instance_id,
)
from core.decision.mechanics.ledger_snapshot import LedgerSnapshotSerializer
from core.decision.mechanics.ledger_sync import LedgerPerceptionSyncer
from core.decision.mechanics.traits import get_trait_registry
from core.settings import GLOBAL_SETTINGS

logger = logging.getLogger("BoardLedger")

# 同角色/同槽位连续卖牌防抖窗口：防止「中文名卖一次、拼音别名再卖一次」的重复出售
SELL_DUPLICATE_GUARD_S = 6.0


def _is_aha_role(role_name: str) -> bool:
    """判定角色是否属于特殊实体（由 TraitRegistry / season_rules.yaml 驱动，零硬编码）。"""
    return is_special_role(role_name)


def get_twin_unit_groups() -> Tuple[Tuple[str, ...], ...]:
    """从 TraitRegistry 获取当前赛季的双生同体角色组配置。"""
    return get_trait_registry().get_twin_unit_groups()


TWIN_UNIT_GROUPS: Tuple[Tuple[str, ...], ...] = get_twin_unit_groups()


class BoardLedger:
    """内存棋盘台账 (线程安全与商店遮挡保护)

    维护整局游戏中战场阵容、备战席、背包装备、人口金币的真实状态。
    所有写操作均由 self._lock (RLock) 保护，支持多线程安全访问。
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._lock = threading.RLock()
        self.field_slots = SlotContainer()
        self.bench_slots = SlotContainer()
        self.item_slots = SlotContainer()
        self.unassigned_items: List[ItemSlotState] = []

        self.current_gold: int = 0
        self.current_pop: int = 0
        self.max_capacity: int = 5
        self._max_capacity_observed: bool = False
        self.round_shop_opened: bool = False
        self.underpop_shop_reopens: int = 0
        self.shop_visited_stages: Set[str] = set()
        self.last_shop_visited_stage: str = ""
        self.last_shop_open_ts: float = 0.0
        self.last_combat_started_stage: str = ""
        self.last_combat_started_ts: float = 0.0
        self.round_num: int = 1
        self.policy_engine = kwargs.get("policy_engine", None)
        self.equipment_mgr = kwargs.get("equipment_mgr", None)
        self.max_bench_capacity: int = int(GLOBAL_SETTINGS.bench.default_capacity)
        self._bench_miss_frames: int = 0
        self.blocked_deploy_roles: Set[str] = set()
        self.rule_unit_pop_costs: Dict[str, int] = {}
        self.rule_locked_bench_roles: Set[str] = set()
        self.rule_blocked_deploy_roles: Set[str] = set()
        self._last_deploy_attempt: Optional[Tuple[str, Tuple[int, int], Tuple[int, int], str, bool]] = None
        self.shop_open_attempts: int = 0
        self.needs_recheck_before_battle: bool = False
        self._optimistic_buy_until: float = 0.0
        self._combat_dispatched_in_round: bool = False
        # 列车商店弹窗「专用关闭」策略轮换水位（0=未尝试；由 close_train_shop_popup 递增）
        self._train_shop_close_streak: int = 0
        self._settlement_advanced_in_round: bool = False
        # 最近卖牌尝试：(角色标准名, 槽位网格, 时间戳, 原始名)；用于同卡重复出售防抖
        self._recent_sell_attempts: List[Tuple[str, Tuple[int, int], float, str]] = []
        self.aha_present: bool = False
        self.aha_tier: int = 4
        self.aha_props_inventory: List[str] = []
        self.empowered_synergy_roles: Dict[str, Set[str]] = {}
        self._listeners: List[Any] = []
        self.arbiter = DiscrepancyArbiter(k_consecutive=3, conf_thresh=0.85)
        self._syncer = LedgerPerceptionSyncer()
        self._serializer = LedgerSnapshotSerializer()

    def set_rule_overrides(
        self,
        *,
        unit_pop_costs: Optional[Dict[str, int]] = None,
        locked_bench_roles: Optional[Sequence[str]] = None,
        blocked_deploy_roles: Optional[Sequence[str]] = None,
    ) -> None:
        """同步统一规则总线的人口占用、备战席禁卖与禁上阵角色覆盖（零硬编码规则名）。"""
        with self._lock:
            self.rule_unit_pop_costs = {
                str(k).strip(): max(1, int(v))
                for k, v in (unit_pop_costs or {}).items()
                if str(k).strip()
            }
            self.rule_locked_bench_roles = {
                str(r).strip() for r in (locked_bench_roles or ()) if str(r).strip()
            }
            self.rule_blocked_deploy_roles = {
                str(r).strip() for r in (blocked_deploy_roles or ()) if str(r).strip()
            }
            if self.field_slots:
                self.current_pop = count_effective_population(
                    self.field_slots,
                    unit_pop_costs=self.rule_unit_pop_costs,
                )

    def record_temporary_bond(self, role_name: str, bond_name: str) -> None:
        """记录局内事件赋予某角色的额外临时羁绊（如巡海游侠赋能），并即时触发台账同步"""
        r = str(role_name or "").strip()
        b = str(bond_name or "").strip()
        if not r or not b:
            return
        with self._lock:
            roles_set = self.empowered_synergy_roles.setdefault(b, set())
            if r in roles_set:
                return
            roles_set.add(r)
            self._notify_board_changed()

    def get_temporary_bond_roles(self, bond_name: str) -> Set[str]:
        with self._lock:
            return set(self.empowered_synergy_roles.get(str(bond_name or "").strip(), set()))

    def get_empowered_synergy_roles(self) -> Dict[str, Set[str]]:
        """返回局内全部临时赋予羁绊映射的线程安全快照"""
        with self._lock:
            return {
                b: set(roles)
                for b, roles in self.empowered_synergy_roles.items()
                if roles
            }

    def get_roles_with_item_keyword(self, keywords: Sequence[str]) -> Set[str]:
        """查询当前场上与备战席中，装备栏佩戴了包含指定关键词装备的角色集合"""
        kws = [str(k).strip() for k in (keywords or []) if str(k).strip()]
        if not kws:
            return set()
        matched: Set[str] = set()
        with self._lock:
            for s in list(self.field_slots) + list(self.bench_slots):
                if not getattr(s, "is_occupied", False):
                    continue
                r_name = str(getattr(s, "role_name", "") or "").strip()
                if not r_name or r_name.lower() in ("empty", "空", "unknown"):
                    continue
                for it in getattr(s, "equipped_items", []) or []:
                    it_str = str(it or "").strip()
                    if it_str and any(kw in it_str for kw in kws):
                        matched.add(r_name)
                        break
        return matched

    def get_front_row_roles(self, exclude_roles: Optional[Sequence[str]] = None) -> List[str]:
        """获取当前局内记录的场上前排角色名列表（可排除特定角色）"""
        excl = {str(x).strip() for x in (exclude_roles or []) if str(x).strip()}
        roles: List[str] = []
        with self._lock:
            for s in self.field_slots:
                if not getattr(s, "is_occupied", False) or getattr(s, "is_placeholder", False):
                    continue
                row = str(getattr(s, "row", "") or "").strip()
                if row and row != "前排":
                    continue
                r_name = str(getattr(s, "role_name", "") or "").strip()
                if not r_name or r_name.lower() in ("empty", "空", "unknown") or r_name in excl:
                    continue
                if r_name not in roles:
                    roles.append(r_name)
        return roles

    def register_listener(self, callback: Any) -> None:
        with self._lock:
            if callback not in self._listeners:
                self._listeners.append(callback)

    def unregister_listener(self, callback: Any) -> None:
        with self._lock:
            if callback in self._listeners:
                self._listeners.remove(callback)

    @staticmethod
    def _sell_guard_grid(center: Any) -> Tuple[int, int]:
        try:
            return (int(center[0]) // 40, int(center[1]) // 40)
        except (TypeError, ValueError, IndexError):
            return (0, 0)

    def _canonical_role_for_guard(self, role_name: Any) -> str:
        raw = str(role_name or "").strip()
        if not raw:
            return ""
        pe = getattr(self, "policy_engine", None)
        resolver = getattr(pe, "resolve_role_name", None) if pe is not None else None
        if callable(resolver):
            try:
                resolved = str(resolver(raw) or "").strip()
                if resolved:
                    return resolved
            except Exception:
                pass
        return raw

    def mark_sell_attempt(
        self,
        role_name: Any,
        center: Any,
        *,
        ts: Optional[float] = None,
    ) -> None:
        """记录一次卖牌尝试（供同卡重复出售防抖）。"""
        canon = self._canonical_role_for_guard(role_name)
        grid = self._sell_guard_grid(center)
        now = float(ts if ts is not None else time.time())
        with self._lock:
            self._recent_sell_attempts.append((canon, grid, now, str(role_name or "")))
            if len(self._recent_sell_attempts) > 32:
                self._recent_sell_attempts = self._recent_sell_attempts[-32:]

    def is_sell_blocked(
        self,
        role_name: Any,
        center: Any,
        *,
        ts: Optional[float] = None,
        cooldown_s: float = SELL_DUPLICATE_GUARD_S,
    ) -> bool:
        """同一张卡（标准名 + 槽位网格）在冷却窗口内是否已尝试出售过。"""
        canon = self._canonical_role_for_guard(role_name)
        grid = self._sell_guard_grid(center)
        now = float(ts if ts is not None else time.time())
        window = max(0.0, float(cooldown_s))
        with self._lock:
            for c_name, c_grid, c_ts, _raw in self._recent_sell_attempts:
                if (now - c_ts) > window:
                    continue
                if c_grid != grid:
                    continue
                if c_name and canon:
                    if c_name == canon:
                        return True
                elif c_grid == grid:
                    # 角色名未知时退化为位置防抖
                    return True
        return False

    def clear_sell_attempts(self) -> None:
        with self._lock:
            self._recent_sell_attempts.clear()

    def _notify_board_changed(self) -> None:
        try:
            from core.state_machine.match_state import GLOBAL_MATCH_STATE

            GLOBAL_MATCH_STATE.sync_from_ledger(
                self,
                equipment_mgr=getattr(self, "equipment_mgr", None),
            )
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
            return sum(
                max(1, int(c.star))
                for c in self.field_slots
                if c.is_occupied and c.role_name and not c.is_special_entity and not c.is_placeholder and not _is_aha_role(c.role_name)
            )

    def get_role_star_count(self, role_name: str) -> Dict[int, int]:
        """统计全盘 (战场+备战席) 该角色的各星级实例数量"""
        with self._lock:
            counts = {1: 0, 2: 0, 3: 0}
            for s in list(self.field_slots) + list(self.bench_slots):
                if s.is_occupied and s.role_name == role_name:
                    st = int(getattr(s, "star", 1) or 1)
                    if st in counts:
                        counts[st] += 1
            return counts

    def _refresh_aha_state(self) -> None:
        """根据全队最新总星级动态刷新含升费机制角色（如星神★阿哈）的位阶形态，其余完全按普通角色处理"""
        reg = get_trait_registry()
        with self._lock:
            def _has_tier_upgrade(slot: Any) -> bool:
                if not getattr(slot, "is_occupied", False):
                    return False
                spec = reg.get_trait(getattr(slot, "role_name", ""))
                return bool(spec is not None and spec.tier_thresholds)

            aha_role_name = ""
            for s in (list(self.field_slots) + list(self.bench_slots)):
                if _has_tier_upgrade(s):
                    aha_role_name = str(getattr(s, "role_name", "") or "").strip()
                    break
            has_aha = bool(aha_role_name)
            self.aha_present = has_aha
            if has_aha:
                tot_stars = self.get_total_team_stars()
                new_tier = SpecialEntityTrait.calculate_tier(tot_stars, role_name=aha_role_name)
                self.aha_tier = new_tier
                for s in list(self.field_slots) + list(self.bench_slots):
                    if _has_tier_upgrade(s):
                        s.special_tier = new_tier

    def invalidate(self) -> None:
        """使当前跨帧瞬态缓存与占位记忆失效，强制下一感知帧重建精确台账"""
        with self._lock:
            self._bench_miss_frames = 0
            self._last_deploy_attempt = None
            self._optimistic_buy_until = 0.0
            self._combat_dispatched_in_round = False
            self.blocked_deploy_roles.clear()
            self.needs_recheck_before_battle = True
            self.arbiter.clear()
            self._notify_board_changed()

    def mark_shop_visited(self, stage: str = "") -> None:
        """明确记录当前回合（及对应真实阶段码）已经看过商店，防止同回合反复点击金币重进商店。"""
        clean_stage = str(stage or "").strip()
        with self._lock:
            self.round_shop_opened = True
            self.shop_open_attempts = 0
            if clean_stage:
                self.shop_visited_stages.add(clean_stage)
                self.last_shop_visited_stage = clean_stage

    def has_visited_shop_in_stage(self, stage: str = "") -> bool:
        """判断当前回合或当前真实阶段码是否已经看过商店。"""
        clean_stage = str(stage or "").strip()
        with self._lock:
            if clean_stage and clean_stage in self.shop_visited_stages:
                return True
            if self.round_shop_opened:
                # 若阶段码已真实推进到未访问的新阶段，自动视为新回合未看过商店
                if clean_stage and self.last_shop_visited_stage and clean_stage != self.last_shop_visited_stage:
                    self.round_shop_opened = False
                    self.shop_open_attempts = 0
                    self.underpop_shop_reopens = 0
                    return False
                return True
            return False

    def record_shop_open_click(self) -> None:
        """记录一次点击金币展开商店的时间戳（用于动画防抖冷却，避免连点开→关）。"""
        with self._lock:
            self.last_shop_open_ts = time.monotonic()

    def record_combat_started(self, stage: str = "") -> None:
        """记录点击出战时的真实阶段码与时间戳，防止出战动画期间同阶段抢跑再开商店。"""
        clean_stage = str(stage or "").strip()
        with self._lock:
            self.last_combat_started_ts = time.monotonic()
            if clean_stage:
                self.last_combat_started_stage = clean_stage
                self.shop_visited_stages.add(clean_stage)
                self.last_shop_visited_stage = clean_stage

    def start_new_round(self) -> None:
        """回合更替状态重置：重置商店展开标志、清空上阵弹回黑名单与乐观买卡时间戳"""
        with self._lock:
            self.round_shop_opened = False
            self.underpop_shop_reopens = 0
            self.round_num += 1
            self.blocked_deploy_roles.clear()
            self._last_deploy_attempt = None
            self.shop_open_attempts = 0
            self.needs_recheck_before_battle = False
            self._bench_miss_frames = 0
            self._optimistic_buy_until = 0.0
            self._combat_dispatched_in_round = False

    def advance_round_on_combat(self) -> bool:
        """点击出战时的幂等回合推进门禁：防止动画延迟同回合重复累加或与战后结算双重累加"""
        with self._lock:
            if self._combat_dispatched_in_round:
                return False
            self.start_new_round()
            self._combat_dispatched_in_round = True
            self._settlement_advanced_in_round = False
            return True

    def on_settlement_confirmed(self) -> bool:
        """战后结算点击确认时的幂等门禁"""
        with self._lock:
            if self._combat_dispatched_in_round:
                self._combat_dispatched_in_round = False
                self._settlement_advanced_in_round = True
                return False
            if self._settlement_advanced_in_round:
                return False
            self.start_new_round()
            self._settlement_advanced_in_round = True
            return True

    def update_field_slot(
        self,
        slot_id: int,
        role_name: str = "",
        star: int = 1,
        is_occupied: bool = True,
        equipped_items: Optional[List[str]] = None,
        box: Optional[List[int]] = None,
        center: Optional[Tuple[int, int]] = None,
        row: str = "前排",
        *args: Any,
        **kwargs: Any,
    ) -> None:
        """更新战场槽位信息"""
        with self._lock:
            slot = self.field_slots.get_by_id(slot_id)
            if slot is None:
                slot = FieldSlotState(slot_id=slot_id)
                self.field_slots.append(slot)
            prev_role = slot.role_name
            slot.role_name, slot.star, slot.is_occupied, slot.row = role_name, star, is_occupied, row
            if is_occupied and role_name:
                if not slot.instance_id or prev_role != role_name:
                    slot.instance_id = str(kwargs.get("instance_id") or _new_instance_id(role_name))
                if _is_aha_role(role_name) or kwargs.get("is_special_entity"):
                    slot.is_special_entity = True
                    slot.star = int(StarLevel.NON_STAR)
                    slot.special_tier = int(kwargs.get("special_tier") or self.aha_tier)
                else:
                    slot.is_special_entity = False
            else:
                slot.instance_id = ""
                slot.is_special_entity = False
            if equipped_items is not None:
                slot.equipped_items = list(equipped_items)
            if box is not None:
                slot.box = list(box)
            if center is not None:
                slot.center = center
            self._refresh_aha_state()

    def update_bench_slot(
        self,
        slot_id: int,
        role_name: str = "",
        star: int = 1,
        is_occupied: bool = True,
        box: Optional[List[int]] = None,
        center: Optional[Tuple[int, int]] = None,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        """更新备战席槽位信息"""
        with self._lock:
            slot = self.bench_slots.get_by_id(slot_id)
            if slot is None:
                slot = BenchSlotState(slot_id=slot_id)
                self.bench_slots.append(slot)
            prev_role = slot.role_name
            slot.role_name, slot.star, slot.is_occupied = role_name, star, is_occupied
            if is_occupied and role_name:
                if not slot.instance_id or prev_role != role_name:
                    slot.instance_id = str(kwargs.get("instance_id") or _new_instance_id(role_name))
                if _is_aha_role(role_name) or kwargs.get("is_special_entity"):
                    slot.is_special_entity = True
                    slot.star = int(StarLevel.NON_STAR)
                    slot.special_tier = int(kwargs.get("special_tier") or self.aha_tier)
                else:
                    slot.is_special_entity = False
            else:
                slot.instance_id = ""
                slot.is_special_entity = False
            if box is not None:
                slot.box = list(box)
            if center is not None:
                slot.center = center
            self._refresh_aha_state()

    def record_deploy(
        self,
        role_name: Union[str, Tuple[int, int]] = "",
        from_pos: Optional[Tuple[int, int]] = None,
        to_pos: Optional[Tuple[int, int]] = None,
        is_replacement: bool = False,
    ) -> bool:
        """记录单位上阵、替换或站位调整（兼容 (role_name, from_pos, to_pos) 与 (from_pos, to_pos) 两种签名）"""
        if isinstance(role_name, (tuple, list)) and len(role_name) >= 2 and to_pos is None:
            actual_to = tuple(from_pos) if isinstance(from_pos, (tuple, list)) else (0, 0)
            actual_from = (int(role_name[0]), int(role_name[1]))
            actual_role = ""
        else:
            actual_role = str(role_name or "")
            actual_from = tuple(from_pos) if from_pos is not None else (0, 0)
            actual_to = tuple(to_pos) if to_pos is not None else (0, 0)

        with self._lock:
            self._combat_dispatched_in_round = False
            tol = float(GLOBAL_SETTINGS.placement.cluster_tolerance)
            src = _match_slot_by_pos(self.bench_slots, actual_from, tol)
            src_field = _match_slot_by_pos(self.field_slots, actual_from, tol)
            if src is None and src_field is None and actual_role:
                hits = [b for b in self.bench_slots if getattr(b, "role_name", "") == actual_role]
                if len(hits) == 1:
                    src = hits[0]

            dst = _match_slot_by_pos(self.field_slots, actual_to, tol)

            if src is not None:
                eff_role = actual_role or src.role_name
                prev_dst_role = getattr(dst, "role_name", "") if dst is not None else ""
                if eff_role and actual_from != (0, 0) and actual_to != (0, 0):
                    self._last_deploy_attempt = (eff_role, tuple(actual_from), tuple(actual_to), prev_dst_role, bool(is_replacement))
                src_star = int(getattr(src, "star", 1) if getattr(src, "star", None) is not None else 1)
                src_items = list(getattr(src, "equipped_items", []) or [])
                src_id = getattr(src, "instance_id", "") or _new_instance_id(eff_role)
                src_spec = bool(getattr(src, "is_special_entity", False)) or _is_aha_role(eff_role)
                src_tier = int(getattr(src, "special_tier", 1) or 1)

                src.role_name, src.is_occupied = "", False
                src.star = 1
                src.equipped_items = []
                src.instance_id = ""
                src.is_special_entity = False
                src.special_tier = 1

                if dst is not None:
                    dst.role_name, dst.is_occupied = eff_role, True
                    dst.star = int(StarLevel.NON_STAR) if src_spec else src_star
                    dst.equipped_items = src_items
                    dst.is_placeholder = False
                    dst.instance_id = src_id
                    dst.is_special_entity = src_spec
                    dst.special_tier = src_tier
                    if not is_replacement:
                        self.current_pop = count_effective_population(
                            self.field_slots,
                            unit_pop_costs=self.rule_unit_pop_costs,
                        )
                self._refresh_aha_state()
                self._notify_board_changed()
                return True

            if src_field is not None and dst is not None and src_field is not dst:
                self.record_field_swap(actual_from, actual_to, role_name=actual_role)
                return True
            return False

    def record_field_swap(
        self,
        from_pos: Optional[Tuple[int, int]] = None,
        to_pos: Optional[Tuple[int, int]] = None,
        role_name: str = "",
        *,
        pos_a: Optional[Tuple[int, int]] = None,
        pos_b: Optional[Tuple[int, int]] = None,
    ) -> None:
        """记录场上两位角色互换或场内站位调整"""
        src_pt = from_pos if from_pos is not None else pos_a
        dst_pt = to_pos if to_pos is not None else pos_b
        if src_pt is None or dst_pt is None:
            return
        with self._lock:
            self._combat_dispatched_in_round = False
            tol = float(GLOBAL_SETTINGS.placement.cluster_tolerance)
            src = _match_slot_by_pos(self.field_slots, src_pt, tol)
            dst = _match_slot_by_pos(self.field_slots, dst_pt, tol)
            if src is not None and dst is not None and src is not dst:
                src_role = src.role_name or role_name
                src_occ = bool(src.is_occupied)
                src_star = int(getattr(src, "star", 1) if getattr(src, "star", None) is not None else 1)
                src_items = list(getattr(src, "equipped_items", []) or [])
                src_ph = bool(getattr(src, "is_placeholder", False))
                src_id = getattr(src, "instance_id", "")
                src_spec = bool(getattr(src, "is_special_entity", False))
                src_tier = int(getattr(src, "special_tier", 1) or 1)

                dst_role = dst.role_name if dst.is_occupied else ""
                dst_occ = bool(dst.is_occupied)
                dst_star = int(getattr(dst, "star", 1) if getattr(dst, "star", None) is not None else 1)
                dst_items = list(getattr(dst, "equipped_items", []) or [])
                dst_ph = bool(getattr(dst, "is_placeholder", False))
                dst_id = getattr(dst, "instance_id", "")
                dst_spec = bool(getattr(dst, "is_special_entity", False))
                dst_tier = int(getattr(dst, "special_tier", 1) or 1)

                dst.role_name, dst.is_occupied = src_role, src_occ
                dst.star, dst.equipped_items, dst.is_placeholder = src_star, src_items, src_ph
                dst.instance_id, dst.is_special_entity, dst.special_tier = src_id, src_spec, src_tier

                src.role_name, src.is_occupied = dst_role, dst_occ
                src.star, src.equipped_items, src.is_placeholder = dst_star, dst_items, dst_ph
                src.instance_id, src.is_special_entity, src.special_tier = dst_id, dst_spec, dst_tier
                self._refresh_aha_state()
                self._notify_board_changed()
                return
            self.record_deploy(role_name, src_pt, dst_pt, is_replacement=True)

    def record_swap(
        self,
        from_pos: Optional[Tuple[int, int]] = None,
        to_pos: Optional[Tuple[int, int]] = None,
        role_name: str = "",
        *,
        pos_a: Optional[Tuple[int, int]] = None,
        pos_b: Optional[Tuple[int, int]] = None,
    ) -> None:
        """统一换位接口别名（兼容 pos_a/pos_b 与 from_pos/to_pos）"""
        self.record_field_swap(from_pos=from_pos, to_pos=to_pos, role_name=role_name, pos_a=pos_a, pos_b=pos_b)

    def record_shop_sell(
        self,
        role_name: Union[str, Tuple[int, int]] = "",
        from_pos: Optional[Union[Tuple[int, int], int]] = None,
        refund: Optional[int] = None,
        *args: Any,
        **kwargs: Any,
    ) -> bool:
        """记录出售角色：精确坐标优先、距离仲裁、装备返还，并对受保护特殊实体实施防误售硬拦截"""
        if isinstance(role_name, (tuple, list)) and len(role_name) >= 2:
            actual_pos = (int(role_name[0]), int(role_name[1]))
            actual_role = ""
            if refund is None and isinstance(from_pos, (int, float)):
                refund = int(from_pos)
        else:
            actual_role = str(role_name or "")
            actual_pos = tuple(from_pos) if isinstance(from_pos, (tuple, list)) and len(from_pos) >= 2 else (0, 0)

        if refund is None:
            refund = GLOBAL_SETTINGS.economy.shop_sell_refund
        with self._lock:
            self._combat_dispatched_in_round = False
            tol = float(GLOBAL_SETTINGS.placement.cluster_tolerance)
            field_hit = _match_slot_by_pos(self.field_slots, actual_pos, tol)
            bench_hit = _match_slot_by_pos(self.bench_slots, actual_pos, tol)

            if field_hit is not None and bench_hit is not None:
                f_dist = math.hypot(field_hit.center[0] - actual_pos[0], field_hit.center[1] - actual_pos[1])
                b_dist = math.hypot(bench_hit.center[0] - actual_pos[0], bench_hit.center[1] - actual_pos[1])
                if f_dist <= b_dist:
                    bench_hit = None
                else:
                    field_hit = None

            if field_hit is None and bench_hit is None and actual_role:
                f_hits = [s for s in self.field_slots if getattr(s, "role_name", "") == actual_role]
                b_hits = [b for b in self.bench_slots if getattr(b, "role_name", "") == actual_role]
                if len(f_hits) == 1 and not b_hits:
                    field_hit = f_hits[0]
                elif len(b_hits) == 1 and not f_hits:
                    bench_hit = b_hits[0]

            if field_hit is None and bench_hit is None:
                return False

            target_hit = field_hit if field_hit is not None else bench_hit
            # 重复卖出空槽位（同一张卡中文名售出后又被拼音别名/延迟帧召回）绝不再次记账加金币
            hit_occupied = bool(getattr(target_hit, "role_name", "")) or bool(
                getattr(target_hit, "is_occupied", False)
            )
            if not hit_occupied:
                logger.debug(
                    "重复卖出空槽位已拦截（角色已售出）: pos=%s role=%s", actual_pos, actual_role
                )
                return False
            hit_role = getattr(target_hit, "role_name", "") or actual_role
            # 卖牌动作记录：同一张卡的中文名/拼音别名共享同一标准名 + 槽位网格防抖
            guard_pos = actual_pos if tuple(actual_pos) != (0, 0) else tuple(getattr(target_hit, "center", (0, 0)) or (0, 0))
            self.mark_sell_attempt(hit_role, guard_pos)
            reg = get_trait_registry()
            is_protected_special = reg.is_protected_from_sell(
                hit_role,
                is_special=bool(getattr(target_hit, "is_special_entity", False) and SpecialEntityTrait.PROTECTED_FROM_SELL),
            )
            if is_protected_special:
                logger.error(f"【安全拦截】严禁售卖特殊神祇单位【{hit_role}】！操作已硬性熔断阻断。")
                return False
            if hit_role and hit_role in self.rule_locked_bench_roles:
                logger.warning(f"【规则拦截】角色【{hit_role}】受当前局内规则锁定不可出售，已阻断。")
                return False

            returned_items: List[str] = []
            if field_hit is not None:
                sold_role = field_hit.role_name or actual_role
                if sold_role:
                    self.blocked_deploy_roles.discard(sold_role)
                self._last_deploy_attempt = None
                returned_items.extend(getattr(field_hit, "equipped_items", []) or [])
                field_hit.role_name, field_hit.is_occupied = "", False
                field_hit.star = 1
                field_hit.equipped_items = []
                field_hit.instance_id = ""
                field_hit.is_special_entity = False
                field_hit.special_tier = 1
                self.current_pop = count_effective_population(
                    self.field_slots,
                    unit_pop_costs=self.rule_unit_pop_costs,
                )
            elif bench_hit is not None:
                returned_items.extend(getattr(bench_hit, "equipped_items", []) or [])
                bench_hit.role_name, bench_hit.is_occupied = "", False
                bench_hit.star = 1
                bench_hit.equipped_items = []
                bench_hit.instance_id = ""
                bench_hit.is_special_entity = False
                bench_hit.special_tier = 1

            for it_name in returned_items:
                if it_name:
                    self.unassigned_items.append(ItemSlotState(slot_id=len(self.unassigned_items), item_name=it_name))
            self.current_gold += int(refund)
            self._refresh_aha_state()
            self._notify_board_changed()
            return True

    def record_shop_buy(self, role_name: str, cost: int = 1, allow_merge: bool = False) -> bool:
        """记录商店买牌：即时扣减台账金币，并将首个空闲备战席槽位乐观标记为占用；
        备战席已满但购买后可直接三合一升星（或 allow_merge=True）时，按即时合成处理并释放被消耗的备战槽位。
        """
        with self._lock:
            self._combat_dispatched_in_round = False
            self.current_gold = max(0, self.current_gold - max(0, int(cost)))
            eff_name = role_name or "新购角色"
            is_aha = _is_aha_role(eff_name)
            if is_aha:
                eff_name = SpecialEntityTrait.ROLE_NAME or eff_name
                self.aha_present = True
                self.aha_tier = SpecialEntityTrait.calculate_aha_tier(self.get_total_team_stars())

            placed = False
            for b in self.bench_slots:
                if not b.is_occupied or not b.role_name or b.role_name == "empty":
                    b.role_name = eff_name
                    b.star = int(StarLevel.NON_STAR) if is_aha else 1
                    b.equipped_items = []
                    b.is_occupied = True
                    b.instance_id = _new_instance_id(eff_name)
                    b.is_special_entity = is_aha
                    b.special_tier = self.aha_tier if is_aha else 1
                    self._optimistic_buy_until = time.time() + 1.0
                    b.optimistic_buy_until = self._optimistic_buy_until
                    placed = True
                    break

            if not placed and not is_aha and eff_name and eff_name != "新购角色":
                canon_target = self._canonical_role_for_guard(eff_name) or eff_name

                def _same_role(slot_obj: Any) -> bool:
                    rn = str(getattr(slot_obj, "role_name", "") or "").strip()
                    if not rn or rn == "empty":
                        return False
                    if rn == eff_name:
                        return True
                    return bool(canon_target) and (self._canonical_role_for_guard(rn) == canon_target)

                f1 = [
                    f for f in self.field_slots
                    if getattr(f, "is_occupied", False)
                    and int(getattr(f, "star", 1) or 1) == 1
                    and _same_role(f)
                ]
                b1 = [
                    b for b in self.bench_slots
                    if getattr(b, "is_occupied", False)
                    and int(getattr(b, "star", 1) or 1) == 1
                    and _same_role(b)
                ]
                if (len(f1) + len(b1)) >= 2:
                    # 优先升级场上 1★，否则升级首个备战席 1★，并清空被合成消耗的备战席槽位
                    if f1:
                        target_slot = f1[0]
                        consumed = (f1[1:] + b1)[:1]
                    else:
                        target_slot = b1[0]
                        consumed = b1[1:2]
                    target_slot.star = min(3, max(2, int(getattr(target_slot, "star", 1) or 1) + 1))
                    for c_slot in consumed:
                        c_slot.role_name, c_slot.is_occupied = "", False
                        c_slot.star = 1
                        c_slot.equipped_items = []
                        c_slot.instance_id = ""
                        c_slot.is_special_entity = False
                        c_slot.special_tier = 1
                        c_slot.optimistic_buy_until = 0.0
                    self._optimistic_buy_until = time.time() + 1.0
                    if hasattr(target_slot, "optimistic_buy_until"):
                        target_slot.optimistic_buy_until = self._optimistic_buy_until
                    placed = True
                elif allow_merge:
                    # 决策层已确认该牌可触发满席直接合成（允许别名/延迟帧容错）
                    self._optimistic_buy_until = time.time() + 1.0
                    placed = True

            self._refresh_aha_state()
            self._notify_board_changed()
            return placed

    def record_star_upgrade(
        self,
        slot_id: int = 0,
        role_name: str = "",
        new_star: Optional[int] = None,
        consumed_pos: Optional[Sequence[Tuple[int, int]]] = None,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        """记录角色升星并同步清理被合成消耗的同源槽位"""
        with self._lock:
            target = None
            if slot_id:
                target = self.field_slots.get_by_id(slot_id) or self.bench_slots.get_by_id(slot_id)
            if target is None and role_name:
                f_hits = [f for f in self.field_slots if f.is_occupied and f.role_name == role_name]
                b_hits = [b for b in self.bench_slots if b.is_occupied and b.role_name == role_name]
                if f_hits:
                    target = f_hits[0]
                elif b_hits:
                    target = b_hits[0]
            if target is not None:
                cur_star = int(getattr(target, "star", 1) or 1)
                target.star = max(1, min(3, int(new_star))) if new_star is not None else min(3, cur_star + 1)

            if consumed_pos:
                tol = float(GLOBAL_SETTINGS.placement.cluster_tolerance)
                for pt in consumed_pos:
                    f_hit = _match_slot_by_pos(self.field_slots, tuple(pt), tol)
                    if f_hit is not None and f_hit is not target and f_hit.is_occupied:
                        f_hit.role_name, f_hit.is_occupied = "", False
                        f_hit.equipped_items = []
                        f_hit.instance_id = ""
                        f_hit.is_special_entity = False
                        self.current_pop = max(0, self.current_pop - 1)
                        continue
                    b_hit = _match_slot_by_pos(self.bench_slots, tuple(pt), tol)
                    if b_hit is not None and b_hit is not target and b_hit.is_occupied:
                        b_hit.role_name, b_hit.is_occupied = "", False
                        b_hit.equipped_items = []
                        b_hit.instance_id = ""
                        b_hit.is_special_entity = False
            self._refresh_aha_state()

    def add_unassigned_item(self, item: ItemSlotState) -> None:
        with self._lock:
            self.unassigned_items.append(item)

    def clear(self) -> None:
        """全量清空台账数据"""
        with self._lock:
            self.field_slots.clear()
            self.bench_slots.clear()
            self.item_slots.clear()
            self.unassigned_items.clear()
            self.blocked_deploy_roles.clear()
            self.rule_unit_pop_costs.clear()
            self.rule_locked_bench_roles.clear()
            self.rule_blocked_deploy_roles.clear()
            self.empowered_synergy_roles.clear()
            self._last_deploy_attempt = None
            self.shop_open_attempts = 0
            self.needs_recheck_before_battle = False
            self._combat_dispatched_in_round = False
            self._settlement_advanced_in_round = False
            self._recent_sell_attempts.clear()
            self.aha_present = False
            self.aha_tier = 4

    def reset_for_new_match(self) -> None:
        """跨局完整清空台账状态并恢复初始回合/经济/人口指标，广播变更通知"""
        with self._lock:
            self.clear()
            self.current_gold = 0
            self.current_pop = 0
            self.max_capacity = 5
            self._max_capacity_observed = False
            self.round_shop_opened = False
            self.underpop_shop_reopens = 0
            self.shop_visited_stages.clear()
            self.last_shop_visited_stage = ""
            self.last_shop_open_ts = 0.0
            self.last_combat_started_stage = ""
            self.last_combat_started_ts = 0.0
            self.round_num = 1
            self._bench_miss_frames = 0
            self._optimistic_buy_until = 0.0
            self.aha_props_inventory.clear()
            self._recent_sell_attempts.clear()
            self.arbiter.clear()
            self._notify_board_changed()

    def get_all_active_units(self) -> List[str]:
        """获取场上所有已激活角色的名称列表"""
        with self._lock:
            return [s.role_name for s in self.field_slots if s.is_occupied and s.role_name]

    def can_upgrade(self, role_name: str) -> bool:
        if not role_name:
            return False
        with self._lock:
            c1 = sum(1 for s in list(self.field_slots) + list(self.bench_slots) if s.is_occupied and s.role_name == role_name and s.star == 1)
            c2 = sum(1 for s in list(self.field_slots) + list(self.bench_slots) if s.is_occupied and s.role_name == role_name and s.star == 2)
            return c1 >= 3 or c2 >= 3

    def sync_from_perception(self, ctx: Any, placement_mgr: Optional[Any] = None) -> None:
        """委托 LedgerPerceptionSyncer 从 PerceptionContext 同步棋盘槽位与人口数据"""
        self._syncer.sync_from_perception(self, ctx, placement_mgr=placement_mgr)

    def to_snapshot_dict(self) -> Dict[str, Any]:
        """委托 LedgerSnapshotSerializer 导出可 JSON 序列化的棋盘台账快照字典"""
        return self._serializer.to_snapshot_dict(self)

    def restore_from_snapshot(self, snapshot: Dict[str, Any]) -> bool:
        """委托 LedgerSnapshotSerializer 从快照字典恢复棋盘台账状态并广播变更"""
        return self._serializer.restore_from_snapshot(self, snapshot)


__all__ = [
    "FieldSlotState",
    "BenchSlotState",
    "ItemSlotState",
    "SlotContainer",
    "BoardLedger",
    "StarLevel",
    "SpecialEntityTrait",
    "DiscrepancyArbiter",
    "TWIN_UNIT_GROUPS",
    "count_effective_population",
]
