# -*- coding: utf-8 -*-
"""
cw_sim/environment.py - 独立货币战争无头仿真环境 (StandaloneCurrencyWarEnv)

100% 脱离 autochess 运行，纯 Python 标准库，单核可跑数十~数百局/秒，专门面向策略与模型自我迭代：
  - 初始 Lv3、100 HP（受「开局不利 -10」等词缀修正）
  - 连胜 1->+1, 2->+2, >=3->+3（失败重置）；利息每 10G +1 上限 +5
  - 9 张公共卡池 + BWIKI Lv1~Lv10 刷新概率 + 晶矿掉落与未刷新商店异步独立
  - 基础晶矿球（金币/散件/成装/英雄/扳手）+ 全 9 类节点与弹窗效果
  - 装备自动 2 合 1 合成 + 星徽付与羁绊 + 拆装扳手全卸回背包
"""
from __future__ import annotations

import random
from typing import Any, Dict, List, Optional, Set, Tuple

from cw_sim.card_pool import SharedCardPool
from cw_sim.combat_model import DualAxisCombatModel
from cw_sim.data_loader import SimDataBundle, load_sim_data
from cw_sim.effect_parser import parse_adventure_effect
from cw_sim.nodes import generate_stage_mineral_orbs, resolve_modal_node
from cw_sim.schemas import (
    CharacterSpec,
    CombatReport,
    SimActiveModifiers,
    SimConfig,
    SimMatchSummary,
    SimMineralOrb,
    SimRealismConfig,
    SimRoundTrace,
    SimShopSlot,
    SimUnit,
    resolve_realism_config,
)


def _canonical_role_name(name: str) -> str:
    return str(name or "").replace("•", "·").strip()


def _empty_penalty_stats() -> Dict[str, int]:
    return {
        "auto_affixes": 0,
        "shop_ocr_misses": 0,
        "drag_failures": 0,
        "modal_misreads": 0,
        "minerals_missed": 0,
        "budget_cutoffs": 0,
        "equip_misplaces": 0,
    }


class StandaloneCurrencyWarEnv:
    """独立可复现的货币战争无头仿真器 (1-1 -> 3-7)。"""

    def __init__(
        self,
        config: Optional[SimConfig] = None,
        *,
        bundle: Optional[SimDataBundle] = None,
        combat_model: Optional[DualAxisCombatModel] = None,
    ) -> None:
        self.config = config or SimConfig()
        self.bundle = bundle or load_sim_data()
        self.combat_model = combat_model or DualAxisCombatModel(self.bundle)
        self.pool = SharedCardPool(self.bundle)
        self.rng = random.Random(int(self.config.seed))

        self._next_uid: int = 1
        self.round_index: int = 0
        self.level: int = 3
        self.exp: int = 0
        self.gold: int = 6
        self.hp: int = 100
        self.win_streak: int = 0
        self.wins: int = 0
        self.losses: int = 0
        self.total_gold_earned: int = 0
        self.total_refreshes: int = 0
        self.total_exp_buys: int = 0
        self.total_crystal_drops: int = 0
        self.shop_locked: bool = False
        # 扩展机制开关（schema 未定义的效果统一落在 effect_flags，避免污染战斗乘区）
        self.effect_flags: Dict[str, float] = {}
        self.bag_overflow: int = 0          # 装备溢出背包计数（保证不丢失）
        self.craft_fail_used: bool = False  # 「变宝为废」按位面重置（每个位面首次合成）
        self._craft_fail_plane: int = 0
        self._delayed_gold_queue: List[Tuple[int, int]] = []  # [(trigger_round_index, gold_amount)]
        self._fatal_guard_used: bool = False  # 首次致命伤害锁 1 血（名刀保底）
        self._last_node_was_combat: bool = False
        self._chimera_triggered_planes: Set[int] = set()
        self.boss_preview: Optional[Dict[str, Any]] = None
        self.realism_cfg: SimRealismConfig = resolve_realism_config(
            self.config.realism, self.config.realism_overrides
        )
        self.penalty_stats: Dict[str, int] = _empty_penalty_stats()
        self.round_actions_used: int = 0
        self._round_action_limit: int = 0
        self._budget_cutoff_this_round: bool = False

        self.field_units: List[SimUnit] = []
        self.bench_units: List[SimUnit] = []
        self.bag_items: List[str] = []
        self.wrench_count: int = 0
        self.shop_slots: List[SimShopSlot] = []
        self.modifiers = SimActiveModifiers()
        self.traces: List[SimRoundTrace] = []
        self.done: bool = False
        self.cleared: bool = False

        self.reset(seed=self.config.seed)

    # ------------------------------------------------------------------
    # 初始化与效果应用
    # ------------------------------------------------------------------
    def reset(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            self.config.seed = int(seed)
        self.rng = random.Random(int(self.config.seed))
        self.pool.reset()

        self._next_uid = 1
        self.round_index = 0
        self.level = int(self.bundle.economy.get("initial_level", self.config.initial_level))
        self.exp = 0
        self.gold = int(self.config.initial_gold)
        self.hp = int(self.config.initial_hp)
        self.win_streak = 0
        self.wins = 0
        self.losses = 0
        self.total_gold_earned = self.gold
        self.total_refreshes = 0
        self.total_exp_buys = 0
        self.total_crystal_drops = 0
        self.shop_locked = False
        self.effect_flags = {}
        self.bag_overflow = 0
        self.craft_fail_used = False
        self._craft_fail_plane = 0
        self._delayed_gold_queue = []
        self._fatal_guard_used = False
        self._last_node_was_combat = False
        self._chimera_triggered_planes = set()
        self.boss_preview = None
        self.realism_cfg = resolve_realism_config(
            self.config.realism, self.config.realism_overrides
        )
        self.penalty_stats = _empty_penalty_stats()
        self.round_actions_used = 0
        self._round_action_limit = int(self.realism_cfg.action_budget_per_round)
        self._budget_cutoff_this_round = False

        self.field_units = []
        self.bench_units = []
        self.bag_items = []
        self.wrench_count = 0
        self.shop_slots = []
        self.traces = []
        self.done = False
        self.cleared = False

        active_affixes = list(self.config.affixes)
        if not active_affixes and int(self.realism_cfg.auto_affix_count) > 0:
            affix_pool = sorted(self.bundle.affix_effects.keys())
            k = min(int(self.realism_cfg.auto_affix_count), len(affix_pool))
            if k > 0:
                active_affixes = list(self.rng.sample(affix_pool, k=k))
                self.penalty_stats["auto_affixes"] = len(active_affixes)

        self.modifiers = SimActiveModifiers(
            selected_adventure=self.config.adventure,
            active_affixes=active_affixes,
        )
        if self.config.adventure:
            self.apply_effect_delta(parse_adventure_effect(self.config.adventure))
        for af in active_affixes:
            eff = self.bundle.affix_effects.get(af)
            if eff:
                self.apply_effect_delta(eff)

        # 软性自动战斗缺陷惩罚：提高敌人等效血量（+50%~+100%），杜绝旧版 DPS×auto_eff 与 EHP×auto_eff 的平方级崩塌
        soft_ehp = float(getattr(self.realism_cfg, "enemy_ehp_soft_mult", 1.0) or 1.0)
        auto_eff = float(self.realism_cfg.auto_battle_efficiency)
        if soft_ehp <= 1.0 and 0.0 < auto_eff < 1.0:
            soft_ehp = round(1.0 / max(0.45, auto_eff), 4)
        self.modifiers.enemy_ehp_soft_mult = max(1.0, soft_ehp)

    def apply_effect_delta(self, eff: Dict[str, Any]) -> None:
        if not isinstance(eff, dict):
            return
        self.modifiers.extra_pop = min(3, self.modifiers.extra_pop + int(eff.get("extra_pop", 0) or 0))
        self.modifiers.interest_cap_delta += int(eff.get("interest_cap_delta", 0) or 0)
        self.modifiers.round_gold_bonus += int(eff.get("round_gold_bonus", 0) or 0)
        self.modifiers.refresh_cost_delta += int(eff.get("refresh_cost_delta", 0) or 0)
        self.modifiers.free_refreshes_banked += int(eff.get("free_refreshes", 0) or 0)
        if eff.get("team_dps_mult"):
            self.modifiers.team_dps_mult *= float(eff["team_dps_mult"])
        if eff.get("team_ehp_mult"):
            self.modifiers.team_ehp_mult *= float(eff["team_ehp_mult"])
        if eff.get("team_power_mult"):
            self.modifiers.team_power_mult *= float(eff["team_power_mult"])
        if eff.get("enemy_hp_mult"):
            self.modifiers.enemy_hp_mult *= float(eff["enemy_hp_mult"])
        if eff.get("enemy_atk_mult"):
            self.modifiers.enemy_atk_mult *= float(eff["enemy_atk_mult"])
        if eff.get("enemy_speed_pct"):
            self.modifiers.enemy_speed_pct += float(eff["enemy_speed_pct"])
        if eff.get("boss_enemy_mult"):
            self.modifiers.boss_enemy_mult *= float(eff["boss_enemy_mult"])
        if eff.get("non_boss_enemy_mult"):
            self.modifiers.non_boss_enemy_mult *= float(eff["non_boss_enemy_mult"])
        if eff.get("countdown_delta_pct"):
            self.modifiers.countdown_delta_pct += float(eff["countdown_delta_pct"])
        if eff.get("combat_countdown_delta_pct"):
            self.modifiers.combat_countdown_delta_pct += float(eff["combat_countdown_delta_pct"])
        if eff.get("boss_countdown_delta_pct"):
            self.modifiers.boss_countdown_delta_pct += float(eff["boss_countdown_delta_pct"])
        if eff.get("hp_loss_mult"):
            self.modifiers.hp_loss_mult *= float(eff["hp_loss_mult"])
        if eff.get("initial_hp_delta"):
            self.hp = max(1, self.hp + int(eff["initial_hp_delta"]))
        if isinstance(eff.get("plane_enemy_mults"), dict):
            for pk, mv in eff["plane_enemy_mults"].items():
                pi = int(pk)
                self.modifiers.plane_enemy_mults[pi] = self.modifiers.plane_enemy_mults.get(pi, 1.0) * float(mv)

        # ---- 机制开关（不进入战斗乘区，落在 effect_flags） ----
        for flag in (
            "exp_cost_delta",
            "exp_cost_delta_lv8",
            "exp_cost_hp",
            "sold_out_chance",
            "craft_fail_chance",
            "refresh_cost_restore_refreshes",
        ):
            if eff.get(flag):
                self.effect_flags[flag] = self.effect_flags.get(flag, 0.0) + float(eff[flag])
        if eff.get("delayed_gold_nodes") and eff.get("delayed_gold_amount"):
            trigger_idx = self.round_index + int(eff["delayed_gold_nodes"])
            self._delayed_gold_queue.append((trigger_idx, int(eff["delayed_gold_amount"])))
        if eff.get("supply_role_gold"):
            self.effect_flags["supply_role_gold"] = self.effect_flags.get("supply_role_gold", 0.0) + float(
                eff["supply_role_gold"]
            )

        # ---- 折算类效果（schema 未单列的机制，用双轴/战力代理） ----
        if eff.get("unit_star_bonus"):
            self.modifiers.team_dps_mult *= 1.0 + 0.04 * float(eff["unit_star_bonus"])
            self.modifiers.team_ehp_mult *= 1.0 + 0.04 * float(eff["unit_star_bonus"])
        if eff.get("bond_count_bonus"):
            self.modifiers.team_power_mult *= 1.0 + 0.02 * float(eff["bond_count_bonus"])
        if eff.get("generic_buff"):
            self.modifiers.team_power_mult *= float(eff["generic_buff"])

        # ---- 即时资源 ----
        if eff.get("instant_gold"):
            g = int(eff["instant_gold"])
            self.gold += g
            self.total_gold_earned += g
        if eff.get("instant_exp"):
            self.add_exp(int(eff["instant_exp"]))
        if eff.get("hp_recover"):
            self.heal_hp(int(eff["hp_recover"]))
        if eff.get("wrench_drop"):
            self.wrench_count += int(eff["wrench_drop"])
        for _ in range(int(eff.get("basic_item_drops", 0) or 0)):
            self.add_random_basic_item()
        for _ in range(int(eff.get("advanced_item_drops", 0) or 0)):
            if self.bundle.advanced_items:
                self.add_item_to_bag(self.rng.choice(sorted(self.bundle.advanced_items.keys())))
        if eff.get("emblem_bond"):
            emb = f"{eff['emblem_bond']}星徽"
            if emb in self.bundle.emblems:
                self.add_item_to_bag(emb)
        for _ in range(int(eff.get("random_emblem", 0) or 0)):
            if self.bundle.emblems:
                self.add_item_to_bag(self.rng.choice(sorted(self.bundle.emblems.keys())))
        for _ in range(int(eff.get("hero_copies", 0) or 0)):
            self.grant_halo_target_copy()

    # ------------------------------------------------------------------
    # 属性与经济规则（连胜 1/2/3 + 利息 10G/+1 上限 5）
    # ------------------------------------------------------------------
    @property
    def max_pop(self) -> int:
        pop_map = self.bundle.shop_odds.get("population_by_level", {})
        base = int(pop_map.get(str(self.level), self.level))
        return max(1, base + int(self.modifiers.extra_pop))

    @property
    def current_pop(self) -> int:
        return len(self.field_units)

    @property
    def refresh_cost(self) -> int:
        base = int(self.bundle.economy.get("refresh_cost", 2))
        delta = int(self.modifiers.refresh_cost_delta)
        restore_thr = int(self.effect_flags.get("refresh_cost_restore_refreshes", 0) or 0)
        if delta > 0 and restore_thr > 0 and (self.total_refreshes >= restore_thr or self.level >= 9):
            delta = 0
        return max(0, base + delta)

    @property
    def max_level(self) -> int:
        return int(self.bundle.economy.get("max_level", 10))

    @property
    def prep_budget_exhausted(self) -> bool:
        """本回合是否已触发过操作预算截断（仅当智能体真实试图超限操作后为 True）。"""
        return self._budget_cutoff_this_round

    def _sample_round_action_limit(self) -> int:
        raw = float(self.realism_cfg.action_budget_per_round or 0.0)
        if raw <= 0.0:
            return 0
        base = int(raw)
        frac = raw - base
        if frac > 1e-6 and self.rng.random() < frac:
            return base + 1
        return max(1, base)

    def _consume_action_budget(self) -> bool:
        limit = int(self._round_action_limit)
        if limit <= 0:
            return True
        if self.round_actions_used >= limit:
            if not self._budget_cutoff_this_round:
                self.penalty_stats["budget_cutoffs"] += 1
                self._budget_cutoff_this_round = True
            return False
        self.round_actions_used += 1
        return True

    def _has_duplicate_on_field(self, role_name: str, *, exclude_uid: Optional[int] = None) -> bool:
        if self.config.allow_duplicate_deploy:
            return False
        canon = _canonical_role_name(role_name)
        return any(
            u.uid != exclude_uid and _canonical_role_name(u.role_name) == canon
            for u in self.field_units
        )

    def get_three_star_roles(self) -> Set[str]:
        return {u.role_name for u in (self.field_units + self.bench_units) if u.star >= 3}

    def get_current_stage_spec(self) -> Optional[Dict[str, Any]]:
        if 0 <= self.round_index < len(self.bundle.stage_flow):
            return self.bundle.stage_flow[self.round_index]
        return None

    def compute_interest(self, gold: Optional[int] = None) -> int:
        g = self.gold if gold is None else int(gold)
        icfg = self.bundle.economy.get("interest", {})
        step = max(1, int(icfg.get("step", 10)))
        per_step = int(icfg.get("bonus_per_step", 1))
        max_bonus = max(0, int(icfg.get("max_bonus", 5)) + int(self.modifiers.interest_cap_delta))
        return min(max_bonus, max(0, (g // step) * per_step))

    def compute_win_streak_bonus(self, streak: Optional[int] = None) -> int:
        s = self.win_streak if streak is None else int(streak)
        if s <= 0:
            return 0
        return min(3, s)

    def _compute_base_income(self, plane: int, stage_id: str, node_type: str) -> int:
        cfg = self.bundle.economy.get("base_round_income", {})
        if not isinstance(cfg, dict):
            return 4
        if node_type == "boss" and "boss" in cfg:
            return int(cfg["boss"])
        pk = f"plane{plane}"
        if pk in cfg and isinstance(cfg[pk], dict):
            try:
                sub = int(str(stage_id).split("-")[1])
            except Exception:
                sub = 1
            rk = f"round{min(5, max(1, sub))}"
            if rk in cfg[pk]:
                return int(cfg[pk][rk])
            vals = [int(cfg[pk][k]) for k in sorted(cfg[pk]) if isinstance(cfg[pk][k], (int, float))]
            return vals[-1] if vals else 4
        return int(cfg.get(str(plane), 4))

    def get_sell_refund(self, unit: SimUnit) -> int:
        tbl = self.bundle.economy.get("sell_refund_table", {})
        val = (tbl.get(str(unit.cost)) or {}).get(str(unit.star))
        if val is not None:
            return int(val)
        return max(1, unit.cost * unit.copies_consumed)

    # ------------------------------------------------------------------
    # 经验 / 升级 / 商店 / 备战 / 装备 / 扳手
    # ------------------------------------------------------------------
    def exp_to_next_level(self, level: Optional[int] = None) -> Optional[int]:
        lv = self.level if level is None else int(level)
        if lv >= self.max_level:
            return None
        val = (self.bundle.economy.get("exp_to_next_level") or {}).get(str(lv))
        return int(val) if val is not None else None

    def add_exp(self, amount: int) -> int:
        if amount <= 0 or self.level >= self.max_level:
            return 0
        self.exp += int(amount)
        ups = 0
        while self.level < self.max_level:
            need = self.exp_to_next_level(self.level)
            if need is None or self.exp < need:
                break
            self.exp -= need
            self.level += 1
            ups += 1
        return ups

    def buy_exp(self) -> bool:
        """购买经验：成本受策略（exp_cost_delta）与「奋斗协议」（exp_cost_hp，用生命换经验）影响。"""
        if self.level >= self.max_level:
            return False
        lv8_tax = int(self.effect_flags.get("exp_cost_delta_lv8", 0) or 0) if self.level >= 8 else 0
        cost = max(0, int(self.bundle.economy.get("buy_exp_cost", 4)) + int(self.effect_flags.get("exp_cost_delta", 0)) + lv8_tax)
        gain = int(self.bundle.economy.get("buy_exp_gain", 4))
        hp_cost = int(self.effect_flags.get("exp_cost_hp", 0) or 0)
        if hp_cost > 0:
            if self.hp <= hp_cost:
                return False
            if not self._consume_action_budget():
                return False
            self.hp -= hp_cost
        else:
            if self.gold < cost:
                return False
            if not self._consume_action_budget():
                return False
            self.gold -= cost
        self.total_exp_buys += 1
        self.add_exp(gain)
        return True

    def _make_unit(self, spec: CharacterSpec, zone: str = "bench", slot_idx: int = 0) -> SimUnit:
        u = SimUnit(
            uid=self._next_uid,
            role_name=spec.name,
            cost=spec.cost,
            star=1,
            bonds=spec.bonds,
            role_types=spec.role_types,
            preferred_row=spec.preferred_row,
            zone=zone,
            slot_idx=slot_idx,
        )
        self._next_uid += 1
        return u

    def _free_bench_slot(self) -> Optional[int]:
        used = {u.slot_idx for u in self.bench_units}
        for i in range(self.config.bench_size):
            if i not in used:
                return i
        return None

    def can_immediate_merge(self, role_name: str) -> bool:
        all_u = self.field_units + self.bench_units
        return sum(1 for u in all_u if u.role_name == role_name and u.star == 1) >= 2

    def _try_merge_stars(self, role_name: str) -> bool:
        """1★→2★→3★ 级联 3 合 1。

        - 宿主优先「已上阵 → 装备更多 → uid 更小」，保证场上核心不被误吃；
        - 被吃单位的装备优先塞进宿主（≤3 件），塞不下的**全部回流背包**（背包满也不丢失）；
        - 星徽（emblem）迁入宿主时同步写入 emblem_bonds，避免羁绊脱落；
        - 合并结束后修复备战席临时越界槽位。
        """
        merged_any = False
        for target_star in (1, 2):
            while True:
                matches = [
                    u for u in (self.field_units + self.bench_units)
                    if u.role_name == role_name and u.star == target_star
                ]
                if len(matches) < 3:
                    break
                matches.sort(
                    key=lambda u: (1 if u.zone != "bench" else 0, len(u.equipped_items), -u.uid),
                    reverse=True,
                )
                host = matches[0]
                for cons in matches[1:3]:
                    for item in list(cons.equipped_items):
                        if len(host.equipped_items) < 3:
                            host.equipped_items.append(item)
                            bond = self.bundle.emblems.get(item)
                            if bond and bond not in host.emblem_bonds:
                                host.emblem_bonds.append(bond)
                        else:
                            self._overflow_items([item])
                    cons.equipped_items.clear()
                    cons.emblem_bonds.clear()
                    for zone in (self.field_units, self.bench_units):
                        for idx, unit in enumerate(zone):
                            if unit is cons:
                                zone.pop(idx)
                                break
                        else:
                            continue
                        break
                host.star = target_star + 1
                merged_any = True
        for idx, unit in enumerate(self.bench_units):
            if not (0 <= unit.slot_idx < self.config.bench_size):
                free = self._free_bench_slot()
                unit.slot_idx = free if free is not None else min(idx, self.config.bench_size - 1)
        return merged_any

    def add_hero_to_roster(self, spec: CharacterSpec) -> Tuple[bool, bool]:
        free_slot = self._free_bench_slot()
        if free_slot is not None:
            self.bench_units.append(self._make_unit(spec, zone="bench", slot_idx=free_slot))
            self._try_merge_stars(spec.name)
            return True, False
        if self.can_immediate_merge(spec.name):
            self.bench_units.append(self._make_unit(spec, zone="bench", slot_idx=self.config.bench_size))
            self._try_merge_stars(spec.name)
            for idx, u in enumerate(self.bench_units):
                if u.slot_idx >= self.config.bench_size:
                    s = self._free_bench_slot()
                    u.slot_idx = s if s is not None else idx
            return True, False
        self.gold += spec.cost
        self.total_gold_earned += spec.cost
        return False, True

    def add_item_to_bag(self, item_name: str) -> bool:
        if not item_name or len(self.bag_items) >= self.config.max_bag_items:
            return False
        self.bag_items.append(item_name)
        return True

    def add_random_basic_item(self) -> Optional[str]:
        if not self.bundle.basic_items or len(self.bag_items) >= self.config.max_bag_items:
            return None
        it = self.rng.choice(self.bundle.basic_items)
        self.bag_items.append(it)
        return it

    @property
    def max_hp(self) -> int:
        """小队生命上限（数据 combat_benchmark.max_team_hp，缺省 100）。"""
        return int(self.bundle.combat_benchmark.get("max_team_hp", 100) or 100)

    def heal_hp(self, amount: int) -> int:
        if amount <= 0:
            return 0
        before = self.hp
        self.hp = min(self.max_hp, self.hp + int(amount))
        return self.hp - before

    def _overflow_items(self, items: List[str]) -> List[str]:
        """装备回收（永不丢失）：背包满时仍回收到背包，并累计 bag_overflow 便于审计。"""
        moved: List[str] = []
        for item in items:
            if not item:
                continue
            if len(self.bag_items) >= self.config.max_bag_items:
                self.bag_overflow += 1
            self.bag_items.append(item)
            moved.append(item)
        return moved

    def grant_halo_target_copy(self) -> Optional[str]:
        """「自我拷贝 / 领猎人」类光环：按光环目标角色补一张同名角色。"""
        target = str(self.modifiers.selected_halos[-1][1] or "") if self.modifiers.selected_halos else ""
        spec = self.bundle.characters.get(target) if target else None
        if spec is None:
            pool = [
                s for s in sorted(self.bundle.characters.values(), key=lambda spec: spec.name)
                if s.name not in self.get_three_star_roles()
            ]
            if not pool:
                return None
            spec = self.rng.choice(pool)
        self.add_hero_to_roster(spec)
        return spec.name

    # ------------------------------------------------------------------
    # 锁店
    # ------------------------------------------------------------------
    def lock_shop(self) -> None:
        self.shop_locked = True

    def unlock_shop(self) -> None:
        self.shop_locked = False

    def toggle_shop_lock(self) -> bool:
        self.shop_locked = not self.shop_locked
        return self.shop_locked

    def open_mineral_orbs(self, orbs: List[SimMineralOrb]) -> List[str]:
        opened: List[str] = []
        miss_p = float(self.realism_cfg.mineral_miss_prob)
        for orb in orbs:
            if miss_p > 0.0 and self.rng.random() < miss_p:
                self.penalty_stats["minerals_missed"] += 1
                continue
            if orb.kind == "gold":
                amt = int(orb.value)
                self.gold += amt
                self.total_gold_earned += amt
                opened.append(f"gold:+{amt}")
            elif orb.kind in ("basic_item", "advanced_item"):
                if self.add_item_to_bag(str(orb.value)):
                    opened.append(f"item:{orb.value}")
            elif orb.kind == "wrench":
                self.wrench_count += 1
                opened.append("wrench:+1")
            elif orb.kind == "hero":
                spec = self.bundle.characters.get(str(orb.value))
                if spec is not None:
                    self.total_crystal_drops += 1
                    self.add_hero_to_roster(spec)
                    opened.append(f"hero:{spec.name}")
        return opened

    def refresh_shop(self, *, free: bool = False) -> bool:
        if not free:
            if self.modifiers.free_refreshes_banked <= 0 and self.gold < self.refresh_cost:
                return False
            if not self._consume_action_budget():
                return False
            if self.modifiers.free_refreshes_banked > 0:
                self.modifiers.free_refreshes_banked -= 1
            else:
                self.gold -= self.refresh_cost
            self.total_refreshes += 1

        self.shop_locked = False
        self.shop_slots = self.pool.roll_shop(
            self.level,
            self.rng,
            current_shop=self.shop_slots,
            three_star_roles=self.get_three_star_roles(),
            slot_count=self.config.shop_slots,
        )
        # 词缀「供不应求」：有 sold_out_chance 概率一个栏位被【卖掉了】占位
        sold_out = float(self.effect_flags.get("sold_out_chance", 0.0) or 0.0)
        if sold_out > 0 and self.shop_slots and self.rng.random() < sold_out:
            dead = self.shop_slots.pop()
            self.pool.return_sold_unit(dead.role_name, 1)
        # 真实对局惩罚：商店 OCR 漏识别，槽位标记为 ocr_missed（智能体本轮看漏该卡）
        ocr_miss = float(self.realism_cfg.shop_ocr_miss_prob)
        if ocr_miss > 0.0:
            for slot in self.shop_slots:
                if self.rng.random() < ocr_miss:
                    slot.ocr_missed = True
                    self.penalty_stats["shop_ocr_misses"] += 1
        return True

    def buy_shop_slot(self, slot_idx: int) -> bool:
        target = next((s for s in self.shop_slots if s.slot_idx == slot_idx and not s.purchased), None)
        if target is None or self.gold < target.cost:
            return False
        spec = self.bundle.characters.get(target.role_name)
        if spec is None:
            return False
        if self._free_bench_slot() is None and not self.can_immediate_merge(spec.name):
            return False
        if not self._consume_action_budget():
            return False
        self.gold -= target.cost
        target.purchased = True
        self.add_hero_to_roster(spec)
        return True

    def sell_unit(self, uid: int) -> int:
        unit = next((u for u in self.bench_units if u.uid == uid), None)
        from_bench = unit is not None
        if unit is None:
            unit = next((u for u in self.field_units if u.uid == uid), None)
            if unit is None:
                return 0
        if not self._consume_action_budget():
            return 0
        if from_bench:
            self.bench_units.remove(unit)
        else:
            self.field_units.remove(unit)

        refund = self.get_sell_refund(unit)
        self.gold += refund
        self.total_gold_earned += refund
        self.pool.return_sold_unit(unit.role_name, copies=unit.copies_consumed)
        self._overflow_items(list(unit.equipped_items))
        unit.equipped_items.clear()
        unit.emblem_bonds.clear()
        return refund

    def deploy_unit(self, uid: int, row: Optional[str] = None) -> bool:
        if self.current_pop >= self.max_pop:
            return False
        unit = next((u for u in self.bench_units if u.uid == uid), None)
        if unit is None:
            return False
        if self._has_duplicate_on_field(unit.role_name):
            return False
        if not self._consume_action_budget():
            return False
        if float(self.realism_cfg.drag_fail_prob) > 0.0 and self.rng.random() < float(self.realism_cfg.drag_fail_prob):
            self.penalty_stats["drag_failures"] += 1
            return False
        target_row = row if row in ("front", "back") else ("back" if unit.preferred_row == "back" else "front")
        self.bench_units.remove(unit)
        unit.zone = target_row
        unit.slot_idx = len(self.field_units)
        self.field_units.append(unit)
        return True

    def replace_field_unit(self, bench_uid: int, field_uid: int) -> bool:
        b = next((u for u in self.bench_units if u.uid == bench_uid), None)
        f = next((u for u in self.field_units if u.uid == field_uid), None)
        if b is None or f is None:
            return False
        if self._has_duplicate_on_field(b.role_name, exclude_uid=f.uid):
            return False
        if not self._consume_action_budget():
            return False
        if float(self.realism_cfg.drag_fail_prob) > 0.0 and self.rng.random() < float(self.realism_cfg.drag_fail_prob):
            self.penalty_stats["drag_failures"] += 1
            return False
        b_slot, f_slot = b.slot_idx, f.slot_idx
        self.bench_units.remove(b)
        self.field_units.remove(f)
        b.zone = "back" if b.preferred_row == "back" else "front"
        b.slot_idx = f_slot
        f.zone = "bench"
        f.slot_idx = b_slot
        self.field_units.append(b)
        self.bench_units.append(f)
        return True

    def equip_bag_item(self, bag_idx: int, target_uid: int) -> bool:
        """把背包第 bag_idx 件装备穿到目标单位（上阵或备战席均可）。

        两件简易散件会自动合成为进阶装备；词缀「变宝为废」按 craft_fail_chance
        只让**首次**合成失败（产物降级为随机散件，模拟变成垃圾袋）。
        """
        if not (0 <= bag_idx < len(self.bag_items)):
            return False
        unit = next((u for u in self.field_units if u.uid == target_uid), None)
        if unit is None:
            unit = next((u for u in self.bench_units if u.uid == target_uid), None)
        if unit is None:
            return False
        item_name = self.bag_items[bag_idx]
        basic_set = set(self.bundle.basic_items)
        can_synth = item_name in basic_set and any(
            existing in basic_set
            and tuple(sorted((item_name, existing))) in self.bundle.synthesis_recipes
            for existing in unit.equipped_items
        )
        if not can_synth and len(unit.equipped_items) >= 3:
            return False
        if not self._consume_action_budget():
            return False
        if float(self.realism_cfg.drag_fail_prob) > 0.0 and self.rng.random() < float(self.realism_cfg.drag_fail_prob):
            self.penalty_stats["drag_failures"] += 1
            return False

        # 真实对局惩罚：穿装拖拽偏移错挂到其他上阵单位（模拟实局装备分散/挂错挂件）
        misplace_p = float(self.realism_cfg.equip_misplace_prob)
        if misplace_p > 0.0 and len(self.field_units) >= 2 and self.rng.random() < misplace_p:
            alts = sorted(
                (u for u in self.field_units if u.uid != unit.uid and len(u.equipped_items) < 3),
                key=lambda u: u.uid,
            )
            if alts:
                unit = self.rng.choice(alts)
                self.penalty_stats["equip_misplaces"] += 1

        # 自动 2 散件合成进阶装备
        if item_name in basic_set:
            for idx, existing in enumerate(unit.equipped_items):
                if existing in basic_set:
                    adv = self.bundle.synthesis_recipes.get(tuple(sorted((item_name, existing))))
                    if adv:
                        self.bag_items.pop(bag_idx)
                        fail_chance = float(self.effect_flags.get("craft_fail_chance", 0.0) or 0.0)
                        if fail_chance > 0 and not self.craft_fail_used and self.rng.random() < fail_chance:
                            self.craft_fail_used = True
                            unit.equipped_items[idx] = "垃圾袋"
                        else:
                            unit.equipped_items[idx] = adv
                        return True

        if len(unit.equipped_items) >= 3:
            return False
        self.bag_items.pop(bag_idx)
        unit.equipped_items.append(item_name)
        bond = self.bundle.emblems.get(item_name)
        if bond and bond not in unit.emblem_bonds:
            unit.emblem_bonds.append(bond)
        return True

    def _random_basic_item_name(self) -> str:
        if self.bundle.basic_items:
            return self.rng.choice(self.bundle.basic_items)
        return "折叠小刀"

    def use_wrench_detach(self, target_uid: int) -> List[str]:
        """拆装扳手：把目标角色（上阵或备战席）身上**全部**装备一次性卸回背包。

        背包容量不足也照常卸下（装备永不丢失，溢出计入 bag_overflow），
        星徽随装备一起脱下，emblem_bonds 同步清空。
        """
        if self.wrench_count <= 0:
            return []
        unit = next((u for u in self.field_units if u.uid == target_uid), None)
        if unit is None:
            unit = next((u for u in self.bench_units if u.uid == target_uid), None)
        if unit is None or not unit.equipped_items:
            return []
        if not self._consume_action_budget():
            return []
        if float(self.realism_cfg.drag_fail_prob) > 0.0 and self.rng.random() < float(self.realism_cfg.drag_fail_prob):
            self.penalty_stats["drag_failures"] += 1
            return []
        self.wrench_count -= 1
        detached = list(unit.equipped_items)
        unit.equipped_items.clear()
        unit.emblem_bonds.clear()
        self._overflow_items(detached)
        return detached

    # ------------------------------------------------------------------
    # 主循环推进 (1-1 -> 3-7)
    # ------------------------------------------------------------------
    def step_round(self, agent: Any) -> Optional[SimRoundTrace]:
        if self.done:
            return None
        stage_spec = self.get_current_stage_spec()
        if stage_spec is None:
            self.done = True
            self.cleared = True
            return None

        stage_id = str(stage_spec.get("stage_id", f"1-{self.round_index + 1}"))
        plane = int(stage_spec.get("plane", 1))
        node_type = str(stage_spec.get("node_type", "combat"))
        # 「变宝为废」按位面重置（每个位面首次合成触发）
        if plane != self._craft_fail_plane:
            self._craft_fail_plane = plane
            self.craft_fail_used = False
        self.round_actions_used = 0
        self._round_action_limit = self._sample_round_action_limit()
        self._budget_cutoff_this_round = False
        gold_start = self.gold
        hp_before = self.hp
        income_breakdown = {"base": 0, "interest": 0, "streak": 0, "bonus": 0}
        modal_events: List[str] = []
        actions_taken: List[str] = []
        extra_enemy_mult = 1.0

        # 0. 延迟金币兑现（如奇美拉·画饼王：进入 15 个节点后发放）
        if self._delayed_gold_queue:
            still_pending: List[Tuple[int, int]] = []
            for trig_r, g_amt in self._delayed_gold_queue:
                if self.round_index >= trig_r:
                    self.gold += g_amt
                    self.total_gold_earned += g_amt
                    income_breakdown["bonus"] += g_amt
                else:
                    still_pending.append((trig_r, g_amt))
            self._delayed_gold_queue = still_pending

        # 1. 回合收入 & 自然经验（严格仅在上一节点为战斗节点后结算；非战斗补给节点不白发 6 轮经济与经验）
        if self.round_index > 0 and self._last_node_was_combat:
            base_inc = self._compute_base_income(plane, stage_id, node_type)
            interest_inc = self.compute_interest()
            streak_inc = self.compute_win_streak_bonus()
            bonus_inc = int(self.modifiers.round_gold_bonus)
            total_inc = base_inc + interest_inc + streak_inc + bonus_inc
            self.gold += total_inc
            self.total_gold_earned += total_inc
            income_breakdown.update({"base": base_inc, "interest": interest_inc, "streak": streak_inc, "bonus": income_breakdown["bonus"] + bonus_inc})
            self.add_exp(int(self.bundle.economy.get("natural_exp_per_round", 2)))

        # 2. 每节点自动免费刷新商店（若锁定则保留上回合商店并自动解锁）
        if self.shop_locked and self.shop_slots:
            self.shop_locked = False
        else:
            self.refresh_shop(free=True)

        # 3. 节点基础晶矿球掉落并拾取（英雄晶矿掉落异步独立于当前未刷新商店）
        orbs = generate_stage_mineral_orbs(self, stage_spec, plane=plane, node_type=node_type)
        orbs_opened = self.open_mineral_orbs(orbs)

        # 4. 节点弹窗处理（补给/遭遇已接通；奇兽花园仅在激活>=3人时每平面触发 1 次）
        modal_queue = list(stage_spec.get("triggers_modal") or [])
        if (
            plane not in self._chimera_triggered_planes
            and self.combat_model.compute_active_bonds(self.field_units).get("奇兽花园", 0) >= 3
            and "chimera_garden" not in modal_queue
        ):
            modal_queue.append("chimera_garden")
            self._chimera_triggered_planes.add(plane)
        for modal_kind in modal_queue:
            evt, enc_mult = resolve_modal_node(self, agent, str(modal_kind), stage_id=stage_id, plane=plane)
            if evt:
                modal_events.append(evt)
            extra_enemy_mult *= enc_mult

        # 5. 智能体整备阶段（商店买卖/D牌/买经验 + 部署/替换/穿装/扳手转移）
        actions_taken.extend(agent.act_prep(self, stage_id=stage_id, plane=plane, node_type=node_type))

        # 6. 战斗结算（补给节点跳过战斗）
        combat_rep: Optional[CombatReport] = None
        if node_type != "supply":
            self._last_node_was_combat = True
            combat_rep = self.combat_model.resolve_battle(
                stage_id=stage_id,
                plane=plane,
                node_type=node_type,
                difficulty=self.config.difficulty,
                field_units=self.field_units,
                modifiers=self.modifiers,
                rng=self.rng,
                extra_enemy_mult=extra_enemy_mult,
            )
            if combat_rep.won:
                self.wins += 1
                self.win_streak += 1
                # BWIKI 真实规则：1-9 / 2-7 首领节点通关奖励简易武装
                if node_type == "boss" and plane in (1, 2):
                    self.add_random_basic_item()
            else:
                self.losses += 1
                self.win_streak = 0
                next_hp = self.hp - combat_rep.hp_loss
                # 实机真实保底（名刀/保险机制）：每局首次致命伤害锁 1 点生命值
                if next_hp <= 0 and self.hp > 1 and not self._fatal_guard_used:
                    self._fatal_guard_used = True
                    self.hp = 1
                else:
                    self.hp = max(0, next_hp)
            active_bonds = combat_rep.active_bonds
        else:
            self._last_node_was_combat = False
            active_bonds = self.combat_model.compute_active_bonds(self.field_units)

        trace = SimRoundTrace(
            round_index=self.round_index,
            stage_id=stage_id,
            plane=plane,
            node_type=node_type,
            level=self.level,
            exp=self.exp,
            gold_start=gold_start,
            gold_end=self.gold,
            income_breakdown=income_breakdown,
            hp_before=hp_before,
            hp_after=self.hp,
            win_streak_after=self.win_streak,
            combat=combat_rep,
            field_units=[{"role": u.role_name, "cost": u.cost, "star": u.star, "zone": u.zone, "items": list(u.equipped_items)} for u in self.field_units],
            bench_units=[{"role": u.role_name, "cost": u.cost, "star": u.star} for u in self.bench_units],
            bag_items=list(self.bag_items),
            active_bonds=active_bonds,
            orbs_opened=orbs_opened,
            modal_events=modal_events,
            actions_taken=actions_taken,
        )
        if self.config.record_traces:
            self.traces.append(trace)

        self.round_index += 1
        if self.hp <= 0:
            self.done = True
            self.cleared = False
        elif self.round_index >= len(self.bundle.stage_flow):
            self.done = True
            self.cleared = True
        return trace

    def _compute_grade(self) -> str:
        if not self.cleared:
            return "FAIL"
        if self.hp >= 100:
            return "SSS"
        if self.hp >= 90:
            return "SS"
        if self.hp >= 70:
            return "S"
        if self.hp >= 40:
            return "A"
        return "B"

    def run_episode(self, agent: Any) -> SimMatchSummary:
        if hasattr(agent, "on_match_start"):
            agent.on_match_start(self)
        last_stage = "1-1"
        while not self.done:
            tr = self.step_round(agent)
            if tr is not None:
                last_stage = tr.stage_id

        final_bonds = self.combat_model.compute_active_bonds(self.field_units)
        sorted_bonds = sorted(final_bonds.items(), key=lambda kv: kv[1], reverse=True)
        main_bond = getattr(agent, "main_bond", "") or (sorted_bonds[0][0] if sorted_bonds else "")
        support_bonds = [b for b, c in sorted_bonds if b != main_bond and c >= 2][:3]
        return SimMatchSummary(
            seed=self.config.seed,
            difficulty=self.config.difficulty,
            cleared=self.cleared,
            final_stage=last_stage,
            rounds_played=self.round_index,
            final_hp=self.hp,
            final_level=self.level,
            rank_grade=self._compute_grade(),
            wins=self.wins,
            losses=self.losses,
            main_bond=main_bond,
            support_bonds=support_bonds,
            final_board=[
                {"role_name": u.role_name, "cost": u.cost, "star": u.star, "zone": u.zone, "items": list(u.equipped_items)}
                for u in self.field_units
            ],
            final_bonds=final_bonds,
            three_star_units=sorted(self.get_three_star_roles()),
            total_gold_earned=self.total_gold_earned,
            total_refreshes=self.total_refreshes,
            total_exp_buys=self.total_exp_buys,
            total_crystal_drops=self.total_crystal_drops,
            selected_env=self.modifiers.selected_env,
            selected_strategies=list(self.modifiers.selected_strategies),
            selected_adventure=self.modifiers.selected_adventure,
            affixes=list(self.modifiers.active_affixes),
            realism=self.realism_cfg.name,
            penalty_stats=dict(self.penalty_stats),
            traces=list(self.traces),
        )
