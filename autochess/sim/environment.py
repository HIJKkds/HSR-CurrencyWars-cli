# -*- coding: utf-8 -*-
"""
autochess/sim/environment.py - 货币战争无头运营/宏观博弈仿真环境 (1-1 -> 3-7)

核心不变量（严格对齐用户实机规则与 BWIKI 数据）：
1. 初始 Lv3、初始小队生命 100（受词缀如「开局不利 -10」修正）。
2. 连胜奖励：1 连胜 +1G、2 连胜 +2G、≥3 连胜 +3G，战败立即清零；无连败奖励。
3. 利息：每 10 金币 +1G，最高 +5G（受词缀/奇遇/策略 interest_cap_delta 修正）。
4. 卡池默认每张卡 9 张；晶矿掉落角色与当前未刷新商店异步独立：
   - 晶矿先掉落使某角色达 3★ 时，未刷新的商店仍保留该卡；
   - 反之未刷新商店里有该卡时，晶矿仍可掉落并合出 3★；
   - 仅在下一次刷新商店时才按「已 3★ 集合 + 卡池余量」过滤。
5. 自动 3 合 1 升星（1★×3 -> 2★, 2★×3 -> 3★），合并装备（超出 3 格自动退回背包）。
"""
from __future__ import annotations

import random
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from sim.card_pool import SharedCardPool
from sim.combat_evaluator import CombatEvaluator
from sim.data_loader import CharacterSpec, SimDataBundle, load_sim_data
from sim.schemas import (
    SimActiveModifiers,
    SimConfig,
    SimMatchSummary,
    SimRoundTrace,
    SimShopSlot,
    SimUnit,
)


class CurrencyWarSimEnv:
    """可复现、可单步推进也可整局运行的货币战争无头仿真器。"""

    def __init__(
        self,
        config: Optional[SimConfig] = None,
        bundle: Optional[SimDataBundle] = None,
    ) -> None:
        self.config = config or SimConfig()
        self.bundle = bundle or load_sim_data()
        self.rng = random.Random(int(self.config.seed))
        self.pool = SharedCardPool(self.bundle)
        self.combat = CombatEvaluator(self.bundle)

        self._next_uid: int = 1
        self.round_index: int = 0
        self.level: int = int(self.config.initial_level)
        self.exp: int = 0
        self.gold: int = int(self.config.initial_gold)
        self.hp: int = int(self.config.initial_hp)
        self.win_streak: int = 0
        self.wins: int = 0
        self.losses: int = 0
        self.total_gold_earned: int = 0
        self.total_refreshes: int = 0
        self.total_exp_buys: int = 0
        self.total_crystal_drops: int = 0

        self.field_units: List[SimUnit] = []
        self.bench_units: List[SimUnit] = []
        self.bag_items: List[str] = []
        self.shop_slots: List[SimShopSlot] = []
        self.modifiers = SimActiveModifiers()
        self.traces: List[SimRoundTrace] = []
        self.done: bool = False
        self.cleared: bool = False

        self.reset(seed=self.config.seed)

    # ------------------------------------------------------------------
    # 初始化与基础查询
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
        self.hp = int(self.bundle.combat_benchmark.get("initial_team_hp", self.config.initial_hp))
        self.win_streak = 0
        self.wins = 0
        self.losses = 0
        self.total_gold_earned = self.gold
        self.total_refreshes = 0
        self.total_exp_buys = 0
        self.total_crystal_drops = 0

        self.field_units = []
        self.bench_units = []
        self.bag_items = []
        self.shop_slots = []
        self.traces = []
        self.done = False
        self.cleared = False
        self.modifiers = SimActiveModifiers(
            selected_adventure=self.config.adventure,
            active_affixes=list(self.config.affixes),
        )
        self._apply_initial_adventure_and_affixes()

    def _apply_initial_adventure_and_affixes(self) -> None:
        bm = self.bundle.combat_benchmark
        adv = self.config.adventure
        if adv and isinstance(bm.get("adventures"), dict) and adv in bm["adventures"]:
            self._apply_modifier_dict(bm["adventures"][adv])

        affix_map = bm.get("affix_modifiers", {})
        for af in self.config.affixes:
            if isinstance(affix_map, dict) and af in affix_map:
                self._apply_modifier_dict(affix_map[af])

    def _apply_modifier_dict(self, eff: Dict[str, Any]) -> None:
        if not isinstance(eff, dict):
            return
        self.modifiers.extra_pop += int(eff.get("extra_pop", 0) or 0)
        self.modifiers.interest_cap_delta += int(eff.get("interest_cap_delta", 0) or 0)
        self.modifiers.round_gold_bonus += int(eff.get("round_gold_bonus", 0) or 0)
        self.modifiers.refresh_cost_delta += int(eff.get("refresh_cost_delta", 0) or 0)
        self.modifiers.free_refreshes_banked += int(eff.get("free_refreshes_banked", 0) or 0)
        if eff.get("team_power_mult"):
            self.modifiers.team_power_mult *= float(eff["team_power_mult"])
        if eff.get("enemy_power_mult"):
            self.modifiers.enemy_power_mult *= float(eff["enemy_power_mult"])
        if eff.get("boss_enemy_mult"):
            self.modifiers.boss_enemy_mult *= float(eff["boss_enemy_mult"])
        if eff.get("hp_loss_mult"):
            self.modifiers.hp_loss_mult *= float(eff["hp_loss_mult"])
        if eff.get("initial_hp_delta"):
            self.hp = max(1, self.hp + int(eff["initial_hp_delta"]))
        if isinstance(eff.get("plane_enemy_mults"), dict):
            for pk, mv in eff["plane_enemy_mults"].items():
                pi = int(pk)
                self.modifiers.plane_enemy_mults[pi] = self.modifiers.plane_enemy_mults.get(pi, 1.0) * float(mv)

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
        return max(0, base + int(self.modifiers.refresh_cost_delta))

    @property
    def max_level(self) -> int:
        return int(self.bundle.economy.get("max_level", 10))

    def get_three_star_roles(self) -> Set[str]:
        return {u.role_name for u in (self.field_units + self.bench_units) if u.star >= 3}

    def get_current_stage_spec(self) -> Optional[Dict[str, Any]]:
        if 0 <= self.round_index < len(self.bundle.stage_flow):
            return self.bundle.stage_flow[self.round_index]
        return None

    # ------------------------------------------------------------------
    # 经济计算（连胜 1/2/3 + 利息 10G/+1 上限 5）
    # ------------------------------------------------------------------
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
        # 严格对齐用户规则：1 连胜 +1, 2 连胜 +2, >=3 连胜 +3
        return min(3, s)

    def _compute_base_income(self, plane: int, stage_id: str, node_type: str) -> int:
        cfg = self.bundle.economy.get("base_round_income", {})
        if not isinstance(cfg, dict):
            return 4
        if node_type == "boss" and "boss" in cfg:
            return int(cfg["boss"])
        p_key = f"plane{plane}"
        if p_key in cfg and isinstance(cfg[p_key], dict):
            # 取 stage_id 的第二段作为小关号
            try:
                sub = int(str(stage_id).split("-")[1])
            except Exception:
                sub = 1
            r_key = f"round{min(5, max(1, sub))}"
            if r_key in cfg[p_key]:
                return int(cfg[p_key][r_key])
            vals = [int(v) for v in cfg[p_key].values() if isinstance(v, (int, float))]
            return vals[-1] if vals else 4
        return int(cfg.get(str(plane), 4))

    def get_sell_refund(self, unit: SimUnit) -> int:
        tbl = self.bundle.economy.get("sell_refund_table", {})
        c_map = tbl.get(str(unit.cost), {})
        val = c_map.get(str(unit.star))
        if val is not None:
            return int(val)
        return max(1, unit.cost * unit.copies_consumed)

    # ------------------------------------------------------------------
    # 经验与等级
    # ------------------------------------------------------------------
    def _exp_needed(self, level: int) -> Optional[int]:
        if level >= self.max_level:
            return None
        tbl = self.bundle.economy.get("exp_to_next_level", {})
        val = tbl.get(str(level))
        return int(val) if val is not None else None

    def add_exp(self, amount: int) -> int:
        """增加经验并自动连续升级，返回升级次数。"""
        if amount <= 0 or self.level >= self.max_level:
            return 0
        self.exp += int(amount)
        ups = 0
        while self.level < self.max_level:
            need = self._exp_needed(self.level)
            if need is None or self.exp < need:
                break
            self.exp -= need
            self.level += 1
            ups += 1
        return ups

    def buy_exp(self) -> bool:
        if self.level >= self.max_level:
            return False
        cost = int(self.bundle.economy.get("buy_exp_cost", 4))
        gain = int(self.bundle.economy.get("buy_exp_gain", 4))
        if self.gold < cost:
            return False
        self.gold -= cost
        self.total_exp_buys += 1
        self.add_exp(gain)
        return True

    # ------------------------------------------------------------------
    # 单位、升星、商店与晶矿异步掉落
    # ------------------------------------------------------------------
    def _make_unit(self, spec: CharacterSpec, zone: str = "bench", slot_idx: int = 0) -> SimUnit:
        u = SimUnit(
            uid=self._next_uid,
            role_name=spec.name,
            cost=spec.cost,
            star=1,
            bonds=spec.bonds,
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

    def _can_merge_on_gain(self, role_name: str) -> bool:
        """即使备战席满，若手里已有 2 张同角色 1★（可立即 3 合 1），依然允许买入/拾取。"""
        all_u = self.field_units + self.bench_units
        one_stars = [u for u in all_u if u.role_name == role_name and u.star == 1]
        return len(one_stars) >= 2

    def _try_merge_stars(self, role_name: str) -> bool:
        """递归执行 3 合 1 升星（优先保留场上单位，保留装备并将溢出装备退回背包）。"""
        merged_any = False
        for target_star in (1, 2):
            while True:
                matches = [
                    u for u in (self.field_units + self.bench_units)
                    if u.role_name == role_name and u.star == target_star
                ]
                if len(matches) < 3:
                    break
                # 优先保留场上带装备最多的单位作为主体
                matches.sort(
                    key=lambda u: (1 if u.zone != "bench" else 0, len(u.equipped_items), -u.uid),
                    reverse=True,
                )
                host = matches[0]
                consumed = matches[1:3]
                host.star = target_star + 1
                for c in consumed:
                    for it in c.equipped_items:
                        if len(host.equipped_items) < 3:
                            host.equipped_items.append(it)
                        elif len(self.bag_items) < self.config.max_bag_items:
                            self.bag_items.append(it)
                    if c in self.field_units:
                        self.field_units.remove(c)
                    elif c in self.bench_units:
                        self.bench_units.remove(c)
                merged_any = True
        return merged_any

    def add_hero_to_roster(self, spec: CharacterSpec) -> Tuple[bool, bool]:
        """将新获得的 1★ 英雄加入备战席并触发自动升星；返回 (added_or_merged, overflow_sold)。"""
        free_slot = self._free_bench_slot()
        if free_slot is not None:
            self.bench_units.append(self._make_unit(spec, zone="bench", slot_idx=free_slot))
            self._try_merge_stars(spec.name)
            return True, False

        if self._can_merge_on_gain(spec.name):
            self.bench_units.append(self._make_unit(spec, zone="bench", slot_idx=self.config.bench_size))
            self._try_merge_stars(spec.name)
            # 清理临时超界槽位编号
            for idx, u in enumerate(self.bench_units):
                if u.slot_idx >= self.config.bench_size:
                    slot = self._free_bench_slot()
                    u.slot_idx = slot if slot is not None else idx
            return True, False

        # 备战席满且无法合并：自动折算金币
        self.gold += spec.cost
        self.total_gold_earned += spec.cost
        return False, True

    def refresh_shop(self, *, free: bool = False) -> bool:
        if not free:
            if self.modifiers.free_refreshes_banked > 0:
                self.modifiers.free_refreshes_banked -= 1
            else:
                cost = self.refresh_cost
                if self.gold < cost:
                    return False
                self.gold -= cost
            self.total_refreshes += 1

        self.shop_slots = self.pool.roll_shop(
            self.level,
            self.rng,
            current_shop=self.shop_slots,
            three_star_roles=self.get_three_star_roles(),
            slot_count=self.config.shop_slots,
        )
        return True

    def buy_shop_slot(self, slot_idx: int) -> bool:
        target = next((s for s in self.shop_slots if s.slot_idx == slot_idx and not s.purchased), None)
        if target is None:
            return False
        if self.gold < target.cost:
            return False
        spec = self.bundle.characters.get(target.role_name)
        if spec is None:
            return False
        if self._free_bench_slot() is None and not self._can_merge_on_gain(spec.name):
            return False

        self.gold -= target.cost
        target.purchased = True
        self.add_hero_to_roster(spec)
        return True

    def trigger_crystal_hero_drop(self, preferred_cost: Optional[int] = None) -> Optional[str]:
        """触发晶矿英雄掉落（严格与当前未刷新的商店异步独立）。"""
        spec = self.pool.draw_crystal_drop_hero(
            self.level,
            self.rng,
            preferred_cost=preferred_cost,
            three_star_roles=self.get_three_star_roles(),
        )
        if spec is None:
            return None
        self.total_crystal_drops += 1
        self.add_hero_to_roster(spec)
        return spec.name

    def sell_unit(self, uid: int) -> int:
        unit = next((u for u in self.bench_units if u.uid == uid), None)
        if unit is not None:
            self.bench_units.remove(unit)
        else:
            unit = next((u for u in self.field_units if u.uid == uid), None)
            if unit is None:
                return 0
            self.field_units.remove(unit)

        refund = self.get_sell_refund(unit)
        self.gold += refund
        self.total_gold_earned += refund
        self.pool.return_sold_unit(unit.role_name, copies=unit.copies_consumed)
        for it in unit.equipped_items:
            if len(self.bag_items) < self.config.max_bag_items:
                self.bag_items.append(it)
        return refund

    def deploy_unit(self, uid: int, row: Optional[str] = None) -> bool:
        if self.current_pop >= self.max_pop:
            return False
        unit = next((u for u in self.bench_units if u.uid == uid), None)
        if unit is None:
            return False
        target_row = row if row in ("front", "back") else ("back" if unit.preferred_row == "back" else "front")
        self.bench_units.remove(unit)
        unit.zone = target_row
        unit.slot_idx = len(self.field_units)
        self.field_units.append(unit)
        return True

    def replace_field_unit(self, bench_uid: int, field_uid: int) -> bool:
        b_unit = next((u for u in self.bench_units if u.uid == bench_uid), None)
        f_unit = next((u for u in self.field_units if u.uid == field_uid), None)
        if b_unit is None or f_unit is None:
            return False
        b_slot = b_unit.slot_idx
        f_zone = "back" if b_unit.preferred_row == "back" else "front"
        f_slot = f_unit.slot_idx

        self.bench_units.remove(b_unit)
        self.field_units.remove(f_unit)

        b_unit.zone = f_zone
        b_unit.slot_idx = f_slot
        f_unit.zone = "bench"
        f_unit.slot_idx = b_slot

        self.field_units.append(b_unit)
        self.bench_units.append(f_unit)
        return True

    def equip_bag_item(self, bag_idx: int, target_uid: int) -> bool:
        """从背包装备一件散件或成装到场上角色；若满足合成配方自动合成进阶装备。"""
        if not (0 <= bag_idx < len(self.bag_items)):
            return False
        unit = next((u for u in self.field_units if u.uid == target_uid), None)
        if unit is None:
            return False
        item_name = self.bag_items[bag_idx]
        basic_set = set(self.bundle.basic_items)

        # 检查是否可与角色身上已有散件自动合成进阶装备
        if item_name in basic_set:
            for idx, existing in enumerate(unit.equipped_items):
                if existing in basic_set:
                    key = tuple(sorted((item_name, existing)))
                    adv = self.bundle.synthesis_recipes.get(key)
                    if adv:
                        self.bag_items.pop(bag_idx)
                        unit.equipped_items[idx] = adv
                        return True

        if len(unit.equipped_items) >= 3:
            return False
        self.bag_items.pop(bag_idx)
        unit.equipped_items.append(item_name)
        return True

    def add_random_basic_item(self) -> Optional[str]:
        if len(self.bag_items) >= self.config.max_bag_items or not self.bundle.basic_items:
            return None
        it = self.rng.choice(self.bundle.basic_items)
        self.bag_items.append(it)
        return it

    # ------------------------------------------------------------------
    # 回合主循环与结算
    # ------------------------------------------------------------------
    def _sample_drop_count(self, spec_val: Any) -> int:
        if isinstance(spec_val, (list, tuple)) and len(spec_val) >= 2:
            lo, hi = int(spec_val[0]), int(spec_val[1])
            return self.rng.randint(min(lo, hi), max(lo, hi))
        if isinstance(spec_val, (int, float)):
            return max(0, int(spec_val))
        return 0

    def step_round(self, agent: Any) -> Optional[SimRoundTrace]:
        """推进 1 个完整小关（收入 -> 刷新 -> 掉落/弹窗 -> 策略整备 -> 战斗结算）。"""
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
        gold_start = self.gold
        hp_before = self.hp
        income_breakdown = {"base": 0, "interest": 0, "streak": 0, "bonus": 0, "drops": 0}
        modal_events: List[str] = []
        actions_taken: List[str] = []

        # 1. 回合开始收入 & 自然经验（首关 1-1 不重复结算上一关战果收入，仅发初始资源与刷新）
        if self.round_index > 0:
            base_inc = self._compute_base_income(plane, stage_id, node_type)
            interest_inc = self.compute_interest()
            streak_inc = self.compute_win_streak_bonus()
            bonus_inc = int(self.modifiers.round_gold_bonus)
            total_inc = base_inc + interest_inc + streak_inc + bonus_inc
            self.gold += total_inc
            self.total_gold_earned += total_inc
            income_breakdown.update(
                {"base": base_inc, "interest": interest_inc, "streak": streak_inc, "bonus": bonus_inc}
            )
            self.add_exp(int(self.bundle.economy.get("natural_exp_per_round", 2)))

        # 2. 每节点自动免费刷新商店 1 次
        self.refresh_shop(free=True)

        # 3. 节点随机掉落（晶矿英雄掉落异步于商店）
        drops = stage_spec.get("expected_drops") or {}
        n_items = self._sample_drop_count(drops.get("equip_piece", drops.get("items", 0)))
        n_crystals = self._sample_drop_count(drops.get("crystal", drops.get("crystal_heroes", 0)))
        n_gold = self._sample_drop_count(drops.get("gold", 0))
        if n_gold > 0:
            self.gold += n_gold
            self.total_gold_earned += n_gold
            income_breakdown["drops"] = n_gold
        for _ in range(n_items):
            self.add_random_basic_item()
        for _ in range(n_crystals):
            dropped = self.trigger_crystal_hero_drop()
            if dropped:
                actions_taken.append(f"crystal_drop:{dropped}")

        # 4. 触发弹窗节点（投资环境 / 投资策略 / 补给 / 茶歇 / 奇美拉 / 主角光环 / 遭遇）
        for modal_kind in stage_spec.get("triggers_modal") or []:
            evt = agent.handle_modal(self, str(modal_kind), stage_id=stage_id, plane=plane)
            if evt:
                modal_events.append(evt)

        # 5. 策略整备阶段（商店买卖/D牌/买经验 + 备战部署/替换/穿装）
        prep_acts = agent.act_prep_phase(self, stage_id=stage_id, plane=plane, node_type=node_type)
        actions_taken.extend(prep_acts)

        # 6. 战斗结算（补给节点无战斗）
        won: Optional[bool] = None
        team_power, active_bonds = self.combat.compute_team_power(self.field_units, self.modifiers)
        enemy_power = 0.0
        if node_type != "supply":
            won, hp_loss, team_power, enemy_power, active_bonds = self.combat.resolve_battle(
                stage_id=stage_id,
                plane=plane,
                node_type=node_type,
                difficulty=self.config.difficulty,
                field_units=self.field_units,
                modifiers=self.modifiers,
                rng=self.rng,
            )
            if won:
                self.wins += 1
                self.win_streak += 1
            else:
                self.losses += 1
                self.win_streak = 0
                self.hp = max(0, self.hp - hp_loss)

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
            won=won,
            team_power=team_power,
            enemy_power=enemy_power,
            field_units=[f"{u.role_name}({u.star}★)" for u in self.field_units],
            bench_units=[f"{u.role_name}({u.star}★)" for u in self.bench_units],
            active_bonds=active_bonds,
            actions_taken=actions_taken,
            modal_events=modal_events,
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
        if self.hp >= 90:
            return "SSS"
        if self.hp >= 70:
            return "SS"
        if self.hp >= 40:
            return "S"
        if self.hp >= 20:
            return "A"
        return "B"

    def run_episode(self, agent: Any) -> SimMatchSummary:
        """完整运行一局 1-1 -> 3-7 仿真并返回结算摘要。"""
        if hasattr(agent, "on_match_start"):
            agent.on_match_start(self)

        last_stage = "1-1"
        while not self.done:
            tr = self.step_round(agent)
            if tr is not None:
                last_stage = tr.stage_id

        _, final_bonds = self.combat.compute_team_power(self.field_units, self.modifiers)
        main_bond = getattr(getattr(agent, "policy_engine", None), "main_bond", "") or ""
        support_bonds = (
            list(agent.policy_engine.get_active_support_bonds())
            if hasattr(getattr(agent, "policy_engine", None), "get_active_support_bonds")
            else []
        )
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
                {
                    "role_name": u.role_name,
                    "cost": u.cost,
                    "star": u.star,
                    "zone": u.zone,
                    "items": list(u.equipped_items),
                }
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
            traces=list(self.traces),
        )
