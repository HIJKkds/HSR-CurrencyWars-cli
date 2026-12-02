# -*- coding: utf-8 -*-
"""
autochess/sim/combat_evaluator.py - 宏观战力评估与概率战斗结算模块

把上场阵容（费用、星级、羁绊档位、前后排合规性、成装/散件、奇遇/策略/主角光环修正）
映射为可校准的战力值，并与当前关卡难度/位面/词缀敌方战力曲线对比，给出确定性可复现的胜负与扣血。
"""
from __future__ import annotations

import math
import random
from typing import Dict, List, Sequence, Tuple

from sim.data_loader import SimDataBundle
from sim.schemas import SimActiveModifiers, SimUnit

# 基础单体战力：高费卡与高星级具备非线性跃迁
_COST_BASE_POWER: Dict[int, float] = {1: 11.0, 2: 16.5, 3: 24.0, 4: 36.0, 5: 54.0}
_STAR_MULT: Dict[int, float] = {1: 1.0, 2: 1.85, 3: 3.25}


class CombatEvaluator:
    """战力打分与战斗胜负/扣血评估器。"""

    def __init__(self, bundle: SimDataBundle) -> None:
        self.bundle = bundle
        self.basic_set = set(bundle.basic_items)
        self.advanced_set = set(bundle.advanced_items)

    def compute_active_bonds(self, field_units: Sequence[SimUnit]) -> Dict[str, int]:
        """按去重角色名统计场上各羁绊人数。"""
        seen_roles = set()
        counts: Dict[str, int] = {}
        for u in field_units:
            if u.role_name in seen_roles:
                continue
            seen_roles.add(u.role_name)
            for b in u.bonds:
                counts[b] = counts.get(b, 0) + 1
        return counts

    def compute_team_power(
        self,
        field_units: Sequence[SimUnit],
        modifiers: SimActiveModifiers,
    ) -> Tuple[float, Dict[str, int]]:
        """计算当前上阵小队综合战力与激活羁绊统计。"""
        active_bonds = self.compute_active_bonds(field_units)
        if not field_units:
            return 0.0, active_bonds

        unit_power = 0.0
        halo_targets = {target for _, target in modifiers.selected_halos if target}

        for u in field_units:
            base = _COST_BASE_POWER.get(max(1, min(5, int(u.cost))), 12.0)
            star_m = _STAR_MULT.get(max(1, min(3, int(u.star))), 1.0)
            p = base * star_m

            # 站位合规性微调（前排站后排或纯后排站前排略降效）
            if u.preferred_row != "both" and u.zone in ("front", "back") and u.zone != u.preferred_row:
                p *= 0.90

            # 装备战力：成装价值远高于散件，主 C 满 3 成装有额外联动增益
            adv_cnt = 0
            comp_cnt = 0
            for it in u.equipped_items:
                if it in self.advanced_set or (it not in self.basic_set and it):
                    adv_cnt += 1
                else:
                    comp_cnt += 1
            equip_bonus = adv_cnt * (14.0 + 3.0 * u.cost) + comp_cnt * 4.5
            if adv_cnt >= 3:
                equip_bonus *= 1.18
            p += equip_bonus

            # 主角光环持有者获得显著战力加成
            if u.role_name in halo_targets:
                p *= 1.18

            unit_power += p

        # 羁绊档位加成（支持高段位 2/2/2 多拼图与深羁绊 4/6/8 双路径）
        bond_power = 0.0
        for bname, cnt in active_bonds.items():
            tiers = self.bundle.bond_tiers.get(bname) or [2, 4, 6]
            reached = [t for t in tiers if cnt >= t]
            if not reached:
                continue
            tier_idx = len(reached)  # 1, 2, 3...
            highest = reached[-1]
            bond_power += 12.0 * tier_idx + 4.5 * highest

        # 投资策略 / 投资环境数量带来的中后期隐性强度成长
        meta_bonus = 1.0 + 0.05 * len(modifiers.selected_strategies) + (0.04 if modifiers.selected_env else 0.0)
        total = (unit_power + bond_power) * meta_bonus * max(0.5, float(modifiers.team_power_mult))
        return total, active_bonds

    def get_enemy_power(
        self,
        stage_id: str,
        plane: int,
        node_type: str,
        difficulty: str,
        modifiers: SimActiveModifiers,
    ) -> float:
        bm = self.bundle.combat_benchmark
        curve = bm.get("stage_power_curve", {})
        base = float(curve.get(stage_id, 40.0 * plane))
        diff_cfg = (bm.get("difficulty_tiers") or {}).get(difficulty, {})
        diff_mult = float(diff_cfg.get("enemy_power_mult", 1.0))
        plane_mult = float(modifiers.plane_enemy_mults.get(plane, 1.0))
        boss_mult = float(modifiers.boss_enemy_mult) if node_type == "boss" else 1.0
        return base * diff_mult * float(modifiers.enemy_power_mult) * plane_mult * boss_mult

    def resolve_battle(
        self,
        *,
        stage_id: str,
        plane: int,
        node_type: str,
        difficulty: str,
        field_units: Sequence[SimUnit],
        modifiers: SimActiveModifiers,
        rng: random.Random,
    ) -> Tuple[bool, int, float, float, Dict[str, int]]:
        """执行单回合战斗判定，返回 (won, hp_loss, team_power, enemy_power, active_bonds)。"""
        team_power, active_bonds = self.compute_team_power(field_units, modifiers)
        enemy_power = self.get_enemy_power(stage_id, plane, node_type, difficulty, modifiers)

        if team_power <= 0.0:
            win_prob = 0.0
        else:
            # 温度与敌方战力成比例，保证前期和后期概率曲线平滑一致
            temp = max(12.0, enemy_power * 0.14)
            z = max(-12.0, min(12.0, (team_power - enemy_power) / temp))
            win_prob = 1.0 / (1.0 + math.exp(-z))

        won = rng.random() < win_prob
        if won:
            return True, 0, team_power, enemy_power, active_bonds

        # 计算战败扣血
        hp_rules = self.bundle.combat_benchmark.get("hp_loss_rules", {})
        base_map = hp_rules.get("base_by_plane", {"1": 8, "2": 14, "3": 20})
        base_loss = float(base_map.get(str(plane), 10))
        if node_type == "boss":
            base_loss += float(hp_rules.get("boss_extra", 6))

        deficit_ratio = max(0.0, (enemy_power - team_power) / max(1.0, enemy_power))
        deficit_extra = deficit_ratio * float(hp_rules.get("deficit_scale", 12.0))

        diff_cfg = (self.bundle.combat_benchmark.get("difficulty_tiers") or {}).get(difficulty, {})
        diff_hp_mult = float(diff_cfg.get("hp_loss_mult", 1.0))
        max_loss = int(hp_rules.get("max_loss_per_round", 35))
        loss = int(round((base_loss + deficit_extra) * diff_hp_mult * float(modifiers.hp_loss_mult)))
        loss = max(1, min(max_loss, loss))
        return False, loss, team_power, enemy_power, active_bonds
