# -*- coding: utf-8 -*-
"""
autochess/sim/schemas.py - 货币战争运营/宏观博弈仿真器核心数据结构
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class SimConfig:
    """单局/批量仿真配置参数。"""

    difficulty: str = "A8_20"  # "standard" | "A8_18" | "A8_20" 等
    initial_level: int = 3
    initial_hp: int = 100
    initial_gold: int = 6
    bench_size: int = 9
    shop_slots: int = 5
    max_bag_items: int = 10
    adventure: Optional[str] = None  # 例如 "绯绯狐" / "泡泡狼" / "周天鸽"
    affixes: List[str] = field(default_factory=list)
    seed: int = 42
    max_shop_steps_per_round: int = 24
    max_prep_steps_per_round: int = 24
    # 透传给 CurrencyWarPolicyEngine 的策略实验参数（用于 A/B 对照）
    policy_overrides: Dict[str, Any] = field(default_factory=dict)
    enable_lineup_model: bool = True
    record_traces: bool = True


@dataclass
class SimUnit:
    """仿真棋盘/备战席上的单位实例。"""

    uid: int
    role_name: str
    cost: int
    star: int = 1
    bonds: Tuple[str, ...] = ()
    preferred_row: str = "front"  # "front" | "back" | "both"
    zone: str = "bench"  # "front" | "back" | "bench"
    slot_idx: int = 0
    equipped_items: List[str] = field(default_factory=list)

    @property
    def copies_consumed(self) -> int:
        if self.star >= 3:
            return 9
        if self.star == 2:
            return 3
        return 1

    def to_policy_dict(self) -> Dict[str, Any]:
        return {
            "uid": self.uid,
            "role_name": self.role_name,
            "name": self.role_name,
            "cost": self.cost,
            "star": self.star,
            "bonds": list(self.bonds),
            "zone": self.zone,
            "slot_id": self.slot_idx,
            "slot_idx": self.slot_idx,
            "equipped_items": list(self.equipped_items),
            "box": [100 + self.slot_idx * 120, 400 if self.zone != "bench" else 820, 200 + self.slot_idx * 120, 520 if self.zone != "bench" else 940],
        }


@dataclass
class SimShopSlot:
    """商店单个卡槽状态（未刷新前与晶矿掉落异步独立）。"""

    slot_idx: int
    role_name: str
    cost: int
    bonds: Tuple[str, ...] = ()
    purchased: bool = False
    drawn_from_pool: bool = True

    def to_policy_dict(self) -> Dict[str, Any]:
        return {
            "index": self.slot_idx,
            "slot_idx": self.slot_idx,
            "role_name": self.role_name,
            "name": self.role_name,
            "cost": self.cost,
            "bonds": list(self.bonds),
            "purchased": self.purchased,
            "box": [320 + self.slot_idx * 240, 760, 520 + self.slot_idx * 240, 980],
        }


@dataclass
class SimActiveModifiers:
    """本局已生效的奇遇 / 投资环境 / 投资策略 / 主角光环 / 词缀结构化修正。"""

    extra_pop: int = 0
    interest_cap_delta: int = 0
    round_gold_bonus: int = 0
    refresh_cost_delta: int = 0
    free_refreshes_banked: int = 0
    team_power_mult: float = 1.0
    enemy_power_mult: float = 1.0
    plane_enemy_mults: Dict[int, float] = field(default_factory=dict)
    boss_enemy_mult: float = 1.0
    hp_loss_mult: float = 1.0
    selected_env: Optional[str] = None
    selected_strategies: List[str] = field(default_factory=list)
    selected_halos: List[Tuple[str, str]] = field(default_factory=list)  # (halo_name, target_role)
    selected_adventure: Optional[str] = None
    active_affixes: List[str] = field(default_factory=list)


@dataclass
class SimRoundTrace:
    """单小关仿真轨迹记录。"""

    round_index: int
    stage_id: str
    plane: int
    node_type: str
    level: int
    exp: int
    gold_start: int
    gold_end: int
    income_breakdown: Dict[str, int]
    hp_before: int
    hp_after: int
    win_streak_after: int
    won: Optional[bool]
    team_power: float
    enemy_power: float
    field_units: List[str]
    bench_units: List[str]
    active_bonds: Dict[str, int]
    actions_taken: List[str] = field(default_factory=list)
    modal_events: List[str] = field(default_factory=list)


@dataclass
class SimMatchSummary:
    """单局仿真结算摘要。"""

    seed: int
    difficulty: str
    cleared: bool
    final_stage: str
    rounds_played: int
    final_hp: int
    final_level: int
    rank_grade: str
    wins: int
    losses: int
    main_bond: str
    support_bonds: List[str]
    final_board: List[Dict[str, Any]]
    final_bonds: Dict[str, int]
    three_star_units: List[str]
    total_gold_earned: int
    total_refreshes: int
    total_exp_buys: int
    total_crystal_drops: int
    selected_env: Optional[str]
    selected_strategies: List[str]
    selected_adventure: Optional[str]
    affixes: List[str]
    traces: List[SimRoundTrace] = field(default_factory=list)

    def to_dict(self, include_traces: bool = False) -> Dict[str, Any]:
        out = {
            "seed": self.seed,
            "difficulty": self.difficulty,
            "cleared": self.cleared,
            "final_stage": self.final_stage,
            "rounds_played": self.rounds_played,
            "final_hp": self.final_hp,
            "final_level": self.final_level,
            "rank_grade": self.rank_grade,
            "wins": self.wins,
            "losses": self.losses,
            "main_bond": self.main_bond,
            "support_bonds": list(self.support_bonds),
            "final_board": list(self.final_board),
            "final_bonds": dict(self.final_bonds),
            "three_star_units": list(self.three_star_units),
            "total_gold_earned": self.total_gold_earned,
            "total_refreshes": self.total_refreshes,
            "total_exp_buys": self.total_exp_buys,
            "total_crystal_drops": self.total_crystal_drops,
            "selected_env": self.selected_env,
            "selected_strategies": list(self.selected_strategies),
            "selected_adventure": self.selected_adventure,
            "affixes": list(self.affixes),
        }
        if include_traces:
            out["traces"] = [
                {
                    "round_index": t.round_index,
                    "stage_id": t.stage_id,
                    "plane": t.plane,
                    "node_type": t.node_type,
                    "level": t.level,
                    "gold_start": t.gold_start,
                    "gold_end": t.gold_end,
                    "hp_before": t.hp_before,
                    "hp_after": t.hp_after,
                    "won": t.won,
                    "team_power": round(t.team_power, 1),
                    "enemy_power": round(t.enemy_power, 1),
                    "field_units": t.field_units,
                    "active_bonds": t.active_bonds,
                    "modal_events": t.modal_events,
                }
                for t in self.traces
            ]
        return out
