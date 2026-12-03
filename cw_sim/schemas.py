# -*- coding: utf-8 -*-
"""
cw_sim/schemas.py - 独立货币战争仿真框架 (cw_sim) 共享数据结构契约（零外部依赖）
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class CharacterSpec:
    name: str
    cost: int
    bonds: Tuple[str, ...]
    preferred_row: str = "front"  # "front" | "back" | "both"
    role_types: Tuple[str, ...] = ()  # ("主c", "辅助", "生存")
    tags: Tuple[str, ...] = ()
    recommended_items: Tuple[str, ...] = ()


@dataclass
class SimMineralOrb:
    """基础晶矿/奖励球结构（金币球、散件球、成装球、英雄球）。"""

    kind: str  # "gold" | "basic_item" | "advanced_item" | "hero" | "wrench"
    value: Any  # gold: int, item: str, hero: str (role_name)
    source: str = "stage_drop"


@dataclass
class SimUnit:
    uid: int
    role_name: str
    cost: int
    star: int = 1
    bonds: Tuple[str, ...] = ()
    role_types: Tuple[str, ...] = ()
    preferred_row: str = "front"
    zone: str = "bench"  # "front" | "back" | "bench"
    slot_idx: int = 0
    equipped_items: List[str] = field(default_factory=list)
    emblem_bonds: List[str] = field(default_factory=list)

    @property
    def effective_bonds(self) -> Tuple[str, ...]:
        if not self.emblem_bonds:
            return self.bonds
        return tuple(dict.fromkeys((*self.bonds, *self.emblem_bonds)))

    @property
    def copies_consumed(self) -> int:
        if self.star >= 3:
            return 9
        if self.star == 2:
            return 3
        return 1


@dataclass
class SimShopSlot:
    slot_idx: int
    role_name: str
    cost: int
    bonds: Tuple[str, ...] = ()
    purchased: bool = False
    drawn_from_pool: bool = True
    ocr_missed: bool = False


@dataclass
class SimRealismConfig:
    """真实对局失误与操作落后惩罚模型配置。

    用于模拟自动化模型在实局中遇到的四类损耗：
      1. 词缀压力：A8 默认自动抽取 4 条真实负词缀（不再裸跑 0 词缀）；
      2. 感知失误：商店 OCR 漏看角色、弹窗卡片错选、晶矿球漏拾取；
      3. 执行与耗时落后：单回合整备操作预算截断、Win32 拖拽滑脱、装备错挂；
      4. 局内自动战斗折损：游戏内置自动 AI 空大/错集火/慢奶导致的攻防效率衰减。
    """

    name: str = "ideal"
    auto_affix_count: int = 0
    action_budget_per_round: float = 0.0  # 0 表示不限制；支持小数（如 16.0）
    shop_ocr_miss_prob: float = 0.0
    drag_fail_prob: float = 0.0
    modal_ocr_noise_prob: float = 0.0
    mineral_miss_prob: float = 0.0
    equip_misplace_prob: float = 0.0
    auto_battle_efficiency: float = 1.0
    # 软性自动战斗缺陷惩罚：提高敌人等效血量 +50%~+100%（1.50~2.00），替代旧版双轴平方塌陷
    enemy_ehp_soft_mult: float = 1.0


REALISM_PRESETS: Dict[str, SimRealismConfig] = {
    "ideal": SimRealismConfig(
        name="ideal",
        auto_affix_count=0,
        action_budget_per_round=0.0,
        shop_ocr_miss_prob=0.0,
        drag_fail_prob=0.0,
        modal_ocr_noise_prob=0.0,
        mineral_miss_prob=0.0,
        equip_misplace_prob=0.0,
        auto_battle_efficiency=1.0,
        enemy_ehp_soft_mult=1.0,
    ),
    "realistic": SimRealismConfig(
        name="realistic",
        auto_affix_count=4,
        action_budget_per_round=18.0,
        shop_ocr_miss_prob=0.03,
        drag_fail_prob=0.03,
        modal_ocr_noise_prob=0.05,
        mineral_miss_prob=0.03,
        equip_misplace_prob=0.04,
        auto_battle_efficiency=1.0,
        enemy_ehp_soft_mult=1.65,
    ),
    "harsh": SimRealismConfig(
        name="harsh",
        auto_affix_count=4,
        action_budget_per_round=15.0,
        shop_ocr_miss_prob=0.04,
        drag_fail_prob=0.04,
        modal_ocr_noise_prob=0.07,
        mineral_miss_prob=0.04,
        equip_misplace_prob=0.05,
        auto_battle_efficiency=1.0,
        enemy_ehp_soft_mult=1.90,
    ),
}


def resolve_realism_config(
    realism: Optional[Any] = "ideal",
    overrides: Optional[Dict[str, Any]] = None,
) -> SimRealismConfig:
    """将预设名或 SimRealismConfig 解析为标准化配置，支持字段级覆写。"""
    if isinstance(realism, SimRealismConfig):
        base = SimRealismConfig(**realism.__dict__)
    else:
        key = str(realism or "ideal").strip().lower()
        if key not in REALISM_PRESETS:
            raise ValueError(f"unsupported realism preset: {realism!r} (expected one of {sorted(REALISM_PRESETS)})")
        base = SimRealismConfig(**REALISM_PRESETS[key].__dict__)
    if overrides:
        for k, v in overrides.items():
            if not hasattr(base, k):
                raise ValueError(f"unknown realism override field: {k!r}")
            setattr(base, k, v)
    return base


@dataclass
class SimActiveModifiers:
    extra_pop: int = 0
    interest_cap_delta: int = 0
    round_gold_bonus: int = 0
    refresh_cost_delta: int = 0
    free_refreshes_banked: int = 0
    team_dps_mult: float = 1.0
    team_ehp_mult: float = 1.0
    team_power_mult: float = 1.0
    enemy_hp_mult: float = 1.0
    enemy_ehp_soft_mult: float = 1.0  # 软性自动战斗缺陷惩罚（敌人等效血量 +50%~+100%）
    enemy_atk_mult: float = 1.0
    enemy_speed_pct: float = 0.0
    plane_enemy_mults: Dict[int, float] = field(default_factory=dict)
    boss_enemy_mult: float = 1.0
    non_boss_enemy_mult: float = 1.0
    countdown_delta_pct: float = 0.0  # 词缀如 决战在即/时间刺客 对倒计时行动值窗口的修正
    combat_countdown_delta_pct: float = 0.0  # 仅普通/精英战斗倒计时修正（如 战个痛快 -15%）
    boss_countdown_delta_pct: float = 0.0    # 仅首领战倒计时修正（如 战个痛快 +10%）
    hp_loss_mult: float = 1.0
    selected_env: Optional[str] = None
    selected_strategies: List[str] = field(default_factory=list)
    selected_halos: List[Tuple[str, str]] = field(default_factory=list)  # (halo_name, target_role)
    selected_adventure: Optional[str] = None
    active_affixes: List[str] = field(default_factory=list)


@dataclass
class CombatReport:
    """双轴攻防+倒计时行动值战斗结算输出。"""

    won: bool
    hp_loss: int
    win_prob: float
    team_dps: float
    team_ehp: float
    team_power: float
    enemy_power: float
    clear_time_ratio: float  # <1.0 表示在倒计时行动值内清场，>1.0 表示超时未清场
    active_bonds: Dict[str, int]
    breakdown: Dict[str, float] = field(default_factory=dict)


@dataclass
class SimConfig:
    difficulty: str = "A8_20"
    initial_level: int = 3
    initial_hp: int = 100
    initial_gold: int = 6
    bench_size: int = 9
    shop_slots: int = 5
    max_bag_items: int = 10
    adventure: Optional[str] = None
    affixes: List[str] = field(default_factory=list)
    seed: int = 42
    max_shop_steps_per_round: int = 24
    record_traces: bool = True
    realism: str = "ideal"
    realism_overrides: Dict[str, Any] = field(default_factory=dict)
    allow_duplicate_deploy: bool = False
    agent_params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SimRoundTrace:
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
    combat: Optional[CombatReport]
    field_units: List[Dict[str, Any]]
    bench_units: List[Dict[str, Any]]
    bag_items: List[str]
    active_bonds: Dict[str, int]
    orbs_opened: List[str] = field(default_factory=list)
    modal_events: List[str] = field(default_factory=list)
    actions_taken: List[str] = field(default_factory=list)


@dataclass
class SimMatchSummary:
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
    realism: str = "ideal"
    penalty_stats: Dict[str, int] = field(default_factory=dict)
    traces: List[SimRoundTrace] = field(default_factory=list)

    def to_dict(self, include_traces: bool = False) -> Dict[str, Any]:
        out: Dict[str, Any] = {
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
            "realism": self.realism,
            "penalty_stats": dict(self.penalty_stats),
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
                    "win_streak_after": t.win_streak_after,
                    "won": t.combat.won if t.combat else None,
                    "team_power": round(t.combat.team_power, 1) if t.combat else 0.0,
                    "enemy_power": round(t.combat.enemy_power, 1) if t.combat else 0.0,
                    "clear_time_ratio": round(t.combat.clear_time_ratio, 3) if t.combat else 0.0,
                    "field_units": t.field_units,
                    "active_bonds": t.active_bonds,
                    "orbs_opened": t.orbs_opened,
                    "modal_events": t.modal_events,
                }
                for t in self.traces
            ]
        return out
