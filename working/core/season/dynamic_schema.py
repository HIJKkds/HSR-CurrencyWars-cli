# -*- coding: utf-8 -*-
"""
core/season/dynamic_schema.py - 局内动态数据表与羁绊引擎强类型契约 (Pydantic V2)

两层数据管理架构 (Two-Tier Data Architecture)：
- Tier 1: 预加载不可变底表 (Static Base Tables)：全量英雄基础四维数值、羁绊断点阶梯与前/后台百分比加成；
- Tier 2: 响应式局内动态表 (Reactive Dynamic In-Game Tables)：唯一去重英雄集合、转职星徽增量、阿哈通配符、战力乘区汇总。
"""
from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Literal, Optional, Set
from pydantic import BaseModel, Field


class SynergyTierQuality(str, Enum):
    NONE = "NONE"
    BRONZE = "BRONZE"
    SILVER = "SILVER"
    GOLD = "GOLD"
    PRISMATIC = "PRISMATIC"


class StatModifier(BaseModel):
    """单条数值属性加成契约"""
    property_type: str = Field(..., description="属性枚举代码 (如 hp_pct, atk_pct, spd_pct, dmg_reduction)")
    value: float = Field(default=0.0, description="加成数值")
    is_ratio: bool = Field(default=True, description="是否为百分比乘区")


class SynergyTierDefinition(BaseModel):
    """单个羁绊档位阶梯配置定义"""
    tier_level: int = Field(..., ge=1, description="档位序号 (1, 2, 3...)")
    required_count: int = Field(..., ge=1, description="达成该档位所需棋子数")
    quality: SynergyTierQuality = Field(default=SynergyTierQuality.BRONZE, description="品质徽章颜色")
    stat_bonuses: List[StatModifier] = Field(default_factory=list, description="该档位赋予的数值加成列表")


class StaticSynergyDefinition(BaseModel):
    """Tier 1: 预加载只读不可变羁绊底表数据结构"""
    synergy_id: str = Field(..., description="羁绊唯一ID (如 trailblaze_silver_rail, starry_chamber)")
    name: str = Field(..., description="羁绊中文名 (如 开拓银轨, 千星商会)")
    breakpoints: List[int] = Field(default_factory=list, description="断点阶梯序列 (如 [2, 4, 6])")
    member_character_ids: List[str] = Field(default_factory=list, description="属于该羁绊的原生角色ID集合")
    tier_definitions: Dict[int, SynergyTierDefinition] = Field(default_factory=dict, description="档位详情映射 (档位级别 -> 档位定义)")


class StaticChampionData(BaseModel):
    """Tier 1: 预加载只读不可变角色四维底表数据结构"""
    char_id: str = Field(..., description="角色ID (如 firefly, jingliu)")
    name: str = Field(..., description="角色规范中文名 (如 流萤, 镜流)")
    cost: int = Field(default=1, ge=1, le=7, description="购买费用")
    base_hp: int = Field(default=1000, description="基础生命值")
    base_atk: int = Field(default=100, description="基础攻击力")
    base_def: int = Field(default=80, description="基础防御力")
    base_spd: int = Field(default=100, description="基础速度")
    bonds: List[str] = Field(default_factory=list, description="原生所属羁绊列表")
    preferred_position: Literal["front", "back", "flex"] = Field(default="flex", description="推荐站位偏好")


class ActiveSynergyState(BaseModel):
    """Tier 2: 响应式局内实时动态羁绊计算全息状态"""
    synergy_id: str = Field(..., description="羁绊ID")
    name: str = Field(..., description="羁绊中文名")
    distinct_champions: List[str] = Field(default_factory=list, description="场上已去重的该羁绊有效英雄列表")
    emblem_holders: List[str] = Field(default_factory=list, description="通过转职星徽获得该羁绊的棋子列表")
    wildcard_count: int = Field(default=0, description="通配符额外增量 (如阿哈神迹)")
    total_effective_count: int = Field(default=0, description="综合有效计数 = 去重数 + 星徽数 + 通配数")
    active_tier_level: int = Field(default=0, description="当前激活的档位级别 (0 表示未激活)")
    quality: SynergyTierQuality = Field(default=SynergyTierQuality.NONE, description="当前档位品质")
    deficit_to_next: Optional[int] = Field(default=None, description="距离下一激活档位的差额 (0 表示已满档)")
    aggregated_bonuses: Dict[str, float] = Field(default_factory=dict, description="当前档位赋予的全部数值属性乘区汇总")

    @property
    def is_active(self) -> bool:
        return self.active_tier_level > 0


class LiveDynamicStateTables(BaseModel):
    """Tier 2: 局内宏观对局实时动态环境表"""
    stage_phase: str = Field(default="2-1", description="当前大关与小阶段 (如 2-3, 3-1)")
    round_number: int = Field(default=1, ge=1)
    current_gold: int = Field(default=0, ge=0)
    current_pop: int = Field(default=1, ge=1, le=10)
    max_pop: int = Field(default=10)
    interest_tier: int = Field(default=0, ge=0, le=5, description="当前锁定的利息档位 (min(5, gold // 10))")
    player_hp: int = Field(default=100, ge=0, le=100)
    streak_count: int = Field(default=0, description="连胜为正，连败为负")
    shop_slots_names: List[str] = Field(default_factory=list, description="当前商店 5 槽位展示的角色名称")
    bench_occupied_count: int = Field(default=0, ge=0, le=8)
