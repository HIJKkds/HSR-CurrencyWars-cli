# -*- coding: utf-8 -*-
"""
A:/working/core/season/schema.py - 赛季资源包强类型数据契约 (Pydantic V2)
"""
from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field


class PositioningMode(str, Enum):
    FRONT_ONLY = "FRONT_ONLY"   # 纯前台 (前排专属)
    BACK_ONLY = "BACK_ONLY"     # 纯后台 (后排专属)
    DUAL_ROLE = "DUAL_ROLE"     # 前后台皆可 (双定位动态赋能)

    @classmethod
    def from_cn_label(cls, label: str) -> "PositioningMode":
        clean = (label or "").strip()
        if clean in ("前后排", "前后台", "皆可", "DUAL_ROLE"):
            return cls.DUAL_ROLE
        if clean in ("后排", "后台", "BACK_ONLY"):
            return cls.BACK_ONLY
        if clean in ("前排", "前台", "FRONT_ONLY"):
            return cls.FRONT_ONLY
        return cls.DUAL_ROLE


class BondInteractionMode(str, Enum):
    NONE = "NONE"                         # 普通多人羁绊
    PASSIVE_INDEPENDENT = "PASSIVE"       # 自动生效型独立羁绊 (如 幻乐之主)
    TARGET_ALLY_UNIT = "TARGET_ALLY_UNIT" # 上阵触发选择队友契约遮罩 (如 巡海游侠 / 盗火行者)
    MODAL_SELECTION = "MODAL_SELECTION"   # 触发专属模态选择窗


class EmpowermentConfig(BaseModel):
    front_base_bonus: float = Field(default=10.0, description="前排落位基础效用加成")
    back_base_bonus: float = Field(default=10.0, description="后排落位基础效用加成")
    bond_row_preference: Dict[str, Literal["FRONT", "BACK"]] = Field(
        default_factory=dict,
        description="当特定主羁绊激活时，双定位角色优先去前排还是后排",
    )


class CharacterConfig(BaseModel):
    char_id: str = Field(..., description="角色唯一标识或拼音缩写，对应 gallery 文件名")
    name: str = Field(..., description="角色标准中文名")
    aliases: List[str] = Field(default_factory=list, description="别名、简称与常见OCR误识词")
    cost: int = Field(default=1, ge=1, le=5)
    position_mode: PositioningMode = PositioningMode.DUAL_ROLE
    empowerment: EmpowermentConfig = Field(default_factory=EmpowermentConfig)
    multi_bonds: List[str] = Field(default_factory=list, description="所属多人羁绊名称列表")
    independent_bond: Optional[str] = None
    is_core_carry: bool = Field(default=False, description="是否可作为阵容核心主C培养")
    max_star_limit: int = Field(default=3, ge=3, le=4)
    recommended_items: List[str] = Field(default_factory=list)
    base_score: float = Field(default=100.0, description="角色基础评分")


class BondConfig(BaseModel):
    bond_id: str
    name: str
    category: Literal["MULTI", "INDEPENDENT"] = "MULTI"
    breakpoints: List[int] = Field(default_factory=lambda: [2, 4, 6])
    tier_weight: float = Field(default=1.0, description="羁绊全局强度权重")
    base_weight: float = Field(default=1.0, description="羁绊基础权重")
    interaction_mode: BondInteractionMode = BondInteractionMode.NONE


class EquipmentCategory(str, Enum):
    BASIC = "BASIC"               # 简易散件 (可2合1)
    DIAMOND = "DIAMOND"           # 红钻/蓝钻
    ADVANCED = "ADVANCED"         # 进阶装备/特权装备
    EMBLEM = "EMBLEM"             # 阵营/流派转职星徽
    FUNCTIONAL = "FUNCTIONAL"     # 拆装扳手/重铸器/冶金炉/投影仪/武装箱 (严禁当普通装备穿戴!)


class EquipmentConfig(BaseModel):
    equip_id: str
    name: str
    aliases: List[str] = Field(default_factory=list)
    category: EquipmentCategory
    raw_source: Optional[str] = None
    recipes: List[Tuple[str, str]] = Field(default_factory=list, description="展开后的二元合成配方列表")
    granted_bond: Optional[str] = Field(default=None, description="若是转职星徽，赋予的羁绊名称")
    weight: Optional[float] = Field(default=None, description="装备权重（仅基础装备和进阶装备生效）")


class StrategyCardConfig(BaseModel):
    card_id: str
    name: str
    card_type: Literal["ENVIRONMENT", "STRATEGY", "ADVISOR"]
    rarity: Literal["SILVER", "GOLD", "PRISMATIC", "NORMAL"] = "NORMAL"
    base_score: float = 50.0
    is_economy_boost: bool = False
    grants_4star_cost1: bool = False
    synergy_bond_bonuses: Dict[str, float] = Field(default_factory=dict)
    ocr_keywords: List[str] = Field(default_factory=list)


class PolicyHyperParams(BaseModel):
    standard_interest_floor: int = 50
    standard_buy_exp_threshold: int = 54
    standard_reroll_threshold: int = 52
    overclock_reroll_threshold: int = 10
    eviction_utility_min_gain: float = 15.0
    backbone_type: Literal["dinov2", "mobilenet_v3"] = "dinov2"
    similarity_thresholds: Dict[str, float] = Field(
        default_factory=lambda: {"slot_shop": 0.76, "slot_front": 0.68, "slot_bench": 0.68, "slot_item": 0.74}
    )


class RoleTraitConfig(BaseModel):
    """特殊机制角色元数据配置契约（供 Layer ② TraitRegistry 通用驱动）"""
    model_config = ConfigDict(extra="allow")

    canonical_id: Optional[str] = None
    aliases: List[str] = Field(default_factory=list)
    keywords: List[str] = Field(default_factory=list)
    is_special_entity: bool = False
    protected_from_sell: bool = False
    bypass_star_roi: bool = False
    bypass_star_synthesis: bool = False
    non_star: bool = False
    exclude_from_team_stars: bool = False
    wildcard_synergy: Optional[str] = None
    wildcard_bonus: int = 0
    exclusive_items: List[str] = Field(default_factory=list)
    default_tier: int = 0
    tier_thresholds: List[Dict[str, Any]] = Field(default_factory=list)
    twin_group_id: Optional[str] = None
    preferred_row: Optional[str] = None
    summons_twin: Optional[str] = None
    summoned_by: Optional[str] = None
    has_bond_modal_select: bool = False
    ranger_excluded: bool = False
    bond_interaction: Optional[str] = None


class SeasonRulesConfig(BaseModel):
    model_config = ConfigDict(extra="allow")

    season_id: str = Field(default="season_4_7", description="规则配置所属赛季标识")
    season_name: str = Field(default="货币战争：入画奇航", description="规则配置所属赛季名称")
    candidate_main_bonds: List[str] = Field(
        default_factory=lambda: [
            "开拓银轨", "幻月游戏", "仙舟舰队", "千星商会", "奇兽花园",
            "梦境交织", "黄金大饭店", "云上五骁", "小小巨人", "少女乐队",
            "星核猎手", "星间旅人", "追击", "连击", "召唤", "反击",
            "群攻", "能量", "击破", "持续伤害", "欢愉", "守护", "治疗",
        ],
        description="候选主羁绊池",
    )
    high_cost_support_roles: List[str] = Field(
        default_factory=list,
        description="用户指定/自定义的特定高费辅助角色名单",
    )
    hero_root_mapping: Dict[str, str] = Field(
        default_factory=dict,
        description="跨形态英雄到根英雄的规范映射",
    )
    same_hero_equiv_groups: List[List[str]] = Field(
        default_factory=list,
        description="场上互斥的同名/跨形态英雄等价组",
    )
    twin_unit_groups: List[List[str]] = Field(
        default_factory=list,
        description="双生同体角色组（同组多实体在场共占 1 人口）",
    )
    ranger_excluded_roles: List[str] = Field(
        default_factory=list,
        description="巡海游侠赋能排除角色名单",
    )
    dreamweave_default_roles: List[str] = Field(
        default_factory=list,
        description="梦境交织默认基础角色名单",
    )
    role_traits: Dict[str, RoleTraitConfig] = Field(
        default_factory=dict,
        description="特殊机制角色元数据定义",
    )
    bond_special_interactions: Dict[str, Dict[str, Any]] = Field(
        default_factory=dict,
        description="羁绊专属商店/弹窗交互配置",
    )
    stage_schedule_ref: Dict[str, Any] = Field(
        default_factory=dict,
        description="阶段节点调度表配置引用",
    )


class SeasonManifest(BaseModel):
    season_id: str
    season_name: str
    version: str = "2.0.0"
    data_ssot: Optional[str] = None
    base_resolution: Tuple[int, int] = (1920, 1080)
    hyperparams: PolicyHyperParams = Field(default_factory=PolicyHyperParams)
    characters: Dict[str, CharacterConfig] = Field(default_factory=dict)
    bonds: Dict[str, BondConfig] = Field(default_factory=dict)
    equipment: Dict[str, EquipmentConfig] = Field(default_factory=dict)
    strategy_cards: Dict[str, StrategyCardConfig] = Field(default_factory=dict)
    rules: SeasonRulesConfig = Field(default_factory=SeasonRulesConfig)


__all__ = [
    "PositioningMode",
    "BondInteractionMode",
    "EmpowermentConfig",
    "CharacterConfig",
    "BondConfig",
    "EquipmentCategory",
    "EquipmentConfig",
    "StrategyCardConfig",
    "PolicyHyperParams",
    "RoleTraitConfig",
    "SeasonRulesConfig",
    "SeasonManifest",
]
