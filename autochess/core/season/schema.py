"""core/season/schema.py - 赛季资源包强类型数据契约 (Pydantic V2)"""
from __future__ import annotations
from enum import Enum
from typing import Any, Dict, List, Literal, Optional, Tuple
from pydantic import BaseModel, ConfigDict, Field
class PositioningMode(str, Enum):
    FRONT_ONLY = "FRONT_ONLY"; BACK_ONLY = "BACK_ONLY"; DUAL_ROLE = "DUAL_ROLE"
    @classmethod
    def from_cn_label(cls, label: str) -> "PositioningMode":
        clean = (label or "").strip()
        if clean in ("前后排", "前后台", "皆可", "DUAL_ROLE"): return cls.DUAL_ROLE
        if clean in ("后排", "后台", "BACK_ONLY"): return cls.BACK_ONLY
        if clean in ("前排", "前台", "FRONT_ONLY"): return cls.FRONT_ONLY
        return cls.DUAL_ROLE
class BondInteractionMode(str, Enum):
    NONE = "NONE"; PASSIVE_INDEPENDENT = "PASSIVE"; TARGET_ALLY_UNIT = "TARGET_ALLY_UNIT"; MODAL_SELECTION = "MODAL_SELECTION"
class EmpowermentConfig(BaseModel):
    front_base_bonus: float = 10.0; back_base_bonus: float = 10.0; bond_row_preference: Dict[str, Literal["FRONT", "BACK"]] = Field(default_factory=dict)
class CharacterConfig(BaseModel):
    char_id: str; name: str; aliases: List[str] = Field(default_factory=list); cost: int = Field(default=1, ge=1, le=7); position_mode: PositioningMode = PositioningMode.DUAL_ROLE
    empowerment: EmpowermentConfig = Field(default_factory=EmpowermentConfig); multi_bonds: List[str] = Field(default_factory=list); independent_bond: Optional[str] = None; is_core_carry: bool = False
    max_star_limit: int = Field(default=3, ge=3, le=4); recommended_items: List[str] = Field(default_factory=list); base_score: float = 100.0
class BondConfig(BaseModel):
    bond_id: str; name: str; category: Literal["MULTI", "INDEPENDENT"] = "MULTI"; breakpoints: List[int] = Field(default_factory=lambda: [2, 4, 6]); tier_weight: float = 1.0; base_weight: float = 1.0; interaction_mode: BondInteractionMode = BondInteractionMode.NONE
class EquipmentCategory(str, Enum):
    BASIC = "BASIC"; DIAMOND = "DIAMOND"; ADVANCED = "ADVANCED"; EMBLEM = "EMBLEM"; FUNCTIONAL = "FUNCTIONAL"
class EquipmentConfig(BaseModel):
    equip_id: str; name: str; aliases: List[str] = Field(default_factory=list); category: EquipmentCategory; raw_source: Optional[str] = None; recipes: List[Tuple[str, str]] = Field(default_factory=list); granted_bond: Optional[str] = None; weight: Optional[float] = None
class StrategyCardConfig(BaseModel):
    card_id: str; name: str; card_type: Literal["ENVIRONMENT", "STRATEGY", "ADVISOR"]; rarity: Literal["SILVER", "GOLD", "PRISMATIC", "NORMAL"] = "NORMAL"; base_score: float = 50.0; is_economy_boost: bool = False; grants_4star_cost1: bool = False
    synergy_bond_bonuses: Dict[str, float] = Field(default_factory=dict); ocr_keywords: List[str] = Field(default_factory=list)
class PolicyHyperParams(BaseModel):
    standard_interest_floor: int = 50; standard_buy_exp_threshold: int = 54; standard_reroll_threshold: int = 52; overclock_reroll_threshold: int = 10; eviction_utility_min_gain: float = 15.0
    backbone_type: Literal["dinov2", "mobilenet_v3"] = "dinov2"; similarity_thresholds: Dict[str, float] = Field(default_factory=lambda: {"slot_shop": 0.76, "slot_front": 0.68, "slot_bench": 0.68, "slot_item": 0.74})
class RoleTraitConfig(BaseModel):
    model_config = ConfigDict(extra="allow"); canonical_id: Optional[str] = None; aliases: List[str] = Field(default_factory=list); keywords: List[str] = Field(default_factory=list); is_special_entity: bool = False; protected_from_sell: bool = False; unmovable: bool = False; equipment_locked: bool = False; bypass_star_roi: bool = False; bypass_star_synthesis: bool = False
    non_star: bool = False; exclude_from_team_stars: bool = False; wildcard_synergy: Optional[str] = None; wildcard_bonus: int = 0; exclusive_items: List[str] = Field(default_factory=list); default_tier: int = 0; tier_thresholds: List[Dict[str, Any]] = Field(default_factory=list)
    twin_group_id: Optional[str] = None; preferred_row: Optional[str] = None; summons_twin: Optional[str] = None; summoned_by: Optional[str] = None; has_bond_modal_select: bool = False; ranger_excluded: bool = False; bond_interaction: Optional[str] = None
_CANDIDATE_MAIN_BONDS = ( "开拓银轨", "幻月游戏", "仙舟舰队", "千星商会", "梦境交织", "黄金大饭店", "云上五骁", "小小巨人", "少女乐队", "星核猎手", "星间旅人", "追击", "连击", "召唤", "反击", "群攻", "能量", "击破", "持续伤害", "欢愉", "守护", "治疗", )
class SeasonRulesConfig(BaseModel):
    model_config = ConfigDict(extra="allow"); season_id: str = "season_4_7"; season_name: str = "货币战争：入画奇航"; candidate_main_bonds: List[str] = Field(default_factory=lambda: list(_CANDIDATE_MAIN_BONDS))
    high_cost_support_roles: List[str] = Field(default_factory=list); hero_root_mapping: Dict[str, str] = Field(default_factory=dict); same_hero_equiv_groups: List[List[str]] = Field(default_factory=list); twin_unit_groups: List[List[str]] = Field(default_factory=list)
    ranger_excluded_roles: List[str] = Field(default_factory=list); dreamweave_default_roles: List[str] = Field(default_factory=list)
    role_traits: Dict[str, RoleTraitConfig] = Field(default_factory=dict); bond_special_interactions: Dict[str, Dict[str, Any]] = Field(default_factory=dict); stage_schedule_ref: Dict[str, Any] = Field(default_factory=dict)
class SeasonManifest(BaseModel):
    season_id: str; season_name: str; version: str = "2.0.0"; data_ssot: Optional[str] = None; base_resolution: Tuple[int, int] = (1920, 1080); hyperparams: PolicyHyperParams = Field(default_factory=PolicyHyperParams); characters: Dict[str, CharacterConfig] = Field(default_factory=dict)
    bonds: Dict[str, BondConfig] = Field(default_factory=dict); equipment: Dict[str, EquipmentConfig] = Field(default_factory=dict); strategy_cards: Dict[str, StrategyCardConfig] = Field(default_factory=dict); rules: SeasonRulesConfig = Field(default_factory=SeasonRulesConfig)
__all__ = ["PositioningMode", "BondInteractionMode", "EmpowermentConfig", "CharacterConfig", "BondConfig", "EquipmentCategory", "EquipmentConfig", "StrategyCardConfig", "PolicyHyperParams", "RoleTraitConfig", "SeasonRulesConfig", "SeasonManifest",]
