# -*- coding: utf-8 -*-
"""
core/season - 赛季资产、SSOT 仓储、静态数据与模糊匹配子系统
"""
from core.season.environment_matcher import EnvironmentMatcher
from core.season.fuzzy_matcher import FuzzyCardMatcher, ProtagonistHaloMatcher, extract_stage_code, load_stage_schedule
from core.season.manager import SeasonAssetManager, get_season_manager, normalize_equipment_variant_name
from core.season.recommender import Recommender
from core.season.repository import DataRepository, get_data_repository
from core.season.schema import (
    BondConfig,
    BondInteractionMode,
    CharacterConfig,
    EmpowermentConfig,
    EquipmentCategory,
    EquipmentConfig,
    PolicyHyperParams,
    PositioningMode,
    RoleTraitConfig,
    SeasonManifest,
    SeasonRulesConfig,
    StrategyCardConfig,
)
from core.season.strategy_matcher import StrategyMatcher

__all__ = [
    "DataRepository",
    "get_data_repository",
    "SeasonAssetManager",
    "get_season_manager",
    "normalize_equipment_variant_name",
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
    "FuzzyCardMatcher",
    "ProtagonistHaloMatcher",
    "extract_stage_code",
    "load_stage_schedule",
    "Recommender",
    "StrategyMatcher",
    "EnvironmentMatcher",
]
