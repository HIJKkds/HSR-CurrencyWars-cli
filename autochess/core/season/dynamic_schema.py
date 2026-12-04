"""core/season/dynamic_schema.py - Tier-1 静态底表与 Tier-2 局内动态表 Pydantic V2 契约"""
from __future__ import annotations
from enum import Enum
from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field
class SynergyTierQuality(str, Enum):
    NONE = "NONE"; BRONZE = "BRONZE"; SILVER = "SILVER"; GOLD = "GOLD"; PRISMATIC = "PRISMATIC"
class StatModifier(BaseModel):
    property_type: str; value: float = 0.0; is_ratio: bool = True
class SynergyTierDefinition(BaseModel):
    tier_level: int = Field(..., ge=1); required_count: int = Field(..., ge=1); quality: SynergyTierQuality = SynergyTierQuality.BRONZE; stat_bonuses: List[StatModifier] = Field(default_factory=list)
class StaticSynergyDefinition(BaseModel):
    synergy_id: str; name: str; breakpoints: List[int] = Field(default_factory=list); member_character_ids: List[str] = Field(default_factory=list); tier_definitions: Dict[int, SynergyTierDefinition] = Field(default_factory=dict)
class StaticChampionData(BaseModel):
    char_id: str; name: str; cost: int = Field(default=1, ge=1, le=7); base_hp: int = 1000; base_atk: int = 100; base_def: int = 80; base_spd: int = 100; bonds: List[str] = Field(default_factory=list); preferred_position: Literal["front", "back", "flex"] = "flex"
class ActiveSynergyState(BaseModel):
    synergy_id: str; name: str; distinct_champions: List[str] = Field(default_factory=list); emblem_holders: List[str] = Field(default_factory=list); wildcard_count: int = 0; total_effective_count: int = 0; active_tier_level: int = 0; quality: SynergyTierQuality = SynergyTierQuality.NONE
    deficit_to_next: Optional[int] = None; aggregated_bonuses: Dict[str, float] = Field(default_factory=dict)
    @property
    def is_active(self) -> bool: return self.active_tier_level > 0
