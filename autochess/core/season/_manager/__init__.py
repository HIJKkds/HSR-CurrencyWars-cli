# -*- coding: utf-8 -*-
"""
core/season/_manager - SeasonAssetManager 内部加载、名称解析与静态底表构建子模块
"""
from core.season._manager.dataset_builder import build_static_synergy_dataset
from core.season._manager.loaders import (
    build_ocr_lexicon,
    load_aliases,
    load_bonds,
    load_characters,
    load_equipment,
    load_strategies,
    normalize_equipment_variant_name,
)
from core.season._manager.resolver import cached_resolve, resolve_canonical_name

__all__ = [
    "normalize_equipment_variant_name",
    "load_aliases",
    "load_characters",
    "load_bonds",
    "load_equipment",
    "load_strategies",
    "build_ocr_lexicon",
    "resolve_canonical_name",
    "cached_resolve",
    "build_static_synergy_dataset",
]
