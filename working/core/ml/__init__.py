# -*- coding: utf-8 -*-
"""
core/ml - 轻量化阵容推理与攻略先验机器学习管线（Phase 1 & Phase 2 基础架构）
"""
from __future__ import annotations

from core.ml.dataset_builder import LineupDatasetBuilder, LineupRankingDataset, RankingGroup
from core.ml.feature_extractor import FEATURE_NAMES, LineupFeatureExtractor
from core.ml.guide_parser import GuideParser
from core.ml.schema import (
    GuideLineupRecord,
    LineupTrainingSample,
    OpeningConditionSpec,
    StageLineupSnapshot,
    StageRoleUnit,
    load_lineup_records_jsonl,
    save_lineup_records_jsonl,
)

__all__ = [
    "StageRoleUnit",
    "StageLineupSnapshot",
    "OpeningConditionSpec",
    "GuideLineupRecord",
    "LineupTrainingSample",
    "GuideParser",
    "LineupFeatureExtractor",
    "LineupDatasetBuilder",
    "LineupRankingDataset",
    "RankingGroup",
    "FEATURE_NAMES",
    "save_lineup_records_jsonl",
    "load_lineup_records_jsonl",
]
