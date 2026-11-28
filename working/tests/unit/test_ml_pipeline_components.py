# -*- coding: utf-8 -*-
"""Unit tests for core/ml/feature_extractor.py, guide_parser.py, and dataset_builder.py."""
from __future__ import annotations

import inspect
import time

import numpy as np
import pytest

from core.decision.currency_war_policy import CurrencyWarPolicyEngine
from core.ml import feature_extractor as fe_mod
from core.ml.dataset_builder import LineupDatasetBuilder, is_achievement_farm_guide
from core.ml.feature_extractor import FEATURE_NAMES, LineupFeatureExtractor
from core.ml.guide_parser import GuideParser
from core.ml.schema import GuideLineupRecord, StageLineupSnapshot, StageRoleUnit


@pytest.fixture(scope="module")
def policy_engine():
    return CurrencyWarPolicyEngine()


@pytest.fixture(scope="module")
def sample_roles(policy_engine):
    # Pick real active S2 roles from SSOT policy_engine._char_costs
    roles = [r for r in sorted(policy_engine._char_costs.keys()) if r]
    assert len(roles) >= 8
    return roles


def _make_synthetic_guide(
    post_id: str,
    roles: list[str],
    *,
    title: str = "测试阵容攻略",
    main_bond: str = "开拓银轨",
) -> GuideLineupRecord:
    early_roles = roles[:4]
    mid_roles = roles[:6]
    final_roles = roles[:7]
    return GuideLineupRecord(
        post_id=post_id,
        title=title,
        roles=final_roles,
        main_bond=main_bond,
        support_bond="",
        main_carries=[final_roles[0]],
        early_stage=StageLineupSnapshot(
            stage="Early",
            front_roles=[StageRoleUnit(name=r, row="前排") for r in early_roles[:2]],
            back_roles=[StageRoleUnit(name=r, row="后排") for r in early_roles[2:]],
        ),
        mid_stage=StageLineupSnapshot(
            stage="Mid",
            front_roles=[StageRoleUnit(name=r, row="前排") for r in mid_roles[:3]],
            back_roles=[StageRoleUnit(name=r, row="后排") for r in mid_roles[3:]],
        ),
        final_stage=StageLineupSnapshot(
            stage="Final",
            front_roles=[StageRoleUnit(name=r, row="前排") for r in final_roles[:3]],
            back_roles=[StageRoleUnit(name=r, row="后排") for r in final_roles[3:]],
        ),
        quality_weight=2.0,
    )


class TestLineupFeatureExtractor:
    def test_feature_vector_is_strictly_30d_float32_finite(self, policy_engine, sample_roles):
        assert len(FEATURE_NAMES) == 30
        guide = _make_synthetic_guide("g1", sample_roles)
        ext = LineupFeatureExtractor(policy_engine=policy_engine, guide_records=[guide])

        vec = ext.extract_candidate_features(
            board_roles=sample_roles[:2],
            bench_roles=[sample_roles[2]],
            candidate_role=sample_roles[3],
            stage_plane=2,
            gold=25,
            current_pop=2,
            max_pop=6,
        )
        assert isinstance(vec, np.ndarray)
        assert vec.shape == (30,)
        assert vec.dtype == np.float32
        assert np.all(np.isfinite(vec))

        # Batch extraction and empty batch
        mat = ext.extract_batch(sample_roles[:2], [], sample_roles[2:5], stage_plane=1)
        assert mat.shape == (3, 30) and mat.dtype == np.float32 and np.all(np.isfinite(mat))
        empty_mat = ext.extract_batch([], [], [])
        assert empty_mat.shape == (0, 30) and empty_mat.dtype == np.float32

        # Boundary unknown/empty candidate
        unk = ext.extract_candidate_features([], [], "未知角色XYZ", gold=0, current_pop=0, max_pop=0)
        assert unk.shape == (30,) and unk.dtype == np.float32 and np.all(np.isfinite(unk))

    def test_feature_extractor_is_strictly_account_profile_agnostic(self, policy_engine, sample_roles):
        src = inspect.getsource(fe_mod)
        assert "account_profile" not in src

        ext = LineupFeatureExtractor(policy_engine=policy_engine)
        v1 = ext.extract_candidate_features(sample_roles[:1], [], sample_roles[2])
        # Even if a caller attaches account_profile to policy_engine, extractor ignores it
        setattr(policy_engine, "account_profile", {"owned_skins": ["x"], "rank": 999})
        try:
            v2 = ext.extract_candidate_features(sample_roles[:1], [], sample_roles[2])
        finally:
            if hasattr(policy_engine, "account_profile"):
                delattr(policy_engine, "account_profile")
        np.testing.assert_array_equal(v1, v2)


class TestGuideParser:
    def test_parse_official_lineup_valid_and_wrapper(self, policy_engine, sample_roles):
        parser = GuideParser(policy_engine=policy_engine, min_roles=4)
        raw_official = {
            "data": {
                "lineup": {
                    "id": "off-101",
                    "title": "T0 测试强力阵容",
                    "description": "<p>稳定上分阵容</p>",
                    "nickname": "攻略作者",
                    "tourn_detail": {
                        "season_id": "2",
                        "is_expired": False,
                        "role_stages": [
                            {
                                "stage": "early",
                                "front_roles": [{"name": sample_roles[0]}, {"name": sample_roles[1]}],
                                "back_roles": [{"name": sample_roles[2]}, {"name": sample_roles[3]}],
                            },
                            {
                                "stage": "final",
                                "front_roles": [{"name": sample_roles[0]}, {"name": sample_roles[1]}, {"name": sample_roles[2]}],
                                "back_roles": [{"name": sample_roles[3]}, {"name": sample_roles[4]}],
                            },
                        ],
                    },
                    "game_data": {"interact": {"like": 120, "favour": 80}},
                }
            }
        }
        rec = parser.parse_official_lineup(raw_official)
        assert rec is not None
        assert rec.post_id == "off-101"
        assert len(rec.roles) >= 4
        assert rec.early_stage is not None and rec.final_stage is not None
        assert rec.quality_weight > 0.0

    @pytest.mark.parametrize(
        "bad_payload",
        [
            None,
            {},
            [],
            "not-a-mapping",
            {"id": "exp-1", "tourn_detail": {"is_expired": True}},
            {"id": "s1-1", "tourn_detail": {"season_id": "1"}},
            {"id": "too-few", "tourn_detail": {"season_id": "2", "role_stages": []}},
        ],
    )
    def test_parse_official_lineup_rejects_invalid_and_expired_safely(self, policy_engine, bad_payload):
        parser = GuideParser(policy_engine=policy_engine, min_roles=4)
        assert parser.parse_official_lineup(bad_payload) is None

    def test_parse_post_and_parse_batch_tolerance(self, policy_engine, sample_roles):
        parser = GuideParser(policy_engine=policy_engine, min_roles=3)
        good_post = {
            "post_id": "p-1",
            "title": "T1 S2 阵容推荐",
            "content": "核心角色：" + " ".join(sample_roles[:4]),
            "like_num": 50,
            "collect_num": 20,
        }
        bad_post = {"post_id": "p-bad", "title": "S1 零和博弈旧版", "content": "仅限S1"}
        recs = parser.parse_batch([good_post, bad_post, {}])
        assert len(recs) == 1
        assert recs[0].post_id == "p-1"


class TestLineupDatasetBuilder:
    def test_build_small_synthetic_guides_split_groups_and_trap_tags(self, policy_engine, sample_roles):
        t0 = time.perf_counter()
        guides = [
            _make_synthetic_guide("g-train-1", sample_roles[:7], title="常规阵容A"),
            _make_synthetic_guide("g-train-2", sample_roles[1:8], title="常规阵容B"),
            _make_synthetic_guide("g-val-3", sample_roles[:7], title="常规阵容C"),
        ]
        assert is_achievement_farm_guide(GuideLineupRecord(post_id="af", title="两把拿完星琼解锁16羁绊", roles=sample_roles[:4])) is True
        assert is_achievement_farm_guide(guides[0]) is False

        builder = LineupDatasetBuilder(
            policy_engine=policy_engine,
            seed=42,
            samples_per_stage=2,
            negatives_per_group=3,
        )
        ds = builder.build(guides, val_ratio=0.33)
        elapsed = time.perf_counter() - t0
        assert elapsed < 2.0

        # Strict post_id train/val separation (no leakage)
        assert set(ds.train_guide_ids).isdisjoint(set(ds.val_guide_ids))
        assert len(ds.train_guide_ids) == 2 and len(ds.val_guide_ids) == 1

        assert ds.X_train.ndim == 2 and ds.X_train.shape[1] == 30 and ds.X_train.dtype == np.float32
        assert ds.X_val.ndim == 2 and ds.X_val.shape[1] == 30 and ds.X_val.dtype == np.float32
        assert np.all(np.isfinite(ds.X_train)) and np.all(np.isfinite(ds.X_val))
        assert len(ds.groups_train) > 0 and len(ds.groups_val) > 0

        for grp in ds.groups_train:
            assert len(grp.pos_indices) >= 1
            assert len(grp.neg_indices) >= 1
            assert all(ds.y_train[i] == 1.0 for i in grp.pos_indices)
            assert all(ds.y_train[i] == 0.0 for i in grp.neg_indices)
            assert set(grp.trap_neg_indices).issubset(set(grp.neg_indices))

        if builder._trap_roles:
            assert any(len(g.trap_neg_indices) > 0 for g in ds.groups_train)
