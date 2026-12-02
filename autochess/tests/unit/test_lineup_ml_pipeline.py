# -*- coding: utf-8 -*-
"""
tests/unit/test_lineup_ml_pipeline.py - Phase 1 & Phase 2 轻量阵容推理 ML 管线单元测试
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from core.decision.currency_war_policy import CurrencyWarPolicyEngine
from core.ml import (
    FEATURE_NAMES,
    GuideLineupRecord,
    GuideParser,
    LineupFeatureExtractor,
    LineupTrainingSample,
)
from core.ml.dataset_builder import LineupDatasetBuilder, is_achievement_farm_guide
from core.ml.schema import (
    StageLineupSnapshot,
    StageRoleUnit,
    load_lineup_records_jsonl,
    load_training_samples_jsonl,
    save_lineup_records_jsonl,
    save_training_samples_jsonl,
)
from tools import miyoushe_guide_harvester as harvester_mod


class TestMLSchemaRoundTrip(unittest.TestCase):
    """1. GuideLineupRecord & LineupTrainingSample 字典与 JSONL 往返验证"""

    def test_guide_lineup_record_jsonl_round_trip(self) -> None:
        records = [
            GuideLineupRecord(
                post_id="p_001",
                title="S2 T0 欢愉阿哈",
                source="miyoushe",
                season="S2",
                roles=["星神★阿哈", "砂金·戏浪", "银狼LV.999", "花火", "真珠"],
                main_bond="欢愉",
                support_bond="千星商会",
                main_carries=["砂金·戏浪", "银狼LV.999"],
                core_equipments=["欢愉星徽", "星航履"],
                tier_hint="T0",
                likes=120,
                bookmarks=85,
                quality_weight=5.88,
                created_at="2026-05-01T12:00:00+00:00",
                raw_url="https://www.miyoushe.com/sr/article/p_001",
            ),
            GuideLineupRecord(
                post_id="p_002",
                title="S2 T1 追击飞霄",
                roles=["飞霄", "不死途", "知更鸟", "砂金"],
                main_bond="追击",
                tier_hint="T1",
            ),
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            jsonl_path = Path(tmpdir) / "nested" / "curated.jsonl"
            saved_path = save_lineup_records_jsonl(records, jsonl_path)
            self.assertEqual(saved_path, jsonl_path)
            loaded = load_lineup_records_jsonl(jsonl_path)
            self.assertEqual(len(loaded), 2)
            self.assertEqual(loaded[0].to_dict(), records[0].to_dict())
            self.assertEqual(loaded[1].roles, ["飞霄", "不死途", "知更鸟", "砂金"])
            self.assertEqual(loaded[1].season, "S2")

    def test_lineup_training_sample_round_trip(self) -> None:
        samples = [
            LineupTrainingSample(
                sample_id="s_001",
                board_roles=["白厄", "星神★阿哈"],
                bench_roles=["花火"],
                candidate_role="砂金·戏浪",
                label=1.0,
                weight=2.5,
                main_bond="欢愉",
                support_bond="千星商会",
                stage_plane=2,
                gold=35,
                current_pop=3,
                max_pop=6,
                source_post_id="p_001",
                features=[0.1 * i for i in range(len(FEATURE_NAMES))],
                meta={"note": "unit_test"},
            )
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "samples.jsonl"
            save_training_samples_jsonl(samples, out_path)
            loaded = load_training_samples_jsonl(out_path)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0].to_dict(), samples[0].to_dict())


class TestGuideParser(unittest.TestCase):
    """2. GuideParser S2 攻略解析、别名映射、S1 过滤与去重"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.engine = CurrencyWarPolicyEngine()
        cls.parser = GuideParser(policy_engine=cls.engine)

    def test_parse_s2_guide_with_alias_bonds_tier_and_equipments(self) -> None:
        raw_post = {
            "post_id": "10086",
            "title": "【S2 入画奇航】T0 欢愉虚照体系冲分攻略",
            "text": (
                "核心阵容：虚照、砂金·戏浪、银狼LV.999、花火、真珠、托帕&账账。\n"
                "主C推荐砂金戏浪和银狼LV.999，核心装备带欢愉星徽、星航履和永动机。"
            ),
            "likes": 250,
            "bookmarks": 180,
            "created_at": 1777600000,
        }
        rec = self.parser.parse_post(raw_post)
        self.assertIsNotNone(rec)
        assert rec is not None

        self.assertEqual(rec.post_id, "10086")
        self.assertEqual(rec.season, "S2")
        self.assertIn("星神★阿哈", rec.roles)
        self.assertEqual(rec.roles[0], "星神★阿哈")
        self.assertIn("砂金·戏浪", rec.roles)
        self.assertIn("银狼LV.999", rec.roles)
        self.assertEqual(rec.main_bond, "欢愉")
        self.assertIn(rec.support_bond, self.engine.get_overlapping_support_bonds("欢愉"))
        self.assertIn("砂金·戏浪", rec.main_carries)
        self.assertIn("银狼LV.999", rec.main_carries)
        self.assertEqual(rec.tier_hint, "T0")
        self.assertIn("欢愉星徽", rec.core_equipments)
        self.assertIn("星航履", rec.core_equipments)
        self.assertIn("永动机", rec.core_equipments)
        self.assertGreater(rec.quality_weight, 1.0)

    def test_rejects_fewer_than_min_roles_and_s1_obsolete(self) -> None:
        too_few = {
            "post_id": "short_1",
            "title": "S2 三人小阵",
            "text": "虚照、花火、砂金·戏浪",
        }
        self.assertIsNone(self.parser.parse_post(too_few))

        s1_only = {
            "post_id": "old_s1",
            "title": "S1 零和博弈旧版阵容推荐",
            "text": "仅限S1使用：卡芙卡、黑天鹅、椒丘、藿藿、桂乃芬。",
        }
        self.assertIsNone(self.parser.parse_post(s1_only))

    def test_parse_batch_deduplicates_by_post_id_and_role_fingerprint(self) -> None:
        posts = [
            {
                "post_id": "dup_1",
                "title": "T1 追击阵容",
                "text": "飞霄、不死途、知更鸟、砂金、托帕&账账",
                "likes": 10,
                "bookmarks": 5,
            },
            {
                "post_id": "dup_1",
                "title": "T0 追击阵容（更新版）",
                "text": "飞霄、不死途、知更鸟、砂金、托帕&账账",
                "likes": 200,
                "bookmarks": 100,
            },
            {
                "post_id": "dup_2_same_roles",
                "title": "T2 换皮追击",
                "text": "砂金、托帕&账账、飞霄、不死途、知更鸟",
                "likes": 1,
                "bookmarks": 0,
            },
        ]
        records = self.parser.parse_batch(posts)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].post_id, "dup_1")
        self.assertEqual(records[0].tier_hint, "T0")

    def test_parse_official_lineup_rejects_invalid_expired_and_short_payloads(self) -> None:
        """官方阵容接口 parser 拒绝矩阵：非映射 / 过期 / S1 / 角色不足 一律安全返回 None。"""
        parser = GuideParser(policy_engine=self.engine, min_roles=4)
        bad_payloads = [
            None,
            {},
            [],
            "not-a-mapping",
            {"id": "exp-1", "tourn_detail": {"is_expired": True}},
            {"id": "s1-1", "tourn_detail": {"season_id": "1"}},
            {"id": "too-few", "tourn_detail": {"season_id": "2", "role_stages": []}},
        ]
        for bad in bad_payloads:
            with self.subTest(payload=repr(bad)):
                self.assertIsNone(parser.parse_official_lineup(bad))


class TestLineupFeatureExtractor(unittest.TestCase):
    """3. LineupFeatureExtractor 维度、数值有效性及关键业务特征验证"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.engine = CurrencyWarPolicyEngine()

    def _idx(self, name: str) -> float:
        return float(FEATURE_NAMES.index(name))

    def test_feature_shape_dtype_finiteness_and_batch(self) -> None:
        extractor = LineupFeatureExtractor(policy_engine=self.engine)
        vec = extractor.extract_candidate_features(
            board_roles=["星神★阿哈", "花火"],
            bench_roles=["砂金·戏浪"],
            candidate_role="银狼LV.999",
            stage_plane=2,
            gold=40,
            current_pop=3,
            max_pop=6,
            main_bond="欢愉",
            support_bond="千星商会",
        )
        self.assertEqual(vec.shape, (len(FEATURE_NAMES),))
        self.assertEqual(vec.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(vec)))

        batch = extractor.extract_batch(
            board_roles=["星神★阿哈", "花火"],
            bench_roles=[],
            candidate_roles=["砂金·戏浪", "风堇", "银狼LV.999"],
            main_bond="欢愉",
            support_bond="千星商会",
        )
        self.assertEqual(batch.shape, (3, len(FEATURE_NAMES)))
        self.assertEqual(batch.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(batch)))

        empty_batch = extractor.extract_batch([], [], [])
        self.assertEqual(empty_batch.shape, (0, len(FEATURE_NAMES)))
        self.assertEqual(empty_batch.dtype, np.float32)

    def test_fills_missing_sustain_and_pair_and_breakpoint(self) -> None:
        extractor = LineupFeatureExtractor(policy_engine=self.engine)
        # 白厄(主c,辅助) + 星神★阿哈(辅助) 缺少「生存」，风堇含「生存」标签
        vec_sustain = extractor.extract_candidate_features(
            board_roles=["白厄", "星神★阿哈"],
            bench_roles=[],
            candidate_role="风堇",
        )
        fmap = dict(zip(FEATURE_NAMES, vec_sustain.tolist()))
        self.assertEqual(fmap["is_role_sustain"], 1.0)
        self.assertEqual(fmap["fills_missing_sustain"], 1.0)
        self.assertAlmostEqual(fmap["missing_role_type_ratio"], 1.0 / 3.0, places=5)

        # 已有 2 张砂金·戏浪（场上1张 + 备战1张），触发对子升星及主攻+辅助双羁绊桥梁
        vec_pair = extractor.extract_candidate_features(
            board_roles=["砂金·戏浪", "星神★阿哈"],
            bench_roles=["砂金·戏浪"],
            candidate_role="砂金·戏浪",
            main_bond="欢愉",
            support_bond="千星商会",
        )
        pmap = dict(zip(FEATURE_NAMES, vec_pair.tolist()))
        self.assertEqual(pmap["already_on_field"], 1.0)
        self.assertEqual(pmap["is_pair_upgrade"], 1.0)
        self.assertEqual(pmap["in_main_bond"], 1.0)
        self.assertEqual(pmap["in_support_bond"], 1.0)
        self.assertEqual(pmap["is_dual_bond_bridge"], 1.0)
        self.assertEqual(pmap["is_main_bond_carry"], 1.0)

        # 触发「欢愉」3 羁绊断点（星神★阿哈 + 花火 + 砂金·戏浪 = 3 欢愉）
        vec_bp = extractor.extract_candidate_features(
            board_roles=["星神★阿哈", "花火"],
            bench_roles=[],
            candidate_role="砂金·戏浪",
            main_bond="欢愉",
        )
        bmap = dict(zip(FEATURE_NAMES, vec_bp.tolist()))
        self.assertEqual(bmap["triggers_new_breakpoint"], 1.0)
        self.assertEqual(bmap["min_breakpoint_gap_norm"], 0.0)

        # 触发「召唤」2 羁绊断点（遐蝶 + 风堇 = 2 召唤）
        vec_summon_bp = extractor.extract_candidate_features(
            board_roles=["遐蝶"],
            bench_roles=[],
            candidate_role="风堇",
            main_bond="召唤",
        )
        smap = dict(zip(FEATURE_NAMES, vec_summon_bp.tolist()))
        self.assertEqual(smap["triggers_new_breakpoint"], 1.0)
        self.assertEqual(smap["min_breakpoint_gap_norm"], 0.0)

    def test_has_trap_bond_flag_when_marked(self) -> None:
        # 使用独立引擎副本并在内存态标记陷阱羁绊，不修改 data/bond_classifications.json
        eng_copy = CurrencyWarPolicyEngine()
        eng_copy._bond_types = dict(eng_copy._bond_types)
        eng_copy._bond_types["反击"] = ("陷阱",)
        extractor = LineupFeatureExtractor(policy_engine=eng_copy)
        vec = extractor.extract_candidate_features(
            board_roles=["星神★阿哈"],
            bench_roles=[],
            candidate_role="克拉拉",
        )
        fmap = dict(zip(FEATURE_NAMES, vec.tolist()))
        self.assertEqual(fmap["has_trap_bond"], 1.0)

    def test_guide_weighted_support_positive_on_match(self) -> None:
        guide = GuideLineupRecord(
            post_id="g_1",
            title="欢愉阿哈",
            roles=["星神★阿哈", "砂金·戏浪", "银狼LV.999", "花火", "真珠"],
            main_bond="欢愉",
            quality_weight=4.5,
        )
        extractor = LineupFeatureExtractor(policy_engine=self.engine, guide_records=[guide])
        vec_match = extractor.extract_candidate_features(
            board_roles=["星神★阿哈", "花火"],
            bench_roles=[],
            candidate_role="砂金·戏浪",
            main_bond="欢愉",
        )
        vec_miss = extractor.extract_candidate_features(
            board_roles=["星神★阿哈", "花火"],
            bench_roles=[],
            candidate_role="乱破",
            main_bond="欢愉",
        )
        mmap = dict(zip(FEATURE_NAMES, vec_match.tolist()))
        xmap = dict(zip(FEATURE_NAMES, vec_miss.tolist()))
        self.assertGreater(mmap["guide_weighted_support"], 0.0)
        self.assertGreater(mmap["guide_max_jaccard"], 0.0)
        self.assertEqual(xmap["guide_weighted_support"], 0.0)
        self.assertEqual(xmap["guide_max_jaccard"], 0.0)

    def test_official_three_stage_guide_parsing_opening_compat_and_stage_features(self) -> None:
        parser = GuideParser(policy_engine=self.engine)
        official_sample = {
            "id": "6ae2e8a44dedc0ec578a8fbe",
            "title": "【6连击3奇兽花园】我的天哪，阿格莱雅大人！",
            "tempo_tag": "速升9级",
            "overclock_applicable": True,
            "author": "夏日专属相片",
            "favour": "43万",
            "like": "19万",
            "description": "前期凑出连击和奇兽花园，过程中补连击羁绊角色，在获得阿格莱雅之前主要靠那刻夏输出，后期可以将那刻夏的装备给阿格莱雅。",
            "early_roles": {
                "front": ["那刻夏", "长夜月", "星期日"],
                "back": ["刻律德菈", "白露"],
                "bonds": {"连击": 4},
            },
            "mid_roles": {
                "front": ["那刻夏", "星期日", "长夜月", "镜流"],
                "back": ["刻律德菈", "白露"],
                "bonds": {"连击": 5, "奇兽花园": 3},
            },
            "final_roles": {
                "front": ["阿格莱雅", "风堇", "星期日", "那刻夏"],
                "back": ["刻律德菈", "藿藿", "寒鸦", "镜流"],
                "carries": ["阿格莱雅", "那刻夏"],
                "bonds": {"连击": 6, "奇兽花园": 3, "治疗": 2},
            },
            "protagonist_halos": [
                {"role": "阿格莱雅", "preferred": ["普攻精英"], "secondary": []},
                {"role": "那刻夏", "preferred": ["普攻精英", "一瞬提拔", "社交大师"], "secondary": []},
            ],
            "equip_priority": {
                "basic": ["轮滑鞋", "折叠小刀"],
                "advanced": ["反螺旋舞步", "火力风暴潮", "反重力皮靴"],
            },
            "strategies": {"preferred": ["市场活力", "采购专员•彩", "节假日礼盒"], "secondary": []},
            "environments": ["连击概念股"],
        }

        rec = parser.parse_official_lineup(official_sample)
        self.assertIsNotNone(rec)
        assert rec is not None
        self.assertEqual(rec.post_id, "6ae2e8a44dedc0ec578a8fbe")
        self.assertEqual(rec.source, "currency_wars_showcase")
        self.assertEqual(rec.bookmarks, 430000)
        self.assertEqual(rec.likes, 190000)
        self.assertEqual(rec.opening_conditions.tempo_mode, "fast_9")
        self.assertEqual(rec.opening_conditions.target_level, 9)
        self.assertIn("阿格莱雅", rec.protagonist_halos)
        self.assertIn("连击概念股", rec.recommended_environments)
        self.assertIn("那刻夏", rec.get_stage_roles(1))
        self.assertIn("阿格莱雅", rec.get_stage_roles(3))

        # 开局契合度：命中推荐投资环境 + 前期过渡角色 + 关键散件 -> 显著高于未命中
        compat_good = rec.compute_opening_compatibility(
            owned_roles=["那刻夏", "星期日"],
            environment="连击概念股",
            strategies=["市场活力"],
            items=["轮滑鞋"],
        )
        compat_bad = rec.compute_opening_compatibility(
            owned_roles=["波提欧", "忘归人"],
            environment="击破概念股",
            strategies=[],
            items=[],
        )
        self.assertGreater(compat_good, compat_bad + 0.35)

        # JSONL 完整三阶段契约往返一致
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "official.jsonl"
            save_lineup_records_jsonl([rec], p)
            reloaded = load_lineup_records_jsonl(p)
            self.assertEqual(len(reloaded), 1)
            self.assertEqual(reloaded[0].opening_conditions.tempo_mode, "fast_9")
            self.assertEqual(reloaded[0].get_stage_roles(1), rec.get_stage_roles(1))
            self.assertEqual(reloaded[0].protagonist_halos, rec.protagonist_halos)

        # 40 维阶段感知特征：位面 1 优先匹配前期阵容角色（白露），位面 3 匹配最终 C 位（阿格莱雅）
        extractor = LineupFeatureExtractor(policy_engine=self.engine, guide_records=[rec])
        self.assertEqual(len(FEATURE_NAMES), 40)
        for name in (
            "is_locked_primary_carry",
            "in_locked_guide_final",
            "in_locked_guide_stage",
            "shares_bond_with_primary_carry",
            "is_unrelated_external_carry",
            "board_carry_saturation",
            "global_guide_flex_rate",
            "is_functional_support_or_sustain",
            "is_redundant_bond_filler",
            "carry_support_cooccur_rate",
        ):
            self.assertIn(name, FEATURE_NAMES)
        v_early = extractor.extract_candidate_features(
            board_roles=["那刻夏", "星期日"],
            bench_roles=[],
            candidate_role="白露",
            stage_plane=1,
            environment="连击概念股",
        )
        v_carry = extractor.extract_candidate_features(
            board_roles=["那刻夏", "星期日", "风堇", "镜流"],
            bench_roles=[],
            candidate_role="阿格莱雅",
            stage_plane=3,
            environment="连击概念股",
        )
        emap = dict(zip(FEATURE_NAMES, v_early.tolist()))
        cmap = dict(zip(FEATURE_NAMES, v_carry.tolist()))
        self.assertGreater(emap["guide_stage_match"], 0.0)
        self.assertGreater(emap["guide_opening_compat"], 0.7)
        self.assertGreater(cmap["guide_is_recommended_carry"], 0.0)

    def test_end_to_end_train_onnx_export_and_scorer_integration(self) -> None:
        """端到端冒烟：DatasetBuilder -> PyTorch 训练 -> ONNX 导出 -> LineupModelScorer 推理与引擎融合"""
        from core.decision.lineup_model_scorer import LineupModelScorer
        from core.ml.train_lineup_model import train_and_export_lineup_model

        sample_guides = [
            GuideLineupRecord(
                post_id=f"smoke_{i}",
                title=f"烟测攻略{i}",
                roles=["阿格莱雅", "风堇", "星期日", "那刻夏", "刻律德菈", "藿藿"],
                main_bond="连击",
                support_bond="治疗",
                main_carries=["阿格莱雅"],
                recommended_environments=["连击概念股"],
                preferred_strategies=["市场活力"],
                quality_weight=3.0,
            )
            for i in range(4)
        ]
        with tempfile.TemporaryDirectory() as td:
            onnx_p = Path(td) / "ranker.onnx"
            meta_p = Path(td) / "ranker.meta.json"
            guides_p = Path(td) / "guides.jsonl"
            save_lineup_records_jsonl(sample_guides, guides_p)

            rep = train_and_export_lineup_model(
                sample_guides,
                policy_engine=self.engine,
                model_out_path=onnx_p,
                meta_out_path=meta_p,
                epochs=8,
                hidden_dim=16,
                samples_per_stage=2,
            )
            self.assertTrue(onnx_p.is_file())
            self.assertTrue(meta_p.is_file())
            self.assertLess(rep["onnx_max_abs_diff"], 1e-3)

            # 缺失文件时必须安全静默回退
            missing_scorer = LineupModelScorer(
                policy_engine=self.engine,
                model_path=Path(td) / "missing.onnx",
                meta_path=Path(td) / "missing.meta.json",
            )
            self.assertFalse(missing_scorer.is_available)
            self.assertEqual(missing_scorer.score_candidates(["那刻夏"], [], ["阿格莱雅"]), {})

            # 加载刚导出的 ONNX 并通过 policy_engine.enable_lineup_model() 挂载
            pe = CurrencyWarPolicyEngine()
            ok = pe.enable_lineup_model(model_path=onnx_p, meta_path=meta_p, guides_path=guides_p)
            self.assertTrue(ok)
            self.assertIsNotNone(pe.lineup_model_scorer)
            scores = pe.lineup_model_scorer.score_candidates(
                board_roles=["那刻夏", "星期日"],
                bench_roles=[],
                candidate_roles=["阿格莱雅", "波提欧"],
                stage_plane=3,
                main_bond="连击",
                support_bond="治疗",
                environment="连击概念股",
            )
            self.assertIn("阿格莱雅", scores)
            self.assertIn("波提欧", scores)
            self.assertGreaterEqual(scores["阿格莱雅"], -25.0)
            self.assertLessEqual(scores["阿格莱雅"], 45.0)

    def test_feature_extractor_is_account_profile_agnostic(self) -> None:
        """合并自已删除的高冗余测试：源码层与运行时双重校验 40 维特征与账号档案解耦。"""
        import inspect as _inspect

        from core.ml import feature_extractor as _feature_extractor_mod

        self.assertNotIn("account_profile", _inspect.getsource(_feature_extractor_mod))

        extractor = LineupFeatureExtractor(policy_engine=self.engine)
        kwargs = dict(
            board_roles=["星神★阿哈", "花火"],
            bench_roles=[],
            candidate_roles=["砂金·戏浪", "风堇", "银狼LV.999"],
            main_bond="欢愉",
            support_bond="千星商会",
        )
        base = extractor.extract_batch(**kwargs)
        setattr(self.engine, "account_profile", {"owned_skins": ["x"], "rank": 999})
        try:
            after = extractor.extract_batch(**kwargs)
        finally:
            self.engine.account_profile = None
        np.testing.assert_array_equal(base, after)


class TestMiyousheGuideHarvester(unittest.TestCase):
    """4. miyoushe_guide_harvester 离线导入与 mocked requests.get（含 429 优雅中止）"""

    def test_offline_import_json_and_markdown_dump(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            raw_dir = root / "raw_guides"
            curated_path = root / "curated_lineups.jsonl"

            json_file = root / "guides.json"
            json_file.write_text(
                json.dumps(
                    [
                        {
                            "post_id": "off_json_1",
                            "title": "S2 T0 欢愉虚照体系",
                            "text": "阵容：虚照、砂金·戏浪、银狼LV.999、花火、真珠",
                            "likes": 60,
                            "bookmarks": 40,
                        }
                    ],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            md_file = root / "guides.md"
            md_file.write_text(
                (
                    "# S2 T1 追击飞霄流\n"
                    "核心：飞霄、不死途、知更鸟、砂金、托帕&账账，装备推荐永动机。\n"
                    "\n---\n"
                    "# 无效短帖\n"
                    "只有花火\n"
                ),
                encoding="utf-8",
            )

            harvester = harvester_mod.MiyousheGuideHarvester(
                raw_dir=raw_dir,
                curated_path=curated_path,
            )
            res1 = harvester.import_offline_file(json_file)
            self.assertEqual(res1["parsed_count"], 1)
            self.assertEqual(res1["curated_total"], 1)

            res2 = harvester.import_offline_file(md_file, merge_existing=True)
            self.assertEqual(res2["raw_count"], 2)
            self.assertEqual(res2["parsed_count"], 1)
            self.assertEqual(res2["curated_total"], 2)

            self.assertTrue(curated_path.is_file())
            self.assertGreaterEqual(len(list(raw_dir.glob("*.json"))), 2)
            loaded = load_lineup_records_jsonl(curated_path)
            self.assertEqual(len(loaded), 2)
            self.assertEqual({r.main_bond for r in loaded}, {"欢愉", "追击"})

    def test_mocked_requests_get_success_and_graceful_429_abort(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            harvester = harvester_mod.MiyousheGuideHarvester(
                raw_dir=root / "raw",
                curated_path=root / "curated.jsonl",
                request_delay_s=0.1,  # 应被钳位为 >= 1.0s
            )
            self.assertGreaterEqual(harvester.request_delay_s, 1.0)

            ok_payload = {
                "retcode": 0,
                "data": {
                    "is_last": True,
                    "last_id": "20",
                    "list": [
                        {
                            "post": {
                                "post_id": "bbs_999",
                                "subject": "S2 T0.5 召唤遐蝶体系",
                                "content": "阵容：遐蝶、风堇、昔涟、星期日、景元",
                                "created_at": 1777600000,
                            },
                            "stat": {"like_num": 88, "bookmark_num": 55},
                        }
                    ],
                },
            }
            mock_ok_resp = SimpleNamespace(
                status_code=200,
                json=lambda: ok_payload,
            )

            with mock.patch.object(harvester_mod.requests, "get", return_value=mock_ok_resp) as m_get:
                posts, aborted = harvester.fetch_public_posts("货币战争", max_pages=2)
                self.assertFalse(aborted)
                self.assertEqual(len(posts), 1)
                self.assertEqual(posts[0]["post_id"], "bbs_999")
                self.assertEqual(m_get.call_args.kwargs["params"]["gids"], 6)

                summary = harvester.curate_posts(posts, tag="mock_ok")
                self.assertEqual(summary["parsed_count"], 1)
                loaded = load_lineup_records_jsonl(root / "curated.jsonl")
                self.assertEqual(loaded[0].main_bond, "召唤")

            mock_429_resp = SimpleNamespace(status_code=429, json=lambda: {})
            with mock.patch.object(harvester_mod.requests, "get", return_value=mock_429_resp):
                posts_429, aborted_429 = harvester.fetch_public_posts("货币战争", max_pages=2)
                self.assertTrue(aborted_429)
                self.assertEqual(posts_429, [])


class TestLineupDatasetBuilder(unittest.TestCase):
    """4. 数据集构建：train/val 按 post_id 严格不重叠、成就农场攻略剔除、陷阱负样本标记"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.engine = CurrencyWarPolicyEngine()
        roles = [r for r in sorted(cls.engine._char_costs.keys()) if r]
        assert len(roles) >= 8
        cls.roles = roles

    @staticmethod
    def _make_guide(post_id: str, roles: list, *, title: str = "测试阵容攻略") -> GuideLineupRecord:
        early_roles, mid_roles, final_roles = roles[:4], roles[:6], roles[:7]
        return GuideLineupRecord(
            post_id=post_id,
            title=title,
            roles=final_roles,
            main_bond="开拓银轨",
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

    def test_build_disjoint_split_and_achievement_farm_tag(self) -> None:
        roles = self.roles
        guides = [
            self._make_guide("g-train-1", roles[:7], title="常规阵容A"),
            self._make_guide("g-train-2", roles[1:8], title="常规阵容B"),
            self._make_guide("g-val-3", roles[:7], title="常规阵容C"),
        ]
        self.assertTrue(
            is_achievement_farm_guide(
                GuideLineupRecord(post_id="af", title="两把拿完星琼解锁16羁绊", roles=roles[:4])
            )
        )
        self.assertFalse(is_achievement_farm_guide(guides[0]))

        builder = LineupDatasetBuilder(
            policy_engine=self.engine,
            seed=42,
            samples_per_stage=2,
            negatives_per_group=3,
        )
        ds = builder.build(guides, val_ratio=0.33)

        # train/val 严格按 post_id 隔离，零泄漏
        self.assertTrue(set(ds.train_guide_ids).isdisjoint(set(ds.val_guide_ids)))
        self.assertEqual(len(ds.train_guide_ids), 2)
        self.assertEqual(len(ds.val_guide_ids), 1)

        self.assertEqual(ds.X_train.shape[1], 40)
        self.assertEqual(ds.X_train.dtype, np.float32)
        self.assertEqual(ds.X_val.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(ds.X_train)) and np.all(np.isfinite(ds.X_val)))
        self.assertTrue(len(ds.groups_train) > 0 and len(ds.groups_val) > 0)

        for grp in ds.groups_train:
            self.assertGreaterEqual(len(grp.pos_indices), 1)
            self.assertGreaterEqual(len(grp.neg_indices), 1)
            self.assertTrue(all(ds.y_train[i] == 1.0 for i in grp.pos_indices))
            self.assertTrue(all(ds.y_train[i] == 0.0 for i in grp.neg_indices))
            self.assertTrue(set(grp.trap_neg_indices).issubset(set(grp.neg_indices)))


if __name__ == "__main__":
    unittest.main()
