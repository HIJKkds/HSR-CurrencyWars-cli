# -*- coding: utf-8 -*-
"""
回归测试：
1. 取消副羁绊乘数加成（secondary_bond_multiplier = 1.0）
2. 角色三标签分类（不互斥：主c / 辅助 / 生存）与阵容三职责补齐/防误拆保护
3. 羁绊三标签分类（不互斥：主攻 / 辅助 / 陷阱）、每局【主攻 + 角色交叉辅助】双羁绊选型与克制加权
4. Web 两个新分类网页（/role-classifier, /bond-classifier）及其 REST API
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from core.decision.board_ledger import BenchSlotState, BoardLedger, FieldSlotState
from core.decision.currency_war_policy import CurrencyWarPolicyEngine
from core.settings import GLOBAL_SETTINGS


class TestSecondaryBondCancelledAndDualBondSelection(unittest.TestCase):
    """取消副羁绊加成 + 主攻/辅助/陷阱双羁绊选型与克制加权"""

    def test_secondary_bond_multiplier_cancelled(self) -> None:
        self.assertEqual(GLOBAL_SETTINGS.bench.secondary_bond_multiplier, 1.0)
        pe = CurrencyWarPolicyEngine()
        pe.main_bond = "开拓银轨"
        pe.support_bond = ""
        pe.secondary_bonds = ["千星商会", "追击"]

        # 副羁绊权重不再乘以 1.5
        self.assertEqual(pe.get_effective_bond_weight("千星商会"), 1.0)
        self.assertEqual(pe.get_effective_bond_weight("追击"), 1.0)
        # 未设为 paired support_bond 的副羁绊成员不享受副羁绊加成，纯按自身基础权重分判定
        fc_base = float(pe._char_base_scores.get("翡翠", 100.0))
        fx_base = float(pe._char_base_scores.get("飞霄", 100.0))
        self.assertEqual(pe.calculate_role_score("翡翠"), fc_base)
        self.assertEqual(pe.calculate_role_score("飞霄"), fx_base)

    def test_main_bond_from_offensive_only_and_trap_excluded(self) -> None:
        pe = CurrencyWarPolicyEngine()
        # 标记【治疗】仅辅助，标记【奇兽花园】为陷阱
        pe._bond_types["奇兽花园"] = ("主攻", "陷阱")
        pe._bond_types["治疗"] = ("辅助",)

        off_bonds = pe.get_offensive_bonds()
        self.assertNotIn("奇兽花园", off_bonds)
        self.assertNotIn("治疗", off_bonds)
        self.assertIn("开拓银轨", off_bonds)

        # 即使场上放了 2 名奇兽花园/治疗角色，derive_main_bond 也绝不选陷阱或纯辅助羁绊
        field = [
            FieldSlotState(slot_id=1, role_name="阿格莱雅", is_occupied=True, center=(400, 400)),
            FieldSlotState(slot_id=2, role_name="风堇", is_occupied=True, center=(500, 400)),
            FieldSlotState(slot_id=3, role_name="姬子·启行", is_occupied=True, center=(600, 400)),
        ]
        chosen_main = pe.derive_main_bond(field, [])
        self.assertNotEqual(chosen_main, "奇兽花园")
        self.assertNotEqual(chosen_main, "治疗")
        self.assertIn("主攻", pe.get_bond_types(chosen_main))
        self.assertFalse(pe.is_trap_bond(chosen_main))

    def test_overlapping_support_bond_paired_and_restrained_scoring(self) -> None:
        pe = CurrencyWarPolicyEngine()
        # 场上放 2 名【奇兽花园】角色（含风堇，同时属于【奇兽花园】和【治疗】）
        field = [
            FieldSlotState(slot_id=1, role_name="阿格莱雅", is_occupied=True, center=(400, 400)),
            FieldSlotState(slot_id=2, role_name="风堇", is_occupied=True, center=(550, 400)),
            FieldSlotState(slot_id=3, role_name="罗刹", is_occupied=True, center=(700, 400)),
        ]
        chosen_main = pe.derive_main_bond(field, [])
        self.assertEqual(chosen_main, "奇兽花园")
        # 搭配的辅助羁绊不限个数（软性加权允许无基础交集的非陷阱辅助羁绊亦被选用；场上同时含连击与治疗，两者均应进入辅助羁绊集）
        self.assertIn(pe.support_bond, ("治疗", "连击"))
        self.assertIn("治疗", pe.support_bonds)
        for sb in pe.support_bonds:
            self.assertIn("辅助", pe.get_bond_types(sb))
            self.assertFalse(pe.is_trap_bond(sb))

        # 主攻+辅助羁绊内角色适度加权（不夸张）：基础分 + 主攻(+35) / 任意激活辅助(+25，仅记一次) / 主c(+65)
        score_main_carry = pe.calculate_role_score("阿格莱雅")   # 100 + 35 + (连击辅助+25若激活) + 65
        expected_carry = 225.0 if any(b in pe.support_bonds for b in pe.get_character_bonds("阿格莱雅")) else 200.0
        fj_base = float(pe._char_base_scores.get("风堇", 100.0))
        score_bridge = pe.calculate_role_score("风堇")          # base + 35 + 25
        score_main_unit = pe.calculate_role_score("那刻夏")      # 100 + 35 (+25 若其辅助羁绊亦激活)
        expected_main_unit = 160.0 if any(b in pe.support_bonds for b in pe.get_character_bonds("那刻夏")) else 135.0
        score_sup_unit = pe.calculate_role_score("罗刹")        # 100 + 25 = 125
        active_bonds_set = {pe.main_bond} | set(pe.support_bonds)
        unrelated_role = next(
            (
                rn for rn, bs in pe._char_bonds.items()
                if rn not in ("阿格莱雅", "风堇", "那刻夏", "罗刹")
                and not (set(bs or ()) & active_bonds_set)
                and float(pe._char_base_scores.get(rn, 100.0)) == 100.0
            ),
            "波提欧",
        )
        unrelated_base = float(pe._char_base_scores.get(unrelated_role, 100.0))
        score_unrelated = pe.calculate_role_score(unrelated_role)

        self.assertEqual(score_main_carry, expected_carry)
        self.assertEqual(score_bridge, fj_base + 60.0)
        self.assertEqual(score_main_unit, expected_main_unit)
        self.assertEqual(score_sup_unit, 125.0)
        self.assertEqual(score_unrelated, unrelated_base)

        # 验证“其余角色按权重分判定”：若某非激活羁绊角色权重分调高至 180，可自然压过普通羁绊挂件
        pe._char_base_scores[unrelated_role] = 180.0
        self.assertEqual(pe.calculate_role_score(unrelated_role), 180.0)
        self.assertGreater(pe.calculate_role_score(unrelated_role), score_main_unit)


class TestLineupThreeRoleTypesCoverage(unittest.TestCase):
    """角色三标签（不互斥：主c / 辅助 / 生存）与阵容缺口补齐"""

    def test_role_types_non_mutually_exclusive_and_missing_detection(self) -> None:
        pe = CurrencyWarPolicyEngine()
        # 角色三职责标签支持不互斥多选（如藿藿/风堇同时拥有辅助与生存，阿格莱雅为主c）
        self.assertIn("主c", pe.get_character_role_types("阿格莱雅"))
        self.assertIn("辅助", pe.get_character_role_types("风堇"))
        self.assertIn("生存", pe.get_character_role_types("风堇"))
        self.assertIn("辅助", pe.get_character_role_types("藿藿"))
        self.assertIn("生存", pe.get_character_role_types("藿藿"))

        # 仅有纯主c（黄泉）+ 纯辅助（花火）时，缺【生存】
        field = [
            FieldSlotState(slot_id=1, role_name="黄泉", is_occupied=True, center=(400, 400)),
            FieldSlotState(slot_id=2, role_name="花火", is_occupied=True, center=(550, 400)),
        ]
        self.assertEqual(pe.get_missing_lineup_role_types(field), ("生存",))

        # 补入白露（生存）后三职责齐备
        field.append(FieldSlotState(slot_id=3, role_name="白露", is_occupied=True, center=(700, 400)))
        self.assertEqual(pe.get_missing_lineup_role_types(field), ())

    def test_shop_buys_missing_sustain_role_to_complete_three_types(self) -> None:
        pe = CurrencyWarPolicyEngine()
        pe.main_bond = "梦境交织"
        pe.support_bond = "小小巨人"

        # 当前阵容仅有主c+辅助，缺少【生存】
        field = [
            FieldSlotState(slot_id=1, role_name="黄泉", is_occupied=True, center=(400, 400)),
            FieldSlotState(slot_id=2, role_name="花火", is_occupied=True, center=(550, 400)),
        ]
        bench = [
            BenchSlotState(slot_id=i, role_name="", is_occupied=False, center=(200 + i * 80, 850))
            for i in range(1, 5)
        ]
        # 商店刷新出非双羁绊的生存位【白露】（原分 100，补齐缺失职责【生存】+25 -> 125 > 105）与无关输出【波提欧】（100）
        shop_cards = [
            {"role_name": "波提欧", "cost": 1, "box": [300, 800, 450, 950], "center": (375, 875)},
            {"role_name": "白露", "cost": 2, "box": [500, 800, 650, 950], "center": (575, 875)},
        ]
        plan = pe.plan_shop_decision(
            shop_cards=shop_cards,
            gold=20,
            field_units=field,
            bench_units=bench,
            current_pop=2,
            max_pop=2,
            round_num=5,
        )
        self.assertIn(1, plan["buy_indices"])
        self.assertNotIn(0, plan["buy_indices"])
        buy_reasons = [a["reason"] for a in plan["actions"] if a.get("action_type") == "buy"]
        self.assertTrue(any("生存" in r for r in buy_reasons), buy_reasons)


class TestWebClassifierPagesAndAPI(unittest.TestCase):
    """验证两个新 Web 页面及分类读写 API"""

    def test_pages_and_roundtrip_api(self) -> None:
        from web import server as web_server

        client = web_server.app.test_client()

        # 1. 两个 HTML 页面均可访问且包含三大分类关键字
        r1 = client.get("/role-classifier")
        self.assertEqual(r1.status_code, 200)
        html1 = r1.get_data(as_text=True)
        for kw in ("主c", "辅助", "生存"):
            self.assertIn(kw, html1)

        r2 = client.get("/bond-classifier")
        self.assertEqual(r2.status_code, 200)
        html2 = r2.get_data(as_text=True)
        for kw in ("主攻", "辅助", "陷阱"):
            self.assertIn(kw, html2)

        # 2. GET 接口返回完整数据
        g_roles = client.get("/api/role-classifications").get_json()
        self.assertTrue(g_roles["success"])
        self.assertGreaterEqual(len(g_roles["characters"]), 50)
        self.assertIn("阿格莱雅", g_roles["roles"])

        g_bonds = client.get("/api/bond-classifications").get_json()
        self.assertTrue(g_bonds["success"])
        self.assertGreaterEqual(len(g_bonds["bonds"]), 20)
        self.assertIn("开拓银轨", g_bonds["classifications"])

        # 3. POST 接口校验非法类型并隔离沙箱测试原子保存
        bad_r = client.post("/api/role-classifications", json={"roles": {"阿格莱雅": ["非法类型"]}})
        self.assertEqual(bad_r.status_code, 400)
        bad_b = client.post("/api/bond-classifications", json={"bonds": {"开拓银轨": ["非法羁绊类"]}})
        self.assertEqual(bad_b.status_code, 400)

        with tempfile.TemporaryDirectory() as td:
            with mock.patch.object(web_server, "_get_target_data_dirs", return_value=[td]), \
                 mock.patch.object(web_server, "_sync_in_memory_caches", return_value=None):
                ok_r = client.post(
                    "/api/role-classifications",
                    json={"roles": {"阿格莱雅": ["主c"], "风堇": ["主c", "生存"]}},
                )
                self.assertEqual(ok_r.status_code, 200)
                saved_r = json.loads((Path(td) / "role_classifications.json").read_text(encoding="utf-8"))
                self.assertEqual(saved_r["roles"]["风堇"], ["主c", "生存"])

                ok_b = client.post(
                    "/api/bond-classifications",
                    json={"bonds": {"开拓银轨": ["主攻"], "能量": ["辅助"], "测试陷阱": ["陷阱"]}},
                )
                self.assertEqual(ok_b.status_code, 200)
                saved_b = json.loads((Path(td) / "bond_classifications.json").read_text(encoding="utf-8"))
                self.assertEqual(saved_b["bonds"]["测试陷阱"], ["陷阱"])


if __name__ == "__main__":
    unittest.main()
