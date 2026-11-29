# -*- coding: utf-8 -*-
"""
tests/unit/test_m3_three_layer_architecture.py - M3 三层架构与关键修复专项单元测试

覆盖：
1. DataRepository st_mtime_ns 热重载与防污染副本 + ui_keywords.yaml / season_rules.yaml 关键节校验
2. AST 字符扫描断言 Layer ② (core/decision/mechanics/, core/state_machine/flows.py) 零中文业务硬编码
3. core/state_machine/flows.py 三套通用流程模板 (PickTopKAndConfirmFlow, RefreshQuotaThenPickFlow, BudgetPurchaseLoopFlow)
4. 丹恒 4 选 1 弹窗 (DanhengBondSelectHandler) 读取 main_bond 并精准对在场变体写入临时赋能羁绊
5. empowered_synergy_roles 在 derive_main_bond / evaluate_personalized_role_score / is_qualified_support / calculate_role_score 四处完全一致
6. MatchSessionStore.restore_to_runtime() 闭环回写 GLOBAL_MATCH_STATE，后续 arbiter.step() 不反向覆盖
7. HotkeySettings、ReportExporter (html.escape XSS 防护)、prefer_onnx=False、真实 process_and_identify 耗时、B 类预留接口存在性
"""
from __future__ import annotations

import ast
import os
import re
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from core.decision.board_ledger import BenchSlotState, BoardLedger, FieldSlotState
from core.decision.currency_war_policy import CurrencyWarPolicyEngine
from core.decision.equipment_engine import EquipmentManager
from core.infra.action import ActionExecutor
from core.perception._recognizer.yolo_runtime import YoloRuntime
from core.perception.recognizer import LiveGameRecognizer
from core.season.repository import DataRepository, get_data_repository
from core.settings import GLOBAL_SETTINGS, HotkeySettings
from core.state_machine.arbiter import build_currency_war_state_machine
from core.state_machine.context import PerceptionContext
from core.state_machine.flows import (
    BudgetPurchaseLoopFlow,
    BudgetSnapshot,
    PickTopKAndConfirmFlow,
    RefreshQuotaThenPickFlow,
)
from core.state_machine.match_state import GLOBAL_MATCH_STATE
from core.state_machine.nodes.modals.base import SpecialModalContext
from core.state_machine.nodes.modals.danheng_bond_select import (
    DanhengBondSelectHandler,
    match_danheng_bond_cards,
    resolve_present_twin_targets,
)
from core.state_machine.nodes.special_multi_select_node import SpecialMultiSelectStateNode
from core.state_machine.session_store import MatchSessionStore, RuntimePolicyModifiers
from core.telemetry import CombatTelemetryCollector, ReportExporter


class TestLayer1DataRepositoryAndConfigs(unittest.TestCase):
    """1. 验证 Layer ① DataRepository st_mtime_ns 热重载、防污染副本与 SSOT 配置结构"""

    def test_repository_mtime_hot_reload_and_defensive_copy(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            json_path = root / "sample_weights.json"
            yaml_path = root / "season_rules.yaml"
            kw_path = root / "ui_keywords.yaml"

            json_path.write_text('{"k": [1, 2], "nested": {"v": 10}}', encoding="utf-8")
            yaml_path.write_text("season_id: test_s1\npartners:\n  p1:\n    route_type: eco\n", encoding="utf-8")
            kw_path.write_text("lobby:\n  start_game_keywords:\n    - 开始\n", encoding="utf-8")

            repo = DataRepository(data_dir=root)
            d1 = repo.get_json("sample_weights.json")
            self.assertEqual(d1["k"], [1, 2])

            # 外部篡改返回对象不得污染仓储内部缓存
            d1["k"].append(999)
            d1["nested"]["v"] = -1
            d2 = repo.get_json("sample_weights.json")
            self.assertEqual(d2["k"], [1, 2])
            self.assertEqual(d2["nested"]["v"], 10)

            # 文件未修改时缓存命中（零重新解析）
            mtime_before = repo.get_mtime_ns("sample_weights.json")
            with mock.patch.object(Path, "read_text", side_effect=AssertionError("未变更不应重复读盘")):
                d3 = repo.get_json("sample_weights.json")
                self.assertEqual(d3["nested"]["v"], 10)

            # 写入新内容且保证 mtime_ns 变化 -> 自动热重载
            time.sleep(0.02)
            json_path.write_text('{"k": [3, 4], "nested": {"v": 99}}', encoding="utf-8")
            # 保险起见显式递增 mtime_ns 避免低精度文件系统同 tick
            new_ns = (mtime_before or time.time_ns()) + 5_000_000
            os.utime(json_path, ns=(new_ns, new_ns))

            d4 = repo.get_json("sample_weights.json")
            self.assertEqual(d4["k"], [3, 4])
            self.assertEqual(d4["nested"]["v"], 99)

            # YAML 防污染 + 热重载
            sr = repo.get_season_rules()
            self.assertEqual(sr["season_id"], "test_s1")
            sr["partners"]["p1"]["route_type"] = "hacked"
            self.assertEqual(repo.get_season_rules()["partners"]["p1"]["route_type"], "eco")

    def test_ssot_ui_keywords_and_season_rules_required_sections(self) -> None:
        repo = get_data_repository()
        rules = repo.get_season_rules()
        for key in (
            "role_traits",
            "twin_unit_groups",
            "ranger_excluded_roles",
            "dreamweave_default_roles",
        ):
            self.assertIn(key, rules, f"data/season_rules.yaml 缺少必要规则键: {key}")

        for removed_key in ("partners", "dialogue_event", "protagonist_event"):
            self.assertNotIn(removed_key, rules, f"非官方规则键 {removed_key} 应已从 season_rules.yaml 删除")
        self.assertIn("星神★阿哈", rules["role_traits"])
        self.assertIn(["丹恒·饮月", "丹恒·腾荒"], rules["twin_unit_groups"])
        self.assertIn("不死途", rules["ranger_excluded_roles"])
        self.assertTrue(len(rules["dreamweave_default_roles"]) >= 4)

        ui_kw = repo.get_ui_keywords()
        for section in (
            "lobby",
            "combat",
            "settlement",
            "protagonist",
            "special_multi_select",
            "three_card_and_modal",
            "non_character_labels",
        ):
            self.assertIn(section, ui_kw, f"data/ui_keywords.yaml 缺少必要分节: {section}")
        self.assertNotIn("dialogue", ui_kw)
        self.assertIn("danheng_bond_select", ui_kw["special_multi_select"])


class TestLayer2ZeroChineseBusinessHardcoding(unittest.TestCase):
    """2. AST 扫描断言 Layer ② 通用原语与流程模板零中文业务硬编码"""

    _CN_RE = re.compile(r"[\u4e00-\u9fff]")
    _ALLOWED_GENERIC_SLOT_TOKENS = frozenset({"空", "前排", "后排", "前后排", "未知角色", "新购角色"})

    @staticmethod
    def _collect_non_docstring_string_literals(py_file: Path):
        src = py_file.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(py_file))
        doc_nodes = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
                first = node.body[0]
                if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                    doc_nodes.add(id(first.value))
        literals = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in doc_nodes:
                literals.append((node.lineno, node.value))
        return literals

    def test_flows_and_mechanics_have_no_chinese_business_hardcoding(self) -> None:
        project_root = Path(__file__).resolve().parents[2]
        flows_path = project_root / "core" / "state_machine" / "flows.py"
        self.assertTrue(flows_path.exists())
        for lineno, val in self._collect_non_docstring_string_literals(flows_path):
            self.assertIsNone(
                self._CN_RE.search(val),
                f"core/state_machine/flows.py:{lineno} 出现非法中文硬编码字面量: {val!r}",
            )

        mech_dir = project_root / "core" / "decision" / "mechanics"
        mech_files = sorted(mech_dir.rglob("*.py"))
        self.assertGreaterEqual(len(mech_files), 5)
        for mf in mech_files:
            for lineno, val in self._collect_non_docstring_string_literals(mf):
                if self._CN_RE.search(val):
                    self.assertIn(
                        val,
                        self._ALLOWED_GENERIC_SLOT_TOKENS,
                        f"{mf}:{lineno} 出现业务中文硬编码字面量: {val!r}",
                    )


class TestLayer2FlowTemplates(unittest.TestCase):
    """3. 验证 flows.py 三套通用编排模板"""

    def test_pick_topk_and_confirm_flow(self) -> None:
        picked_records = []
        ctx = PerceptionContext(
            detections=[
                {"class_name": "slot_shop", "box": [100, 300, 260, 500], "center": (180, 400), "score_tag": 10.0},
                {"class_name": "slot_shop", "box": [400, 300, 560, 500], "center": (480, 400), "score_tag": 95.0},
                {"class_name": "slot_shop", "box": [700, 300, 860, 500], "center": (780, 400), "score_tag": 70.0},
                {"class_name": "btn_battle", "box": [860, 760, 1060, 820], "center": (960, 790)},
            ]
        )
        exe = ActionExecutor(dry_run=True)
        flow = PickTopKAndConfirmFlow(
            scanner=lambda c: [d for d in c.detections if d["class_name"] == "slot_shop"],
            scorer=lambda d, _c: float(d["score_tag"]),
            top_k=2,
            confirm_locator=lambda c: next((d for d in c.detections if d["class_name"] == "btn_battle"), None),
            on_complete=lambda sel, _c, _e: picked_records.extend([s["score_tag"] for s in sel]),
            picked_action_type="custom_topk_picked",
        )
        res = flow.run_detailed(ctx, exe)
        self.assertTrue(res.success)
        self.assertEqual(res.action_type, "custom_topk_picked")
        self.assertEqual(picked_records, [95.0, 70.0])
        self.assertEqual(res.scores, [95.0, 70.0])

    def test_refresh_quota_then_pick_flow_refreshes_then_picks(self) -> None:
        frame_low = PerceptionContext(
            detections=[
                {"class_name": "slot_shop", "box": [100, 300, 260, 500], "center": (180, 400), "val": 20.0},
                {"class_name": "btn_refresh", "box": [120, 820, 200, 880], "center": (160, 850)},
            ]
        )
        frame_high = PerceptionContext(
            detections=[
                {"class_name": "slot_shop", "box": [100, 300, 260, 500], "center": (180, 400), "val": 120.0},
                {"class_name": "btn_battle", "box": [860, 760, 1060, 820], "center": (960, 790)},
            ]
        )
        refreshed_flag = [False]
        picked_vals = []
        exe = ActionExecutor(dry_run=True)

        flow = RefreshQuotaThenPickFlow(
            scanner=lambda c: [d for d in c.detections if d["class_name"] == "slot_shop"],
            scorer=lambda d, _c: float(d["val"]),
            quota_resolver=lambda _c: 0 if refreshed_flag[0] else 1,
            refresh_locator=lambda c, _s: next((d for d in c.detections if d["class_name"] == "btn_refresh"), None),
            confirm_locator=lambda c: next((d for d in c.detections if d["class_name"] == "btn_battle"), None),
            min_accept_score=80.0,
            max_rescan_rounds=2,
            rescan_provider=lambda: frame_high if refreshed_flag[0] else frame_low,
            on_refreshed=lambda _btn, _c: refreshed_flag.__setitem__(0, True),
            on_complete=lambda sel, _c, _e: picked_vals.append(sel[0]["val"]),
            picked_action_type="refreshed_then_picked",
        )
        res = flow.run_detailed(frame_low, exe)
        self.assertTrue(res.success)
        self.assertTrue(res.refreshed)
        self.assertEqual(res.action_type, "refreshed_then_picked")
        self.assertEqual(picked_vals, [120.0])

    def test_budget_purchase_loop_flow_respects_budget_and_slots(self) -> None:
        state = {"gold": 10, "used": 6, "max": 8}
        bought = []

        def _budget_reader(_c: PerceptionContext) -> BudgetSnapshot:
            return BudgetSnapshot(gold=state["gold"], used_slots=state["used"], max_slots=state["max"])

        def _planner(budget: BudgetSnapshot, cands, _ctx):
            if budget.free_slots <= 0 or budget.available_gold < 4:
                return None
            idx = len(bought)
            if idx >= len(cands):
                return None
            return {"action_type": "buy", "target": cands[idx], "cost": 4}

        def _on_purchase(plan, _budget, _ctx):
            state["gold"] -= plan["cost"]
            state["used"] += 1
            bought.append(plan["target"]["id"])

        ctx = PerceptionContext(
            detections=[
                {"id": "c1", "box": [100, 700, 220, 860], "center": (160, 780)},
                {"id": "c2", "box": [300, 700, 420, 860], "center": (360, 780)},
                {"id": "c3", "box": [500, 700, 620, 860], "center": (560, 780)},
            ]
        )
        flow = BudgetPurchaseLoopFlow(
            budget_reader=_budget_reader,
            scanner=lambda c: c.detections,
            planner=_planner,
            on_purchase=_on_purchase,
            max_iterations=5,
            done_action_type="loop_purchased",
        )
        res = flow.run_detailed(ctx, ActionExecutor(dry_run=True))
        self.assertTrue(res.success)
        self.assertEqual(res.action_type, "loop_purchased")
        self.assertEqual(res.purchases_count, 2)
        self.assertEqual(bought, ["c1", "c2"])


class TestDanhengModalAndEmpoweredSynergyConsistency(unittest.TestCase):
    """4 & 5. 验证丹恒 4 选 1 修复与 empowered_synergy_roles 四处完全一致"""

    def test_danheng_bond_select_reads_main_bond_and_targets_present_twin(self) -> None:
        # TODO_ 占位羁绊名必须被过滤
        todo_matched = match_danheng_bond_cards(
            [({"box": [1, 1, 2, 2]}, "TODO_丹恒羁绊1"), ({"box": [3, 3, 4, 4]}, "TODO_丹恒羁绊2")],
            {"candidate_bonds": ["TODO_丹恒羁绊1", "TODO_丹恒羁绊2"]},
        )
        self.assertEqual(todo_matched, [])

        # 当场上存在「丹恒·腾荒」时，读取 policy_engine.main_bond 并精准写入丹恒·腾荒（不误写丹恒·饮月）
        pe = CurrencyWarPolicyEngine()
        pe.main_bond = "开拓银轨"
        bl = BoardLedger()
        bl.update_field_slot(0, role_name="丹恒·腾荒", star=2, is_occupied=True, center=(500, 500))

        ctx = PerceptionContext(
            detections=[
                {"class_name": "slot_shop", "box": [200, 300, 380, 550], "center": (290, 425), "ocr_text": "千星商会"},
                {"class_name": "slot_shop", "box": [500, 300, 680, 550], "center": (590, 425), "ocr_text": "开拓银轨"},
                {"class_name": "slot_shop", "box": [800, 300, 980, 550], "center": (890, 425), "ocr_text": "欢愉"},
                {"class_name": "slot_shop", "box": [1100, 300, 1280, 550], "center": (1190, 425), "ocr_text": "能量"},
                {"class_name": "btn_battle", "box": [860, 760, 1060, 820], "center": (960, 790), "ocr_text": "确认选择"},
            ]
        )
        cards_with_ocr = [
            (ctx.detections[0], "千星商会"),
            (ctx.detections[1], "开拓银轨"),
            (ctx.detections[2], "欢愉"),
            (ctx.detections[3], "能量"),
        ]
        special_cfg = {
            "danheng_bond_select": {
                "candidate_bonds": ["千星商会", "开拓银轨", "欢愉", "能量"],
                "by_bond": {"千星商会": 90.0, "开拓银轨": 75.0, "欢愉": 75.0, "能量": 75.0},
            }
        }
        handler = DanhengBondSelectHandler()
        node_stub = SimpleNamespace(
            policy_engine=pe,
            board_ledger=bl,
            equipment_mgr=EquipmentManager(),
        )
        modal_ctx = SpecialModalContext(
            node=node_stub,
            ctx=ctx,
            shop_cards=[d for d, _ in cards_with_ocr],
            cards_with_ocr=cards_with_ocr,
            all_card_text="千星商会 开拓银轨 欢愉 能量",
            full_ocr_text="丹恒双生羁绊选择",
            modal_confirm_btn=ctx.detections[4],
            special_cfg=special_cfg,
            dreamweave_cfg={},
            chimera_cfg={},
            ui_keywords={"danheng_bond_select": {"todo_prefix": "TODO_", "target_roles": ["丹恒·饮月", "丹恒·腾荒"]}},
            special_prefs={},
        )
        matched = handler.match(modal_ctx)
        self.assertIsNotNone(matched)
        res = handler.execute(modal_ctx, matched, ActionExecutor(dry_run=True))
        self.assertTrue(res.success)
        self.assertEqual(res.action_type, "special_danheng_bond_picked")
        self.assertIn("开拓银轨", res.message)
        self.assertIn("丹恒·腾荒", bl.get_temporary_bond_roles("开拓银轨"))
        self.assertNotIn("丹恒·饮月", bl.get_temporary_bond_roles("开拓银轨"))

        # 当场上存在「丹恒·饮月」时，精准写入丹恒·饮月
        bl2 = BoardLedger()
        bl2.update_field_slot(0, role_name="丹恒·饮月", star=2, is_occupied=True, center=(500, 500))
        targets2 = resolve_present_twin_targets(bl2, ctx, policy_engine=pe, ui_keywords=modal_ctx.ui_keywords)
        self.assertEqual(targets2, ["丹恒·饮月"])

    def test_empowered_synergy_roles_consistent_across_all_four_methods(self) -> None:
        # 选用无「开拓银轨」原生羁绊的角色「托帕&账账」(基础羁绊: 千星商会, 追击)
        role = "托帕&账账"
        bond = "开拓银轨"

        pe_base = CurrencyWarPolicyEngine()
        pe_base.main_bond = bond
        score_base = pe_base.calculate_role_score(role)
        pers_base = pe_base.evaluate_personalized_role_score(role, stage="mid")
        self.assertLess(score_base, 500.0)
        self.assertEqual(pers_base, score_base)

        # 通过 BoardLedger.record_temporary_bond + sync_empowered_synergy_roles 注入临时赋能羁绊
        # 场上同时放 1 名原生「开拓银轨」角色（瓦尔特）使「开拓银轨」计数达到 2（4.0分）严格高于其他 1 计分羁绊，确保 derive_main_bond 确定性推导
        bl = BoardLedger()
        bl.update_field_slot(0, role_name=role, star=2, is_occupied=True, center=(400, 400))
        bl.update_field_slot(1, role_name="瓦尔特", star=1, is_occupied=True, center=(600, 400))
        bl.record_temporary_bond(role, bond)

        pe_emp = CurrencyWarPolicyEngine()
        pe_emp.sync_empowered_synergy_roles(bl.get_empowered_synergy_roles())
        pe_emp.apply_runtime_modifiers(RuntimePolicyModifiers(bond_bonus={bond: 40.0}))

        # 1. derive_main_bond: 计入临时赋能羁绊，确定性推导主羁绊为「开拓银轨」
        derived = pe_emp.derive_main_bond(field_units=bl.field_slots, bench_units=[])
        self.assertEqual(derived, bond)

        # 2. calculate_role_score: 主羁绊取消全员 5x 乘数，非主 C 赋能角色解除非主羁绊上限并保持合理区间，
        #    而主羁绊主 C（如姬子·启行）获得主 C 加分
        score_emp = pe_emp.calculate_role_score(role)
        self.assertGreater(score_emp, score_base)
        self.assertLess(score_emp, 500.0)
        self.assertGreater(pe_emp.calculate_role_score("姬子·启行"), pe_emp.calculate_role_score("瓦尔特"))

        # 3. evaluate_personalized_role_score: 叠加 bond_bonus[bond] (+40.0)
        pers_emp = pe_emp.evaluate_personalized_role_score(role, stage="mid")
        self.assertAlmostEqual(pers_emp, round(score_emp + 40.0, 4))

        # 4. is_qualified_support: 已视为主羁绊成员，不再被误判为“非主羁绊外援”
        self.assertFalse(pe_emp.is_qualified_support(role))


class TestSessionRestoreToRuntimeSSOT(unittest.TestCase):
    """6. 验证 MatchSessionStore.restore_to_runtime() 闭环回写 GLOBAL_MATCH_STATE"""

    def setUp(self) -> None:
        GLOBAL_MATCH_STATE.reset_for_new_match("test_restore_ssot_setup")

    def tearDown(self) -> None:
        GLOBAL_MATCH_STATE.reset_for_new_match("test_restore_ssot_teardown")

    def test_restore_to_runtime_syncs_global_match_state_and_survives_arbiter_step(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = MatchSessionStore(session_dir=tmpdir)
            store.start_new_match(assigned_partner="三月兔", season_id="season_2")
            store.update_context(
                stage="2-4",
                round_num=4,
                hp=42,
                investment_environments=["红钻贵族"],
                investment_strategies=["利息上调"],
                main_bond="开拓银轨",
                secondary_bonds=["千星商会"],
            )

            # 模拟进程重启后：GLOBAL_MATCH_STATE 处于干净的未知状态
            GLOBAL_MATCH_STATE.reset_for_new_match("fresh_boot_before_restore")
            self.assertIsNone(GLOBAL_MATCH_STATE.hp)
            self.assertIsNone(GLOBAL_MATCH_STATE.investment_environment)
            self.assertEqual(GLOBAL_MATCH_STATE.investment_strategies, [])

            store2 = MatchSessionStore(session_dir=tmpdir)
            bl2 = BoardLedger()
            pe2 = CurrencyWarPolicyEngine()
            self.assertTrue(store2.restore_to_runtime(board_ledger=bl2, policy_engine=pe2))

            # 验证 GLOBAL_MATCH_STATE 已被闭环回写
            self.assertIsNotNone(GLOBAL_MATCH_STATE.partner)
            self.assertEqual(GLOBAL_MATCH_STATE.partner.name, "三月兔")
            self.assertEqual(GLOBAL_MATCH_STATE.stage, "2-4")
            self.assertEqual(GLOBAL_MATCH_STATE.hp, 42)
            self.assertEqual(GLOBAL_MATCH_STATE.investment_environment, "红钻贵族")
            self.assertIn("利息上调", GLOBAL_MATCH_STATE.investment_strategies)

            # 后续 arbiter.step() 不得反向清空/覆盖已恢复的环境/策略/HP/阶段
            sm = build_currency_war_state_machine(
                dry_run=True,
                board_ledger=bl2,
                policy_engine=pe2,
                session_store=store2,
            )
            ctx = PerceptionContext(
                detections=[
                    {"class_name": "btn_battle", "box": [850, 850, 1050, 930], "center": (950, 890), "ocr_text": "继续"}
                ]
            )
            sm.step(ctx, ActionExecutor(dry_run=True))

            self.assertIsNotNone(GLOBAL_MATCH_STATE.partner)
            self.assertEqual(GLOBAL_MATCH_STATE.partner.name, "三月兔")
            self.assertEqual(GLOBAL_MATCH_STATE.stage, "2-4")
            self.assertEqual(GLOBAL_MATCH_STATE.hp, 42)
            self.assertEqual(GLOBAL_MATCH_STATE.investment_environment, "红钻贵族")
            self.assertIn("利息上调", GLOBAL_MATCH_STATE.investment_strategies)


class TestInfraTelemetryPerceptionAndReservedHooks(unittest.TestCase):
    """7. 验证 HotkeySettings、ReportExporter XSS 防护、prefer_onnx=False、真实耗时与 B 类预留接口"""

    def test_hotkey_settings_and_settings_adapter(self) -> None:
        self.assertIsInstance(GLOBAL_SETTINGS.hotkey, HotkeySettings)
        self.assertEqual(GLOBAL_SETTINGS.hotkey.pause_key, "F8")
        self.assertEqual(GLOBAL_SETTINGS.hotkey.snapshot_key, "F9")
        self.assertEqual(GLOBAL_SETTINGS.hotkey.emergency_abort_key, "Shift+Esc")
        self.assertTrue(GLOBAL_SETTINGS.hotkey.require_foreground_for_keys)

        from core.settings_adapter import SettingsAdapter

        adapter = SettingsAdapter(GLOBAL_SETTINGS)
        self.assertIn("hotkey", adapter.CATEGORY_MAP)
        self.assertIn("vision", adapter.CATEGORY_MAP)
        self.assertEqual(adapter.get_setting("hotkey", "pause_key"), "F8")

    def test_report_exporter_html_escape_xss_protection(self) -> None:
        xss_match = '<script>alert("xss_match")</script>'
        xss_role = '<img src=x onerror="alert(1)">'
        telemetry = CombatTelemetryCollector(match_id=xss_match)
        telemetry.record_round_snapshot(round_num=1, gold=30, pop=4, player_hp=100, won=True)
        telemetry.record_star_upgrade(xss_role, target_star=2, round_num=1)
        telemetry.complete_match(final_rank=1)

        exporter = ReportExporter(telemetry=telemetry)
        with tempfile.TemporaryDirectory() as tmpdir:
            html_path = exporter.export_html(Path(tmpdir) / "report.html")
            json_path = exporter.export_json(Path(tmpdir) / "report.json")
            self.assertTrue(html_path.exists())
            self.assertTrue(json_path.exists())
            html_content = html_path.read_text(encoding="utf-8")
            self.assertNotIn('<script>alert("xss_match")</script>', html_content)
            self.assertNotIn('<img src=x onerror="alert(1)">', html_content)
            self.assertIn("&lt;script&gt;", html_content)
            self.assertIn("&lt;img src=x", html_content)

    def test_prefer_onnx_false_not_overridden_and_real_pipeline_timing(self) -> None:
        fake_dm_cfg = SimpleNamespace(prefer_onnx=True)
        fake_vision_cfg = SimpleNamespace(prefer_onnx=True)
        owner_false = LiveGameRecognizer.__new__(LiveGameRecognizer)
        owner_false.prefer_onnx = False
        owner_false._explicit_prefer_onnx = False

        with mock.patch("core.perception._recognizer.yolo_runtime.GLOBAL_SETTINGS") as mock_gs:
            mock_gs.deep_metric = fake_dm_cfg
            mock_gs.vision = fake_vision_cfg
            self.assertFalse(YoloRuntime.resolve_prefer_onnx(owner_false))

        # 验证 process_and_identify 记录真实分段耗时（非硬编码 0.0）
        rec = LiveGameRecognizer.__new__(LiveGameRecognizer)
        rec.yolo_model = object()
        rec.metric_engine = None
        rec.ocr_engine = None
        rec.enable_metric = False
        rec.enable_ocr = False
        rec.save_session_default = False
        rec.write_preview_default = False
        rec.device = "cpu"
        rec.font_drawer = None

        def _slow_boxes(_frame, _h, _w):
            time.sleep(0.005)
            return iter([(0, 0.9, (100, 100, 200, 200), "btn_battle")])

        rec._iter_yolo_boxes = _slow_boxes
        frame = np.zeros((108, 192, 3), dtype=np.uint8)
        report = rec.process_and_identify(frame, render_annotations=False, save_session=False, write_preview_file=False)
        self.assertIsNotNone(report)
        self.assertGreater(report["performance"]["yolo_infer_ms"], 1.0)
        self.assertGreater(report["timing_ms"]["yolo_ms"], 1.0)
        self.assertGreater(report["performance"]["total_pipeline_ms"], 1.0)

    def test_category_b_reserved_methods_and_configs_preserved(self) -> None:
        # 1. LiveGameRecognizer B 类预留方法
        for method_name in ("estimate_star_from_roi", "recognize_rois_ocr", "is_static_frame"):
            self.assertTrue(callable(getattr(LiveGameRecognizer, method_name, None)), f"缺失 B 类方法: {method_name}")

        # 2. SpecialMultiSelectStateNode unknown_modal badcase 采样方法
        self.assertTrue(callable(getattr(SpecialMultiSelectStateNode, "_save_unknown_modal_sample", None)))

        # 3. EquipmentManager 视觉配装预留方法
        self.assertTrue(callable(getattr(EquipmentManager, "get_hero_equipped_items", None)))

        # 4. DataRepository 中的 B 类预留配置段
        repo = get_data_repository()
        settlement_kw = repo.get_ui_keywords("settlement")
        self.assertIn("tea_break_reserved_keywords", settlement_kw)
        rules = repo.get_season_rules()
        self.assertIn("stage_schedule_ref", rules)


if __name__ == "__main__":
    unittest.main()
