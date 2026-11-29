# -*- coding: utf-8 -*-
"""公开 API 契约：表驱动校验符号存在性与关键签名（不加载模型）"""
from __future__ import annotations

import importlib
import inspect
import unittest
from pathlib import Path

# (模块, 符号, 期望类型)
SYMBOLS = [
    # --- 基础设施 ---
    ("core.infra.config", "SystemConfig", "class"),
    ("core.infra.config", "config", "data"),
    ("core.infra.config", "get_project_root", "func"),
    ("core.infra.config", "get_yolo_home", "func"),
    ("core.infra.config", "get_data_dir", "func"),
    ("core.infra.config", "get_captures_dir", "func"),
    ("core.infra.config", "get_venv_python", "func"),
    ("core.infra.elevation", "is_admin", "func"),
    ("core.infra.elevation", "ensure_system_context", "func"),
    ("core.infra.elevation", "request_elevation", "func"),
    ("core.infra.geometry", "WindowGeometry", "class"),
    ("core.infra.geometry", "CoordinateTransformer", "class"),
    ("core.infra.geometry", "UILayoutAnchors", "class"),
    ("core.infra.geometry", "get_anchor_pos", "func"),
    ("core.infra.capture", "StarRailCapture", "class"),
    ("core.infra.capture", "get_shared_capture", "func"),
    ("core.infra.action", "ActionExecutor", "class"),
    ("core.infra.action", "ActionID", "class"),
    ("core.infra.action", "ClickMode", "class"),
    ("core.infra.action", "EmergencyAbortException", "class"),
    # --- 感知 ---
    ("core.perception.recognizer", "LiveGameRecognizer", "class"),
    ("core.perception.recognizer", "CLASS_NAMES", "data"),
    ("core.perception.recognizer", "COLOR_PALETTE", "data"),
    ("core.perception.recognizer", "ChineseLabelDrawer", "class"),
    ("core.perception.recognizer", "parse_population_text", "func"),
    ("core.perception.recognizer", "parse_ocr_decision", "func"),
    ("core.perception.visualizer", "render_full_annotations", "func"),
    ("core.perception.visualizer", "build_pair_comparison_card", "func"),
    ("core.perception.visualizer", "build_overview_comparison_board", "func"),
    ("core.perception.html_reporter", "generate_html_report", "func"),
    ("core.perception.html_reporter", "print_terminal_summary", "func"),
    # --- 赛季 ---
    ("core.season.schema", "PositioningMode", "class"),
    ("core.season.schema", "EquipmentCategory", "class"),
    ("core.season.schema", "CharacterConfig", "class"),
    ("core.season.schema", "BondConfig", "class"),
    ("core.season.schema", "EquipmentConfig", "class"),
    ("core.season.schema", "StrategyCardConfig", "class"),
    ("core.season.schema", "SeasonManifest", "class"),
    ("core.season.fuzzy_matcher", "FuzzyCardMatcher", "class"),
    ("core.season.manager", "SeasonAssetManager", "class"),
    ("core.season.manager", "get_season_manager", "func"),
    ("core.season.recommender", "Recommender", "class"),
    ("core.season.strategy_matcher", "StrategyMatcher", "class"),
    ("core.season.environment_matcher", "EnvironmentMatcher", "class"),
    # --- 决策 ---
    ("core.decision.board_ledger", "BoardLedger", "class"),
    ("core.decision.board_ledger", "FieldSlotState", "class"),
    ("core.decision.board_ledger", "BenchSlotState", "class"),
    ("core.decision.board_ledger", "ItemSlotState", "class"),
    ("core.decision.currency_war_policy", "CurrencyWarPolicyEngine", "class"),
    ("core.decision.equipment_engine", "EquipmentManager", "class"),
    ("core.decision.equipment_engine", "is_functional_item", "func"),
    ("core.decision.equipment_reforge_engine", "EquipmentReforgeEngine", "class"),
    ("core.decision.placement_engine", "PlacementManager", "class"),
    ("core.decision.reroll_policy_plugin", "StrategyRerollController", "class"),
    ("core.decision.reroll_policy_plugin", "StrategyDecisionController", "class"),
    # --- 状态机 ---
    ("core.state_machine.base", "StateID", "class"),
    ("core.state_machine.base", "ActionResult", "class"),
    ("core.state_machine.base", "BaseStateNode", "class"),
    ("core.state_machine.context", "PerceptionContext", "class"),
    ("core.state_machine.scorer", "FeatureWeightConfig", "class"),
    ("core.state_machine.scorer", "StateSignature", "class"),
    ("core.state_machine.scorer", "MultiModalScorer", "class"),
    ("core.state_machine.arbiter", "StarStateMachine", "class"),
    ("core.state_machine.arbiter", "build_currency_war_state_machine", "func"),
    ("core.state_machine.runner", "CurrencyWarGameRunner", "class"),
    ("core.state_machine.subtasks", "BaseSubTask", "class"),
    ("core.state_machine.subtasks", "click_target", "func"),
    ("core.state_machine.subtasks", "find_confirm_target", "func"),
    ("core.state_machine.subtasks", "find_keyword_target", "func"),
    # --- 节点（8 大状态） ---
    ("core.state_machine.nodes", "LobbyStateNode", "class"),
    ("core.state_machine.nodes", "EnvSelectStateNode", "class"),
    ("core.state_machine.nodes", "StrategySelectStateNode", "class"),
    ("core.state_machine.nodes", "SupplyStateNode", "class"),
    ("core.state_machine.nodes", "EncounterStateNode", "class"),
    ("core.state_machine.nodes", "ArmamentBoxStateNode", "class"),
    ("core.state_machine.nodes", "CombatStateNode", "class"),
    ("core.state_machine.nodes", "SettlementStateNode", "class"),
    ("core.state_machine.nodes", "DecisionMakeNode", "class"),
    # --- Web ---
    ("web.server", "app", "data"),
    ("web.perception", "Perception", "class"),
]

# 关键字签名：构造器必须包含的参数名（防止"名字还在、参数被改"）
SIGNATURES = [
    ("core.infra.action", "ActionExecutor", ["dry_run", "default_mode"]),
    ("core.infra.capture", "StarRailCapture", ["target_title"]),
    ("core.perception.recognizer", "LiveGameRecognizer", ["enable_metric", "enable_ocr"]),
    ("core.state_machine.runner", "CurrencyWarGameRunner", ["dry_run", "recognizer", "state_machine"]),
    ("core.decision.currency_war_policy", "CurrencyWarPolicyEngine", []),
    ("core.decision.board_ledger", "BoardLedger", []),
    ("core.season.manager", "SeasonAssetManager", []),
]

# 关键可调用方法：类必须暴露的方法名
METHODS = [
    ("core.infra.action", "ActionExecutor", ["click", "click_box", "drag", "press_key", "press_v", "check_kill_switch"]),
    ("core.infra.capture", "StarRailCapture", ["start", "stop", "get_latest_frame", "capture_single_frame"]),
    ("core.perception.recognizer", "LiveGameRecognizer",
     ["recognize", "count_detections", "process_and_identify", "release"]),
    ("core.state_machine.runner", "CurrencyWarGameRunner", ["start", "stop", "pause", "resume"]),
    ("core.decision.currency_war_policy", "CurrencyWarPolicyEngine",
     ["plan_shop_decision", "plan_supply_decision", "calculate_role_score",
      "evaluate_combat_action_bidding", "get_eviction_candidate", "derive_main_bond"]),
    ("core.decision.equipment_engine", "EquipmentManager", ["plan_equipment_actions"]),
    ("core.decision.placement_engine", "PlacementManager", ["classify_field_slots", "get_role_name_from_det"]),
    ("core.decision.board_ledger", "BoardLedger", ["update_bench_slot", "get_all_active_units", "sync_from_perception"]),
]


class TestPublicApi(unittest.TestCase):
    """符号、签名与方法表契约"""

    def test_symbols(self):
        for module_name, symbol, kind in SYMBOLS:
            with self.subTest(module=module_name, symbol=symbol):
                module = importlib.import_module(module_name)
                self.assertTrue(hasattr(module, symbol), f"{module_name}.{symbol} 缺失")
                obj = getattr(module, symbol)
                if kind == "class":
                    self.assertTrue(inspect.isclass(obj), f"{module_name}.{symbol} 不是类")
                elif kind == "func":
                    self.assertTrue(callable(obj), f"{module_name}.{symbol} 不可调用")
                else:
                    self.assertIsNotNone(obj, f"{module_name}.{symbol} 为空")

    def test_constructor_signatures(self):
        for module_name, class_name, params in SIGNATURES:
            with self.subTest(cls=f"{module_name}.{class_name}"):
                cls = getattr(importlib.import_module(module_name), class_name)
                signature = inspect.signature(cls.__init__)
                for param in params:
                    self.assertIn(param, signature.parameters, f"{class_name}.__init__ 缺少参数 {param}")

    def test_key_methods(self):
        for module_name, class_name, methods in METHODS:
            cls = getattr(importlib.import_module(module_name), class_name)
            for method in methods:
                with self.subTest(cls=class_name, method=method):
                    self.assertTrue(callable(getattr(cls, method, None)), f"{class_name}.{method} 不可调用")

    def test_removed_legacy_aliases_absent(self):
        removed = [
            ("core.infra.config", "get_yolo_dir"),
            ("core.infra.config", "YOLO_DIR"),
            ("core.infra.action", "ModelActionInterface"),
            ("core.infra.action", "check_kill_switch"),
            ("core.decision.board_ledger", "StarAwareBoardLedger"),
            ("core.decision.currency_war_policy", "CANDIDATE_MAIN_BONDS"),
            ("core.decision.equipment_engine", "EquipmentEngine"),
            ("core.decision.equipment_engine", "FUNCTIONAL_ITEMS"),
            ("core.decision.reroll_policy_plugin", "RerollPolicyPlugin"),
            ("core.state_machine.context", "StateMachineContext"),
            ("core.state_machine.arbiter", "MainStateMachine"),
        ]
        for module_name, symbol in removed:
            with self.subTest(module=module_name, symbol=symbol):
                module = importlib.import_module(module_name)
                self.assertFalse(hasattr(module, symbol), f"历史冗余别名 {module_name}.{symbol} 应已清除")


class TestWiring(unittest.TestCase):
    """跨模块装配契约：状态机节点注册、赛季数据、入口符号"""

    def test_state_machine_nodes_registered(self):
        from core.state_machine.arbiter import build_currency_war_state_machine
        from core.state_machine.base import StateID

        sm = build_currency_war_state_machine(dry_run=True)
        for state in (StateID.SETTLEMENT, StateID.ENV_SELECT, StateID.STRATEGY_SELECT,
                      StateID.SUPPLY, StateID.COMBAT, StateID.BOSS_PREVIEW):
            self.assertIn(state, sm.nodes, f"状态 {state} 未注册节点")
        self.assertNotIn(StateID.ARMAMENT_BOX, sm.nodes, "死节点 StateID.ARMAMENT_BOX 已合并入 SUPPLY，不应注册")
        self.assertIsNotNone(sm.get_state(StateID.LOBBY))

    def test_season_assets_loaded(self):
        from core.season.manager import SeasonAssetManager, get_season_manager

        sm = get_season_manager()
        self.assertIsInstance(sm, SeasonAssetManager)
        self.assertGreater(len(sm.characters), 0)
        self.assertGreater(len(sm.equipment), 0)

    def test_class_names_mapping(self):
        from core.perception.recognizer import CLASS_NAMES

        self.assertIn(0, CLASS_NAMES)
        self.assertEqual(CLASS_NAMES[0], "btn_battle")

    def test_entry_points(self):
        import main
        for name in ("show_status", "run_pipeline", "main"):
            self.assertTrue(hasattr(main, name), f"main.{name} 缺失")

        import api
        for name in ("create_app", "register_extension_router"):
            self.assertTrue(hasattr(api, name), f"api.{name} 缺失")

        from core.settings_adapter import SettingsAdapter
        self.assertTrue(hasattr(SettingsAdapter, "update_setting"))

        from tools.season_harvester import SeasonHarvester
        for name in ("harvest", "validate"):
            self.assertTrue(hasattr(SeasonHarvester, name), f"SeasonHarvester.{name} 缺失")


class TestExternalEngines(unittest.TestCase):
    """视觉底座门面与模糊匹配的运行时契约（不加载权重，仅导入/轻量匹配）"""

    @staticmethod
    def _ensure_yolo_path() -> bool:
        import sys
        from core.infra.config import get_yolo_home
        yolo = str(get_yolo_home())
        if yolo not in sys.path:
            sys.path.insert(0, yolo)
        return Path(yolo).is_dir()

    def test_facade_identity(self):
        if not self._ensure_yolo_path():
            self.skipTest("YOLO 外部工程不存在")
        try:
            from deep_metric.metric_engine import DeepMetricEngine
            from rapid_ocr.ocr_engine import RapidOCREngine
        except ImportError as exc:
            self.skipTest(f"外部视觉工程不可导入: {exc}")
        from core.perception import DeepMetricEngine as DME_root, RapidOCREngine as OCRE_root
        from core.perception.metric_engine import DeepMetricEngine as DME_pkg
        from core.perception.ocr_engine import RapidOCREngine as OCRE_pkg

        self.assertIs(DME_pkg, DeepMetricEngine)
        self.assertIs(DME_root, DeepMetricEngine)
        self.assertIs(OCRE_pkg, RapidOCREngine)
        self.assertIs(OCRE_root, RapidOCREngine)

        for method in ("detect_and_recognize", "recognize_roi", "extract_numbers", "extract_gold"):
            self.assertTrue(callable(getattr(RapidOCREngine, method, None)), f"OCR 缺少 {method}")
        self.assertFalse(hasattr(RapidOCREngine, "detect"))

    def test_fuzzy_matcher_returns_match(self):
        """从当前知识库自身取样，断言"标题能命中自己"（不绑定具体数据条数/名称）"""
        from core.season.fuzzy_matcher import FuzzyCardMatcher

        matcher = FuzzyCardMatcher(db_filename="investment_environment_weights.json")
        self.assertGreater(len(matcher.entries), 0, "环境知识库为空")
        for title in list(matcher.entries)[:10]:
            item, score = matcher.match(title)
            self.assertIsNotNone(item, f"标题 {title!r} 未能命中自身")
            self.assertEqual(item.get("title"), title)
            self.assertGreaterEqual(score, 0.95)


if __name__ == "__main__":
    unittest.main()
