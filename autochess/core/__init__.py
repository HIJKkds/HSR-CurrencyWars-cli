# -*- coding: utf-8 -*-
"""core - 崩坏星穹铁道自走棋（货币战争）自动化与视觉决策核心库 V2.4.1

六大领域子系统（PEP 562 惰性导出：`import core` 不再加载全部子系统，
首次访问具体符号时才导入对应模块，兼顾启动速度与向后兼容）：
- infra: 捕获/输入/几何/提权/配置等系统交互底座
- perception: YOLO 检测、OCR、深度度量与可视化渲染
- season: 赛季 SSOT 资产仓储、资产管理层、阵容编解码与推荐
- decision: 策略/装备/站位/重构等决策算法与机制规则
- telemetry: 对局全息遥测与战报导出
- state_machine: 对局流程编排、状态机节点与运行器
"""
from __future__ import annotations

from importlib import import_module as _import_module
from typing import Any as _Any, Dict as _Dict, Tuple as _Tuple

__version__ = "2.4.1"

#: 符号 -> 所属子模块（单一真源；新增导出只需在此登记一行）
_EXPORTS: _Dict[str, str] = {}


def _declare(module: str, names: str) -> None:
    """登记某子模块对外导出的符号集合（空白分隔）。"""
    for name in names.split():
        _EXPORTS[name] = module


_declare('core.infra', "StarRailCapture get_shared_capture ActionID ActionExecutor ClickMode "
                         "EmergencyAbortException WindowGeometry CoordinateTransformer UILayoutAnchors "
                         "get_anchor_pos is_admin request_elevation ensure_system_context get_project_root "
                         "get_data_dir get_captures_dir get_gallery_dir get_venv_python get_yolo_home get_yolo_weights")
_declare('core.perception', "LiveGameRecognizer DeepMetricEngine RapidOCREngine ChineseLabelDrawer COLOR_PALETTE CLASS_NAMES")
_declare('core.season', "DataRepository get_data_repository SeasonAssetManager get_season_manager PositioningMode "
                        "EquipmentCategory FuzzyCardMatcher Recommender StrategyMatcher EnvironmentMatcher")
_declare('core.decision', "BoardLedger FieldSlotState BenchSlotState ItemSlotState StarLevel SpecialEntityTrait "
                          "DiscrepancyArbiter CurrencyWarPolicyEngine PlacementManager EquipmentManager "
                          "EquipmentReforgeEngine is_functional_item is_clickable_special_item "
                          "StrategyRerollController StrategyDecisionController RerollStage")
_declare('core.telemetry', "CombatTelemetryCollector ReportExporter")
_declare('core.state_machine', "StateID ActionResult BaseStateNode PerceptionContext FeatureWeightConfig "
                              "StateSignature ScorerResult MultiModalScorer PickTopKAndConfirmFlow "
                              "RefreshQuotaThenPickFlow BudgetPurchaseLoopFlow StarStateMachine "
                              "build_currency_war_state_machine CurrencyWarGameRunner MatchSessionStore "
                              "GLOBAL_MATCH_STATE MatchRuntimeState PartnerRecord FieldCharacterRecord "
                              "LobbyStateNode BossPreviewStateNode is_boss_preview_card reset_match_pipeline "
                              "EnvSelectStateNode StrategySelectStateNode SupplyStateNode EncounterStateNode "
                              "ProtagonistSelectStateNode SpecialMultiSelectStateNode find_modal_confirm_button "
                              "ArmamentBoxStateNode CombatStateNode SettlementStateNode TeaBreakStateNode "
                              "is_large_left_partner DecisionMakeNode click_target find_confirm_target "
                              "find_keyword_target find_confirm_button_by_ocr get_card_similarity "
                              "is_low_similarity_card is_btn_battle_in_action CONFIRM_CLASS_NAMES "
                              "CONFIRM_KEYWORDS SETTLEMENT_KEYWORDS ACTION_IN_PROGRESS_KEYWORDS")
_declare('core.settings', "GLOBAL_SETTINGS GameSettings EconomySettings ShopSettings BenchSettings "
                           "EquipmentSettings PlacementSettings OCRSettings UISettings TimingSettings "
                           "StrategySettings CaptureSettings MouseSettings DetectionLossSettings "
                           "VisionSettings DeepMetricSettings SeasonSettings HotkeySettings "
                           "extract_slot_role_name extract_slot_center extract_slot_id")

#: 允许以属性方式访问的子模块名（`from core import season` / `core.season.xxx`）
_SUBMODULES: _Tuple[str, ...] = (
    "infra", "perception", "season", "decision", "telemetry", "state_machine",
    "settings", "settings_adapter", "agent_bridge", "ml",
)

__all__ = [*_EXPORTS, "__version__"]


def __getattr__(name: str) -> _Any:
    """PEP 562 惰性属性解析：按需导入符号所属子系统，避免 `import core` 全量加载。"""
    module = _EXPORTS.get(name)
    if module is not None:
        value = getattr(_import_module(module), name)
        globals()[name] = value  # 缓存，后续访问走模块字典快路径
        return value
    if name in _SUBMODULES:
        submodule = _import_module(f"core.{name}")
        globals()[name] = submodule
        return submodule
    raise AttributeError(f"module 'core' has no attribute {name!r}")


def __dir__() -> list:
    return sorted({*globals(), *_EXPORTS, *_SUBMODULES})

