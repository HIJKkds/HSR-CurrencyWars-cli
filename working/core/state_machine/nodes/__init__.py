"""
状态机节点模块 (State Machine Nodes)
==================================
汇聚并重导出各个游戏状态的处理节点与辅助函数。

包含 9 大状态节点类：
- LobbyStateNode: 状态 6B 备战大厅
- EnvSelectStateNode: 状态 1 局内环境三选一
- StrategySelectStateNode: 状态 2 强化增益三选一
- DecisionMakeNode: 状态 3 商店购买/经验升级/刷新决策
- SupplyStateNode: 状态 4 补给/自选宝箱
- ArmamentBoxStateNode: 状态 5 军备箱三选一
- CombatStateNode: 状态 6 战斗整备中枢
- SettlementStateNode: 状态 0 结算完成
- EncounterStateNode: 状态 7 遭遇事件选择
"""

from .shared_helpers import (
    ThreeCardRefreshTracker,
    _calc_strat_synergy,
    _card_left_axis,
    _click_card_and_confirm,
    _drag_safe,
    _execute_three_card_select,
    _extract_slot_ocr_if_needed,
    _get_card_ocr_text,
    _is_same_button,
    _reset_shared_matchers,
    _reset_three_card_refresh_state,
    _three_card_refresh_state,
    handle_low_similarity_modal_cards,
)

from .settlement_node import SettlementStateNode
from .tea_break_node import TeaBreakStateNode, is_large_left_partner
from .boss_preview_node import BossPreviewStateNode, is_boss_preview_card
from .env_select_node import EnvSelectStateNode
from .strategy_select_node import StrategySelectStateNode
from .shop_node import DecisionMakeNode
from .supply_node import SupplyStateNode
from .armament_node import ArmamentBoxStateNode
from .encounter_node import EncounterStateNode
from .protagonist_node import ProtagonistSelectStateNode
from .special_multi_select_node import SpecialMultiSelectStateNode, find_modal_confirm_button
from .combat_node import CombatStateNode, LobbyStateNode, reset_match_pipeline

__all__ = [
    # 状态节点核心导出
    "LobbyStateNode",
    "BossPreviewStateNode",
    "is_boss_preview_card",
    "reset_match_pipeline",
    "EnvSelectStateNode",
    "StrategySelectStateNode",
    "DecisionMakeNode",
    "SupplyStateNode",
    "ArmamentBoxStateNode",
    "CombatStateNode",
    "SettlementStateNode",
    "TeaBreakStateNode",
    "is_large_left_partner",
    "EncounterStateNode",
    "ProtagonistSelectStateNode",
    "SpecialMultiSelectStateNode",
    "find_modal_confirm_button",
    # 共享辅助方法与兼容符号导出
    "ThreeCardRefreshTracker",
    "_reset_three_card_refresh_state",
    "_three_card_refresh_state",
    "_reset_shared_matchers",
    "_extract_slot_ocr_if_needed",
    "_get_card_ocr_text",
    "_click_card_and_confirm",
    "_drag_safe",
    "_card_left_axis",
    "_is_same_button",
    "_calc_strat_synergy",
    "_execute_three_card_select",
    "handle_low_similarity_modal_cards",
]
