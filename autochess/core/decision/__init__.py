# -*- coding: utf-8 -*-
"""
core/decision - 算法决策与棋盘建模子系统
汇聚全息槽位账本、经济与购卡策略、二部图布阵算法、身躯直合配装、开局三选一决策。
"""
from core.decision.board_ledger import (
    BoardLedger,
    FieldSlotState,
    BenchSlotState,
    ItemSlotState,
)
from core.decision.mechanics import (
    StarLevel,
    SpecialEntityTrait,
    DiscrepancyArbiter,
)
from core.decision.currency_war_policy import (
    CurrencyWarPolicyEngine,
)
from core.decision.economy_willingness import (
    check_gold_intention,
    get_spend_willingness,
)
from core.decision.placement_engine import (
    PlacementManager,
)
from core.decision.equipment_engine import (
    EquipmentManager,
    is_functional_item,
    is_clickable_special_item,
)
from core.decision.equipment_reforge_engine import (
    EquipmentReforgeEngine,
    ReforgeActionType,
)
from core.decision.reroll_policy_plugin import (
    StrategyRerollController,
    StrategyDecisionController,
    RerollStage,
)
from core.decision.investment_special_handler import (
    InvestmentImpactRule,
    InvestmentImpactAssessment,
    InvestmentSpecialHandler,
    get_investment_special_handler,
    normalize_investment_key,
)
from core.decision.match_rule_bus import (
    HaloTargetEvaluation,
    ProtagonistHaloRule,
    PartnerRule,
    RulePluginContext,
    ActiveMatchRules,
    RulePluginRegistry,
    MatchRuleBus,
    get_match_rule_bus,
    reset_match_rule_bus,
    register_rule_plugin,
    unregister_rule_plugin,
)

__all__ = [
    "BoardLedger",
    "FieldSlotState",
    "BenchSlotState",
    "ItemSlotState",
    "StarLevel",
    "SpecialEntityTrait",
    "DiscrepancyArbiter",
    "CurrencyWarPolicyEngine",
    "get_spend_willingness",
    "check_gold_intention",
    "PlacementManager",
    "EquipmentManager",
    "EquipmentReforgeEngine",
    "ReforgeActionType",
    "is_functional_item",
    "is_clickable_special_item",
    "StrategyRerollController",
    "StrategyDecisionController",
    "RerollStage",
    "InvestmentImpactRule",
    "InvestmentImpactAssessment",
    "InvestmentSpecialHandler",
    "get_investment_special_handler",
    "normalize_investment_key",
    "HaloTargetEvaluation",
    "ProtagonistHaloRule",
    "PartnerRule",
    "RulePluginContext",
    "ActiveMatchRules",
    "RulePluginRegistry",
    "MatchRuleBus",
    "get_match_rule_bus",
    "reset_match_rule_bus",
    "register_rule_plugin",
    "unregister_rule_plugin",
]
