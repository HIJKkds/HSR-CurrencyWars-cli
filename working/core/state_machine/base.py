# -*- coding: utf-8 -*-
"""
core/state_machine/base.py - 状态机基础枚举与抽象接口
"""
from enum import Enum
from dataclasses import dataclass
from typing import Optional, Any


class StateID(Enum):
    """全局核心对局状态枚举"""
    LOBBY = "lobby"
    BOSS_PREVIEW = "boss_preview"
    ENV_SELECT = "env_select"
    STRATEGY_SELECT = "strategy_select"
    SUPPLY = "supply"
    ENCOUNTER = "encounter"
    PROTAGONIST_SELECT = "protagonist_select"
    ARMAMENT_BOX = "armament_box"
    COMBAT = "combat"
    SETTLEMENT = "settlement"
    TEA_BREAK = "tea_break"
    SHOP_DECISION = "shop_decision"
    SPECIAL_MULTI_SELECT = "special_multi_select"
    UNKNOWN = "unknown"


@dataclass
class ActionResult:
    """原子动作或子任务执行结果"""
    success: bool
    next_state: Optional[StateID] = None
    message: str = ""
    action_type: str = ""


class BaseStateNode:
    """状态处理节点基类"""
    state_id: StateID = StateID.UNKNOWN

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        from core.state_machine.scorer import FeatureWeightConfig
        self.weight_config = FeatureWeightConfig()

    def evaluate_confidence(self, ctx: Any) -> Any:
        from core.state_machine.scorer import MultiModalScorer
        return MultiModalScorer.evaluate_state(self.state_id, ctx, getattr(self, "weight_config", None))

    def evaluate(self, ctx: Any) -> float:
        """评估当前帧与该状态的匹配置信度"""
        res = self.evaluate_confidence(ctx)
        return float(res[0] if isinstance(res, (tuple, list)) else res)

    def update_weights(
        self,
        w_yolo: float = 0.5,
        w_ocr: float = 0.0,
        w_layout: float = 0.5,
        w_exclusion: float = 0.6,
    ) -> None:
        if not hasattr(self, "weight_config"):
            from core.state_machine.scorer import FeatureWeightConfig
            self.weight_config = FeatureWeightConfig()
        self.weight_config.w_yolo = w_yolo
        self.weight_config.w_ocr = w_ocr
        self.weight_config.w_layout = w_layout
        self.weight_config.w_exclusion = w_exclusion

    def step(self, ctx: Any, executor: Any) -> ActionResult:
        """在该状态下执行单步反应式动作"""
        return ActionResult(success=True)


__all__ = ["StateID", "ActionResult", "BaseStateNode"]
