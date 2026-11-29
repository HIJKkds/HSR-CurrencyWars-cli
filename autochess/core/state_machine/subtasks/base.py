# -*- coding: utf-8 -*-
"""
core/state_machine/subtasks/base.py - 子任务契约基类
"""
from __future__ import annotations

from typing import Any, Optional

from core.infra.action import ActionExecutor
from core.state_machine.base import ActionResult
from core.state_machine.context import PerceptionContext


class BaseSubTask:
    """原子子任务基类（整备期核心逻辑由 evaluate_combat_action_bidding 统一竞价驱动）"""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.node: Optional[Any] = None

    def execute(
        self, ctx: PerceptionContext, executor: ActionExecutor, *args: Any, **kwargs: Any
    ) -> Optional[ActionResult]:
        return None

    def run(
        self, node: Any = None, ctx: Any = None, executor: Any = None, *args: Any, **kwargs: Any
    ) -> Optional[ActionResult]:
        if isinstance(node, PerceptionContext):
            return self.execute(node, ctx or executor, *args, **kwargs)
        self.node = node
        return self.execute(ctx, executor, *args, **kwargs)


__all__ = ["BaseSubTask"]
