# -*- coding: utf-8 -*-
"""测试数据构造器：帧 / 检测框 / 上下文 / 台账 / 槽位。"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


def make_frame(width: int = 1920, height: int = 1080) -> np.ndarray:
    return np.zeros((height, width, 3), dtype=np.uint8)


def det(class_name: str, box: Sequence[float] = (0, 0, 100, 100), **kwargs: Any) -> Dict[str, Any]:
    """构造一条检测结果（默认补齐 center / conf / similarity）"""
    x1, y1, x2, y2 = [float(v) for v in box[:4]]
    base: Dict[str, Any] = {
        "class_name": class_name,
        "box": [int(x1), int(y1), int(x2), int(y2)],
        "center": [int((x1 + x2) / 2), int((y1 + y2) / 2)],
        "conf": 0.9,
        "similarity": 0.0,
        "name": "",
        "is_empty": False,
    }
    base.update(kwargs)
    return base


def shop_card(box: Sequence[float], name: str = "测试角色", similarity: float = 0.95, **kwargs: Any) -> Dict[str, Any]:
    return det("slot_shop", box, name=name, similarity=similarity, **kwargs)


def build_ctx(detections: Optional[List[Dict[str, Any]]] = None, ocr_tokens: Optional[List[Dict[str, Any]]] = None,
              frame: Optional[np.ndarray] = None, **kwargs: Any):
    from core.state_machine.context import PerceptionContext
    return PerceptionContext(
        frame=frame if frame is not None else make_frame(),
        resolution=(1920, 1080),
        detections=detections or [],
        ocr_tokens=ocr_tokens or [],
        is_stable=True,
        **kwargs,
    )


def build_ledger(**fields: Any):
    """构造带常用默认值的 BoardLedger（可覆盖任意字段）"""
    from core.decision.board_ledger import BoardLedger
    ledger = BoardLedger()
    defaults = dict(round_num=1, current_gold=10, current_pop=2, max_capacity=6, round_shop_opened=True)
    for key, value in defaults.items():
        if hasattr(ledger, key):
            setattr(ledger, key, value)
    for key, value in fields.items():
        setattr(ledger, key, value)
    return ledger


def field_slot(slot_id: int = 0, role_name: str = "", row: str = "前排",
               center: Tuple[int, int] = (300, 400), star: int = 1, **kwargs: Any):
    from core.decision.board_ledger import FieldSlotState
    return FieldSlotState(slot_id=slot_id, role_name=role_name, row=row, center=center,
                          star=star, is_occupied=bool(role_name), **kwargs)


def bench_slot(slot_id: int = 1, role_name: str = "", center: Tuple[int, int] = (300, 800), **kwargs: Any):
    from core.decision.board_ledger import BenchSlotState
    return BenchSlotState(slot_id=slot_id, role_name=role_name, center=center,
                          is_occupied=bool(role_name), **kwargs)


def item_slot(item_name: str = "", center: Tuple[int, int] = (1500, 300), **kwargs: Any):
    from core.decision.board_ledger import ItemSlotState
    return ItemSlotState(item_name=item_name, center=center, **kwargs)
