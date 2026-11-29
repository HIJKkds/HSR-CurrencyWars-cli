# -*- coding: utf-8 -*-
"""
A:/YOLO/training/train_incremental.py - 兼容薄转发入口 (委托至 training.train --mode inc)
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional, Sequence

_YOLO_ROOT = Path(__file__).resolve().parents[1]
if str(_YOLO_ROOT) not in sys.path:
    sys.path.insert(0, str(_YOLO_ROOT))

from training.train import main as _unified_train_main


def main(argv: Optional[Sequence[str]] = None) -> None:
    _unified_train_main(argv=argv, default_mode="inc")


if __name__ == "__main__":
    main()
