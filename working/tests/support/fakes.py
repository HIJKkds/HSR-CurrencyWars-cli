# -*- coding: utf-8 -*-
"""测试假对象：执行器 / 识别器 / WGC 捕获 / YOLO / OCR。

设计原则：最小鸭子类型，只实现被调用到的接口；可选参数统一用 **kwargs 吞掉，
避免被测接口新增可选参数时全部假对象一起报错。
"""
from __future__ import annotations

import types
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


class FakeExecutor:
    """记录型执行器：dry_run 语义，不触碰真实鼠标键盘"""

    dry_run = True
    default_mode = None
    action_history: list = []

    def __init__(self) -> None:
        self.clicks: List[Tuple[int, int]] = []
        self.box_clicks: List[List[float]] = []
        self.drags: List[Any] = []
        self.keys: List[int] = []
        self.parked: int = 0

    # ---- 被状态机节点调用的接口 ----
    def click(self, x: int, y: int, **kwargs: Any):
        self.clicks.append((x, y))
        return {"action": "CLICK", "pos": (x, y)}

    def click_box(self, box: List[float], **kwargs: Any):
        self.box_clicks.append(list(box))
        return {"action": "CLICK_BOX", "box": list(box)}

    def drag(self, *args: Any, **kwargs: Any):
        self.drags.append((args, kwargs))
        return {"action": "DRAG"}

    def press_key(self, vk_code: int, **kwargs: Any):
        self.keys.append(vk_code)
        return {"action": "PRESS_KEY", "vk": vk_code}

    def press_v(self, **kwargs: Any):
        return self.press_key(0x56, **kwargs)

    def press_esc(self, **kwargs: Any):
        return self.press_key(0x1B, **kwargs)

    def park_cursor_safely(self, **kwargs: Any):
        self.parked += 1

    def check_kill_switch(self) -> None:
        return None

    def __getattr__(self, name: str):
        # 未显式实现的可选接口：记录为空操作，避免接口演进导致假对象崩溃
        if name.startswith("_"):
            raise AttributeError(name)

        def _noop(*args: Any, **kwargs: Any):
            return None

        return _noop


class FakeRecognizer:
    """可控识别器：固定 detections、可记录预览开关、支持 count_detections"""

    def __init__(self, detections: Optional[List[Dict[str, Any]]] = None) -> None:
        self.detections = detections or []
        self.preview_flags: List[Optional[bool]] = []
        self.capture_calls = 0
        self.process_calls = 0
        self.count_calls = 0
        self.frame = np.zeros((180, 320, 3), dtype=np.uint8)

    def capture_frame(self, prefer_game: bool = True, custom_image: Optional[str] = None,
                      allow_desktop_fallback: bool = True):
        self.capture_calls += 1
        return self.frame, "fake", 0.0

    def recognize(self, frame: np.ndarray) -> Dict[str, Any]:
        return {
            "detections": self.detections,
            "ocr_results": [],
            "resolution": (frame.shape[1], frame.shape[0]) if frame is not None else (320, 180),
            "extra_info": {},
        }

    def count_detections(self, frame: np.ndarray) -> int:
        self.count_calls += 1
        return len(self.detections)

    def process_and_identify(self, frame: np.ndarray, source_name: str = "capture",
                             capture_ms: float = 0.0, fast_mode: bool = False,
                             save_session: Optional[bool] = None,
                             write_preview_file: Optional[bool] = None, **kwargs: Any):
        self.process_calls += 1
        self.preview_flags.append(write_preview_file)
        return {
            "detections": self.detections,
            "ocr_results": [],
            "resolution": (frame.shape[1], frame.shape[0]),
            "extra_info": {},
            "raw_frame": frame,
            "annotated_frame": frame,
            "annotated_path": "",
        }

    def release(self) -> None:
        return None


class FakeCaptureControl:
    def __init__(self, owner: "FakeWindowsCapture") -> None:
        self.owner = owner

    def stop(self) -> None:
        self.owner.stopped = True

    def is_finished(self) -> bool:
        return self.owner.stopped

    def wait(self, timeout: Optional[float] = None) -> None:
        return None


class FakeWindowsCapture:
    """WGC 替身：不建 D3D 会话，只记录 start/stop 并允许手动触发帧回调"""

    instances: List["FakeWindowsCapture"] = []

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.events: Dict[str, Any] = {}
        self.started = False
        self.stopped = False
        self.control = FakeCaptureControl(self)
        FakeWindowsCapture.instances.append(self)

    def event(self, fn):
        self.events[fn.__name__] = fn
        return fn

    def start_free_threaded(self):
        self.started = True
        return self.control

    def start(self):
        """兼容阻塞式 API：立即触发一次 closed，避免测试挂起"""
        self.started = True
        return None

    def emit_frame(self, frame: np.ndarray) -> None:
        handler = self.events.get("on_frame_arrived")
        if handler is not None:
            # 真实库的 frame.frame_buffer 是 BGRA 缓冲区，这里用最小鸭子类型模拟
            handler(types.SimpleNamespace(frame_buffer=frame), self.control)

    def emit_closed(self) -> None:
        handler = self.events.get("on_closed")
        if handler is not None:
            handler()


class _FakeBox:
    def __init__(self, cid: int, conf: float, xyxy: List[float]) -> None:
        self.cls = [types.SimpleNamespace(item=lambda v=cid: v)]
        self.conf = [types.SimpleNamespace(item=lambda v=conf: v)]
        self.xyxy = [types.SimpleNamespace(tolist=lambda v=list(xyxy): v)]


class FakeYoloModel:
    """可调用假模型：返回预置框，用于验证取框/计数逻辑"""

    def __init__(self, boxes: List[Tuple[int, float, List[float]]]) -> None:
        self.boxes = [_FakeBox(c, f, xy) for c, f, xy in boxes]
        self.calls = 0

    def __call__(self, frame: np.ndarray, **kwargs: Any):
        self.calls += 1
        return [types.SimpleNamespace(boxes=self.boxes)]


class FakeOcrEngine:
    """OCR 替身：按 ROI 记录调用次数，可返回固定文本"""

    def __init__(self, text: str = "测试文本", conf: float = 0.9) -> None:
        self.text = text
        self.conf = conf
        self.roi_calls: List[List[int]] = []

    def recognize_roi(self, frame: np.ndarray, box: Optional[List[int]] = None, **kwargs: Any):
        self.roi_calls.append(list(box or []))
        return self.text, self.conf

    def extract_gold(self, frame: np.ndarray, box: Optional[List[int]] = None, **kwargs: Any):
        return 42

    def extract_numbers(self, frame: np.ndarray, box: Optional[List[int]] = None, **kwargs: Any):
        return 42
