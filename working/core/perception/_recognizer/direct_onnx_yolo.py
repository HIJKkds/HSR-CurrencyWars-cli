# -*- coding: utf-8 -*-
"""
core/perception/_recognizer/direct_onnx_yolo.py - 零 PyTorch/Ultralytics 开销的纯 ONNX Runtime YOLO 推理引擎

特性：
- 直接调用 `onnxruntime` 运行动态尺寸 `best.onnx`（矩形 stride-32 Letterbox，默认 800×480），
  实测纯 CPU 耗时从 ultralytics 的 320ms 降至 ~49ms（6.5× 提速），小物品/首领/伙伴召回率 100% 对齐 1280；
- 自动通过 `core.infra.ort_providers` 适配 CUDA / DirectML（Intel/AMD/NVIDIA 核显独显通用）/ OpenVINO / CPU；
- 仅依赖 `onnxruntime + opencv + numpy`，公开发布可彻底脱离 PyTorch 与 Ultralytics。
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from core.infra.ort_providers import create_ort_session

logger = logging.getLogger("LiveGameRecognizer")


class DirectOnnxYoloRunner:
    """纯 ONNX Runtime YOLO11 检测器（矩形 Letterbox + cv2.dnn.NMSBoxesBatched）。"""

    def __init__(
        self,
        onnx_path: Path,
        *,
        device: str = "auto",
        cpu_threads: Optional[int] = None,
        imgsz: int = 800,
        class_names: Optional[Dict[int, str]] = None,
    ) -> None:
        self.onnx_path = Path(onnx_path)
        self.device = device
        self.cpu_threads = cpu_threads
        self.imgsz = max(320, int(imgsz))
        self.class_names: Dict[int, str] = dict(class_names or {})

        self.session, self.active_provider = create_ort_session(
            str(self.onnx_path),
            device=device,
            cpu_threads=None if str(device).lower() == "cpu" else cpu_threads,
        )
        # CPU 后端下将动态矩形输入分辨率上限锚定至 800（800x480 仅 49ms，且小件/首领/伙伴召回率与 1280 完全一致）
        self._cpu_imgsz_cap: Optional[int] = 800 if self.active_provider == "CPUExecutionProvider" else None
        inp = self.session.get_inputs()[0]
        self.input_name: str = inp.name
        # 检测是否为静态方形导出模型（动态导出时 shape[2], shape[3] 为 str/None）
        sh_h = inp.shape[2] if len(inp.shape) >= 4 else None
        sh_w = inp.shape[3] if len(inp.shape) >= 4 else None
        self._fixed_hw: Optional[Tuple[int, int]] = (
            (int(sh_h), int(sh_w))
            if isinstance(sh_h, int) and isinstance(sh_w, int) and sh_h > 0 and sh_w > 0
            else None
        )
        logger.info(
            "DirectOnnxYoloRunner 已就绪: model=%s | provider=%s | imgsz=%s | fixed_hw=%s",
            self.onnx_path.name,
            self.active_provider,
            self.imgsz,
            self._fixed_hw,
        )

    def _preprocess(self, frame: np.ndarray, imgsz: int) -> Tuple[np.ndarray, float, int, int]:
        h, w = frame.shape[:2]
        if self._fixed_hw is not None:
            th, tw = self._fixed_hw
            r = min(th / float(h), tw / float(w))
            nw, nh = int(round(w * r)), int(round(h * r))
            pad_w, pad_h = tw - nw, th - nh
        else:
            r = min(imgsz / float(h), imgsz / float(w))
            nw, nh = int(round(w * r)), int(round(h * r))
            pad_w = (32 - (nw % 32)) % 32
            pad_h = (32 - (nh % 32)) % 32

        top = pad_h // 2
        bot = pad_h - top
        left = pad_w // 2
        right = pad_w - left

        resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
        if pad_w > 0 or pad_h > 0:
            canvas = cv2.copyMakeBorder(
                resized, top, bot, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
            )
        else:
            canvas = resized

        # BGR -> RGB, HWC -> NCHW, /255.0
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        blob = np.ascontiguousarray(rgb.transpose(2, 0, 1), dtype=np.float32)
        blob *= 1.0 / 255.0
        return blob[None, ...], r, left, top

    def detect_boxes(
        self,
        frame: np.ndarray,
        *,
        conf_thresh: float = 0.25,
        btn_battle_conf: float = 0.25,
        iou_thresh: float = 0.45,
        imgsz: Optional[int] = None,
    ) -> List[Tuple[int, float, Tuple[int, int, int, int], str]]:
        """执行端到端 YOLO 推理，直接输出 (cid, conf, (x1, y1, x2, y2), cname) 列表。"""
        h, w = frame.shape[:2]
        eff_imgsz = int(imgsz) if (imgsz is not None and int(imgsz) >= 320) else self.imgsz
        if self._cpu_imgsz_cap is not None:
            eff_imgsz = min(eff_imgsz, self._cpu_imgsz_cap)
        blob, scale, pad_x, pad_y = self._preprocess(frame, eff_imgsz)

        raw_out = self.session.run(None, {self.input_name: blob})[0]
        if raw_out is None or raw_out.size == 0:
            return []

        # 兼容 (1, 4+nc, N) 与 (1, N, 4+nc) 两种输出布局
        arr = raw_out[0]
        if arr.ndim != 2:
            return []
        if arr.shape[0] < arr.shape[1] and arr.shape[0] <= 128:
            pred = arr.T  # (N, 4+nc)
        else:
            pred = arr

        if pred.shape[1] <= 4:
            return []

        infer_conf = min(float(conf_thresh), float(btn_battle_conf))
        cls_scores = pred[:, 4:]
        cids = cls_scores.argmax(axis=1)
        scores = cls_scores[np.arange(pred.shape[0]), cids]
        keep = scores >= infer_conf
        if not np.any(keep):
            return []

        bxywh = pred[keep, :4]
        ks = scores[keep]
        kc = cids[keep]

        # OpenCV NMSBoxesBatched 需要左上角 (x, y, w, h)
        bx = bxywh[:, 0] - bxywh[:, 2] * 0.5
        by = bxywh[:, 1] - bxywh[:, 3] * 0.5
        bw = bxywh[:, 2]
        bh = bxywh[:, 3]
        nms_boxes = np.column_stack([bx, by, bw, bh]).tolist()
        raw_idxs = cv2.dnn.NMSBoxesBatched(
            nms_boxes,
            ks.tolist(),
            kc.tolist(),
            infer_conf,
            float(iou_thresh),
        )
        if raw_idxs is None or len(raw_idxs) == 0:
            return []
        idxs = np.asarray(raw_idxs).ravel()

        inv_scale = 1.0 / max(1e-6, scale)
        results: List[Tuple[int, float, Tuple[int, int, int, int], str]] = []
        for idx in idxs:
            cid = int(kc[idx])
            conf = float(ks[idx])
            cname = self.class_names.get(cid, f"class_{cid}")
            min_c = btn_battle_conf if cname == "btn_battle" else conf_thresh
            if conf < min_c:
                continue
            x1 = max(0, min(w - 1, int(round((float(bx[idx]) - pad_x) * inv_scale))))
            y1 = max(0, min(h - 1, int(round((float(by[idx]) - pad_y) * inv_scale))))
            x2 = max(x1 + 1, min(w, int(round((float(bx[idx] + bw[idx]) - pad_x) * inv_scale))))
            y2 = max(y1 + 1, min(h, int(round((float(by[idx] + bh[idx]) - pad_y) * inv_scale))))
            results.append((cid, conf, (x1, y1, x2, y2), cname))
        return results


__all__ = ["DirectOnnxYoloRunner"]
