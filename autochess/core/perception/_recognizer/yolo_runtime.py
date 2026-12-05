# -*- coding: utf-8 -*-
"""core/perception/_recognizer/yolo_runtime.py - YOLO 目标检测运行时、设备调度与静态帧判定"""
from __future__ import annotations

from contextlib import nullcontext
import gc
import logging
from pathlib import Path
import time
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from core.settings import GLOBAL_SETTINGS

logger = logging.getLogger("LiveGameRecognizer")

CLASS_NAMES: Dict[int, str] = {
    0: "btn_battle", 1: "btn_refresh", 2: "btn_buy_exp", 3: "num_gold", 4: "num_pop",
    5: "slot_front", 6: "slot_bench", 7: "slot_shop", 8: "slot_item", 9: "drop_mineral",
    10: "num_hp", 11: "num_stage", 12: "slot_partner", 13: "btn_auto_battle", 14: "slot_special_shop",
}
CLASS_CN_NAMES: Dict[int, str] = {
    0: "战斗/确认按钮", 1: "刷新商店按钮", 2: "购买经验按钮", 3: "金币数值区", 4: "人口/等级区",
    5: "上场角色卡槽", 6: "备战席卡槽", 7: "商店多选卡牌", 8: "装备物品槽", 9: "矿物掉落物",
    10: "生命值数值栏", 11: "阶段数数值栏", 12: "奇遇伙伴栏", 13: "自动战斗检测栏", 14: "特殊商店栏",
}
OCR_ENABLED_CLASSES = {
    "btn_battle", "num_gold", "num_pop", "num_hp", "num_stage", "slot_partner", "slot_shop", "slot_special_shop",
}
SHOP_CARD_CLASSES = {"slot_shop"}                  # 商店大图 -> 对应 gallery/characters
BOARD_UNIT_CLASSES = {"slot_front", "slot_bench"}  # 场上/备战席小图 -> 对应 gallery/characters_low
CHARACTER_SLOT_CLASSES = SHOP_CARD_CLASSES | BOARD_UNIT_CLASSES
ITEM_SLOT_CLASSES = {"slot_item"}                  # 装备图标 -> 对应 gallery/items
_NUM_GOLD_CLASS_ID = 3


def _box_iou_xyxy(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    iw = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = float(iw * ih)
    union = float(max(1, (a[2] - a[0]) * (a[3] - a[1]))) + float(max(1, (b[2] - b[0]) * (b[3] - b[1]))) - inter
    return inter / union if union > 0.0 else 0.0


def sanitize_shop_dock_boxes(
    boxes: Sequence[Tuple[int, float, Tuple[int, int, int, int], str]], frame_w: int, frame_h: int,
) -> List[Tuple[int, float, Tuple[int, int, int, int], str]]:
    """修正商店/备战底部栏的跨类误检：右下角 num_gold 偶发被 YOLO 误标为第二个 btn_refresh。

    - 与已检出 num_gold 重叠（IoU >= 0.35 或中心落入其内）直接去重丢弃；
    - 存在备战席底部栏且已有上方真实刷新键时，位于右下角底栏的第二 btn_refresh
      在无 num_gold 时纠偏重标为 num_gold，否则作为重复误检丢弃。
    """
    if not boxes or frame_w <= 0 or frame_h <= 0:
        return list(boxes)
    bench_boxes: List[Tuple[int, int, int, int]] = []
    gold_boxes: List[Tuple[int, int, int, int]] = []
    exp_boxes: List[Tuple[int, int, int, int]] = []
    battle_boxes: List[Tuple[int, int, int, int]] = []
    refresh_indices: List[int] = []
    for idx, (_cid, _conf, b, cname) in enumerate(boxes):
        if cname == "slot_bench":
            bench_boxes.append(b)
        elif cname == "num_gold":
            gold_boxes.append(b)
        elif cname == "btn_buy_exp":
            exp_boxes.append(b)
        elif cname == "btn_battle":
            battle_boxes.append(b)
        elif cname == "btn_refresh":
            refresh_indices.append(idx)
    if not refresh_indices:
        return list(boxes)
    has_prep_dock = len(bench_boxes) >= 4 and (len(exp_boxes) >= 1 or len(battle_boxes) >= 1)
    if not has_prep_dock:
        return list(boxes)
    fw, fh = float(frame_w), float(frame_h)
    has_upper_refresh = any(((boxes[i][2][1] + boxes[i][2][3]) * 0.5) < 0.72 * fh for i in refresh_indices)
    min_bench_y1 = min((b[1] for b in bench_boxes), default=int(fh))
    exp_cys = [(b[1] + b[3]) * 0.5 for b in exp_boxes]
    battle_y2s = [b[3] for b in battle_boxes]
    has_dock_gold = any(
        ((gb[0] + gb[2]) * 0.5) >= 0.72 * fw and ((gb[1] + gb[3]) * 0.5) >= 0.72 * fh for gb in gold_boxes
    )
    out: List[Tuple[int, float, Tuple[int, int, int, int], str]] = []
    relabelled_gold = False
    for item in boxes:
        cid, conf, b, cname = item
        if cname != "btn_refresh":
            out.append(item)
            continue
        cx, cy = (b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5
        # 1) 直接与已检出 num_gold 重叠 -> 必定是跨类重复框，直接丢弃
        if any(_box_iou_xyxy(b, gb) >= 0.35 or (gb[0] <= cx <= gb[2] and gb[1] <= cy <= gb[3]) for gb in gold_boxes):
            continue
        # 2) 已存在上方真实刷新键，且本框位于右下角金币/收起底栏 -> 纠偏为 num_gold 或去重
        if has_upper_refresh and cx >= 0.74 * fw and cy >= 0.75 * fh and b[1] >= 0.70 * fh:
            aligned_with_dock = (
                any(abs(cy - ecy) <= 0.10 * fh for ecy in exp_cys) or cy >= (min_bench_y1 - 0.03 * fh)
            )
            below_battle = (not battle_y2s) or any(cy > by2 for by2 in battle_y2s)
            if aligned_with_dock and below_battle:
                if not has_dock_gold and not relabelled_gold:
                    out.append((_NUM_GOLD_CLASS_ID, conf, b, "num_gold"))
                    relabelled_gold = True
                continue
        out.append(item)
    return out


def sanitize_spatial_prior_boxes(
    boxes: Sequence[Tuple[int, float, Tuple[int, int, int, int], str]], frame_w: int, frame_h: int,
) -> List[Tuple[int, float, Tuple[int, int, int, int], str]]:
    """Unified YOLO post-NMS spatial prior filter (shop dock dedup + skill-bar btn_auto_battle ROI).

    Real annotated frames place btn_auto_battle (Q/E skill UI) strictly in the bottom-right corner
    (cx >= 0.75, cy >= 0.70); using a conservative gate (cx >= 0.70, cy >= 0.65) filters out
    center/left/top false positives (e.g. on investment strategy / shop screens) without dropping
    legitimate skill UI boxes across 16:9 / 16:10 / 21:9 aspect ratios.
    """
    dock_clean = sanitize_shop_dock_boxes(boxes, frame_w, frame_h)
    if not dock_clean or frame_w <= 0 or frame_h <= 0:
        return dock_clean
    fw, fh = float(frame_w), float(frame_h)
    out: List[Tuple[int, float, Tuple[int, int, int, int], str]] = []
    for cid, conf, b, cname in dock_clean:
        if cname == "btn_auto_battle":
            cx = (b[0] + b[2]) * 0.5
            cy = (b[1] + b[3]) * 0.5
            if cx < 0.70 * fw or cy < 0.65 * fh:
                penalized = float(conf) * 0.25
                if penalized < 0.45:
                    continue
                conf = penalized
        out.append((cid, conf, b, cname))
    return out


class YoloRuntime:
    """YOLO 模型加载、取框推理、设备切换与静态帧检测器（无状态/操作 owner）"""

    @staticmethod
    def has_cuda() -> bool:
        try:
            import torch
            return bool(torch.cuda.is_available())
        except Exception:
            return False

    @classmethod
    def resolve_device_str(cls, device_arg: Optional[str]) -> str:
        raw = device_arg
        if raw is None:
            vision_cfg = getattr(GLOBAL_SETTINGS, "vision", None)
            dm_cfg = getattr(GLOBAL_SETTINGS, "deep_metric", None)
            raw = (getattr(vision_cfg, "device", None) or getattr(dm_cfg, "device", None)
                   or getattr(GLOBAL_SETTINGS, "device", None))
        if raw is None or str(raw).strip().lower() == "auto":
            return "cuda:0" if cls.has_cuda() else "cpu"
        dev_str = str(raw).strip()
        if dev_str.lower() == "cuda":
            return "cuda:0" if cls.has_cuda() else "cpu"
        return dev_str

    @staticmethod
    def resolve_backbone_name(raw_name: str) -> str:
        return "dinov2" if "dino" in str(raw_name or "").lower() else "mobilenet_v3"

    @staticmethod
    def resolve_prefer_onnx(owner: Any) -> bool:
        """正确解析 prefer_onnx，严格尊重显式 False 而不被 deep_metric.prefer_onnx 覆盖"""
        explicit = getattr(owner, "_explicit_prefer_onnx", None)
        if explicit is not None:
            return bool(getattr(owner, "prefer_onnx", explicit))
        inst_pref = getattr(owner, "prefer_onnx", None)
        if inst_pref is not None:
            return bool(inst_pref)
        v_pref = getattr(getattr(GLOBAL_SETTINGS, "vision", None), "prefer_onnx", None)
        if v_pref is not None:
            return bool(v_pref)
        return bool(getattr(getattr(GLOBAL_SETTINGS, "deep_metric", None), "prefer_onnx", False))

    @classmethod
    def resolve_onnx_weight_path(cls, yolo_weights: Path, device: str) -> Path:
        """按运行设备路由 ONNX 权重：CPU 优先 <stem>_cpu.onnx，其余设备或缺失时回退 <stem>.onnx。"""
        base_onnx = Path(yolo_weights).with_suffix(".onnx")
        if str(device or "").strip().lower() == "cpu":
            cpu_onnx = base_onnx.with_name(f"{base_onnx.stem}_cpu.onnx")
            if cpu_onnx.exists():
                return cpu_onnx
        return base_onnx

    @classmethod
    def init_model(cls, owner: Any) -> None:
        onnx_weights = cls.resolve_onnx_weight_path(owner.yolo_weights, owner.device)
        prefer_onnx = cls.resolve_prefer_onnx(owner)
        dev_low = str(owner.device).lower()
        # 通用高速直连 ORT 通道：CPU / DirectML / OpenVINO 直接绕过 ultralytics 封装；
        # 若显式要求 CUDA 且 ORT CUDA 运行库真实可用时才走 ORT，否则保留 PyTorch CUDA 独显直推
        want_ort_on_gpu = False
        if prefer_onnx and dev_low.startswith("cuda"):
            try:
                from core.infra.ort_providers import select_ort_providers
                want_ort_on_gpu = any(
                    p in ("CUDAExecutionProvider", "DmlExecutionProvider") for p in select_ort_providers(dev_low)
                )
            except Exception:
                want_ort_on_gpu = False
        if onnx_weights.exists() and (dev_low in ("cpu", "dml", "directml", "openvino") or want_ort_on_gpu):
            try:
                from core.perception._recognizer.direct_onnx_yolo import DirectOnnxYoloRunner
                yolo_imgsz = getattr(owner, "yolo_imgsz", None)
                eff_imgsz = int(yolo_imgsz) if (yolo_imgsz is not None and int(yolo_imgsz) >= 320) else 800
                owner.yolo_model = DirectOnnxYoloRunner(
                    onnx_weights, device=owner.device, cpu_threads=getattr(owner, "cpu_threads", None),
                    imgsz=eff_imgsz, class_names=CLASS_NAMES,
                )
                owner._yolo_loaded_from_weights = True
                return
            except Exception as exc:
                logger.warning(f"DirectOnnxYoloRunner 加载失败，回退 ultralytics 链路: {exc}")
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(f"未能导入 ultralytics 且 DirectOnnxYoloRunner 不可用: {exc}") from exc
        for p in ((owner.yolo_weights, onnx_weights) if prefer_onnx else (owner.yolo_weights,)):
            if p.exists():
                owner.yolo_model = YOLO(str(p))
                owner._yolo_loaded_from_weights = True
                return
        logger.warning(f"YOLO 权重文件不存在: {owner.yolo_weights}")

    @classmethod
    def switch_device(cls, owner: Any, device: str, cpu_threads: int = 4) -> None:
        dev_str = str(device or "cpu").strip()
        dev_low = dev_str.lower()
        if dev_low.startswith("cuda"):
            target_device = (dev_str if ":" in dev_str else "cuda:0") if cls.has_cuda() else "cpu"
        elif dev_low in ("dml", "directml", "openvino"):
            target_device = dev_low
        else:
            target_device = "cpu"
        owner.cpu_threads = max(1, int(cpu_threads))
        prev_device = getattr(owner, "device", "cpu")
        owner.device = target_device
        if (
            getattr(owner, "_yolo_loaded_from_weights", False)
            and prev_device != target_device
            and (cls.resolve_onnx_weight_path(owner.yolo_weights, target_device).exists()
                 or owner.yolo_weights.with_suffix(".onnx").exists())
            and (cls.resolve_prefer_onnx(owner) or target_device in ("cpu", "dml", "directml", "openvino")
                 or str(prev_device).lower() in ("cpu", "dml", "directml", "openvino"))
        ):
            old_yolo = getattr(owner, "yolo_model", None)
            owner.yolo_model = None
            cls._release_component(old_yolo, "yolo_model")
            del old_yolo
            cls._collect_gpu_memory()
            cls.init_model(owner)
        # 懒加载代理下 metric_engine 尚未实例化：设备切换无需触发 DINOv2 初始化
        peek = getattr(owner, "_peek_metric_engine", None)
        metric_engine = peek() if callable(peek) else getattr(owner, "metric_engine", None)
        if metric_engine is not None and hasattr(metric_engine, "switch_device"):
            metric_engine.switch_device(owner.device, cpu_threads=owner.cpu_threads)
        if getattr(owner, "ocr_engine", None) is not None and hasattr(owner.ocr_engine, "configure_runtime"):
            owner.ocr_engine.configure_runtime(device=owner.device, intra_op_num_threads=owner.cpu_threads)
        if getattr(owner, "arcface_classifier", None) is not None:
            try:
                old_arc = owner.arcface_classifier
                owner.arcface_classifier = None
                cls._release_component(old_arc, "arcface_classifier")
                del old_arc
                cls._collect_gpu_memory()
                from core.perception._recognizer.slot_metric_matcher import SlotMetricMatcher
                SlotMetricMatcher._init_arcface_classifier(owner)
            except Exception as exc:
                logger.debug("switch_device 重建 ArcFace 分类器失败: %s", exc)
        logger.info(f"LiveGameRecognizer 设备已切换 -> device={owner.device}, cpu_threads={owner.cpu_threads}")

    @staticmethod
    def init_capture(owner: Any) -> None:
        try:
            from core.infra.capture import get_shared_capture
            owner.capturer = get_shared_capture()
        except Exception:
            owner.capturer = None

    @staticmethod
    def inference_ctx():
        try:
            import torch
            if hasattr(torch, "inference_mode"):
                return torch.inference_mode()
        except Exception:
            pass
        return nullcontext()

    @classmethod
    def iter_yolo_boxes(cls, owner: Any, frame: np.ndarray, h: int, w: int
                        ) -> Iterator[Tuple[int, float, Tuple[int, int, int, int], str]]:
        """唯一的 YOLO 取框逻辑：recognize() 与 count_detections() 共用，保证框集合完全一致"""
        detect_fn = getattr(owner.yolo_model, "detect_boxes", None)
        if callable(detect_fn):  # 快速直通通道：DirectOnnxYoloRunner（纯 ORT，无 PyTorch/Ultralytics 开销）
            raw_items = list(detect_fn(
                frame, conf_thresh=owner.conf_thresh, btn_battle_conf=owner.btn_battle_conf,
                iou_thresh=owner.iou_thresh, imgsz=getattr(owner, "yolo_imgsz", None),
            ))
            yield from sanitize_spatial_prior_boxes(raw_items, w, h)
            return
        from core.perception._recognizer.direct_onnx_yolo import DEFAULT_CLASS_CONF_THRESHOLDS, is_degenerate_yolo_box

        class_conf_map = dict(DEFAULT_CLASS_CONF_THRESHOLDS)
        if getattr(owner, "_explicit_btn_battle_conf", None) is not None:
            class_conf_map["btn_battle"] = float(owner.btn_battle_conf)
        elif hasattr(owner, "btn_battle_conf") and owner.btn_battle_conf is not None:
            class_conf_map["btn_battle"] = float(owner.btn_battle_conf)
        infer_conf = min([float(owner.conf_thresh), float(owner.btn_battle_conf)] + list(class_conf_map.values()))
        infer_kwargs: Dict[str, Any] = {
            "conf": infer_conf, "iou": owner.iou_thresh, "device": owner.device, "verbose": False,
        }
        yolo_imgsz = getattr(owner, "yolo_imgsz", None)
        if yolo_imgsz is not None:
            infer_kwargs["imgsz"] = int(yolo_imgsz)
        with cls.inference_ctx():
            try:
                yolo_out = owner.yolo_model(frame, **infer_kwargs)
            except TypeError:
                infer_kwargs.pop("imgsz", None)
                yolo_out = owner.yolo_model(frame, **infer_kwargs)
        if not (yolo_out and hasattr(yolo_out[0], "boxes") and yolo_out[0].boxes is not None):
            return
        boxes_obj = yolo_out[0].boxes
        cls_arr = getattr(boxes_obj, "cls", None)
        conf_arr = getattr(boxes_obj, "conf", None)
        xyxy_arr = getattr(boxes_obj, "xyxy", None)

        def _to_np(arr: Any) -> Any:
            return arr.detach().cpu().numpy() if hasattr(arr, "detach") else np.asarray(arr)

        def _clip(raw_box: Any) -> Tuple[int, int, int, int]:
            x1 = max(0, min(w - 1, int(round(float(raw_box[0])))))
            y1 = max(0, min(h - 1, int(round(float(raw_box[1])))))
            x2 = max(x1 + 1, min(w, int(round(float(raw_box[2])))))
            y2 = max(y1 + 1, min(h, int(round(float(raw_box[3])))))
            return x1, y1, x2, y2

        def _keep(cname: str, conf: float) -> bool:
            return conf >= float(class_conf_map.get(cname, owner.conf_thresh))

        if cls_arr is not None and conf_arr is not None and xyxy_arr is not None:
            try:
                cls_np, conf_np, xyxy_np = _to_np(cls_arr), _to_np(conf_arr), _to_np(xyxy_arr)
                if cls_np.ndim == 1 and conf_np.ndim == 1 and xyxy_np.ndim == 2 and len(cls_np) == len(conf_np) == len(xyxy_np):
                    raw_items: List[Tuple[int, float, Tuple[int, int, int, int], str]] = []
                    for cid_v, conf_v, raw_box in zip(cls_np, conf_np, xyxy_np):
                        cid, conf = int(cid_v), float(conf_v)
                        cname = CLASS_NAMES.get(cid, f"class_{cid}")
                        if not _keep(cname, conf):
                            continue
                        x1, y1, x2, y2 = _clip(raw_box)
                        if is_degenerate_yolo_box(cname, x1, y1, x2, y2, w, h):
                            continue
                        raw_items.append((cid, conf, (x1, y1, x2, y2), cname))
                    yield from sanitize_spatial_prior_boxes(raw_items, w, h)
                    return
            except Exception:
                pass
        raw_fallback: List[Tuple[int, float, Tuple[int, int, int, int], str]] = []
        for box in boxes_obj:
            cid = int(box.cls[0].item() if hasattr(box.cls[0], "item") else box.cls[0])
            conf = float(box.conf[0].item() if hasattr(box.conf[0], "item") else box.conf[0])
            cname = CLASS_NAMES.get(cid, f"class_{cid}")
            if not _keep(cname, conf):
                continue
            raw_box = box.xyxy[0].tolist() if hasattr(box.xyxy[0], "tolist") else list(box.xyxy[0])
            x1, y1, x2, y2 = _clip(raw_box)
            if is_degenerate_yolo_box(cname, x1, y1, x2, y2, w, h):
                continue
            raw_fallback.append((cid, conf, (x1, y1, x2, y2), cname))
        yield from sanitize_spatial_prior_boxes(raw_fallback, w, h)

    @classmethod
    def count_detections(cls, owner: Any, frame: Optional[np.ndarray]) -> int:
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0 or frame.ndim != 3:
            return 0
        if getattr(owner, "yolo_model", None) is None:
            return 0
        h, w = frame.shape[:2]
        return sum(1 for _ in cls.iter_yolo_boxes(owner, frame, h, w))

    @staticmethod
    def downsample_gray_thumb(frame: np.ndarray, ensure_own: bool = False) -> np.ndarray:
        small = frame[::16, ::16] if (frame.shape[0] >= 16 and frame.shape[1] >= 16) else frame
        if small.ndim == 3:
            return cv2.cvtColor(small, cv2.COLOR_BGRA2GRAY if small.shape[2] == 4 else cv2.COLOR_BGR2GRAY)
        return small.copy() if (ensure_own and not small.flags["OWNDATA"]) else small

    @classmethod
    def is_static_frame(cls, owner: Any, frame: np.ndarray, diff_thresh: float = 0.6) -> bool:
        """Pruning 3A (B 类预留通道): 使用 16x 降采样灰度 MAD 判断当前帧是否完全静止。"""
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            return False
        gray = cls.downsample_gray_thumb(frame, ensure_own=False)
        with owner._get_cache_lock():
            prev = getattr(owner, "_last_frame_gray_thumb", None)
            if prev is None or prev.shape != gray.shape:
                owner._last_frame_gray_thumb = gray.copy() if not gray.flags["OWNDATA"] else gray
                return False
            if float(cv2.mean(cv2.absdiff(gray, prev))[0]) <= float(diff_thresh):
                return True
            owner._last_frame_gray_thumb = gray.copy() if not gray.flags["OWNDATA"] else gray
            return False

    @classmethod
    def invalidate_static_frame_cache(cls, owner: Any) -> None:
        """Invalidate cached gray thumb after any simulated input so next frame always refreshes."""
        if owner is None:
            return
        lock = owner._get_cache_lock() if hasattr(owner, "_get_cache_lock") else None
        if lock is not None:
            with lock:
                owner._last_frame_gray_thumb = None
        else:
            setattr(owner, "_last_frame_gray_thumb", None)

    @staticmethod
    def capture_frame(owner: Any, prefer_game: bool = True, custom_image: Optional[str] = None,
                      allow_desktop_fallback: bool = True) -> Tuple[Optional[np.ndarray], str, float]:
        start = time.perf_counter()

        def cost() -> float:
            return max(0.0, (time.perf_counter() - start) * 1000.0)

        if custom_image:
            p = Path(custom_image)
            if p.exists():
                data = np.fromfile(str(p), dtype=np.uint8)
                if data.size > 0:
                    mat = cv2.imdecode(data, cv2.IMREAD_COLOR)
                    if mat is not None:
                        return mat, f"file:{p.name}", cost()
            return None, "file_not_found", cost()
        if prefer_game and getattr(owner, "capturer", None) is not None:
            try:
                mat = owner.capturer.capture_single_frame(timeout=2.0)
                if mat is not None:
                    return mat, f"game_window:{getattr(owner.capturer, 'matched_title', None) or ''}", cost()
            except Exception:
                pass
        if prefer_game and not allow_desktop_fallback:
            return None, "game_window_not_found", cost()
        if allow_desktop_fallback:
            try:
                from PIL import ImageGrab
                mat = cv2.cvtColor(np.array(ImageGrab.grab()), cv2.COLOR_RGB2BGR)
                if mat is not None and mat.size > 0:
                    return mat, "desktop_gdi", cost()
            except Exception:
                pass
        return None, "capture_error", cost()

    @staticmethod
    def _release_component(obj: Any, name: str) -> None:
        """对单个感知组件执行显式释放：优先 release/close/unload/dispose，其次清空内部 ORT 会话。"""
        if obj is None:
            return
        for method_name in ("release", "close", "unload", "dispose"):
            method = getattr(obj, method_name, None)
            if callable(method):
                try:
                    method()
                    logger.debug("已释放感知组件 %s.%s()", name, method_name)
                except Exception as exc:
                    logger.warning("释放感知组件 %s.%s() 异常: %s", name, method_name, exc)
                return
        # 无显式释放接口时：显式断开 ORT / 原生推理会话引用，让 GC 立即归还显存
        for attr_name in ("session", "_session", "ort_session", "sess", "empty_sess"):
            try:
                session_obj = getattr(obj, attr_name, None)
            except Exception:
                session_obj = None
            if session_obj is None:
                continue
            closer = getattr(session_obj, "close", None)
            if callable(closer):
                try:
                    closer()
                except Exception:
                    pass
            try:
                setattr(obj, attr_name, None)
            except Exception:
                pass

    @staticmethod
    def _clear_owner_caches(owner: Any) -> None:
        """清空识别器上的大对象缓存与并行线程池，避免释放后仍被隐性引用。"""
        if owner is None:
            return
        for attr_name in ("_roi_ocr_memo", "_slot_metric_memo", "_slot_grid_memo", "_slot_prior_memo", "_slot_star_memo"):
            clear = getattr(getattr(owner, attr_name, None), "clear", None)
            if callable(clear):
                try:
                    clear()
                except Exception:
                    pass
        for attr_name in ("_last_frame_gray_thumb", "_last_recognition_result", "_last_recognition_flags",
                          "_last_metric_cfg_sig", "_cached_gallery_cats_sig"):
            if hasattr(owner, attr_name):
                try:
                    setattr(owner, attr_name, None)
                except Exception:
                    pass
        pool = getattr(owner, "_parallel_stage_pool", None)
        if pool is not None:
            try:
                pool.shutdown(wait=False)
            except Exception:
                pass
            try:
                owner._parallel_stage_pool = None
            except Exception:
                pass

    @staticmethod
    def _collect_gpu_memory() -> None:
        """强制 Python GC 并回收 PyTorch CUDA 缓存（torch 未安装 / 无 CUDA 时静默跳过）。"""
        try:
            gc.collect()
        except Exception:
            pass
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                ipc_collect = getattr(torch.cuda, "ipc_collect", None)
                if callable(ipc_collect):
                    try:
                        ipc_collect()
                    except Exception:
                        pass
        except Exception:
            pass

    @staticmethod
    def release(owner: Any) -> None:
        if owner is None:
            return
        yolo_model = getattr(owner, "yolo_model", None)
        metric_engine = getattr(owner, "metric_engine", None)
        arcface_classifier = getattr(owner, "arcface_classifier", None)
        ocr_engine = getattr(owner, "ocr_engine", None)
        # 懒加载代理只断开引用，绝不因为释放而反向触发 DINOv2 初始化。
        # 通过类级标记识别代理，避免对 MagicMock / 其他对象做实例级 duck-typing 误判。
        if callable(getattr(type(metric_engine), "_lazy_is_deferred", None)):
            try:
                metric_engine._lazy_release()
            except Exception as exc:
                logger.debug("释放延迟度量引擎代理异常: %s", exc)
            metric_engine = None
        for obj, name in ((yolo_model, "yolo_model"), (metric_engine, "metric_engine"),
                          (arcface_classifier, "arcface_classifier"), (ocr_engine, "ocr_engine")):
            YoloRuntime._release_component(obj, name)
        obj = None
        YoloRuntime._clear_owner_caches(owner)
        owner.yolo_model = None
        owner.metric_engine = None
        owner.arcface_classifier = None
        owner.ocr_engine = None
        owner.capturer = None
        try:
            owner._yolo_loaded_from_weights = False
        except Exception:
            pass
        # 显式解除栈帧局部强引用并释放全局 RapidOCR 单例，避免 _collect_gpu_memory() 空转
        del yolo_model, metric_engine, arcface_classifier, ocr_engine, obj
        try:
            from core.perception.ocr_engine import release_shared_ocr_engine
            release_shared_ocr_engine()
        except Exception:
            pass
        YoloRuntime._collect_gpu_memory()
        logger.info("视觉感知套件资源已释放（模型 / ORT 会话 / 特征缓存 / CUDA 缓存）。")


__all__ = [
    "CLASS_NAMES", "CLASS_CN_NAMES", "OCR_ENABLED_CLASSES", "SHOP_CARD_CLASSES",
    "BOARD_UNIT_CLASSES", "CHARACTER_SLOT_CLASSES", "ITEM_SLOT_CLASSES", "YoloRuntime",
]