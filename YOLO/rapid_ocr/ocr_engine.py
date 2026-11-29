# -*- coding: utf-8 -*-
"""
A:/YOLO/rapid_ocr/ocr_engine.py - RapidOCR 工业级轻量文字识别引擎

核心特性：
1. 本地独立模型部署：默认挂载 rapid_ocr/models 目录下的 PP-OCRv4 ONNX 模型；
2. 全图文本检索与定位：输出带有检测框、中心坐标、置信度得分的结构化结果；
3. 局部 ROI 快速识别：针对数值区域（金币、人口、轮次、费用）做专用剪裁与纯数字提取；
4. 纯 ONNX Runtime 驱动：支持 CPU 多线程与 GPU 加速；
5. 中文路径安全：全面委托公共 utils.image_io.imread_unicode 读图。
"""

import os
import sys
import hashlib
import re
import time
import logging
import threading
from collections import OrderedDict
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional, Sequence, Union
import numpy as np
import cv2

try:
    import onnxruntime as ort
    # 静默 ONNXRuntime C++ 层因预装 onnxruntime-gpu 缺少 CUDA 13 DLL 产生的 Error 126 告警
    ort.set_default_logger_severity(3)
except Exception:
    ort = None

try:
    from rapidocr_onnxruntime import RapidOCR
except ImportError:
    RapidOCR = None

logger = logging.getLogger("RapidOCREngine")

# =====================================================================
# 模块级高频正则表达式预编译常量 (消除每次推理重复编译开销)
# =====================================================================
RE_WHITESPACE = re.compile(r"\s+")
RE_GRADE_PREFIX = re.compile(r"^[Gg](?:[Oo0-9]{1,2})?$")
RE_DIGITS = re.compile(r"\d+")
RE_FIRST_INT = re.compile(r"\d+")
RE_CHINESE = re.compile(r"[\u4e00-\u9fff]")
RE_NUMERIC_TOKEN = re.compile(r"^[0-9OoIl|!SsB]+$")
RE_TOKEN_PARTS = re.compile(r"[0-9A-Za-z|!]+|[^0-9A-Za-z|!]+")

_CONFUSION_TRANS = str.maketrans({
    "O": "0",
    "o": "0",
    "I": "1",
    "l": "1",
    "|": "1",
    "!": "1",
    "S": "5",
    "s": "5",
    "B": "8",
})

# =====================================================================
# 辅助函数：跨平台 / Windows 中文路径图像安全读取 (委托至公共 utils 模块)
# =====================================================================
try:
    from utils.image_io import imread_unicode
except ImportError:
    def imread_unicode(file_path: Union[str, Path]) -> Optional[np.ndarray]:
        """备用兜底实现"""
        path_str = str(file_path)
        if not os.path.exists(path_str):
            return None
        try:
            data = np.fromfile(path_str, dtype=np.uint8)
            if data.size == 0:
                return None
            return cv2.imdecode(data, cv2.IMREAD_COLOR)
        except Exception as exc:
            logger.error(f"读取图片失败 ({path_str}): {exc}")
            return None


def compute_phash_fingerprint(image: np.ndarray) -> str:
    """计算切片图像的 64 位 pHash 均值感知指纹，先缩放到 8x8 再转灰度以减少像素转换开销。"""
    if image is None or image.size == 0:
        return ""
    small = cv2.resize(image, (8, 8), interpolation=cv2.INTER_AREA)
    if small.ndim == 3:
        channels = small.shape[2]
        if channels == 4:
            small = cv2.cvtColor(small, cv2.COLOR_BGRA2GRAY)
        elif channels == 3:
            small = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        else:
            small = small[:, :, 0]
    avg = float(small.mean())
    return np.packbits(small > avg).tobytes().hex()


def compute_roi_cache_fingerprint(image: np.ndarray) -> str:
    """计算 ROI 缓存指纹：`hxw` 尺寸 + 64bit Blake2b 内容摘要 + 8x8 pHash。

    相比仅用 8x8 均值 pHash，额外加入 ROI 宽高尺寸与 Blake2b 内容摘要，
    避免不同宽高比/不同文本内容的切片因 pHash 碰撞而回读旧文本。
    """
    if image is None or image.size == 0:
        return ""
    h, w = image.shape[:2]
    phash = compute_phash_fingerprint(image)
    try:
        digest = hashlib.blake2b(np.ascontiguousarray(image).tobytes(), digest_size=8).hexdigest()
    except Exception:
        digest = ""
    return f"{h}x{w}:{digest}:{phash}"


def clean_numeric_confusion(text: str) -> str:
    """纠偏常见 OCR 字符混淆 (O/o -> 0, I/l/|/! -> 1, S/s -> 5, B -> 8)，提升数字鲁棒性。"""
    if not text:
        return ""
    return text.translate(_CONFUSION_TRANS)


def _clean_numeric_tokens(text: str) -> str:
    """仅对纯数字/易混淆字符构成的词元做纠偏，避免将普通英文词误转为数字。"""
    if not text:
        return ""
    parts = RE_TOKEN_PARTS.findall(text)
    return "".join(
        p.translate(_CONFUSION_TRANS) if RE_NUMERIC_TOKEN.match(p) else p
        for p in parts
    )


def safe_read_image(image_path: Union[str, Path]) -> Optional[np.ndarray]:
    """安全加载图片，原生支持 Windows Unicode / 中文及特殊字符路径。

    内部委托至 utils.image_io.imread_unicode，完整保留原有函数签名以保证向下兼容。
    """
    return imread_unicode(image_path)


class RapidOCREngine:
    """
    RapidOCR 独立封装引擎 (具备 Det-skip 极速 Rec 旁路通道与 pHash 指纹缓存)
    """
    def __init__(
        self,
        models_dir: Optional[str] = None,
        use_angle_cls: bool = False,
        det_score_thresh: float = 0.5,
        text_score_thresh: float = 0.5,
        max_cache_entries: int = 512,
        device: Optional[str] = None,
        use_cuda: Optional[bool] = None,
        intra_op_num_threads: int = 4,
        inter_op_num_threads: int = 1,
        cpu_threads: Optional[int] = None,
    ):
        """
        :param models_dir: 本地 ONNX 模型所在目录，默认为当前脚本所在目录下的 models/
        :param use_angle_cls: 是否启用文本方向分类器（游戏 UI 通常为正向文字，默认 False 提升速度）
        :param det_score_thresh: 文本检测框过滤阈值
        :param text_score_thresh: 文本识别置信度过滤阈值
        :param max_cache_entries: pHash 指纹缓存最大条目数
        :param device: 推理设备 ('cpu' / 'cuda' / 'cuda:0' / None)
        :param use_cuda: 是否显式启用 CUDA；为 None 时按 device 自动判断
        :param intra_op_num_threads: ONNX Runtime 算子内并行线程数
        :param inter_op_num_threads: ONNX Runtime 算子间并行线程数
        :param cpu_threads: intra_op_num_threads 的统一规范别名
        """
        if RapidOCR is None:
            raise ImportError("未安装 rapidocr_onnxruntime，请在虚拟环境中安装: pip install rapidocr_onnxruntime")

        curr_dir = Path(__file__).resolve().parent
        self.models_dir = Path(models_dir) if models_dir else (curr_dir / "models")
        self.use_angle_cls = bool(use_angle_cls)
        self.det_score_thresh = det_score_thresh
        self.text_score_thresh = text_score_thresh
        self.max_cache_entries = max(0, int(max_cache_entries))
        resolved_threads = cpu_threads if cpu_threads is not None else intra_op_num_threads
        self.intra_op_num_threads = max(1, int(resolved_threads))
        self.inter_op_num_threads = max(1, int(inter_op_num_threads))

        # pHash 内容指纹线程安全 LRU 缓存 (cache_key -> (text, score))
        self._fingerprint_cache: OrderedDict[str, Tuple[str, float]] = OrderedDict()
        self._cache_lock = threading.Lock()

        self.use_cuda, self.device = self._resolve_runtime_cuda(device=device, use_cuda=use_cuda)
        self.use_dml = self._resolve_runtime_dml(device=device, use_cuda=use_cuda, resolved_cuda=self.use_cuda)
        self.ocr = self._build_rapid_ocr()
        logger.info(
            f"RapidOCR 引擎初始化成功 [模型库: {self.models_dir}] [设备: {self.device}, "
            f"CUDA={self.use_cuda}, DML={self.use_dml}, intra={self.intra_op_num_threads}, inter={self.inter_op_num_threads}] "
            f"[已启用 Det-skip 极速旁路与 pHash 缓存]"
        )

    @property
    def cpu_threads(self) -> int:
        return self.intra_op_num_threads

    @staticmethod
    def _import_ort_providers():
        """导入统一 ORT Provider 路由器；支持脱离 autochess 目录独立运行 YOLO 脚本时的 sys.path 回退。"""
        try:
            from core.infra.ort_providers import is_cuda_ort_usable, select_ort_providers
            return select_ort_providers, is_cuda_ort_usable
        except ImportError:
            from deep_metric.paths import get_app_dir
            app_dir = get_app_dir()
            if app_dir.is_dir() and str(app_dir) not in sys.path:
                sys.path.insert(0, str(app_dir))
                from core.infra.ort_providers import is_cuda_ort_usable, select_ort_providers
                return select_ort_providers, is_cuda_ort_usable
            raise

    @classmethod
    def _select_providers(cls, device: Optional[str] = None, use_cuda: Optional[bool] = None) -> List[Any]:
        if ort is None:
            return ["CPUExecutionProvider"]
        try:
            select_ort_providers, _ = cls._import_ort_providers()
            dev_arg = "auto" if device is None else str(device)
            return list(select_ort_providers(dev_arg, use_cuda=use_cuda))
        except Exception:
            return ["CPUExecutionProvider"]

    @classmethod
    def _is_cuda_provider_available(cls) -> bool:
        if ort is None:
            return False
        try:
            _, is_cuda_ort_usable = cls._import_ort_providers()
            return bool(is_cuda_ort_usable())
        except Exception:
            return False

    @classmethod
    def _is_dml_provider_available(cls) -> bool:
        return "DmlExecutionProvider" in cls._select_providers(device="dml", use_cuda=None)

    @classmethod
    def _resolve_runtime_dml(
        cls,
        device: Optional[str] = None,
        use_cuda: Optional[bool] = False,
        *,
        resolved_cuda: Optional[bool] = None,
    ) -> bool:
        if resolved_cuda is True or use_cuda is True:
            return False
        dev_low = str(device or "").strip().lower()
        if dev_low == "cpu":
            return False
        # 显式传入 device="cuda*" 且 use_cuda=False 时，表示禁用 GPU 加速，禁止静默回退到 DirectML
        if use_cuda is False and dev_low.startswith("cuda"):
            return False
        providers = cls._select_providers(device=device, use_cuda=False if use_cuda is False else None)
        return "DmlExecutionProvider" in providers

    @classmethod
    def _resolve_runtime_cuda(
        cls,
        device: Optional[str] = None,
        use_cuda: Optional[bool] = None,
    ) -> Tuple[bool, str]:
        if use_cuda is False:
            return False, "cpu"
        dev_low = str(device or "").strip().lower()
        if dev_low in ("cpu", "dml", "directml", "openvino"):
            return False, dev_low
        if dev_low == "auto" and use_cuda is None:
            providers = cls._select_providers(device="auto", use_cuda=None)
            if providers and providers[0] == "CUDAExecutionProvider":
                return True, "cuda"
            return False, "cpu"
        want_cuda = bool(use_cuda is True or dev_low.startswith("cuda"))
        if not want_cuda:
            return False, "cpu"
        providers = cls._select_providers(device=device, use_cuda=use_cuda)
        if "CUDAExecutionProvider" in providers:
            resolved_dev = device if dev_low.startswith("cuda") else "cuda"
            return True, resolved_dev
        return False, "cpu"

    def _build_rapid_ocr(self) -> Any:
        # 本地 ONNX 模型路径映射
        det_model_path = str(self.models_dir / "ch_PP-OCRv4_det_infer.onnx")
        rec_model_path = str(self.models_dir / "ch_PP-OCRv4_rec_infer.onnx")
        cls_model_path = str(self.models_dir / "ch_ppocr_mobile_v2.0_cls_infer.onnx")

        use_dml = bool(getattr(self, "use_dml", False))
        ocr_kwargs: Dict[str, Any] = {
            "use_cls": self.use_angle_cls,
            "det_use_cuda": self.use_cuda,
            "cls_use_cuda": self.use_cuda,
            "rec_use_cuda": self.use_cuda,
            "det_use_dml": use_dml,
            "cls_use_dml": use_dml,
            "rec_use_dml": use_dml,
            "det_box_thresh": self.det_score_thresh,
            "text_score": self.text_score_thresh,
            "intra_op_num_threads": max(1, int(self.intra_op_num_threads)),
            "inter_op_num_threads": max(1, int(self.inter_op_num_threads)),
        }

        # 若本地存在专用独立模型，则强制使用本地路径
        if os.path.exists(det_model_path):
            ocr_kwargs["det_model_path"] = det_model_path
        if os.path.exists(rec_model_path):
            ocr_kwargs["rec_model_path"] = rec_model_path
        if self.use_angle_cls and os.path.exists(cls_model_path):
            ocr_kwargs["cls_model_path"] = cls_model_path

        try:
            return RapidOCR(**ocr_kwargs)
        except TypeError:
            for k in ("inter_op_num_threads", "det_use_dml", "cls_use_dml", "rec_use_dml"):
                ocr_kwargs.pop(k, None)
            return RapidOCR(**ocr_kwargs)

    def configure_runtime(
        self,
        device: Optional[str] = None,
        intra_op_num_threads: Optional[int] = None,
        cpu_threads: Optional[int] = None,
        use_cuda: Optional[bool] = None,
    ) -> None:
        """动态切换 RapidOCR 推理设备 (CPU/CUDA/DirectML) 或线程数配置。"""
        target_cuda = self.use_cuda
        target_device = self.device
        target_dml = bool(getattr(self, "use_dml", False))
        if device is not None or use_cuda is not None:
            target_cuda, target_device = self._resolve_runtime_cuda(device=device, use_cuda=use_cuda)
            target_dml = self._resolve_runtime_dml(device=device, use_cuda=use_cuda, resolved_cuda=target_cuda)

        raw_threads = cpu_threads if cpu_threads is not None else intra_op_num_threads
        target_threads = (
            max(1, int(raw_threads))
            if raw_threads is not None
            else self.intra_op_num_threads
        )

        if (
            self.ocr is not None
            and target_cuda == self.use_cuda
            and target_dml == bool(getattr(self, "use_dml", False))
            and target_device == self.device
            and target_threads == self.intra_op_num_threads
        ):
            return

        self.use_cuda = target_cuda
        self.use_dml = target_dml
        self.device = target_device
        self.intra_op_num_threads = target_threads
        self.ocr = self._build_rapid_ocr()
        logger.info(
            f"RapidOCR 运行时已切换 [设备: {self.device}, CUDA={self.use_cuda}, DML={self.use_dml}, intra={self.intra_op_num_threads}]"
        )

    def detect_and_recognize(self, image: Union[str, Path, np.ndarray]) -> Tuple[List[Dict[str, Any]], float]:
        """
        全图文本检测与识别
        :param image: 图片路径 (str/Path) 或 OpenCV BGR 图像 (numpy.ndarray)
        :return: (识别列表, 耗时ms)
        """
        if isinstance(image, (str, Path)):
            img_path = str(image)
            if not os.path.exists(img_path):
                logger.error(f"图片路径不存在: {img_path}")
                return [], 0.0
            image = safe_read_image(img_path)
            if image is None:
                logger.error(f"图片安全加载/解码失败: {img_path}")
                return [], 0.0

        if image is None or image.size == 0:
            return [], 0.0
        image = self._normalize_bgr(image)

        h_in, w_in = image.shape[:2]
        upscaled = False
        scale_factor = 2.0
        # 当输入图像高度或宽度 < 36px（如 num_gold、num_pop 小切片）时，先执行 cv2.resize 提升识别率
        if h_in < 36 or w_in < 36:
            image = cv2.resize(image, (0, 0), fx=scale_factor, fy=scale_factor, interpolation=cv2.INTER_CUBIC)
            upscaled = True

        t0 = time.perf_counter()
        results, elapse_list = self.ocr(image)
        cost_ms = (time.perf_counter() - t0) * 1000.0

        detections = []
        if results:
            for item in results:
                box, text, score = item
                score = float(score)
                if score < self.text_score_thresh:
                    continue

                # box 格式为 4 点多边形 [[x1, y1], [x2, y2], [x3, y3], [x4, y4]]
                pts = np.array(box, dtype=np.float32)
                if upscaled:
                    pts = pts / scale_factor

                x_min = int(round(float(np.min(pts[:, 0]))))
                y_min = int(round(float(np.min(pts[:, 1]))))
                x_max = int(round(float(np.max(pts[:, 0]))))
                y_max = int(round(float(np.max(pts[:, 1]))))
                cx = (x_min + x_max) // 2
                cy = (y_min + y_max) // 2

                if upscaled:
                    polygon = [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in pts]
                else:
                    polygon = pts.astype(np.int32).tolist()

                detections.append({
                    "text": text.strip(),
                    "score": round(score, 3),
                    "box": [x_min, y_min, x_max, y_max],
                    "polygon": polygon,
                    "center": (cx, cy)
                })

        return detections, round(cost_ms, 2)

    @staticmethod
    def _normalize_bgr(image: np.ndarray) -> np.ndarray:
        """将灰度或 BGRA 图像规范化为 3 通道 BGR（仅在需要转换时创建副本）。"""
        if image.ndim == 2:
            return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        if image.ndim == 3:
            channels = image.shape[2]
            if channels == 4:
                return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
            if channels == 1:
                return cv2.cvtColor(image[:, :, 0], cv2.COLOR_GRAY2BGR)
        return image

    @staticmethod
    def _resolve_box(
        box: Optional[Sequence[int]],
        bbox: Optional[Sequence[int]],
    ) -> Optional[Sequence[int]]:
        """统一解析 box / bbox 别名参数。"""
        return box if box is not None else bbox

    @staticmethod
    def _resolve_skip_flag(
        skip_detection: bool,
        fast_bypass: Optional[bool],
        det_skip: Optional[bool],
    ) -> bool:
        """统一解析 skip_detection / fast_bypass / det_skip 旁路参数。"""
        if det_skip is not None:
            return bool(det_skip)
        if fast_bypass is not None:
            return bool(fast_bypass)
        return bool(skip_detection)

    @staticmethod
    def _crop_roi(
        image: Optional[np.ndarray],
        box: Optional[Sequence[int]] = None,
        min_upscale_side: int = 32,
        *,
        bbox: Optional[Sequence[int]] = None,
    ) -> Optional[np.ndarray]:
        """安全裁剪 ROI（先切片再转换通道）并规范化通道数，对越界框返回 None。"""
        if image is None or image.size == 0:
            return None

        target_box = box if box is not None else bbox
        if target_box is not None:
            if len(target_box) < 4:
                return None
            x1 = int(target_box[0])
            y1 = int(target_box[1])
            x2 = int(target_box[2])
            y2 = int(target_box[3])
            h, w = image.shape[:2]
            if x1 >= w or y1 >= h or x2 <= 0 or y2 <= 0:
                return None
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(w, x2)
            y2 = min(h, y2)
            if x2 <= x1 or y2 <= y1:
                return None
            roi = image[y1:y2, x1:x2]
        else:
            roi = image

        if roi.size == 0:
            return None

        roi = RapidOCREngine._normalize_bgr(roi)
        if roi.shape[0] < min_upscale_side or roi.shape[1] < min_upscale_side:
            roi = cv2.resize(roi, (0, 0), fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        return roi

    def _format_roi_results(self, results: Any) -> Tuple[str, float]:
        """统一解析 RapidOCR 的 2 元组 (text, score) 或 3 元组 (poly, text, score) 输出并过滤低置信度条目。"""
        if not results:
            return "", 0.0
        texts: List[str] = []
        scores: List[float] = []
        thresh = self.text_score_thresh
        for item in results:
            if not isinstance(item, (list, tuple)) or len(item) < 2:
                continue
            if len(item) >= 3 and not isinstance(item[0], str):
                text_val = str(item[1]).strip()
                score_val = float(item[2])
            else:
                text_val = str(item[0]).strip()
                score_val = float(item[1])
            if text_val and score_val >= thresh:
                texts.append(text_val)
                scores.append(score_val)
        if not texts:
            return "", 0.0
        return " ".join(texts), round(sum(scores) / len(scores), 3)

    def _cache_get(self, cache_key: str) -> Optional[Tuple[str, float]]:
        with self._cache_lock:
            hit = self._fingerprint_cache.get(cache_key)
            if hit is not None:
                self._fingerprint_cache.move_to_end(cache_key)
            return hit

    def _cache_put(self, cache_key: str, value: Tuple[str, float]) -> None:
        max_entries = max(0, int(getattr(self, "max_cache_entries", 512)))
        if max_entries <= 0:
            return
        with self._cache_lock:
            while len(self._fingerprint_cache) >= max_entries:
                self._fingerprint_cache.popitem(last=False)
            self._fingerprint_cache[cache_key] = value

    def _can_batch_text_rec(self) -> bool:
        ocr_obj = getattr(self, "ocr", None)
        if ocr_obj is None:
            return False
        mod = getattr(type(ocr_obj), "__module__", "")
        return mod.startswith("rapidocr_onnxruntime") and callable(getattr(ocr_obj, "text_rec", None))

    def _infer_prepared_roi(self, roi: np.ndarray, skip_det: bool) -> Tuple[str, float]:
        if skip_det:
            try:
                results, _ = self.ocr(roi, use_det=False, use_cls=False)
            except Exception:
                results, _ = self.ocr(roi)
        else:
            results, _ = self.ocr(roi)
        res = self._format_roi_results(results)
        return res if res[0] else ("", 0.0)

    def recognize_roi(
        self,
        image: np.ndarray,
        box: Optional[Sequence[int]] = None,
        skip_detection: bool = False,
        use_cache: bool = True,
        clean_confusions: bool = False,
        *,
        fast_bypass: Optional[bool] = None,
        det_skip: Optional[bool] = None,
        bbox: Optional[Sequence[int]] = None,
    ) -> Tuple[str, float]:
        """
        局部区域 (ROI) 识别：对指定矩形切片进行高精度文字识别。
        - skip_detection=True: 激活 Det-skip Rec-only 极速旁路，跳过 DBNet 检测；若旁路异常则安全回退全流程并按统一 Schema 解析。
        - use_cache=True: 结合图像内容指纹，静态切片直接命中按 skip_detection 隔离的 LRU 缓存。
        """
        target_box = self._resolve_box(box, bbox)
        skip_det = self._resolve_skip_flag(skip_detection, fast_bypass, det_skip)

        roi = self._crop_roi(image, target_box, min_upscale_side=32)
        if roi is None:
            return "", 0.0

        cache_key = ""
        if use_cache:
            fp = compute_roi_cache_fingerprint(roi)
            if fp:
                cache_key = f"{int(skip_det)}:{fp}"
                cached = self._cache_get(cache_key)
                if cached is not None:
                    text, score = cached
                    return (_clean_numeric_tokens(text) if clean_confusions else text), score

        res = self._infer_prepared_roi(roi, skip_det)
        if not res[0]:
            return "", 0.0

        # 极低置信度结果不写入缓存，避免污染后续同指纹切片
        if use_cache and cache_key and float(res[1]) >= self.text_score_thresh:
            self._cache_put(cache_key, res)
        text, score = res
        return (_clean_numeric_tokens(text) if clean_confusions else text), score

    def recognize_rois_bypass_batch(
        self,
        image: np.ndarray,
        boxes: List[Sequence[int]],
        skip_detection: bool = True,
        use_cache: bool = True,
        *,
        det_skip: Optional[bool] = None,
    ) -> List[Tuple[str, float]]:
        """
        批量 Det-skip 旁路多切片抽取：
        对未命中缓存的 ROI 切片优先使用 RapidOCR TextRecognizer 进行原生批量 ONNX 推理。
        """
        if not boxes:
            return []

        skip_det = self._resolve_skip_flag(skip_detection, None, det_skip)
        if not skip_det:
            return [
                self.recognize_roi(image, b, skip_detection=False, use_cache=use_cache)
                for b in boxes
            ]

        outputs: List[Tuple[str, float]] = [("", 0.0)] * len(boxes)
        missed: List[Tuple[int, np.ndarray, str]] = []

        for idx, b in enumerate(boxes):
            roi = self._crop_roi(image, b, min_upscale_side=32)
            if roi is None:
                continue
            cache_key = ""
            if use_cache:
                fp = compute_roi_cache_fingerprint(roi)
                if fp:
                    cache_key = f"1:{fp}"
                    cached = self._cache_get(cache_key)
                    if cached is not None:
                        outputs[idx] = cached
                        continue
            missed.append((idx, roi, cache_key))

        if not missed:
            return outputs

        if len(missed) > 1 and self._can_batch_text_rec():
            try:
                rec_res, _ = self.ocr.text_rec([item[1] for item in missed])
                if isinstance(rec_res, list) and len(rec_res) == len(missed):
                    for (idx, _roi, cache_key), raw_pair in zip(missed, rec_res):
                        res = self._format_roi_results([raw_pair])
                        if res[0]:
                            outputs[idx] = res
                            if use_cache and cache_key:
                                self._cache_put(cache_key, res)
                    return outputs
            except Exception:
                pass

        for idx, roi, cache_key in missed:
            res = self._infer_prepared_roi(roi, skip_det=True)
            if res[0]:
                outputs[idx] = res
                if use_cache and cache_key:
                    self._cache_put(cache_key, res)
        return outputs

    def extract_gold(
        self,
        image: np.ndarray,
        box: Optional[Sequence[int]] = None,
        skip_detection: bool = True,
        clean_confusions: bool = True,
        use_cache: bool = True,
        *,
        fast_bypass: Optional[bool] = None,
        det_skip: Optional[bool] = None,
        bbox: Optional[Sequence[int]] = None,
    ) -> Optional[int]:
        """
        高精度金币数值专用提取器：
        支持 Det-skip 极速旁路 (skip_detection=True) 与空间几何位置过滤两种模式，
        旁路路径单次裁剪不重复放大，严格校对 text_score_thresh 且无人工 <=999 上限截断。
        """
        target_box = self._resolve_box(box, bbox)
        skip_det = self._resolve_skip_flag(skip_detection, fast_bypass, det_skip)

        # 优先走 Det-skip 极速旁路通道（直接传 image+box 避免双次裁剪/放大）
        if skip_det:
            text, score = self.recognize_roi(
                image, box=target_box, skip_detection=True, use_cache=use_cache
            )
            if text and score >= self.text_score_thresh:
                cleaned_toks = [
                    tok for tok in text.split()
                    if not RE_GRADE_PREFIX.match(tok)
                ]
                joined = "".join(cleaned_toks)
                if joined and not RE_CHINESE.search(joined):
                    clean_text = _clean_numeric_tokens(" ".join(cleaned_toks)) if clean_confusions else joined
                    digits = RE_DIGITS.findall(clean_text)
                    if digits:
                        val = int(digits[-1])
                        if val >= 0:
                            return val

        roi = self._crop_roi(image, target_box, min_upscale_side=32)
        if roi is None:
            return None

        # 兜底：完整检测 + 空间几何相对高度 rel_y ≈ 0.45 严密过滤
        results, _ = self.ocr(roi)
        if not results:
            return None

        roi_h = roi.shape[0]
        candidates = []

        for item in results:
            poly = np.array(item[0], dtype=np.float32)
            raw_text = str(item[1]).strip()
            score = float(item[2])
            if score < self.text_score_thresh:
                continue

            y_min = float(np.min(poly[:, 1]))
            y_max = float(np.max(poly[:, 1]))
            y_center = (y_min + y_max) / 2.0
            rel_y = y_center / max(1.0, roi_h)

            raw_tokens = raw_text.split()
            non_grade_tokens = [tok for tok in raw_tokens if not RE_GRADE_PREFIX.match(tok)]
            is_grade = bool(raw_tokens) and len(non_grade_tokens) == 0
            clean = RE_WHITESPACE.sub("", "".join(non_grade_tokens) if not is_grade else raw_text)
            if clean_confusions:
                clean = _clean_numeric_tokens(clean)

            if any(k in clean for k in ("商店", "收起", "以战养战")):
                continue

            if not is_grade and RE_GRADE_PREFIX.match(clean):
                is_grade = True
            nums = [] if is_grade else RE_DIGITS.findall(clean)
            candidates.append({
                "text": raw_text,
                "clean": clean,
                "nums": nums,
                "is_grade": is_grade,
                "rel_y": rel_y,
                "score": score,
            })

        valid_nums = []
        for c in candidates:
            if c["is_grade"] or RE_CHINESE.search(c["clean"]):
                continue
            for n in c["nums"]:
                val = int(n)
                y_dist = abs(c["rel_y"] - 0.45)
                valid_nums.append((val, y_dist, c["score"], c["rel_y"], c["text"]))

        if valid_nums:
            valid_nums.sort(key=lambda x: (x[1], -x[2]))
            return valid_nums[0][0]

        for c in candidates:
            if not c["is_grade"] and c["nums"]:
                return int(c["nums"][-1])

        all_nums = []
        for c in candidates:
            for n in c["nums"]:
                all_nums.append(int(n))
        if all_nums:
            return all_nums[-1]

        return None

    def extract_numbers(
        self,
        image: np.ndarray,
        box: Optional[Sequence[int]] = None,
        skip_detection: bool = True,
        clean_confusions: bool = True,
        use_cache: bool = True,
        *,
        fast_bypass: Optional[bool] = None,
        det_skip: Optional[bool] = None,
        bbox: Optional[Sequence[int]] = None,
    ) -> Optional[int]:
        """
        通用数字提取器：支持 Det-skip 极速旁路 (skip_detection=True) 与字符纠偏。
        适用于人口数、血量、轮次、费用等纯数值抽取。
        """
        target_box = self._resolve_box(box, bbox)
        skip_det = self._resolve_skip_flag(skip_detection, fast_bypass, det_skip)

        if target_box:
            text, score = self.recognize_roi(
                image, box=target_box, skip_detection=skip_det, use_cache=use_cache
            )
            if (not text or score < self.text_score_thresh) and skip_det:
                text, _ = self.recognize_roi(
                    image, box=target_box, skip_detection=False, use_cache=use_cache
                )
        else:
            dets, _ = self.detect_and_recognize(image)
            text = " ".join([d["text"] for d in dets])

        if clean_confusions:
            text = _clean_numeric_tokens(text)
        match = RE_FIRST_INT.search(text)
        if match:
            try:
                return int(match.group())
            except ValueError:
                return None
        return None


def self_test():
    """RapidOCR 自检脚本"""
    print("=" * 75)
    print(f"           RapidOCR 独立引擎部署自检 ({Path(__file__).resolve().parent})")
    print("=" * 75)

    engine = RapidOCREngine()

    # 1. 构造一个带中文与数字的合成测试图像
    test_canvas = np.ones((120, 480, 3), dtype=np.uint8) * 240
    cv2.putText(test_canvas, "StarRail Gold: 9980", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 180), 2)
    cv2.putText(test_canvas, "Exp: 4/10 Level: 5", (20, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (50, 50, 50), 2)

    # 2. 全图识别测试
    dets, cost_ms = engine.detect_and_recognize(test_canvas)
    print(f"[*] 全图测试识别完成! 耗时: {cost_ms} ms, 检出文本块数: {len(dets)}")
    for idx, d in enumerate(dets, 1):
        print(f"  [{idx}] 文本: '{d['text']}' | 置信度: {d['score']:.1%} | 坐标: {d['box']}")

    # 3. 局部数字解析测试 (覆盖金币文本区域 - extract_numbers 通用整数测试)
    gold_num = engine.extract_numbers(test_canvas, box=[15, 15, 300, 65])
    print(f"[*] ROI 通用数字提取测试: 识别数值={gold_num} (预期 9980)")
    assert gold_num == 9980, f"提取数字不符: {gold_num}"

    # 3b. 独立金币专用解析测试 (extract_gold 专用测试)
    dedicated_gold = engine.extract_gold(test_canvas, box=[15, 15, 300, 65])
    print(f"[*] ROI 金币专用提取测试 (extract_gold): 识别数值={dedicated_gold} (预期 9980)")
    assert dedicated_gold == 9980, f"金币专用提取不符: {dedicated_gold}"

    # 4. 纯数字画板独立测试
    num_canvas = np.ones((50, 150, 3), dtype=np.uint8) * 255
    cv2.putText(num_canvas, "1250", (15, 38), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 2)
    pure_num = engine.extract_numbers(num_canvas)
    print(f"[*] 独立纯数字提取测试: 识别数值={pure_num} (预期 1250)")
    assert pure_num == 1250, f"纯数字提取不符: {pure_num}"

    print("[+] RapidOCR 部署与功能验证 100% 通过！\n" + "=" * 75)


__all__ = ["RapidOCREngine", "safe_read_image"]


if __name__ == "__main__":
    self_test()



