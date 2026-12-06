# -*- coding: utf-8 -*-
'''rapid_ocr/ocr_engine.py - RapidOCR 轻量文字识别引擎（PP-OCRv4 ONNX、Det-skip 旁路、pHash 缓存）。'''
import hashlib, logging, os, re, sys, threading, time; from collections import OrderedDict; from pathlib import Path; from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

try:
    import onnxruntime as ort; ort.set_default_logger_severity(3)
except Exception: ort = None
try: from rapidocr_onnxruntime import RapidOCR
except ImportError: RapidOCR = None

logger = logging.getLogger('RapidOCREngine')

RE_WHITESPACE = re.compile(r'\s+')
RE_GRADE_PREFIX = re.compile(r'^[Gg](?:[Oo0-9]{1,2})?$'); RE_DIGITS = re.compile(r'\d+'); RE_FIRST_INT = re.compile(r'\d+'); RE_CHINESE = re.compile(r'[\u4e00-\u9fff]')
RE_NUMERIC_TOKEN = re.compile(r'^[0-9OoIl|!SsB]+$'); RE_TOKEN_PARTS = re.compile(r'[0-9A-Za-z|!]+|[^0-9A-Za-z|!]+')
_CONFUSION_TRANS = str.maketrans({'O': '0', 'o': '0', 'I': '1', 'l': '1', '|': '1', '!': '1', 'S': '5', 's': '5', 'B': '8'})
_RE_THOUSANDS_BETWEEN_DIGITS = re.compile(r'(?<=\d)(?:[,，\u00a0\u2009\u202f\u0027’_]|\s)(?=\d{3}(?!\d))'); _RE_POP_SLASH_TOKEN = re.compile(r'^[0-9OoIl|!SsB]{1,2}[/\\／|][0-9OoIl|!SsB]{1,2}$')
_RE_POP_SEPARATOR_HINT = re.compile(r'[/\\／|]')

try:
    from utils.image_io import imread_unicode
except ImportError:
    def imread_unicode(file_path):
        '''备用兜底实现：Windows 中文路径安全读取。'''; p = str(file_path)
        if not os.path.exists(p): return None
        try: data = np.fromfile(p, dtype=np.uint8); return None if data.size == 0 else cv2.imdecode(data, cv2.IMREAD_COLOR)
        except Exception as exc: logger.error(f'读取图片失败 ({p}): {exc}'); return None

def compute_phash_fingerprint(image: np.ndarray) -> str:
    '''64 位 pHash 均值感知指纹（8x8 灰度）。'''
    if image is None or image.size == 0: return ''
    small = cv2.resize(image, (8, 8), interpolation=cv2.INTER_AREA)
    if small.ndim == 3: ch = small.shape[2]; small = cv2.cvtColor(small, cv2.COLOR_BGRA2GRAY if ch == 4 else cv2.COLOR_BGR2GRAY) if ch in (3, 4) else small[:, :, 0]
    return np.packbits(small > float(small.mean())).tobytes().hex()

def compute_roi_cache_fingerprint(image: np.ndarray) -> str:
    '''ROI 缓存指纹：宽高 + 64bit Blake2b 摘要 + 8x8 pHash。'''
    if image is None or image.size == 0: return ''
    h, w = image.shape[:2]
    try: digest = hashlib.blake2b(np.ascontiguousarray(image).tobytes(), digest_size=8).hexdigest()
    except Exception: digest = ''
    return f'{h}x{w}:{digest}:{compute_phash_fingerprint(image)}'

def clean_numeric_confusion(text: str) -> str:
    '''纠偏常见 OCR 字符混淆 (O/o->0, I/l/|/!->1, S/s->5, B->8)。'''; return text.translate(_CONFUSION_TRANS) if text else ''

def _clean_numeric_tokens(text: str) -> str:
    '''仅对纯数字/易混淆字符构成的词元做纠偏。'''
    if not text: return ''
    return ''.join(p.translate(_CONFUSION_TRANS) if RE_NUMERIC_TOKEN.match(p) else p for p in RE_TOKEN_PARTS.findall(text))

_NUMERIC_TYPES_CACHE: Optional[Tuple[Any, Any]] = None
_NUMERIC_TYPES_LOCK = threading.Lock()

def _numeric_types() -> Tuple[Any, Any]:
    '''加载 autochess 唯一严格数值解析器 parse_numeric_reading；失败显式抛错。'''; global _NUMERIC_TYPES_CACHE
    if _NUMERIC_TYPES_CACHE is not None: return _NUMERIC_TYPES_CACHE
    with _NUMERIC_TYPES_LOCK:
        if _NUMERIC_TYPES_CACHE is not None: return _NUMERIC_TYPES_CACHE
        last_exc: Optional[BaseException] = None
        try: from core.perception.types import NumericReading, parse_numeric_reading; _NUMERIC_TYPES_CACHE = (NumericReading, parse_numeric_reading); return _NUMERIC_TYPES_CACHE
        except Exception as exc: last_exc = exc
        try:
            import importlib.util; from deep_metric.paths import get_app_dir
            leaf = Path(get_app_dir()) / 'core' / 'perception' / 'types.py'; spec = importlib.util.spec_from_file_location('cw_perception_types_leaf', str(leaf))
            if spec is None or spec.loader is None: raise ImportError(f'无法加载数值解析叶子模块: {leaf}')
            module = importlib.util.module_from_spec(spec); sys.modules[spec.name] = module; spec.loader.exec_module(module)
            _NUMERIC_TYPES_CACHE = (module.NumericReading, module.parse_numeric_reading); logger.debug('parse_numeric_reading 以文件叶子模式加载: %s', leaf); return _NUMERIC_TYPES_CACHE
        except Exception as leaf_exc:
            raise RuntimeError('无法加载 core/perception/types.py 的 parse_numeric_reading：数值解析唯一事实源缺失，'
                               '拒绝回退到有缺陷的本地解析逻辑') from (leaf_exc if last_exc is None else last_exc)

def safe_read_image(image_path: Union[str, Path]) -> Optional[np.ndarray]:
    '''安全加载图片，原生支持 Windows Unicode 路径。'''; return imread_unicode(image_path)

class RapidOCREngine:
    '''RapidOCR 封装引擎（Det-skip 极速 Rec 旁路 + pHash 指纹缓存）。'''

    def __init__(self, models_dir: Optional[str] = None, use_angle_cls: bool = False, det_score_thresh: float = 0.5,
                 text_score_thresh: float = 0.5, max_cache_entries: int = 512, device: Optional[str] = None,
                 use_cuda: Optional[bool] = None, intra_op_num_threads: int = 4, inter_op_num_threads: int = 1,
                 cpu_threads: Optional[int] = None):
        if RapidOCR is None:
            raise ImportError('未安装 rapidocr_onnxruntime，请在虚拟环境中安装: pip install rapidocr_onnxruntime')
        self.models_dir = Path(models_dir) if models_dir else (Path(__file__).resolve().parent / 'models')
        self.use_angle_cls, self.det_score_thresh, self.text_score_thresh = bool(use_angle_cls), det_score_thresh, text_score_thresh; self.max_cache_entries = max(0, int(max_cache_entries))
        self.intra_op_num_threads = max(1, int(cpu_threads if cpu_threads is not None else intra_op_num_threads)); self.inter_op_num_threads = max(1, int(inter_op_num_threads))
        self._fingerprint_cache: OrderedDict[str, Tuple[str, float]] = OrderedDict(); self._cache_lock = threading.Lock()
        self.use_cuda, self.device = self._resolve_runtime_cuda(device=device, use_cuda=use_cuda)
        self.use_dml = self._resolve_runtime_dml(device=device, use_cuda=use_cuda, resolved_cuda=self.use_cuda); self.ocr = self._build_rapid_ocr()
        logger.info(f'RapidOCR 引擎初始化成功 [模型库: {self.models_dir}] [设备: {self.device}, CUDA={self.use_cuda}, '
                    f'DML={self.use_dml}, intra={self.intra_op_num_threads}, inter={self.inter_op_num_threads}] [已启用 Det-skip 极速旁路与 pHash 缓存]')

    @property
    def cpu_threads(self) -> int: return self.intra_op_num_threads

    @staticmethod
    def _import_ort_providers():
        '''导入统一 ORT Provider 路由器（支持脱离 autochess 目录独立运行）。'''
        try: from core.infra.ort_providers import is_cuda_ort_usable, select_ort_providers; return select_ort_providers, is_cuda_ort_usable
        except ImportError:
            from deep_metric.paths import get_app_dir; app_dir = get_app_dir()
            if app_dir.is_dir() and str(app_dir) not in sys.path:
                sys.path.insert(0, str(app_dir)); from core.infra.ort_providers import is_cuda_ort_usable, select_ort_providers; return select_ort_providers, is_cuda_ort_usable
            raise

    @classmethod
    def _select_providers(cls, device: Optional[str] = None, use_cuda: Optional[bool] = None) -> List[Any]:
        if ort is None: return ['CPUExecutionProvider']
        try: return list(cls._import_ort_providers()[0]('auto' if device is None else str(device), use_cuda=use_cuda))
        except Exception: return ['CPUExecutionProvider']

    @classmethod
    def _is_cuda_provider_available(cls) -> bool:
        if ort is None: return False
        try: return bool(cls._import_ort_providers()[1]())
        except Exception: return False

    @classmethod
    def _is_dml_provider_available(cls) -> bool: return 'DmlExecutionProvider' in cls._select_providers(device='dml', use_cuda=None)

    @classmethod
    def _resolve_runtime_dml(cls, device: Optional[str] = None, use_cuda: Optional[bool] = False,
                             *, resolved_cuda: Optional[bool] = None) -> bool:
        """解析是否启用 DirectML（显式禁用 CUDA 时不静默回退 DML）。"""
        if resolved_cuda is True or use_cuda is True: return False
        dev_low = str(device or '').strip().lower()
        if dev_low == 'cpu' or (use_cuda is False and dev_low.startswith('cuda')): return False
        return 'DmlExecutionProvider' in cls._select_providers(device=device, use_cuda=False if use_cuda is False else None)

    @classmethod
    def _resolve_runtime_cuda(cls, device: Optional[str] = None, use_cuda: Optional[bool] = None) -> Tuple[bool, str]:
        """解析 (是否启用 CUDA, 规范化设备名)。"""
        if use_cuda is False: return False, 'cpu'
        dev_low = str(device or '').strip().lower()
        if dev_low in ('cpu', 'dml', 'directml', 'openvino'): return False, dev_low
        if dev_low == 'auto' and use_cuda is None:
            providers = cls._select_providers(device='auto', use_cuda=None); return (True, 'cuda') if (providers and providers[0] == 'CUDAExecutionProvider') else (False, 'cpu')
        if not (use_cuda is True or dev_low.startswith('cuda')): return False, 'cpu'
        return (True, device if dev_low.startswith('cuda') else 'cuda') if 'CUDAExecutionProvider' in cls._select_providers(device=device, use_cuda=use_cuda) else (False, 'cpu')

    def _build_rapid_ocr(self) -> Any:
        det_path = str(self.models_dir / 'ch_PP-OCRv4_det_infer.onnx'); rec_path = str(self.models_dir / 'ch_PP-OCRv4_rec_infer.onnx')
        cls_path = str(self.models_dir / 'ch_ppocr_mobile_v2.0_cls_infer.onnx'); dml = bool(getattr(self, 'use_dml', False))
        kw: Dict[str, Any] = {'use_cls': self.use_angle_cls, 'det_use_cuda': self.use_cuda, 'cls_use_cuda': self.use_cuda,
                              'rec_use_cuda': self.use_cuda, 'det_use_dml': dml, 'cls_use_dml': dml, 'rec_use_dml': dml,
                              'det_box_thresh': self.det_score_thresh, 'text_score': self.text_score_thresh,
                              'intra_op_num_threads': max(1, int(self.intra_op_num_threads)),
                              'inter_op_num_threads': max(1, int(self.inter_op_num_threads))}
        if os.path.exists(det_path):
            kw['det_model_path'] = det_path
        if os.path.exists(rec_path): kw['rec_model_path'] = rec_path
        if self.use_angle_cls and os.path.exists(cls_path): kw['cls_model_path'] = cls_path
        try: return RapidOCR(**kw)
        except TypeError:
            for k in ('inter_op_num_threads', 'det_use_dml', 'cls_use_dml', 'rec_use_dml'): kw.pop(k, None)
            return RapidOCR(**kw)

    def configure_runtime(self, device: Optional[str] = None, intra_op_num_threads: Optional[int] = None,
                          cpu_threads: Optional[int] = None, use_cuda: Optional[bool] = None) -> None:
        '''动态切换 RapidOCR 推理设备 (CPU/CUDA/DirectML) 或线程数配置。'''
        target_cuda, target_device = self.use_cuda, self.device; target_dml = bool(getattr(self, 'use_dml', False))
        if device is not None or use_cuda is not None:
            target_cuda, target_device = self._resolve_runtime_cuda(device=device, use_cuda=use_cuda)
            target_dml = self._resolve_runtime_dml(device=device, use_cuda=use_cuda, resolved_cuda=target_cuda)
        raw_threads = cpu_threads if cpu_threads is not None else intra_op_num_threads; target_threads = max(1, int(raw_threads)) if raw_threads is not None else self.intra_op_num_threads
        if (self.ocr is not None and target_cuda == self.use_cuda and target_dml == bool(getattr(self, 'use_dml', False))
                and target_device == self.device and target_threads == self.intra_op_num_threads):
            return
        # 先释放旧会话并触发 GC，避免 GPU 切换瞬间两套模型并存造成 2x 显存尖峰
        self.ocr = None
        import gc as _gc
        _gc.collect()
        self.use_cuda, self.use_dml, self.device = target_cuda, target_dml, target_device; self.intra_op_num_threads = target_threads
        self.ocr = self._build_rapid_ocr(); logger.info(f'RapidOCR 运行时已切换 [设备: {self.device}, CUDA={self.use_cuda}, DML={self.use_dml}, intra={self.intra_op_num_threads}]')

    def release(self) -> None:
        '''显式释放 RapidOCR 内部 ONNX 会话与特征指纹缓存，归还显存/内存。'''
        self.ocr = None
        cache = getattr(self, '_fingerprint_cache', None)
        if hasattr(cache, 'clear'):
            cache.clear()

    def detect_and_recognize(self, image: Union[str, Path, np.ndarray]) -> Tuple[List[Dict[str, Any]], float]:
        '''全图文本检测与识别，返回 (识别列表, 耗时ms)。'''
        if isinstance(image, (str, Path)):
            img_path = str(image)
            if not os.path.exists(img_path): logger.error(f'图片路径不存在: {img_path}'); return [], 0.0
            image = safe_read_image(img_path)
            if image is None: logger.error(f'图片安全加载/解码失败: {img_path}'); return [], 0.0
        if image is None or image.size == 0: return [], 0.0
        image = self._normalize_bgr(image); upscaled = image.shape[0] < 36 or image.shape[1] < 36
        if upscaled: image = cv2.resize(image, (0, 0), fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        if self.ocr is None: self.ocr = self._build_rapid_ocr()
        t0 = time.perf_counter(); results, _ = self.ocr(image); cost_ms = (time.perf_counter() - t0) * 1000.0; detections = []
        for box, text, score in (results or []):
            score = float(score)
            if score < self.text_score_thresh: continue
            pts = np.array(box, dtype=np.float32)
            if upscaled: pts = pts / 2.0
            x_min, y_min = int(round(float(np.min(pts[:, 0])))), int(round(float(np.min(pts[:, 1])))); x_max, y_max = int(round(float(np.max(pts[:, 0])))), int(round(float(np.max(pts[:, 1]))))
            polygon = ([[round(float(p[0]), 2), round(float(p[1]), 2)] for p in pts] if upscaled else pts.astype(np.int32).tolist())
            detections.append({'text': text.strip(), 'score': round(score, 3), 'box': [x_min, y_min, x_max, y_max],
                               'polygon': polygon, 'center': ((x_min + x_max) // 2, (y_min + y_max) // 2)})
        return detections, round(cost_ms, 2)

    @staticmethod
    def _normalize_bgr(image: np.ndarray) -> np.ndarray:
        '''灰度或 BGRA 规范化为 3 通道 BGR（仅在需要转换时创建副本）。'''
        if image.ndim == 2: return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        if image.ndim == 3 and image.shape[2] == 4: return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        if image.ndim == 3 and image.shape[2] == 1: return cv2.cvtColor(image[:, :, 0], cv2.COLOR_GRAY2BGR)
        return image

    @staticmethod
    def _resolve_box(box: Optional[Sequence[int]], bbox: Optional[Sequence[int]]) -> Optional[Sequence[int]]: '''统一解析 box / bbox 别名参数。'''; return box if box is not None else bbox

    @staticmethod
    def _resolve_skip_flag(skip_detection: bool, fast_bypass: Optional[bool], det_skip: Optional[bool]) -> bool:
        '''统一解析 skip_detection / fast_bypass / det_skip 旁路参数。'''
        if det_skip is not None: return bool(det_skip)
        return bool(fast_bypass) if fast_bypass is not None else bool(skip_detection)

    @staticmethod
    def _crop_roi(image: Optional[np.ndarray], box: Optional[Sequence[int]] = None, min_upscale_side: int = 32,
                  *, bbox: Optional[Sequence[int]] = None) -> Optional[np.ndarray]:
        '''安全裁剪 ROI 并规范化通道数，对越界框返回 None。'''
        if image is None or image.size == 0: return None
        target_box = box if box is not None else bbox
        if target_box is not None:
            if len(target_box) < 4: return None
            x1, y1, x2, y2 = int(target_box[0]), int(target_box[1]), int(target_box[2]), int(target_box[3]); h, w = image.shape[:2]
            if x1 >= w or y1 >= h or x2 <= 0 or y2 <= 0: return None
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
            if x2 <= x1 or y2 <= y1: return None
            roi = image[y1:y2, x1:x2]
        else: roi = image
        if roi.size == 0: return None
        roi = RapidOCREngine._normalize_bgr(roi)
        if roi.shape[0] < min_upscale_side or roi.shape[1] < min_upscale_side: roi = cv2.resize(roi, (0, 0), fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        return roi

    def _format_roi_results(self, results: Any) -> Tuple[str, float]:
        '''统一解析 (text, score) / (poly, text, score) 输出并过滤低置信度条目。'''
        if not results: return '', 0.0
        texts, scores = [], []
        for item in results:
            if not isinstance(item, (list, tuple)) or len(item) < 2: continue
            if len(item) >= 3 and not isinstance(item[0], str): text_val, score_val = str(item[1]).strip(), float(item[2])
            else: text_val, score_val = str(item[0]).strip(), float(item[1])
            if text_val and score_val >= self.text_score_thresh: texts.append(text_val); scores.append(score_val)
        return (' '.join(texts), round(sum(scores) / len(scores), 3)) if texts else ('', 0.0)

    def _cache_get(self, cache_key: str) -> Optional[Tuple[str, float]]:
        with self._cache_lock:
            hit = self._fingerprint_cache.get(cache_key)
            if hit is not None: self._fingerprint_cache.move_to_end(cache_key)
            return hit

    def _cache_put(self, cache_key: str, value: Tuple[str, float]) -> None:
        max_entries = max(0, int(getattr(self, 'max_cache_entries', 512)))
        if max_entries <= 0: return
        with self._cache_lock:
            while len(self._fingerprint_cache) >= max_entries: self._fingerprint_cache.popitem(last=False)
            self._fingerprint_cache[cache_key] = value

    def _can_batch_text_rec(self) -> bool:
        ocr_obj = getattr(self, 'ocr', None); return bool(ocr_obj is not None and getattr(type(ocr_obj), '__module__', '').startswith('rapidocr_onnxruntime')
                    and callable(getattr(ocr_obj, 'text_rec', None)))

    def _infer_prepared_roi(self, roi: np.ndarray, skip_det: bool) -> Tuple[str, float]:
        if self.ocr is None: self.ocr = self._build_rapid_ocr()
        if skip_det:
            try: results, _ = self.ocr(roi, use_det=False, use_cls=False)
            except Exception: results, _ = self.ocr(roi)
        else: results, _ = self.ocr(roi)
        res = self._format_roi_results(results); return res if res[0] else ('', 0.0)

    def recognize_roi(self, image: np.ndarray, box: Optional[Sequence[int]] = None, skip_detection: bool = False,
                      use_cache: bool = True, clean_confusions: bool = False, *, fast_bypass: Optional[bool] = None,
                      det_skip: Optional[bool] = None, bbox: Optional[Sequence[int]] = None) -> Tuple[str, float]:
        '''ROI 识别：Det-skip Rec-only 极速旁路 + 内容指纹 LRU 缓存。'''
        skip_det = self._resolve_skip_flag(skip_detection, fast_bypass, det_skip); roi = self._crop_roi(image, self._resolve_box(box, bbox), min_upscale_side=32)
        if roi is None: return '', 0.0
        cache_key = ''
        if use_cache:
            fp = compute_roi_cache_fingerprint(roi)
            if fp:
                cache_key = f'{int(skip_det)}:{fp}'; cached = self._cache_get(cache_key)
                if cached is not None: return (_clean_numeric_tokens(cached[0]) if clean_confusions else cached[0]), cached[1]
        res = self._infer_prepared_roi(roi, skip_det)
        if not res[0]: return '', 0.0
        if use_cache and cache_key and float(res[1]) >= self.text_score_thresh: self._cache_put(cache_key, res)
        return (_clean_numeric_tokens(res[0]) if clean_confusions else res[0]), res[1]

    def recognize_rois_bypass_batch(self, image: np.ndarray, boxes: List[Sequence[int]], skip_detection: bool = True,
                                    use_cache: bool = True, *, det_skip: Optional[bool] = None) -> List[Tuple[str, float]]:
        '''批量 Det-skip 旁路多切片抽取（优先原生批量 text_rec）。'''
        if not boxes: return []
        skip_det = self._resolve_skip_flag(skip_detection, None, det_skip)
        if not skip_det: return [self.recognize_roi(image, b, skip_detection=False, use_cache=use_cache) for b in boxes]
        outputs: List[Tuple[str, float]] = [('', 0.0)] * len(boxes); missed: List[Tuple[int, np.ndarray, str]] = []
        for idx, b in enumerate(boxes):
            roi = self._crop_roi(image, b, min_upscale_side=32)
            if roi is None: continue
            cache_key = ''
            if use_cache and (fp := compute_roi_cache_fingerprint(roi)):
                cache_key = f'1:{fp}'; cached = self._cache_get(cache_key)
                if cached is not None: outputs[idx] = cached; continue
            missed.append((idx, roi, cache_key))
        if not missed: return outputs
        if len(missed) > 1 and self._can_batch_text_rec():
            try:
                rec_res, _ = self.ocr.text_rec([item[1] for item in missed])
                if isinstance(rec_res, list) and len(rec_res) == len(missed):
                    for (idx, _roi, cache_key), raw_pair in zip(missed, rec_res):
                        res = self._format_roi_results([raw_pair])
                        if res[0]:
                            outputs[idx] = res
                            if use_cache and cache_key: self._cache_put(cache_key, res)
                    return outputs
            except Exception: pass
        for idx, roi, cache_key in missed:
            res = self._infer_prepared_roi(roi, skip_det=True)
            if res[0]:
                outputs[idx] = res
                if use_cache and cache_key: self._cache_put(cache_key, res)
        return outputs

    def recognize_full_frame(self, image: np.ndarray, *, max_width: int = 1280, use_cache: bool = True) -> List[Dict[str, Any]]:
        '''全屏 DBNet+Rec OCR（按需用于 UNKNOWN 未知界面的文本/坐标兜底恢复），自带缩放与帧指纹缓存。'''
        if image is None or not isinstance(image, np.ndarray) or image.size == 0:
            return []
        h, w = image.shape[:2]
        if h <= 0 or w <= 0:
            return []
        scale = 1.0
        target = image
        if max_width > 0 and w > max_width:
            scale = float(max_width) / float(w)
            new_h = max(32, int(round(h * scale)))
            target = cv2.resize(image, (int(max_width), new_h), interpolation=cv2.INTER_AREA)
        cache_key = ''
        if use_cache:
            fp = compute_roi_cache_fingerprint(target)
            if fp:
                cache_key = f'full:{int(max_width)}:{fp}'
                with self._cache_lock:
                    full_cache = getattr(self, '_full_frame_cache', None)
                    if isinstance(full_cache, OrderedDict) and cache_key in full_cache:
                        full_cache.move_to_end(cache_key)
                        return [dict(item) for item in full_cache[cache_key]]
        if self.ocr is None:
            self.ocr = self._build_rapid_ocr()
        try:
            results, _ = self.ocr(target)
        except Exception as exc:
            logger.debug('全屏兜底 OCR 推理失败: %s', exc)
            return []
        tokens: List[Dict[str, Any]] = []
        inv = 1.0 / scale if scale > 0 else 1.0
        for item in (results or ()):
            if not isinstance(item, (list, tuple)) or len(item) < 3:
                continue
            pts, raw_txt, raw_score = item[0], item[1], item[2]
            txt = str(raw_txt or '').strip()
            try:
                score_val = float(raw_score)
            except (TypeError, ValueError):
                score_val = 0.0
            if not txt or score_val < self.text_score_thresh:
                continue
            if not isinstance(pts, (list, tuple)) or len(pts) < 4:
                continue
            try:
                xs = [float(p[0]) * inv for p in pts]
                ys = [float(p[1]) * inv for p in pts]
                x1 = max(0, min(w - 1, int(round(min(xs)))))
                y1 = max(0, min(h - 1, int(round(min(ys)))))
                x2 = max(x1 + 1, min(w, int(round(max(xs)))))
                y2 = max(y1 + 1, min(h, int(round(max(ys)))))
            except (TypeError, ValueError, IndexError):
                continue
            tokens.append({
                'text': txt,
                'score': round(score_val, 3),
                'box': [x1, y1, x2, y2],
                'center': (int(round((x1 + x2) * 0.5)), int(round((y1 + y2) * 0.5))),
            })
        if use_cache and cache_key:
            with self._cache_lock:
                full_cache = getattr(self, '_full_frame_cache', None)
                if not isinstance(full_cache, OrderedDict):
                    full_cache = OrderedDict()
                    self._full_frame_cache = full_cache
                full_cache[cache_key] = [dict(item) for item in tokens]
                full_cache.move_to_end(cache_key)
                while len(full_cache) > 8:
                    full_cache.popitem(last=False)
        return tokens

    @staticmethod
    def _parse_strict_gold(text: str, clean_confusions: bool = True) -> Optional[int]:
        '''金币严格解析（整串优先，失败再按词元收敛，中文噪声整串拒收）。'''; _, parse_reading = _numeric_types(); raw = str(text or '').strip()
        if not raw: return None
        clean_text = _clean_numeric_tokens(raw) if clean_confusions else raw; reading = parse_reading('gold', clean_text)
        if reading.ok: return int(reading.value)
        if RE_CHINESE.search(clean_text): return None
        best: Optional[int] = None
        for token in clean_text.split():
            if token and not RE_GRADE_PREFIX.match(token) and (token_reading := parse_reading('gold', token)).ok: best = int(token_reading.value)
        return best

    def extract_gold(self, image: np.ndarray, box: Optional[Sequence[int]] = None, skip_detection: bool = True,
                     clean_confusions: bool = True, use_cache: bool = True, *, fast_bypass: Optional[bool] = None,
                     det_skip: Optional[bool] = None, bbox: Optional[Sequence[int]] = None) -> Optional[int]:
        '''金币数值专用提取：Det-skip 极速旁路 + DBNet 空间几何兜底。'''
        target_box = self._resolve_box(box, bbox); skip_det = self._resolve_skip_flag(skip_detection, fast_bypass, det_skip)
        if skip_det:
            text, score = self.recognize_roi(image, box=target_box, skip_detection=True, use_cache=use_cache)
            if text and score >= self.text_score_thresh:
                val = self._parse_strict_gold(text, clean_confusions=clean_confusions)
                if val is not None: return val
        roi = self._crop_roi(image, target_box, min_upscale_side=32)
        if roi is None: return None
        results, _ = self.ocr(roi)
        if not results: return None
        roi_h = roi.shape[0]; candidates = []
        for item in results:
            poly = np.array(item[0], dtype=np.float32); raw_text = str(item[1]).strip(); score = float(item[2])
            if score < self.text_score_thresh: continue
            rel_y = ((float(np.min(poly[:, 1])) + float(np.max(poly[:, 1]))) / 2.0) / max(1.0, roi_h); raw_tokens = raw_text.split()
            non_grade = [tok for tok in raw_tokens if not RE_GRADE_PREFIX.match(tok)]; is_grade = bool(raw_tokens) and not non_grade
            clean = RE_WHITESPACE.sub('', ''.join(non_grade) if not is_grade else raw_text)
            if clean_confusions: clean = _clean_numeric_tokens(clean)
            if any(k in clean for k in ('商店', '收起', '以战养战')): continue
            if not is_grade and RE_GRADE_PREFIX.match(clean): is_grade = True
            candidates.append({'text': raw_text, 'clean': clean, 'nums': [] if is_grade else RE_DIGITS.findall(clean),
                               'is_grade': is_grade, 'rel_y': rel_y, 'score': score})
        valid_nums = [(int(n), abs(c['rel_y'] - 0.45), c['score'], c['rel_y'], c['text'])
                      for c in candidates if not c['is_grade'] and not RE_CHINESE.search(c['clean']) for n in c['nums']]
        if valid_nums:
            return min(valid_nums, key=lambda x: (x[1], -x[2]))[0]
        for c in candidates:
            if not c['is_grade'] and c['nums']: return int(c['nums'][-1])
        all_nums = [int(n) for c in candidates for n in c['nums']]; return all_nums[-1] if all_nums else None

    def extract_numbers(self, image: np.ndarray, box: Optional[Sequence[int]] = None, skip_detection: bool = True,
                        clean_confusions: bool = True, use_cache: bool = True, *, fast_bypass: Optional[bool] = None,
                        det_skip: Optional[bool] = None, bbox: Optional[Sequence[int]] = None,
                        kind: Optional[str] = None) -> Optional[int]:
        '''通用数字提取（人口/血量/轮次/费用），显式 kind 时完全委托 parse_numeric_reading。'''
        target_box = self._resolve_box(box, bbox); skip_det = self._resolve_skip_flag(skip_detection, fast_bypass, det_skip)
        if target_box:
            text, score = self.recognize_roi(image, box=target_box, skip_detection=skip_det, use_cache=use_cache)
            if (not text or score < self.text_score_thresh) and skip_det: text, _ = self.recognize_roi(image, box=target_box, skip_detection=False, use_cache=use_cache)
        else: dets, _ = self.detect_and_recognize(image); text = ' '.join([d['text'] for d in dets])
        if clean_confusions: text = _clean_numeric_tokens(text)
        if not str(text or '').strip(): return None
        if kind is not None: reading = _numeric_types()[1](str(kind), text); return int(reading.value) if reading.ok else None
        text = _RE_THOUSANDS_BETWEEN_DIGITS.sub('', str(text))
        if _RE_POP_SEPARATOR_HINT.search(text):
            repaired = ' '.join(tok.translate(_CONFUSION_TRANS) if _RE_POP_SLASH_TOKEN.match(tok) else tok for tok in text.split()); pop_reading = _numeric_types()[1]('pop', repaired)
            if pop_reading.ok: return int(pop_reading.value)
            text = repaired
        match = RE_FIRST_INT.search(text)
        if match:
            try: return int(match.group())
            except ValueError: return None
        return None

def self_test():
    '''RapidOCR 自检脚本。'''; print('=' * 75); print(f'           RapidOCR 独立引擎部署自检 ({Path(__file__).resolve().parent})'); print('=' * 75)
    engine = RapidOCREngine(); test_canvas = np.ones((120, 480, 3), dtype=np.uint8) * 240; cv2.putText(test_canvas, 'StarRail Gold: 9980', (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 180), 2)
    cv2.putText(test_canvas, 'Exp: 4/10 Level: 5', (20, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (50, 50, 50), 2); dets, cost_ms = engine.detect_and_recognize(test_canvas)
    print(f'[*] 全图测试识别完成! 耗时: {cost_ms} ms, 检出文本块数: {len(dets)}')
    for idx, d in enumerate(dets, 1): print(f'  [{idx}] 文本: {d["text"]!r} | 置信度: {d["score"]:.1%} | 坐标: {d["box"]}')
    gold_num = engine.extract_numbers(test_canvas, box=[15, 15, 300, 65]); print(f'[*] ROI 通用数字提取测试: 识别数值={gold_num} (预期 9980)')
    assert gold_num == 9980, f'提取数字不符: {gold_num}'; dedicated_gold = engine.extract_gold(test_canvas, box=[15, 15, 300, 65])
    print(f'[*] ROI 金币专用提取测试 (extract_gold): 识别数值={dedicated_gold} (预期 9980)'); assert dedicated_gold == 9980, f'金币专用提取不符: {dedicated_gold}'
    num_canvas = np.ones((50, 150, 3), dtype=np.uint8) * 255; cv2.putText(num_canvas, '1250', (15, 38), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 2)
    pure_num = engine.extract_numbers(num_canvas); print(f'[*] 独立纯数字提取测试: 识别数值={pure_num} (预期 1250)')
    assert pure_num == 1250, f'纯数字提取不符: {pure_num}'; print('[+] RapidOCR 部署与功能验证 100% 通过！\n' + '=' * 75)

__all__ = ['RapidOCREngine', 'safe_read_image']

if __name__ == '__main__':
    self_test()
