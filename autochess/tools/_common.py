# -*- coding: utf-8 -*-
"""tools/_common.py - autochess/tools 共享基建（路径 / 日志 / JSON / HTTP 重试 / HTML / 图像切片去重 / HTML 外壳）。
本文件只依赖标准库；cv2 / numpy 在图像函数内部惰性导入，因此 tools.verify_data 这类
纯标准库脚本在干净 CI runner 上也能安全导入。所有脚本统一先 sys.path 注入 autochess/，
再 from tools._common import ...。
"""
from __future__ import annotations
import hashlib
import html as _html
import json
import logging
import re
import sys
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple
TOOLS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TOOLS_DIR.parent
REPO_ROOT = PROJECT_ROOT.parent
YOLO_ROOT = REPO_ROOT / "YOLO"
DATA_DIR = PROJECT_ROOT / "data"
CAPTURES_DIR = PROJECT_ROOT / "captures"
SEASONS_DIR = PROJECT_ROOT / "assets" / "seasons"
DEFAULT_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)
LOG_FORMAT = "[%(asctime)s][%(levelname)s] %(message)s"
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
VIDEO_EXTS = {".mp4", ".avi", ".mkv", ".mov", ".flv", ".wmv"}
_MISSING = object()
_LOG = logging.getLogger("tools")
# ---------------------------------------------------------------- 路径 / 日志
def ensure_paths(*extra: Path) -> None:
    """把 autochess/ 与 YOLO/（及额外目录）注入 sys.path，兼容顶层与子包脚本。"""
    for path in (PROJECT_ROOT, YOLO_ROOT, *extra):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    logging.basicConfig(level=level, format=LOG_FORMAT)
    return logging.getLogger(name)
def now_tag(fmt: str = "%Y%m%d_%H%M%S") -> str:
    return time.strftime(fmt, time.localtime())
# ---------------------------------------------------------------- JSON / 文本
def load_json(path, default=_MISSING):
    """读 JSON（UTF-8/BOM 容错）；给了 default 则失败返回 default，否则抛异常。"""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        if default is _MISSING:
            raise
        return default
def save_json(path, obj, indent: int = 2, sort_keys: bool = False, ascii: bool = False,
              newline: bool = False) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, ensure_ascii=ascii, indent=indent, sort_keys=sort_keys)
    target.write_text(text + ("\n" if newline else ""), encoding="utf-8")
    return target
def read_text(path, encoding: str = "utf-8") -> str:
    return Path(path).read_text(encoding=encoding)
def write_text(path, text: str, encoding: str = "utf-8") -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding=encoding)
    return target
def dump_line(obj) -> str:
    return json.dumps(obj, ensure_ascii=False)
def iter_jsonl(path) -> Iterator[Any]:
    source = Path(path)
    if not source.is_file():
        return
    for raw in source.read_text(encoding="utf-8-sig").splitlines():
        raw = raw.strip()
        if not raw:
            continue
        try:
            yield json.loads(raw)
        except ValueError:
            continue
def read_jsonl(path) -> List[Any]:
    return list(iter_jsonl(path))
def append_jsonl(path, obj) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as handle:
        handle.write(dump_line(obj) + "\n")
def index_by(rows: Iterable[Any], key: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for row in rows:
        if isinstance(row, dict) and row.get(key) is not None:
            out[str(row[key])] = row
    return out
# ---------------------------------------------------------------- HTTP（带重试）
def build_headers(user_agent: Optional[str] = None, referer: Optional[str] = None,
                  accept: str = "application/json, text/plain, */*",
                  extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    headers = {
        "User-Agent": user_agent or DEFAULT_UA,
        "Accept": accept,
        "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
    }
    if referer:
        headers["Referer"] = referer
    if extra:
        headers.update({key: value for key, value in extra.items() if value})
    return headers
def http_get_bytes(url: str, timeout: float = 15.0, retries: int = 3,
                   headers: Optional[Dict[str, str]] = None, backoff: float = 0.5,
                   referer: Optional[str] = None) -> bytes:
    """带退避重试的 GET；统一 UA/Referer，最终失败收敛为 RuntimeError。"""
    attempts = max(1, int(retries))
    last: Optional[BaseException] = None
    for attempt in range(attempts):
        try:
            request = urllib.request.Request(
                url, headers=headers or build_headers(referer=referer))
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read()
        except Exception as exc:  # noqa: BLE001 - 网络异常统一重试
            last = exc
            if attempt + 1 < attempts:
                time.sleep(max(0.0, backoff) * (attempt + 1))
    raise RuntimeError(f"HTTP GET 失败 {url}: {last}")
def http_get_text(url: str, encoding: str = "utf-8", **kwargs) -> str:
    return http_get_bytes(url, **kwargs).decode(encoding, "replace")
def http_get_json(url: str, **kwargs) -> Any:
    return json.loads(http_get_text(url, **kwargs))
def http_post_json(url: str, payload: Any, timeout: float = 15.0,
                  headers: Optional[Dict[str, str]] = None) -> Any:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    merged = build_headers(extra={"Content-Type": "application/json"})
    merged.update(headers or {})
    request = urllib.request.Request(url, data=body, headers=merged, method="POST")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))
# ---------------------------------------------------------------- HTML
_TAG_RE = re.compile(r"<[^>]+>")
_CELL_RE = re.compile(r"<t[dh][^>]*>(.*?)</t[dh]>", re.S | re.I)
_ROW_RE = re.compile(r"<tr[^>]*>(.*?)</tr>", re.S | re.I)
_LINK_RE = re.compile(r"href=[\x22\x27]([^\x22\x27]+)[\x22\x27]", re.I)
def html_unescape(text) -> str:
    return _html.unescape(text or "")
def strip_tags(markup) -> str:
    return _TAG_RE.sub("", markup or "")
def clean_rich_text(raw) -> str:
    """清理游戏富文本（color/p/br 等标签）并规范换行，保留 #1[i] -> #1 占位符。"""
    if not raw:
        return ""
    text = str(raw).replace("\\n", "\n")
    text = re.sub(r"</p>\s*<p[^>]*>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.IGNORECASE)
    text = _TAG_RE.sub("", text)
    text = _html.unescape(text)
    text = re.sub(r"#(\d+)\[i\]", r"#\1", text)
    return "\n".join(line.strip() for line in text.splitlines() if line.strip()).strip()
def table_cells(markup) -> List[List[str]]:
    """把 HTML 表格拍平成「行 -> 单元格纯文本」。"""
    rows: List[List[str]] = []
    for row_html in _ROW_RE.findall(markup or ""):
        cells = [clean_rich_text(cell) for cell in _CELL_RE.findall(row_html)]
        if cells:
            rows.append(cells)
    return rows
def html_links(markup, base: str = "") -> List[str]:
    out: List[str] = []
    for href in _LINK_RE.findall(markup or ""):
        href = href.strip()
        if not href or href.startswith(("javascript:", "#", "mailto:")):
            continue
        out.append(urllib.parse.urljoin(base, href) if base else href)
    return out
def html_page(title: str, body: str, style: str = "", script: str = "",
              lang: str = "zh-CN", head: str = "") -> str:
    """调参看板 / 标注工作台的单文件离线 HTML 外壳。"""
    style_block = "<style>\n%s\n</style>" % style if style else ""
    script_block = "<script>\n%s\n</script>" % script if script else ""
    return (
        '<!doctype html>\n<html lang="%s">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        "<title>%s</title>\n%s%s\n</head>\n<body>\n%s\n%s\n</body>\n</html>\n"
        % (lang, _html.escape(title), head, style_block, body, script_block)
    )
def write_html(path, markup: str) -> Path:
    return write_text(path, markup)
# ---------------------------------------------------------------- 图像 / 槽位切片
TARGET_CLASSES: Dict[int, str] = {
    5: "slot_front", 6: "slot_bench", 7: "slot_shop", 8: "slot_item",
    12: "slot_partner", 14: "slot_special_shop",
}
NAME_TO_CLASS_ID: Dict[str, int] = {v: k for k, v in TARGET_CLASSES.items()}
TARGET_CLASS_NAMES: Set[str] = set(TARGET_CLASSES.values())
ALL_SUPPORTED_CLASSES: Dict[int, str] = dict(TARGET_CLASSES)
NAME_TO_ID: Dict[str, int] = {v: k for k, v in ALL_SUPPORTED_CLASSES.items()}
DEFAULT_CLASSES: Tuple[str, ...] = (
    "slot_partner", "slot_shop", "slot_bench", "slot_front", "slot_item")
CLASS_ALIASES: Dict[str, str] = {
    "partner": "slot_partner", "shop": "slot_shop", "bench": "slot_bench",
    "front": "slot_front", "item": "slot_item", "special_shop": "slot_special_shop",
}
def _img_libs():
    """惰性导入 cv2 / numpy，保证纯标准库脚本可安全导入本模块。"""
    import cv2
    import numpy
    return cv2, numpy
def imread_unicode(path, flags=None):
    cv2, np = _img_libs()
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_COLOR if flags is None else flags)
    except Exception as exc:  # noqa: BLE001
        _LOG.warning("读取图片失败 %s: %s", path, exc)
        return None
def imread_bgra(path):
    """读图并统一为 BGRA（中文/特殊字符路径安全）。"""
    cv2, np = _img_libs()
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"无法读取图像: {path}")
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
    return cv2.cvtColor(img, cv2.COLOR_BGR2BGRA) if img.shape[2] == 3 else img
def imwrite_unicode(path, img) -> bool:
    cv2, _ = _img_libs()
    try:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        ok, buf = cv2.imencode(target.suffix.lower() or ".png", img)
        if not ok:
            return False
        buf.tofile(str(target))
        return True
    except Exception as exc:  # noqa: BLE001
        _LOG.warning("保存图片失败 %s: %s", path, exc)
        return False
def iter_image_files(root) -> List[Path]:
    root = Path(root)
    if root.is_file():
        return [root] if root.suffix.lower() in IMAGE_EXTS else []
    if not root.is_dir():
        return []
    return sorted(p for p in root.iterdir()
                  if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
def normalize_requested_classes(classes: Optional[Sequence[str]] = None) -> Dict[int, str]:
    """解析 --classes（支持 partner/shop/bench/front/item 简写）为 {class_id: name}。"""
    if not classes:
        return {NAME_TO_ID[name]: name for name in DEFAULT_CLASSES}
    resolved: Dict[int, str] = {}
    invalid: List[str] = []
    for raw in classes:
        key = str(raw).strip().lower()
        canonical = CLASS_ALIASES.get(key, key)
        if canonical in NAME_TO_ID:
            resolved[NAME_TO_ID[canonical]] = canonical
        else:
            invalid.append(raw)
    if invalid:
        valid = ", ".join(sorted(set(NAME_TO_ID) | set(CLASS_ALIASES)))
        raise ValueError(f"不支持的类别: {invalid}，可选类别: {valid}")
    return resolved
def parse_yolo_label_file(
        label_path, img_w: int, img_h: int,
        allowed_classes: Optional[Dict[int, str]] = None,
) -> List[Tuple[str, float, Tuple[int, int, int, int]]]:
    """解析同名 YOLO .txt 标注，返回 [(class_name, conf, (x1, y1, x2, y2)), ...]。"""
    cls_map = allowed_classes or TARGET_CLASSES
    boxes: List[Tuple[str, float, Tuple[int, int, int, int]]] = []
    label_path = Path(label_path)
    if not label_path.is_file():
        return boxes
    try:
        lines = label_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError as exc:
        _LOG.warning("解析标注文件失败 %s: %s", label_path, exc)
        return boxes
    for line in lines:
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            cls_id = int(float(parts[0]))
            xc, yc, bw, bh = (float(parts[1]), float(parts[2]),
                              float(parts[3]), float(parts[4]))
            conf = float(parts[5]) if len(parts) >= 6 else 1.0
        except ValueError:
            continue
        if cls_id not in cls_map:
            continue
        x1 = max(0, min(img_w - 1, int(round((xc - bw / 2.0) * img_w))))
        y1 = max(0, min(img_h - 1, int(round((yc - bh / 2.0) * img_h))))
        x2 = max(x1 + 1, min(img_w, int(round((xc + bw / 2.0) * img_w))))
        y2 = max(y1 + 1, min(img_h, int(round((yc + bh / 2.0) * img_h))))
        boxes.append((cls_map[cls_id], conf, (x1, y1, x2, y2)))
    return boxes
def load_yolo_detector(weights_path=None, device: Optional[str] = None):
    """加载生产 YOLO 权重（pt 缺失时回退 onnx 或默认 runs 权重）。"""
    from ultralytics import YOLO
    from core.infra.config import get_yolo_home, get_yolo_weights
    path = Path(weights_path) if weights_path else Path(get_yolo_weights())
    if not path.exists() and path.with_suffix(".onnx").exists():
        path = path.with_suffix(".onnx")
    if not path.exists():
        fallback = Path(get_yolo_home()) / "runs" / "my_model" / "weights" / "best.pt"
        if fallback.exists():
            path = fallback
    if not path.exists():
        raise FileNotFoundError(f"未找到 YOLO 权重文件: {path}")
    _LOG.info("加载 YOLO 模型权重: %s", path)
    return YOLO(str(path)), device
def detect_target_slots(model, frame, conf_thresh: float = 0.25,
                        iou_thresh: float = 0.45, device: Optional[str] = None,
                        allowed_classes: Optional[Dict[int, str]] = None,
                        imgsz: int = 1280,
                        ) -> List[Tuple[str, float, Tuple[int, int, int, int]]]:
    """YOLO 检测目标槽位，返回按 (类别, x, y) 稳定排序的框。"""
    cls_map = allowed_classes or TARGET_CLASSES
    height, width = frame.shape[:2]
    kwargs: Dict[str, Any] = {"conf": conf_thresh, "iou": iou_thresh, "imgsz": imgsz,
                              "classes": list(cls_map), "verbose": False}
    if device:
        kwargs["device"] = device
    results = model(frame, **kwargs)
    extracted: List[Tuple[str, float, Tuple[int, int, int, int]]] = []
    if not results or getattr(results[0], "boxes", None) is None:
        return extracted
    for box in results[0].boxes:
        raw_cls = box.cls[0]
        cls_id = int(raw_cls.item() if hasattr(raw_cls, "item") else raw_cls)
        if cls_id not in cls_map:
            continue
        raw_conf = box.conf[0]
        conf = float(raw_conf.item() if hasattr(raw_conf, "item") else raw_conf)
        coords = box.xyxy[0].tolist() if hasattr(box.xyxy[0], "tolist") else list(box.xyxy[0])
        x1 = max(0, min(width - 1, int(round(float(coords[0])))))
        y1 = max(0, min(height - 1, int(round(float(coords[1])))))
        x2 = max(x1 + 1, min(width, int(round(float(coords[2])))))
        y2 = max(y1 + 1, min(height, int(round(float(coords[3])))))
        extracted.append((cls_map[cls_id], conf, (x1, y1, x2, y2)))
    extracted.sort(key=lambda item: (item[0], item[2][0], item[2][1]))
    return extracted
def iter_source_frames(
        source_path, video_stride: int = 15,
) -> Iterator[Tuple[str, Any, Optional[Path]]]:
    """统一遍历单图 / 图片目录 / 视频，产出 (stem, BGR 帧, 原图路径或 None)。"""
    cv2, _ = _img_libs()
    source_path = Path(source_path)
    if source_path.is_file():
        suffix = source_path.suffix.lower()
        if suffix in IMAGE_EXTS:
            frame = imread_unicode(source_path)
            if frame is not None and frame.size > 0:
                yield source_path.stem, frame, source_path
            return
        if suffix not in VIDEO_EXTS:
            raise ValueError(f"不支持的输入文件格式: {source_path}")
        capture = cv2.VideoCapture(str(source_path))
        try:
            index = 0
            stride = max(1, int(video_stride))
            while capture.isOpened():
                ok, frame = capture.read()
                if not ok:
                    break
                if index % stride == 0 and frame is not None and frame.size > 0:
                    yield f"{source_path.stem}_f{index:06d}", frame, None
                index += 1
        finally:
            capture.release()
        return
    if not source_path.is_dir():
        raise FileNotFoundError(f"输入路径不存在: {source_path}")
    for path in sorted(source_path.iterdir()):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTS:
            frame = imread_unicode(path)
            if frame is not None and frame.size > 0:
                yield path.stem, frame, path
# ---------------------------------------------------------------- 视觉去重
def extract_core_roi(crop, margin_ratio: float = 0.08):
    """裁掉边缘一定比例，缓解 YOLO 框 1~4px 抖动对相似度的影响。"""
    height, width = crop.shape[:2]
    if height < 16 or width < 16 or margin_ratio <= 0.0:
        return crop
    dy = max(1, int(round(height * margin_ratio)))
    dx = max(1, int(round(width * margin_ratio)))
    if height - 2 * dy < 8 or width - 2 * dx < 8:
        return crop
    return crop[dy:height - dy, dx:width - dx]
_extract_core_roi = extract_core_roi
def compute_dhash(img) -> int:
    """64-bit DCT 感知哈希（跳过直流分量取中位数），抗亮度偏移。"""
    cv2, np = _img_libs()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    resized = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    low = cv2.dct(resized)[:8, :8].copy()
    median = float(np.median(low.flatten()[1:]))
    bits = 0
    for value in low.flatten():
        bits = (bits << 1) | int(value > median)
    return bits
def hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()
def compute_visual_vector(img, size: int = 32):
    """归一化 32x32 BGR 展平向量，用于快速余弦相似度。"""
    cv2, np = _img_libs()
    resized = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    vec = resized.astype(np.float32).reshape(-1)
    norm = float(np.linalg.norm(vec))
    if norm > 1e-6:
        vec /= norm
    return vec
def compute_hsv_hist(img):
    """归一化 HSV 直方图（滤掉极暗像素色相噪点），防止配色不同的卡片误合并。"""
    cv2, np = _img_libs()
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([0, 0, 24], dtype=np.uint8),
                       np.array([180, 255, 255], dtype=np.uint8))
    if int(cv2.countNonZero(mask)) < 16:
        mask = None
    hist = cv2.calcHist([hsv], [0, 1], mask, [18, 8], [0, 180, 0, 256])
    cv2.normalize(hist, hist, alpha=1.0, beta=0.0, norm_type=cv2.NORM_L2)
    return hist.reshape(-1).astype(np.float32)
def compute_sharpness(img) -> float:
    cv2, _ = _img_libs()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())
@dataclass
class KeptSample:
    out_path: Path
    quality_score: float
    dhash: int = 0
    vis_vec: Optional[Any] = None
    hsv_hist: Optional[Any] = None
    metric_vec: Optional[Any] = None
    exact_digest: bytes = b""
class ClassAwareDeduplicator:
    """按类别独立运行的视觉去重器：perceptual / metric / exact / none。"""
    def __init__(self, mode: str = "perceptual", dhash_thresh: int = 10,
                 cos_thresh: float = 0.94, hist_thresh: float = 0.90,
                 metric_thresh: float = 0.90, keep_best: bool = True,
                 metric_engine=None) -> None:
        if mode not in ("perceptual", "metric", "exact", "none"):
            raise ValueError(f"不支持的去重模式: {mode}")
        self.mode = mode
        self.dhash_thresh = int(dhash_thresh)
        self.cos_thresh = float(cos_thresh)
        self.hist_thresh = float(hist_thresh)
        self.metric_thresh = float(metric_thresh)
        self.keep_best = bool(keep_best)
        self._metric_engine = metric_engine
        self._buckets: Dict[str, List[KeptSample]] = {}
        self._exact_sets: Dict[str, Set[bytes]] = {}
    def _ensure_metric_engine(self):
        if self._metric_engine is None:
            from core.perception.metric_engine import DeepMetricEngine
            self._metric_engine = DeepMetricEngine()
        return self._metric_engine
    def _extract_metric_vec(self, crop):
        _, np = _img_libs()
        engine = self._ensure_metric_engine()
        if hasattr(engine, "extract_feature"):
            feature = engine.extract_feature(crop)
        elif hasattr(engine, "extract_features"):
            feature = engine.extract_features([crop])[0]
        else:
            raise RuntimeError("DeepMetricEngine 缺少 extract_feature / extract_features 方法")
        vec = np.asarray(feature, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(vec))
        if norm > 1e-6:
            vec /= norm
        return vec
    @staticmethod
    def _quality_score(crop, conf: float) -> float:
        height, width = crop.shape[:2]
        area_bonus = min(1.0, (height * width) / (160.0 * 160.0)) * 0.25
        sharp_bonus = min(1.0, compute_sharpness(crop) / 800.0) * 0.15
        return float(conf) + area_bonus + sharp_bonus
    def check_and_register(self, cls_name: str, crop, conf: float,
                           candidate_path: Path) -> Tuple[str, Optional[Path]]:
        """返回 ("keep", 新路径) / ("replace", 旧路径) / ("duplicate", None)。"""
        if self.mode == "none":
            return "keep", candidate_path
        if self.mode == "exact":
            _, np = _img_libs()
            sample = np.ascontiguousarray(crop[::2, ::2])
            digest = hashlib.blake2b(sample.tobytes(), digest_size=12).digest()
            seen = self._exact_sets.setdefault(cls_name, set())
            if digest in seen:
                return "duplicate", None
            seen.add(digest)
            return "keep", candidate_path
        _, np = _img_libs()
        core = extract_core_roi(crop, margin_ratio=0.08)
        quality = self._quality_score(crop, conf)
        bucket = self._buckets.setdefault(cls_name, [])
        if self.mode == "perceptual":
            dh = compute_dhash(core)
            vvec = compute_visual_vector(core, size=32)
            hhist = compute_hsv_hist(core)
            for index, kept in enumerate(bucket):
                if hamming_distance(dh, kept.dhash) > self.dhash_thresh:
                    continue
                if float(np.dot(vvec, kept.vis_vec)) < self.cos_thresh:
                    continue
                if float(np.dot(hhist, kept.hsv_hist)) < self.hist_thresh:
                    continue
                if self.keep_best and quality > kept.quality_score + 1e-4:
                    bucket[index] = KeptSample(
                        out_path=kept.out_path, quality_score=quality,
                        dhash=dh, vis_vec=vvec, hsv_hist=hhist)
                    return "replace", kept.out_path
                return "duplicate", None
            bucket.append(KeptSample(out_path=candidate_path, quality_score=quality,
                                     dhash=dh, vis_vec=vvec, hsv_hist=hhist))
            return "keep", candidate_path
        mvec = self._extract_metric_vec(crop)
        hhist = compute_hsv_hist(core)
        hist_floor = max(0.75, self.hist_thresh - 0.10)
        for index, kept in enumerate(bucket):
            if float(np.dot(mvec, kept.metric_vec)) < self.metric_thresh:
                continue
            if float(np.dot(hhist, kept.hsv_hist)) < hist_floor:
                continue
            if self.keep_best and quality > kept.quality_score + 1e-4:
                bucket[index] = KeptSample(out_path=kept.out_path,
                                           quality_score=quality,
                                           hsv_hist=hhist, metric_vec=mvec)
                return "replace", kept.out_path
            return "duplicate", None
        bucket.append(KeptSample(out_path=candidate_path, quality_score=quality,
                                 hsv_hist=hhist, metric_vec=mvec))
        return "keep", candidate_path
