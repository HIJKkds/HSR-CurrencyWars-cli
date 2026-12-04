# -*- coding: utf-8 -*-
"""A:/YOLO/training/contract.py - 15 类 YOLO 训练/导出唯一共享契约 (single source of truth)。"""
from __future__ import annotations

import ast
import math; from pathlib import Path; from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import yaml

__all__ = ["CLASS_NAMES_15", "NUM_CLASSES", "ContractViolation", "contract_error",
           "validate_15cls_contract", "guard_prod_output_dir", "validate_export_artifact"]

CLASS_NAMES_15: Dict[int, str] = dict(enumerate(
    "btn_battle btn_refresh btn_buy_exp num_gold num_pop slot_front slot_bench slot_shop "
    "slot_item drop_mineral num_hp num_stage slot_partner btn_auto_battle slot_special_shop".split()))
NUM_CLASSES: int = len(CLASS_NAMES_15)
PROD_DIR_NAME: str = "my_model"

_YOLO_ROOT = Path(__file__).resolve().parents[1]
_PROJECT_ROOT = _YOLO_ROOT.parent; _TRAINER_COMMON_PATH = _YOLO_ROOT / "training" / "trainer_common.py"
_YOLO_RUNTIME_PATH = _PROJECT_ROOT / "autochess" / "core" / "perception" / "_recognizer" / "yolo_runtime.py"; _DEFAULT_EXPORT_INPUT_SHAPE: Tuple[int, int, int, int] = (1, 3, 736, 1280)
_SPLIT_KEYS: Tuple[str, ...] = ("train", "val", "test"); _IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".dib"}; _IMAGE_DIR_NAMES = {"images", "image", "imgs", "img"}

class ContractViolation(ValueError):
    """15 类训练/导出契约违规异常（继承 ValueError，兼容既有 `except ValueError` 处理）。"""

    def __init__(self, message: str, *, kind: str = "contract",
                 detail: Optional[Mapping[str, Any]] = None) -> None:
        self.kind = str(kind)
        self.detail: Dict[str, Any] = dict(detail or {}); super().__init__(str(message))

def contract_error(message: str, *, kind: str = "contract",
                   detail: Optional[Mapping[str, Any]] = None) -> ContractViolation:
    """构造一条带类别标记的契约违规异常（供各调用点统一 raise）。"""
    return ContractViolation(message, kind=kind, detail=detail)

def _static_class_names_from_python(path: Path) -> Optional[Dict[int, str]]:
    """静态解析目标 Python 文件中的 dict[int, str] 类名映射（不导入，避免 cv2/faiss 等副作用）。"""
    try: tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    except (OSError, SyntaxError, UnicodeDecodeError): return None
    for node in tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1: continue
        target = node.targets[0]
        if not isinstance(target, ast.Name) or target.id != "CLASS_NAMES": continue
        if not isinstance(node.value, ast.Dict): return None
        parsed: Dict[int, str] = {}
        for key, value in zip(node.value.keys, node.value.values):
            try: parsed[int(ast.literal_eval(key))] = str(ast.literal_eval(value))
            except (ValueError, SyntaxError, TypeError): return None
        return parsed
    return None

def _assert_class_name_mirror(actual: Mapping[int, str], *, source: str) -> None:
    normalized = {int(k): str(v) for k, v in actual.items()}
    if normalized == dict(CLASS_NAMES_15): return
    diffs = [f"id={cid}: {source}={normalized.get(cid)!r} vs contract={CLASS_NAMES_15.get(cid)!r}"
             for cid in sorted(set(normalized) | set(CLASS_NAMES_15))
             if normalized.get(cid) != CLASS_NAMES_15.get(cid)]
    raise contract_error("[契约拦截] 15 类类别真值漂移：" + "; ".join(diffs[:6]), kind="class_name_drift",
                         detail={"source": source, "actual": normalized, "expected": dict(CLASS_NAMES_15)})

def _cross_check_siblings() -> None:
    """导入期与 sibling 真值源交叉校验；任一不可用时保持 standalone，绝不因此导入失败。"""
    try: from training.trainer_common import DEFAULT_YOLO_CLASS_NAMES
    except Exception:
        static_names = _static_class_names_from_python(_TRAINER_COMMON_PATH)
        if static_names is not None: _assert_class_name_mirror(static_names, source=str(_TRAINER_COMMON_PATH))
    else: _assert_class_name_mirror(DEFAULT_YOLO_CLASS_NAMES, source="trainer_common.DEFAULT_YOLO_CLASS_NAMES")
    runtime_names = _static_class_names_from_python(_YOLO_RUNTIME_PATH)
    if runtime_names is not None: _assert_class_name_mirror(runtime_names, source="yolo_runtime.CLASS_NAMES")

try:
    _cross_check_siblings()
except ContractViolation: raise
except Exception: pass  # 任何非契约类异常（缺文件、环境缺失）都不得阻塞训练脚本导入

def _parse_yaml_names(raw_names: Any) -> Dict[int, str]:
    if isinstance(raw_names, Mapping):
        parsed: Dict[int, str] = {}
        for key, value in raw_names.items():
            try: parsed[int(key)] = str(value)
            except (TypeError, ValueError) as exc:
                raise contract_error(
                    f"[契约拦截] data.yaml names 存在非法类别键 {key!r}（必须为 0..{NUM_CLASSES - 1} 的整数）",
                    kind="invalid_names_key") from exc
    elif isinstance(raw_names, (list, tuple)):
        parsed = {idx: str(value) for idx, value in enumerate(raw_names)}
    else:
        raise contract_error(
            f"[契约拦截] data.yaml names 缺失或格式无效（须为 dict 或 list，实际 {type(raw_names).__name__}）",
            kind="invalid_names")
    return dict(sorted(parsed.items(), key=lambda kv: kv[0]))

def _resolve_dataset_root(cfg: Mapping[str, Any], yaml_path: Path) -> Path:
    raw_path = cfg.get("path")
    if raw_path is None or str(raw_path).strip() == "": return yaml_path.parent
    root = Path(str(raw_path).strip()); return root if root.is_absolute() else yaml_path.parent / root

def _label_path_for_image(dataset_root: Path, image_entry: Union[str, Path]) -> Path:
    """由图像路径推导标签路径：替换最后一个 images/imgs 目录名为 labels，否则回退 root/labels/<stem>.txt。"""; image_path = Path(image_entry)
    if not image_path.is_absolute(): image_path = dataset_root / image_path
    parts = list(image_path.parts)
    for idx in range(len(parts) - 1, -1, -1):
        if parts[idx].lower() in _IMAGE_DIR_NAMES:
            parts[idx] = "labels"
            try: return Path(*parts).with_suffix(".txt")
            except (TypeError, ValueError): break
    return dataset_root / "labels" / f"{image_path.stem}.txt"

def _iter_split_images(dataset_root: Path, split_name: str, raw_split: Any) -> List[Path]:
    entries: List[Path] = []
    for raw in (raw_split if isinstance(raw_split, (list, tuple)) else [raw_split]):
        if raw is None or str(raw).strip() == "": continue
        item = Path(str(raw).strip())
        if not item.is_absolute(): item = dataset_root / item
        if item.is_file() and item.suffix.lower() == ".txt":
            try: lines = item.read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError as exc:
                raise contract_error(f"[契约拦截] split '{split_name}' 清单文件不可读: {item} ({exc})",
                                     kind="unreadable_split") from exc
            for line in lines:
                text = line.strip()
                if text and not text.startswith("#"): entries.append(Path(text))
        elif item.is_dir(): entries.extend(p for p in item.rglob("*") if p.is_file() and p.suffix.lower() in _IMAGE_SUFFIXES)
        else:
            raise contract_error(
                f"[契约拦截] split '{split_name}' 指向的路径不存在（既非 .txt 清单也非图像目录）: {item}",
                kind="missing_split")
    return entries

def _check_label_file(label_path: Path, *, split_name: str) -> None:
    try: text = label_path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        raise contract_error(f"[契约拦截] 标签文件不可读 ({split_name}): {label_path} ({exc})",
                             kind="unreadable_label") from exc
    for line_no, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"): continue
        parts = stripped.split()
        if len(parts) < 5:
            raise contract_error(
                f"[契约拦截] 标签列数不足 ({split_name}) {label_path}:{line_no} "
                f"需要 5 列 (cls cx cy w h)，实际 {len(parts)}", kind="bad_label_columns")
        try:
            class_id = int(float(parts[0]))
        except (TypeError, ValueError) as exc:
            raise contract_error(
                f"[契约拦截] 标签类别 id 非整数 ({split_name}) {label_path}:{line_no}: {parts[0]!r}",
                kind="bad_label_class") from exc
        if class_id < 0 or class_id >= NUM_CLASSES:
            raise contract_error(
                f"[契约拦截] 标签类别 id {class_id} 越界 [0,{NUM_CLASSES}) ({split_name}) {label_path}:{line_no}",
                kind="label_class_out_of_range",
                detail={"class_id": class_id, "label": str(label_path), "line": line_no, "split": split_name})
        try:
            coords = [float(v) for v in parts[1:5]]
        except (TypeError, ValueError) as exc:
            raise contract_error(
                f"[契约拦截] 标签坐标非数值 ({split_name}) {label_path}:{line_no}: {parts[1:5]!r}",
                kind="bad_label_coord") from exc
        for name, value in zip(("cx", "cy", "w", "h"), coords):
            if not math.isfinite(value):
                raise contract_error(
                    f"[契约拦截] 标签坐标 {name} 非有限值 (NaN/Inf) ({split_name}) {label_path}:{line_no}: {value!r}",
                    kind="non_finite_label_coord")
            if value < 0.0:
                raise contract_error(
                    f"[契约拦截] 标签坐标 {name} 为负值 ({split_name}) {label_path}:{line_no}: {value!r}",
                    kind="negative_label_coord")

def validate_15cls_contract(yaml_path: Union[str, Path]) -> Dict[str, Any]:
    """硬断言 15 类真值契约：nc==15、names 顺序敏感一致、各 split 标签类别/坐标合法。"""; yp = Path(yaml_path)
    if not yp.is_file():
        raise contract_error(
            f"[契约拦截] 数据集配置文件不存在或不可读: {yp}（期望 15 类 data.yaml，如 my_dataset_v15/data.yaml）",
            kind="missing_yaml", detail={"yaml": str(yp)})
    try:
        raw_text = yp.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc: raise contract_error(f"[契约拦截] 数据集配置文件不可读: {yp} ({exc})", kind="unreadable_yaml") from exc
    try: cfg = yaml.safe_load(raw_text)
    except yaml.YAMLError as exc: raise contract_error(f"[契约拦截] data.yaml 解析失败: {yp} ({exc})", kind="yaml_parse_error") from exc
    if not isinstance(cfg, Mapping):
        raise contract_error(f"[契约拦截] data.yaml 顶层结构非映射 (mapping): {yp} (实际 {type(cfg).__name__})",
                             kind="yaml_not_mapping")
    raw_nc = cfg.get("nc")
    if raw_nc is None: raise contract_error(f"[契约拦截] data.yaml 缺少 nc 字段（必须为 nc: {NUM_CLASSES}）: {yp}", kind="missing_nc")
    try: actual_nc = int(raw_nc)
    except (TypeError, ValueError) as exc: raise contract_error(f"[契约拦截] data.yaml nc 字段非法: {raw_nc!r} ({yp})", kind="invalid_nc") from exc
    if actual_nc != NUM_CLASSES:
        raise contract_error(
            f"[契约拦截] 数据集类别数 nc={actual_nc} != 期望 {NUM_CLASSES} ({yp})！"
            "禁止用旧 10 类数据集覆盖 15 类生产模型。", kind="nc_mismatch",
            detail={"nc": actual_nc, "expected": NUM_CLASSES, "yaml": str(yp)})
    if "names" not in cfg:
        raise contract_error(f"[契约拦截] data.yaml 缺少 names 字段（必须为 {NUM_CLASSES} 个类别名）: {yp}",
                             kind="missing_names")
    actual_names = _parse_yaml_names(cfg.get("names"))
    if len(actual_names) != NUM_CLASSES:
        raise contract_error(f"[契约拦截] data.yaml names 长度 {len(actual_names)} != 期望 {NUM_CLASSES} ({yp})",
                             kind="names_length_mismatch")
    if actual_names != dict(CLASS_NAMES_15):
        diffs = [f"id={cid}: actual={actual_names.get(cid)!r} vs expected={CLASS_NAMES_15.get(cid)!r}"
                 for cid in sorted(set(actual_names) | set(CLASS_NAMES_15))
                 if actual_names.get(cid) != CLASS_NAMES_15.get(cid)]
        raise contract_error(f"[契约拦截] data.yaml 类别名称/顺序与 CLASS_NAMES 不一致 ({yp}): " + "; ".join(diffs[:6]),
                             kind="names_mismatch", detail={"diffs": diffs[:6], "yaml": str(yp)})
    dataset_root = _resolve_dataset_root(cfg, yp)
    split_counts: Dict[str, int] = {}; labels_checked = 0
    for split_name in _SPLIT_KEYS:
        if split_name not in cfg or cfg.get(split_name) in (None, ""): continue
        checked = 0
        for image_entry in _iter_split_images(dataset_root, split_name, cfg.get(split_name)):
            label_path = _label_path_for_image(dataset_root, image_entry)
            if not label_path.is_file(): continue
            _check_label_file(label_path, split_name=split_name); checked += 1
        split_counts[split_name] = checked; labels_checked += checked
    return {
        "yaml": str(yp), "nc": NUM_CLASSES,
        "names": [CLASS_NAMES_15[cid] for cid in range(NUM_CLASSES)],
        "train": int(split_counts.get("train", 0)), "val": int(split_counts.get("val", 0)),
        "labels_checked": int(labels_checked), "ok": True,
    }

def guard_prod_output_dir(name: str, promote_to_prod: bool, *, prod_dir_name: str = PROD_DIR_NAME) -> bool:
    """唯一闸门：默认禁止写入 runs/<prod_dir_name>，仅 --promote-to-prod 显式授权才放行。"""; target = str(name or "").strip(); prod_name = str(prod_dir_name or "").strip() or PROD_DIR_NAME
    if target == prod_name and not bool(promote_to_prod):
        raise contract_error(
            f"[安全拦截] 默认禁止直接写入生产实验目录 runs/{prod_name}！请改用候选实验名（如 v15_candidate），"
            "或显式传入 --promote-to-prod。", kind="prod_dir_guard",
            detail={"name": target, "promote_to_prod": bool(promote_to_prod), "prod_dir_name": prod_name})
    return bool(promote_to_prod)

def _resolve_onnx_input_shape(shape: Sequence[Any]) -> Tuple[int, ...]:
    """把 (可能含动态符号的) 输入 shape 归一为确定 4D NCHW；未知维度回退 (1,3,736,1280)。"""; dims: List[int] = []
    for idx, dim in enumerate(shape):
        if isinstance(dim, (int, np.integer)) and int(dim) > 0: dims.append(int(dim))
        else: dims.append(int(_DEFAULT_EXPORT_INPUT_SHAPE[idx] if idx < len(_DEFAULT_EXPORT_INPUT_SHAPE) else 1))
    if not dims: dims = list(_DEFAULT_EXPORT_INPUT_SHAPE)
    while len(dims) < 4: dims.append(_DEFAULT_EXPORT_INPUT_SHAPE[len(dims)])
    return tuple(dims)

def _detect_box_channels(shape: Sequence[int], expected_nc: int) -> Optional[Tuple[int, str]]:
    """识别检测输出通道数：兼容 (1,C,N) 与 (1,N,C) 两种布局，返回 (C, layout) 或 None。"""; target = 4 + int(expected_nc); dims = [int(d) for d in shape]
    if len(dims) >= 2 and dims[-1] == target: return target, "(N,C)"
    if len(dims) >= 2 and dims[-2] == target: return target, "(C,N)"
    return None

def validate_export_artifact(onnx_path: Union[str, Path], *, expected_nc: int = NUM_CLASSES,
                             half: bool = False) -> Dict[str, Any]:
    """导出后强制闸门：ORT 零张量推理，校验 4+nc 通道、全输出有限、分辨率非零。"""
    op = Path(onnx_path)
    if not op.is_file(): raise contract_error(f"[导出校验] ONNX 产物不存在: {op}", kind="missing_onnx", detail={"onnx": str(op)})
    try: size_bytes = op.stat().st_size
    except OSError as exc: raise contract_error(f"[导出校验] ONNX 产物不可读: {op} ({exc})", kind="unreadable_onnx") from exc
    if size_bytes <= 0:
        raise contract_error(f"[导出校验] ONNX 产物为空文件 (0 字节): {op}", kind="empty_onnx",
                             detail={"onnx": str(op), "size": int(size_bytes)})
    try:
        import onnxruntime as ort  # noqa: WPS433 (惰性导入)
    except Exception as exc:
        raise contract_error("onnxruntime 不可用，无法完成导出校验", kind="ort_unavailable",
                             detail={"onnx": str(op), "error": str(exc)}) from exc
    try:
        session = ort.InferenceSession(str(op), providers=["CPUExecutionProvider"])
    except Exception as exc: raise contract_error(f"[导出校验] ONNX 无法加载 (ORT): {op} ({exc})", kind="onnx_load_failed") from exc
    inputs, output_metas = list(session.get_inputs()), list(session.get_outputs())
    if not inputs: raise contract_error(f"[导出校验] ONNX 无输入节点: {op}", kind="no_onnx_input")
    if not output_metas: raise contract_error(f"[导出校验] ONNX 无输出节点: {op}", kind="no_onnx_output")
    input_meta = inputs[0]; input_shape = _resolve_onnx_input_shape(tuple(input_meta.shape or ()))
    use_fp16 = bool(half) or "float16" in str(getattr(input_meta, "type", "") or ""); input_dtype = np.float16 if use_fp16 else np.float32
    try: raw_outputs = session.run(None, {input_meta.name: np.zeros(input_shape, dtype=input_dtype)})
    except Exception as exc:
        raise contract_error(
            f"[导出校验] 零张量推理失败: {op} (input={input_shape}, dtype={np.dtype(input_dtype).name}): {exc}",
            kind="onnx_inference_failed", detail={"onnx": str(op), "input_shape": list(input_shape)}) from exc
    if not raw_outputs:
        raise contract_error(f"[导出校验] 推理未返回任何输出: {op}", kind="empty_onnx_output")
    target_channels = 4 + int(expected_nc); detected_channels: Optional[int] = None; detected_layout: Optional[str] = None; output_reports: List[Dict[str, Any]] = []
    for idx, raw in enumerate(raw_outputs):
        arr = np.asarray(raw); name = output_metas[idx].name if idx < len(output_metas) else f"output_{idx}"; dims = [int(d) for d in arr.shape]
        if arr.size == 0 or any(d <= 0 for d in dims):
            raise contract_error(f"[导出校验] 输出 {name} 分辨率为空/零维度: shape={dims} ({op})",
                                 kind="zero_resolution_output",
                                 detail={"onnx": str(op), "output": name, "shape": dims})
        try:
            finite = bool(np.all(np.isfinite(arr)))
        except (TypeError, ValueError): finite = False
        if not finite:
            raise contract_error(f"[导出校验] 输出 {name} 含 NaN/Inf 非有限值: shape={dims} ({op})",
                                 kind="non_finite_output",
                                 detail={"onnx": str(op), "output": name, "shape": dims})
        entry: Dict[str, Any] = {"name": str(name), "shape": dims, "finite": True}
        channel_info = _detect_box_channels(dims, expected_nc)
        if channel_info is not None:
            channels, layout = channel_info; entry["channels"], entry["layout"] = int(channels), layout
            if detected_channels is None: detected_channels, detected_layout = channels, layout
            elif detected_channels != channels:
                raise contract_error(f"[导出校验] 检测输出通道不一致: {detected_channels} vs {channels} ({op})",
                                     kind="channel_mismatch")
        output_reports.append(entry)
    if detected_channels is None:
        shapes = "; ".join(f"{item['name']}={item['shape']}" for item in output_reports); raise contract_error(
            f"[导出校验] 未找到 {target_channels} 通道 (4+nc={target_channels}) 的检测输出 ({op}): {shapes}",
            kind="missing_box_output",
            detail={"onnx": str(op), "expected_channels": target_channels, "outputs": output_reports})
    return {
        "onnx": str(op), "nc": int(expected_nc), "channels": int(detected_channels),
        "layout": str(detected_layout), "finite": True, "outputs": output_reports,
    }
