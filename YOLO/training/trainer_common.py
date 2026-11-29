# -*- coding: utf-8 -*-
"""
A:/YOLO/training/trainer_common.py - YOLO 训练与导出公共工具库

核心功能：
1. 15 类数据集契约硬断言：校验 data.yaml 的 nc == 15 且 names 与 yolo_runtime.CLASS_NAMES 逐字一致；
2. 几何/增强超参安全锁：强制锁定 fliplr=0.0, flipud=0.0, degrees=0.0，防止镜像破坏前后排语义；
3. 数据集缓存清理 & 跨机路径自愈：清理历史 .cache 文件并修复 train.txt/val.txt 路径；
4. 数据集类别频次统计：用于长尾补偿 × 业务关键度类别权重计算；
5. 原子安全 ONNX 导出 (atomic_export_onnx)：先导出到临时 .tmp.onnx -> ORT 校验 15 类维度与非 NaN
   -> 备份旧版为 .bak.onnx -> os.replace 原子替换，校验失败绝不触碰原权重；
6. 验证集全要素评估指标格式化打印与逐类 JSON 导出 (`reports/yolo_per_class.json`，不跳过缺失类)。
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import yaml

if TYPE_CHECKING:
    from ultralytics import YOLO

logger = logging.getLogger("TrainerCommon")

DEFAULT_YOLO_CLASS_NAMES: Dict[int, str] = {
    0: "btn_battle",
    1: "btn_refresh",
    2: "btn_buy_exp",
    3: "num_gold",
    4: "num_pop",
    5: "slot_front",
    6: "slot_bench",
    7: "slot_shop",
    8: "slot_item",
    9: "drop_mineral",
    10: "num_hp",
    11: "num_stage",
    12: "slot_partner",
    13: "btn_auto_battle",
    14: "slot_special_shop",
}

DEFAULT_DATASET_DIRNAME = "my_dataset_v15"
DEFAULT_P2_MODEL_YAML = "training/yolo11s-p2-15cls.yaml"

LOCKED_GEOMETRY_HYPERPARAMS: Dict[str, float] = {
    "fliplr": 0.0,
    "flipud": 0.0,
    "degrees": 0.0,
}

DEFAULT_SAFE_AUGMENT_HYPERPARAMS: Dict[str, Any] = {
    "mosaic": 0.2,
    "close_mosaic": 25,
    "scale": 0.25,
    "hsv_h": 0.008,
    "hsv_s": 0.25,
    "hsv_v": 0.25,
    "mixup": 0.10,
    "copy_paste": 0.12,
    "auto_augment": None,
    "erasing": 0.0,
}


def get_default_dataset_dir(yolo_root: Union[str, Path]) -> Path:
    return Path(yolo_root) / DEFAULT_DATASET_DIRNAME


def get_default_data_yaml(yolo_root: Union[str, Path]) -> Path:
    return get_default_dataset_dir(yolo_root) / "data.yaml"


def _parse_yaml_names(raw_names: Any) -> Dict[int, str]:
    parsed: Dict[int, str] = {}
    if isinstance(raw_names, Mapping):
        for k, v in raw_names.items():
            try:
                parsed[int(k)] = str(v)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"data.yaml names 包含非法类别键 {k!r}") from exc
    elif isinstance(raw_names, (list, tuple)):
        for idx, v in enumerate(raw_names):
            parsed[idx] = str(v)
    else:
        raise ValueError(f"data.yaml names 格式无效: {type(raw_names).__name__}")
    return dict(sorted(parsed.items(), key=lambda kv: kv[0]))


def validate_dataset_contract(
    data_yaml_path: Union[str, Path],
    expected_names: Mapping[int, str] = DEFAULT_YOLO_CLASS_NAMES,
) -> Dict[str, Any]:
    """强制硬断言 data.yaml 的 nc == 15 且 names 与 CLASS_NAMES 逐字一致，否则立即抛 ValueError。"""
    yp = Path(data_yaml_path)
    if not yp.is_file():
        raise FileNotFoundError(f"数据集配置文件不存在: {yp}")
    cfg = yaml.safe_load(yp.read_text(encoding="utf-8"))
    if not isinstance(cfg, Mapping):
        raise ValueError(f"data.yaml 解析失败或非映射结构: {yp}")

    expected_dict = {int(k): str(v) for k, v in sorted(expected_names.items())}
    expected_nc = len(expected_dict)
    raw_nc = cfg.get("nc")
    if raw_nc is None and isinstance(cfg.get("names"), (Mapping, list, tuple)):
        actual_nc = len(cfg["names"])
    else:
        try:
            actual_nc = int(raw_nc)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"data.yaml 缺少合法 nc 字段 ({yp}): {raw_nc!r}") from exc

    if actual_nc != expected_nc:
        raise ValueError(
            f"[契约拦截] 数据集类别数 nc={actual_nc} != 期望 {expected_nc} ({yp})！"
            "禁止用旧 10 类数据集覆盖 15 类生产模型。"
        )

    actual_names = _parse_yaml_names(cfg.get("names"))
    if actual_names != expected_dict:
        diffs = []
        for cid in sorted(set(expected_dict) | set(actual_names)):
            ev = expected_dict.get(cid)
            av = actual_names.get(cid)
            if ev != av:
                diffs.append(f"id={cid}: actual={av!r} vs expected={ev!r}")
        raise ValueError(
            f"[契约拦截] data.yaml 类别名称/顺序与 CLASS_NAMES 不一致 ({yp}): " + "; ".join(diffs[:6])
        )

    return dict(cfg)


def validate_train_hyperparams(train_kwargs: Mapping[str, Any]) -> None:
    """强制校验不可破坏棋盘前后排站位语义的几何锁定参数。"""
    for key, locked_val in LOCKED_GEOMETRY_HYPERPARAMS.items():
        if key not in train_kwargs:
            raise ValueError(f"[超参拦截] 训练参数缺少必须锁定的字段 {key}={locked_val}")
        actual = float(train_kwargs[key])
        if abs(actual - locked_val) > 1e-9:
            raise ValueError(
                f"[超参拦截] 严禁启用 {key}={actual} (必须锁定为 {locked_val})，"
                "否则会破坏前后排/左右槽位语义！"
            )


def parse_imgsz_spec(
    spec: Union[int, str, Sequence[int], None],
    default: Union[int, Tuple[int, int]] = 1280,
) -> Union[int, Tuple[int, int]]:
    """解析尺寸规格 (如 1280, '1280x736', '1024x576', (736, 1280)) 为 int 或 (H, W) 元组。"""
    if spec is None or spec == "":
        return default
    if isinstance(spec, int):
        return max(32, int(spec))
    if isinstance(spec, (list, tuple)):
        if len(spec) == 1:
            return max(32, int(spec[0]))
        if len(spec) >= 2:
            return (max(32, int(spec[0])), max(32, int(spec[1])))
    text = str(spec).strip().lower().replace("×", "x").replace(",", "x")
    if "x" in text:
        parts = [p.strip() for p in text.split("x") if p.strip()]
        if len(parts) != 2:
            raise ValueError(f"非法尺寸格式: {spec!r}")
        a, b = int(parts[0]), int(parts[1])
        # 常见横屏 WxH 字符串如 '1280x736' / '1024x576' 自动规范为 Ultralytics 所需的 (H, W)
        if a > b:
            return (b, a)
        return (a, b)
    return max(32, int(text))


def clean_dataset_caches(dataset_dir: Union[str, Path]) -> List[str]:
    """清理数据集目录中的全部 Ultralytics 标签缓存文件 (*.cache)。"""
    d_path = Path(dataset_dir)
    if not d_path.exists():
        return []
    cleaned: List[str] = []
    for cache_f in d_path.rglob("*.cache"):
        try:
            if cache_f.is_file():
                cache_f.unlink()
                cleaned.append(cache_f.name)
                logger.info(f"已清理历史标签缓存文件: {cache_f}")
        except Exception as exc:
            logger.warning(f"清理缓存文件异常 [{cache_f}]: {exc}")
    return cleaned


def resolve_and_verify_dataset(dataset_dir: Union[str, Path]) -> Dict[str, Any]:
    """解析并校验 train.txt 与 val.txt，具备异机旧绝对路径自动回退自愈能力。"""
    d_path = Path(dataset_dir)
    train_txt = d_path / "train.txt"
    val_txt = d_path / "val.txt"
    images_dir = d_path / "images"

    local_image_map: Dict[str, str] = {}
    if images_dir.is_dir():
        for entry in os.scandir(images_dir):
            if entry.is_file():
                local_image_map[entry.name] = os.path.abspath(entry.path)

    res: Dict[str, Any] = {
        "train_count": 0,
        "val_count": 0,
        "train_paths": [],
        "val_paths": [],
        "repaired": False,
    }

    for split, txt_path in [("train", train_txt), ("val", val_txt)]:
        if not txt_path.exists():
            logger.warning(f"数据集划分索引文件不存在: {txt_path}")
            continue

        raw_lines = [l.strip() for l in txt_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        resolved_lines: List[str] = []
        needs_rewrite = False
        missing_count = 0

        for line in raw_lines:
            if os.path.exists(line):
                resolved_lines.append(os.path.abspath(line))
            else:
                filename = line.replace("\\", "/").rsplit("/", 1)[-1]
                fallback_resolved = local_image_map.get(filename)
                if fallback_resolved is not None:
                    resolved_lines.append(fallback_resolved)
                    needs_rewrite = True
                else:
                    rel_candidate = d_path / line
                    if rel_candidate.exists():
                        resolved_lines.append(str(rel_candidate.resolve()))
                        needs_rewrite = True
                    else:
                        missing_count += 1
                        logger.warning(f"样本图片在当前磁盘完全缺失: {line}")

        if needs_rewrite and missing_count == 0 and len(resolved_lines) == len(raw_lines):
            try:
                txt_path.write_text("\n".join(resolved_lines) + "\n", encoding="utf-8")
                logger.info(f"[{split}.txt] 跨机路径已成功自愈重写: {len(resolved_lines)} 条有效路径。")
                res["repaired"] = True
            except Exception as exc:
                logger.error(f"自愈重写 {txt_path} 失败: {exc}")
        elif needs_rewrite and missing_count > 0:
            logger.warning(f"[{split}.txt] 存在 {missing_count} 条磁盘缺失样本，跳过重写以避免破坏性截断索引。")

        res[f"{split}_count"] = len(resolved_lines)
        res[f"{split}_paths"] = resolved_lines

    return res


def _image_to_label_path(image_path: Path) -> Path:
    parts = list(image_path.parts)
    for idx in range(len(parts) - 1, -1, -1):
        if parts[idx] == "images":
            parts[idx] = "labels"
            return Path(*parts).with_suffix(".txt")
    return image_path.with_suffix(".txt")


def compute_dataset_class_frequencies(
    dataset_or_data_cfg: Union[str, Path, Dict[str, Any]],
    nc: Optional[int] = None,
) -> Dict[int, int]:
    """统计训练集标注文件 (.txt) 中各类别出现频次，供长尾逆平方根补偿权重计算。"""
    counts: Dict[int, int] = {}
    if isinstance(dataset_or_data_cfg, dict):
        if nc is None and dataset_or_data_cfg.get("nc") is not None:
            try:
                nc = int(dataset_or_data_cfg["nc"])
            except (TypeError, ValueError):
                pass
        base = dataset_or_data_cfg.get("path")
        train_entry = dataset_or_data_cfg.get("train")
        dataset_dir: Optional[Path] = Path(base) if base else None
        if dataset_dir is None and isinstance(train_entry, str) and train_entry:
            t_path = Path(train_entry)
            dataset_dir = t_path.parent
    else:
        dataset_dir = Path(dataset_or_data_cfg)

    if nc is not None and nc > 0:
        for cid in range(nc):
            counts[cid] = 0

    if dataset_dir is None or not dataset_dir.exists():
        return counts

    label_files: List[Path] = []
    train_txt = dataset_dir / "train.txt"
    if train_txt.is_file():
        for raw_line in train_txt.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            img_p = Path(line)
            if not img_p.exists():
                img_p = dataset_dir / "images" / line.replace("\\", "/").rsplit("/", 1)[-1]
            lbl_p = _image_to_label_path(img_p)
            if not lbl_p.is_file():
                lbl_p = dataset_dir / "labels" / f"{img_p.stem}.txt"
            if lbl_p.is_file():
                label_files.append(lbl_p)
    else:
        labels_dir = dataset_dir / "labels"
        if labels_dir.is_dir():
            label_files = sorted(labels_dir.rglob("*.txt"))

    for lbl_p in label_files:
        try:
            for row in lbl_p.read_text(encoding="utf-8", errors="ignore").splitlines():
                toks = row.strip().split()
                if not toks:
                    continue
                cid = int(float(toks[0]))
                if cid >= 0 and (nc is None or cid < nc):
                    counts[cid] = counts.get(cid, 0) + 1
        except Exception:
            continue
    return counts


def backup_weights(
    weights_dir: Union[str, Path],
    target_backup_name: Optional[str] = None
) -> Optional[Path]:
    """将生产最优模型 best.pt 安全备份至 weights/backups/ 归档子目录。"""
    w_dir = Path(weights_dir)
    best_pt = w_dir / "best.pt"
    if not best_pt.exists():
        logger.info(f"未检测到生产模型 {best_pt}，跳过备份。")
        return None

    backups_dir = w_dir / "backups"
    backups_dir.mkdir(parents=True, exist_ok=True)

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    timestamped_backup = backups_dir / f"best_backup_{timestamp}.pt"
    shutil.copy2(str(best_pt), str(timestamped_backup))
    logger.info(f"生产模型已按时间戳归档至: {timestamped_backup}")

    if target_backup_name:
        named_backup = backups_dir / target_backup_name
        if not named_backup.exists():
            shutil.copy2(str(timestamped_backup), str(named_backup))
            logger.info(f"生产模型已同步保存阶段性备份: {named_backup}")

    return timestamped_backup


def verify_onnx_model(
    onnx_path: Union[str, Path],
    *,
    expected_nc: int = 15,
    imgsz: Union[int, Tuple[int, int]] = (736, 1280),
) -> Dict[str, Any]:
    """使用 ONNX Runtime 校验导出模型：确保输出张量确为 4+expected_nc 维且无 NaN/Inf。"""
    import onnxruntime as ort

    p = Path(onnx_path)
    if not p.is_file() or p.stat().st_size <= 0:
        raise ValueError(f"ONNX 文件不存在或为空: {p}")

    sess = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
    inputs = sess.get_inputs()
    if not inputs:
        raise ValueError(f"ONNX 模型缺少输入张量: {p}")
    inp = inputs[0]
    inp_type = str(getattr(inp, "type", "") or "").lower()
    dtype = np.float16 if "float16" in inp_type else np.float32

    if isinstance(imgsz, (tuple, list)):
        h, w = int(imgsz[0]), int(imgsz[1])
    else:
        h = w = int(imgsz)

    sh = list(getattr(inp, "shape", []) or [])
    if len(sh) >= 4:
        if isinstance(sh[2], int) and sh[2] > 0:
            h = int(sh[2])
        if isinstance(sh[3], int) and sh[3] > 0:
            w = int(sh[3])

    dummy = np.zeros((1, 3, h, w), dtype=dtype)
    raw_outputs = sess.run(None, {inp.name: dummy})
    if not raw_outputs:
        raise ValueError(f"ONNX 模型未返回任何输出: {p}")
    out = np.asarray(raw_outputs[0])
    if out.ndim != 3:
        raise ValueError(f"ONNX 输出维度异常 (期望 3D，实际 {out.ndim}D shape={out.shape}): {p}")

    expected_channels = 4 + int(expected_nc)
    if out.shape[1] != expected_channels and out.shape[2] != expected_channels:
        raise ValueError(
            f"ONNX 输出通道数不匹配 (期望 4+{expected_nc}={expected_channels}，实际 shape={out.shape}): {p}"
        )
    if not np.isfinite(out).all():
        raise ValueError(f"ONNX 前向输出包含 NaN 或 Inf: {p}")

    return {
        "onnx_path": str(p),
        "input_shape": [1, 3, h, w],
        "output_shape": [int(x) for x in out.shape],
        "dtype": str(np.dtype(dtype)),
        "nc": int(expected_nc),
    }


def atomic_export_onnx(
    model_or_weights: Union["YOLO", str, Path],
    target_onnx_path: Union[str, Path],
    *,
    imgsz: Union[int, Tuple[int, int]] = (736, 1280),
    dynamic: bool = False,
    simplify: bool = True,
    half: bool = False,
    expected_nc: int = 15,
    backup_dir: Optional[Union[str, Path]] = None,
    _export_fn: Optional[Callable[[Path, Dict[str, Any]], Union[str, Path]]] = None,
) -> Path:
    """原子安全导出 ONNX：临时目录导出 -> .tmp.onnx -> ORT 15类+非NaN 校验 -> 备份 .bak.onnx -> os.replace。"""
    target_p = Path(target_onnx_path)
    target_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_onnx = target_p.with_name(f"{target_p.stem}.tmp.onnx")
    if tmp_onnx.exists():
        tmp_onnx.unlink()

    export_imgsz: Any = list(imgsz) if isinstance(imgsz, (tuple, list)) else int(imgsz)
    export_args: Dict[str, Any] = {
        "format": "onnx",
        "imgsz": export_imgsz,
        "dynamic": bool(dynamic),
        "simplify": bool(simplify),
    }
    if half:
        export_args["half"] = True

    try:
        with tempfile.TemporaryDirectory(prefix="yolo_onnx_export_") as td:
            td_path = Path(td)
            if _export_fn is not None:
                exported_raw = Path(_export_fn(td_path, dict(export_args)))
            else:
                if isinstance(model_or_weights, (str, Path)):
                    src_pt = Path(model_or_weights)
                    if not src_pt.is_file():
                        raise FileNotFoundError(f"待导出权重不存在: {src_pt}")
                    # 复制到临时目录再导出，防止 Ultralytics 原地覆写原目录下的 best.onnx
                    staged_pt = td_path / src_pt.name
                    shutil.copy2(str(src_pt), str(staged_pt))
                    from ultralytics import YOLO
                    model = YOLO(str(staged_pt))
                    exported_raw = Path(str(model.export(**export_args)))
                else:
                    staged_pt = td_path / "staged_model.pt"
                    model_or_weights.save(str(staged_pt))
                    from ultralytics import YOLO
                    staged_model = YOLO(str(staged_pt))
                    exported_raw = Path(str(staged_model.export(**export_args)))

            if not exported_raw.is_file():
                raise FileNotFoundError(f"导出未生成 ONNX 文件: {exported_raw}")
            shutil.copy2(str(exported_raw), str(tmp_onnx))

        verify_info = verify_onnx_model(tmp_onnx, expected_nc=expected_nc, imgsz=imgsz)
        logger.info(
            "ONNX 临时校验通过: output=%s, nc=%s, dtype=%s",
            verify_info["output_shape"],
            verify_info["nc"],
            verify_info["dtype"],
        )

        if target_p.exists():
            bak_onnx = target_p.with_name(f"{target_p.stem}.bak.onnx")
            shutil.copy2(str(target_p), str(bak_onnx))
            if backup_dir is not None:
                b_dir = Path(backup_dir)
                b_dir.mkdir(parents=True, exist_ok=True)
                ts = time.strftime("%Y%m%d_%H%M%S")
                shutil.copy2(str(target_p), str(b_dir / f"{target_p.stem}_backup_{ts}.onnx"))

        os.replace(str(tmp_onnx), str(target_p))
        logger.info(f"ONNX 原子导出完成: {target_p}")
        return target_p
    except Exception:
        if tmp_onnx.exists():
            try:
                tmp_onnx.unlink()
            except OSError:
                pass
        raise


def promote_weights_to_prod(
    candidate_pt: Union[str, Path],
    prod_weights_dir: Union[str, Path],
    *,
    imgsz: Union[int, Tuple[int, int]] = (736, 1280),
    dynamic: bool = False,
    simplify: bool = True,
    half: bool = False,
    expected_nc: int = 15,
) -> Dict[str, Path]:
    """显式晋升候选权重至生产目录：先原子导出并验证 best.onnx，再原子备份并替换 best.pt。"""
    cand_pt = Path(candidate_pt)
    if not cand_pt.is_file():
        raise FileNotFoundError(f"候选权重不存在: {cand_pt}")
    prod_dir = Path(prod_weights_dir)
    prod_dir.mkdir(parents=True, exist_ok=True)
    backups_dir = prod_dir / "backups"
    backups_dir.mkdir(parents=True, exist_ok=True)

    prod_onnx = prod_dir / "best.onnx"
    prod_pt = prod_dir / "best.pt"

    # 先原子导出并校验 ONNX；若失败则在触碰 best.pt 之前抛错中止
    atomic_export_onnx(
        cand_pt,
        prod_onnx,
        imgsz=imgsz,
        dynamic=dynamic,
        simplify=simplify,
        half=half,
        expected_nc=expected_nc,
        backup_dir=backups_dir,
    )

    if prod_pt.exists():
        backup_weights(prod_dir, target_backup_name="best_before_promote.pt")
        shutil.copy2(str(prod_pt), str(prod_dir / "best.bak.pt"))
    tmp_pt = prod_dir / "best.tmp.pt"
    shutil.copy2(str(cand_pt), str(tmp_pt))
    os.replace(str(tmp_pt), str(prod_pt))
    return {"pt": prod_pt, "onnx": prod_onnx}


def export_onnx(
    model_or_weights: Union["YOLO", str, Path],
    imgsz: Union[int, Tuple[int, int]] = 960,
    dynamic: bool = True,
    simplify: bool = True,
    half: bool = False,
    target_onnx_path: Optional[Union[str, Path]] = None,
    expected_nc: int = 15,
) -> str:
    """将 YOLO 模型安全导出为标准化端侧 ONNX 模型（内部走 atomic_export_onnx）。"""
    if target_onnx_path is not None:
        out_p = Path(target_onnx_path)
    elif isinstance(model_or_weights, (str, Path)):
        out_p = Path(model_or_weights).with_suffix(".onnx")
    else:
        out_p = Path("best.onnx")
    exported = atomic_export_onnx(
        model_or_weights,
        out_p,
        imgsz=imgsz,
        dynamic=dynamic,
        simplify=simplify,
        half=half,
        expected_nc=expected_nc,
    )
    return str(exported)


def _normalize_class_names(
    class_names: Optional[Union[Dict[Any, str], Sequence[str]]],
    ap_class_index: Sequence[int],
) -> Dict[int, str]:
    normalized: Dict[int, str] = {}
    if isinstance(class_names, dict):
        for k, v in class_names.items():
            try:
                normalized[int(k)] = str(v)
            except (TypeError, ValueError):
                continue
    elif isinstance(class_names, (list, tuple)):
        for cid, v in enumerate(class_names):
            normalized[cid] = str(v)
    for cid_raw in ap_class_index:
        cid = int(cid_raw)
        if cid not in normalized:
            normalized[cid] = DEFAULT_YOLO_CLASS_NAMES.get(cid, f"class_{cid}")
    if not normalized:
        normalized = dict(DEFAULT_YOLO_CLASS_NAMES)
    return dict(sorted(normalized.items(), key=lambda kv: kv[0]))


def build_per_class_metrics_report(
    val_metrics: Any,
    class_names: Optional[Union[Dict[Any, str], Sequence[str]]] = None,
) -> Dict[str, Any]:
    """构建完整逐类 P/R/mAP50/mAP50-95 报告结构（不跳过 ap_class_index 中缺失的类别）。"""
    box = getattr(val_metrics, "box", val_metrics)
    ap_idx_raw = getattr(box, "ap_class_index", None)
    ap_idx = [int(c) for c in ap_idx_raw] if ap_idx_raw is not None else []
    p_raw = getattr(box, "p", None)
    r_raw = getattr(box, "r", None)
    ap50_raw = getattr(box, "ap50", None)
    ap_raw = getattr(box, "ap", None)
    p_arr = list(p_raw) if p_raw is not None else []
    r_arr = list(r_raw) if r_raw is not None else []
    ap50_arr = list(ap50_raw) if ap50_raw is not None else []
    ap_arr = list(ap_raw) if ap_raw is not None else []

    names_map = _normalize_class_names(class_names, ap_idx)
    idx_pos = {cid: pos for pos, cid in enumerate(ap_idx)}

    per_class: List[Dict[str, Any]] = []
    missing_classes: List[str] = []
    for cid, cname in names_map.items():
        if cid in idx_pos:
            pos = idx_pos[cid]
            p_val = float(p_arr[pos]) if pos < len(p_arr) else 0.0
            r_val = float(r_arr[pos]) if pos < len(r_arr) else 0.0
            m50_val = float(ap50_arr[pos]) if pos < len(ap50_arr) else 0.0
            m_val = float(ap_arr[pos]) if pos < len(ap_arr) else 0.0
            present = True
        else:
            p_val = 0.0
            r_val = 0.0
            m50_val = 0.0
            m_val = 0.0
            present = False
            missing_classes.append(cname)
        per_class.append({
            "class_id": int(cid),
            "class_name": cname,
            "present_in_val": present,
            "precision": round(p_val, 6),
            "recall": round(r_val, 6),
            "map50": round(m50_val, 6),
            "map50_95": round(m_val, 6),
        })

    overall = {
        "precision": round(float(getattr(box, "mp", 0.0) or 0.0), 6),
        "recall": round(float(getattr(box, "mr", 0.0) or 0.0), 6),
        "map50": round(float(getattr(box, "map50", 0.0) or 0.0), 6),
        "map50_95": round(float(getattr(box, "map", 0.0) or 0.0), 6),
    }
    speed = getattr(val_metrics, "speed", None)
    if isinstance(speed, dict) and "inference" in speed:
        overall["inference_ms"] = round(float(speed["inference"]), 4)

    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "num_classes": len(names_map),
        "present_classes_count": len(names_map) - len(missing_classes),
        "missing_classes": missing_classes,
        "overall": overall,
        "per_class": per_class,
    }


def export_per_class_metrics(
    val_metrics: Any,
    class_names: Optional[Union[Dict[Any, str], Sequence[str]]] = None,
    output_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """将逐类 P/R/mAP50 评估结果导出至 reports/yolo_per_class.json（原子写盘）。"""
    report = build_per_class_metrics_report(val_metrics, class_names=class_names)
    out_p = Path(output_path) if output_path is not None else (Path(__file__).resolve().parents[1] / "reports" / "yolo_per_class.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_suffix(out_p.suffix + ".tmp")
    tmp_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(str(tmp_p), str(out_p))
    logger.info(f"逐类评估报告已导出至: {out_p} (共 {report['num_classes']} 类, 缺失类={len(report['missing_classes'])})")
    return report


def print_val_metrics(
    val_metrics: Any,
    class_names: Optional[Union[Dict[Any, str], Sequence[str]]] = None,
    report_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """美化打印 Ultralytics YOLO 验证集评估指标汇总报告（不跳过缺失类），可选同步落盘 JSON。"""
    print("\n" + "=" * 75)
    print("                      YOLO 验证集详细性能评测汇总")
    print("=" * 75)
    report: Dict[str, Any] = {}
    try:
        report = build_per_class_metrics_report(val_metrics, class_names=class_names)
        ov = report["overall"]
        print("【整体指标 (Overall Metrics)】")
        print(f"  - Precision (精准率):  {ov['precision']:.4f}")
        print(f"  - Recall    (召回率):  {ov['recall']:.4f}")
        print(f"  - mAP@0.5:             {ov['map50']:.4f}")
        print(f"  - mAP@0.5:0.95:        {ov['map50_95']:.4f}")
        if "inference_ms" in ov:
            print(f"  - 推理延迟:            {ov['inference_ms']:.2f} ms / 图像")

        print("\n【各类别详细指标 (Per-Class Performance)】")
        print(f" {'ID':<3} | {'类别名称 (Class)':<18} | {'Precision':<9} | {'Recall':<9} | {'mAP50':<9} | {'mAP50-95':<9} | {'状态'}")
        print("-" * 82)
        for row in report["per_class"]:
            status = "OK" if row["present_in_val"] else "MISSING"
            print(
                f" {row['class_id']:<3} | {row['class_name']:<18} | "
                f"{row['precision']:<9.4f} | {row['recall']:<9.4f} | "
                f"{row['map50']:<9.4f} | {row['map50_95']:<9.4f} | {status}"
            )
        if report_path is not None:
            export_per_class_metrics(val_metrics, class_names=class_names, output_path=report_path)
    except Exception as exc:
        print(f"[-] 打印评测指标异常: {exc}")
    print("=" * 75 + "\n")
    return report


def find_base_weights(yolo_root: Union[str, Path]) -> Path:
    """按规范顺序查找官方或已有预训练基底模型。"""
    root = Path(yolo_root)
    candidates = [
        root / "weights" / "yolo11s.pt",
        root / "weights" / "yolo11n.pt",
        root / "yolo11s.pt",
        root / "yolo11n.pt",
    ]
    for c in candidates:
        if c.exists():
            return c
    return candidates[0]
