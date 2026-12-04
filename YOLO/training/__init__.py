# -*- coding: utf-8 -*-
"""A:/YOLO/training - YOLO 基础模型重训、微调、加权惩罚与端侧导出模块。"""
from training.trainer_common import (
    DEFAULT_DATASET_DIRNAME,
    DEFAULT_P2_MODEL_YAML,
    DEFAULT_SAFE_AUGMENT_HYPERPARAMS,
    DEFAULT_YOLO_CLASS_NAMES,
    LOCKED_GEOMETRY_HYPERPARAMS,
    atomic_export_onnx,
    backup_weights,
    build_per_class_metrics_report,
    clean_dataset_caches,
    compute_dataset_class_frequencies,
    export_onnx,
    export_per_class_metrics,
    find_base_weights,
    get_default_data_yaml,
    get_default_dataset_dir,
    parse_imgsz_spec,
    print_val_metrics,
    promote_weights_to_prod,
    resolve_and_verify_dataset,
    validate_dataset_contract,
    validate_train_hyperparams,
    verify_onnx_model,
)

__all__ = [
    "DEFAULT_DATASET_DIRNAME", "DEFAULT_P2_MODEL_YAML", "DEFAULT_SAFE_AUGMENT_HYPERPARAMS",
    "DEFAULT_YOLO_CLASS_NAMES", "LOCKED_GEOMETRY_HYPERPARAMS", "atomic_export_onnx", "backup_weights",
    "build_per_class_metrics_report", "clean_dataset_caches", "compute_dataset_class_frequencies",
    "export_onnx", "export_per_class_metrics", "find_base_weights", "get_default_data_yaml",
    "get_default_dataset_dir", "parse_imgsz_spec", "print_val_metrics", "promote_weights_to_prod",
    "resolve_and_verify_dataset", "validate_dataset_contract", "validate_train_hyperparams",
    "verify_onnx_model",
]
