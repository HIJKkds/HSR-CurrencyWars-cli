# -*- coding: utf-8 -*-
"""
core/infra/atomic_io.py - 全仓统一的原子写盘 (tmp + flush + fsync + os.replace) 与安全 JSON/YAML 读盘原语
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Optional, Union

import yaml

logger = logging.getLogger("AtomicIO")


def atomic_write_text(
    file_path: Union[str, Path],
    text: str,
    *,
    backup: bool = False,
    encoding: str = "utf-8",
    newline: Optional[str] = "\n",
    fsync: bool = True,
) -> Path:
    """同目录临时文件 + flush + fsync + os.replace 原子写入文本文件，可选保留 .bak 备份。"""
    target = Path(file_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    if backup and target.exists():
        bak = Path(str(target) + ".bak")
        try:
            shutil.copy2(target, bak)
        except Exception as exc:
            logger.warning("备份文件失败 (%s): %s", bak, exc)

    tmp = target.parent / f"{target.name}.tmp_{os.getpid()}_{threading.get_ident()}_{time.time_ns()}"
    try:
        with open(tmp, "w", encoding=encoding, newline=newline) as fp:
            fp.write(text)
            fp.flush()
            if fsync:
                os.fsync(fp.fileno())
        os.replace(tmp, target)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    return target


def atomic_write_json(
    file_path: Union[str, Path],
    data: Any,
    *,
    indent: Optional[int] = 2,
    ensure_ascii: bool = False,
    trailing_newline: bool = False,
    backup: bool = False,
    fsync: bool = True,
) -> Path:
    """序列化 JSON 并原子写盘。"""
    text = json.dumps(data, ensure_ascii=ensure_ascii, indent=indent)
    if trailing_newline:
        text += "\n"
    return atomic_write_text(
        file_path,
        text,
        backup=backup,
        fsync=fsync,
    )


def atomic_write_yaml(
    file_path: Union[str, Path],
    data: Any,
    *,
    backup: bool = False,
    fsync: bool = True,
) -> Path:
    """序列化 YAML，回读自检后原子写盘。"""
    text = yaml.safe_dump(
        data,
        allow_unicode=True,
        sort_keys=False,
        default_flow_style=False,
    )
    yaml.safe_load(text)
    return atomic_write_text(
        file_path,
        text,
        backup=backup,
        fsync=fsync,
    )


def read_json_safe(
    file_path: Union[str, Path],
    default: Any = None,
    *,
    warn_on_error: bool = True,
) -> Any:
    """安全读取 JSON 文件，不存在或解析失败时返回 default。"""
    target = Path(file_path)
    if not target.exists():
        return default
    try:
        return json.loads(target.read_text(encoding="utf-8"))
    except Exception as exc:
        if warn_on_error:
            logger.warning("读取 JSON 失败 (%s): %s", target, exc)
        return default


def read_yaml_safe(
    file_path: Union[str, Path],
    default: Any = None,
    *,
    warn_on_error: bool = True,
) -> Any:
    """安全读取 YAML 文件，不存在或解析失败时返回 default。"""
    target = Path(file_path)
    if not target.exists():
        return default
    try:
        loaded = yaml.safe_load(target.read_text(encoding="utf-8"))
        return loaded if loaded is not None else default
    except Exception as exc:
        if warn_on_error:
            logger.warning("读取 YAML 失败 (%s): %s", target, exc)
        return default


__all__ = [
    "atomic_write_text",
    "atomic_write_json",
    "atomic_write_yaml",
    "read_json_safe",
    "read_yaml_safe",
]
