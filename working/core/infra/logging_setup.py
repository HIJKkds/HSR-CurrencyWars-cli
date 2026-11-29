# -*- coding: utf-8 -*-
"""
core/infra/logging_setup.py - 统一的滚动文件与 CLI 日志初始化原语
"""
from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
import sys
from typing import Any, List, Optional, Union

DEFAULT_LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"


def setup_rotating_file_logging(
    log_file: Union[str, Path],
    *,
    level: int = logging.INFO,
    max_bytes: int = 2 * 1024 * 1024,
    backup_count: int = 3,
    console: bool = False,
    stream: Any = None,
    fmt: str = DEFAULT_LOG_FORMAT,
    logger_name: Optional[str] = None,
    force: bool = False,
) -> logging.Logger:
    """初始化带 RotatingFileHandler 的日志器（可选附加控制台流）。"""
    path = Path(log_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    target_logger = logging.getLogger(logger_name) if logger_name else logging.getLogger()
    if force:
        for h in list(target_logger.handlers):
            target_logger.removeHandler(h)
            try:
                h.close()
            except Exception:
                pass
    if not target_logger.handlers or force:
        formatter = logging.Formatter(fmt)
        file_handler = RotatingFileHandler(
            path,
            maxBytes=max_bytes,
            backupCount=backup_count,
            encoding="utf-8",
        )
        file_handler.setFormatter(formatter)
        target_logger.setLevel(level)
        target_logger.addHandler(file_handler)
        if console:
            sh = logging.StreamHandler(stream if stream is not None else sys.stderr)
            sh.setFormatter(formatter)
            target_logger.addHandler(sh)
    return target_logger


def setup_cli_logging(
    *,
    verbose: bool = False,
    log_file: Optional[Union[str, Path]] = None,
    stream: Any = None,
    fmt: str = DEFAULT_LOG_FORMAT,
    logger_name: Optional[str] = None,
) -> logging.Logger:
    """配置 CLI/守护进程诊断日志（默认输出至 stderr，指定 log_file 时输出至文件）。"""
    level = logging.INFO if verbose else logging.WARNING
    handlers: List[logging.Handler] = []
    if log_file:
        lp = Path(log_file)
        lp.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(str(lp), mode="a", encoding="utf-8"))
        level = logging.INFO
    else:
        handlers.append(logging.StreamHandler(stream if stream is not None else sys.stderr))

    formatter = logging.Formatter(fmt)
    for h in handlers:
        h.setFormatter(formatter)

    target_logger = logging.getLogger(logger_name) if logger_name else logging.getLogger()
    for old_h in list(target_logger.handlers):
        target_logger.removeHandler(old_h)
        try:
            old_h.close()
        except Exception:
            pass
    target_logger.setLevel(level)
    for h in handlers:
        target_logger.addHandler(h)
    return target_logger


__all__ = [
    "DEFAULT_LOG_FORMAT",
    "setup_rotating_file_logging",
    "setup_cli_logging",
]
