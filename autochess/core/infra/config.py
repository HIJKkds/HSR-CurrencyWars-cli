# -*- coding: utf-8 -*-
"""
core/config.py - 统一系统路径自适应配置与环境解耦中枢

支持特性：
1. 路径自动探测：基于 __file__ 自动向上推导项目根目录 (autochess) 与兄弟 YOLO 目录；
2. 环境变量高优先级覆盖：
   - SR_YOLO_HOME: 自定义 YOLO 仓库根目录
   - SR_YOLO_WEIGHTS: 自定义 YOLO 模型权重文件路径 (.pt)
   - SR_PROJECT_ROOT: 自定义当前工作项目根目录
   - SR_DATA_DIR: 自定义业务数据目录
   - SR_CAPTURES_DIR: 自定义截图与识别会话保存目录
   - SR_GALLERY_DIR: 自定义细粒度度量检索图库目录
   - SR_VENV_PYTHON: 自定义专用 Python 解释器路径
3. 动态属性访问与热重载支持，杜绝硬编码绝对路径。
"""

import os
import sys
from functools import cached_property
from pathlib import Path
from typing import Optional


class SystemConfig:
    """系统全局路径与环境自适应配置管理器"""

    def __init__(self, base_file: Optional[str] = None):
        self._base_file = base_file or __file__

    @staticmethod
    def _env_path(var_name: str, default: Path) -> Path:
        val = os.environ.get(var_name)
        return Path(val).resolve() if val else default.resolve()

    @cached_property
    def project_root(self) -> Path:
        r"""获取当前项目根目录 (A:\StarRailAutoChess\autochess 或当前项目所在路径)"""
        if "SR_PROJECT_ROOT" in os.environ:
            return Path(os.environ["SR_PROJECT_ROOT"]).resolve()
        base = Path(self._base_file).resolve()
        for candidate in (base.parents[2], base.parent.parent):
            if (candidate / "core").is_dir() or (candidate / "data").is_dir():
                return candidate
        return base.parents[2]

    @cached_property
    def yolo_home(self) -> Path:
        r"""获取 YOLO 目录：环境变量 > 兄弟同级目录 (../YOLO) > 仓库根目录推导兜底"""
        if "SR_YOLO_HOME" in os.environ:
            return Path(os.environ["SR_YOLO_HOME"]).resolve()
        sibling_yolo = self.project_root.parent / "YOLO"
        if sibling_yolo.is_dir():
            return sibling_yolo.resolve()
        fallback_yolo = Path(self._base_file).resolve().parents[3] / "YOLO"
        if fallback_yolo.is_dir():
            return fallback_yolo.resolve()
        return sibling_yolo.resolve()

    @cached_property
    def yolo_weights(self) -> Path:
        """获取 YOLO 模型权重文件路径：环境变量 > runs/my_model/weights/best.pt"""
        return self._env_path("SR_YOLO_WEIGHTS", self.yolo_home / "runs" / "my_model" / "weights" / "best.pt")

    @cached_property
    def data_dir(self) -> Path:
        """获取数据资产目录 (data)"""
        return self._env_path("SR_DATA_DIR", self.project_root / "data")

    @cached_property
    def captures_dir(self) -> Path:
        """获取截图与预览输出目录 (captures)"""
        return self._env_path("SR_CAPTURES_DIR", self.project_root / "captures")

    @cached_property
    def gallery_dir(self) -> Path:
        """获取细粒度检索特征图库目录 (deep_metric/gallery)"""
        return self._env_path("SR_GALLERY_DIR", self.yolo_home / "deep_metric" / "gallery")

    @cached_property
    def venv_python(self) -> Path:
        """获取专用 Python 解释器路径"""
        if "SR_VENV_PYTHON" in os.environ:
            return Path(os.environ["SR_VENV_PYTHON"]).resolve()
        candidate = self.yolo_home / ".venv" / "Scripts" / "python.exe"
        return candidate.resolve() if candidate.exists() else Path(sys.executable).resolve()

    def ensure_environment(self) -> None:
        """确保项目根目录位于 sys.path 前列，外部 YOLO 根目录追加在末尾，防止同名包遮蔽"""
        proj_str = str(self.project_root)
        yolo_str = str(self.yolo_home)
        if proj_str not in sys.path:
            sys.path.insert(0, proj_str)
        if yolo_str not in sys.path:
            sys.path.append(yolo_str)


# 全局配置单例
config = SystemConfig()
config.ensure_environment()


def get_project_root() -> Path:
    """获取项目根目录"""
    return config.project_root


def get_yolo_home() -> Path:
    """获取 YOLO 仓库根目录"""
    return config.yolo_home


def get_yolo_weights() -> Path:
    """获取 YOLO 权重文件路径"""
    return config.yolo_weights


def get_data_dir() -> Path:
    """获取数据目录"""
    return config.data_dir


def get_captures_dir() -> Path:
    """获取截图输出目录"""
    return config.captures_dir


def get_gallery_dir() -> Path:
    """获取细粒度检索图库目录"""
    return config.gallery_dir


def get_venv_python() -> Path:
    """获取虚拟环境 Python 解释器路径"""
    return config.venv_python


PROJECT_ROOT = config.project_root
YOLO_HOME = config.yolo_home
YOLO_WEIGHTS = config.yolo_weights
DATA_DIR = config.data_dir
CAPTURES_DIR = config.captures_dir
GALLERY_DIR = config.gallery_dir
VENV_PYTHON = config.venv_python
