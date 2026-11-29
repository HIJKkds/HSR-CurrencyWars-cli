# -*- coding: utf-8 -*-
"""配置路径与坐标换算（F15l / F15h）：不依赖真实窗口。"""
from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock


class TestConfigPaths(unittest.TestCase):
    def test_env_override_and_properties(self):
        from core.infra.config import SystemConfig

        with tempfile.TemporaryDirectory() as tmpdir:
            env = {"SR_DATA_DIR": tmpdir, "SR_CAPTURES_DIR": tmpdir, "SR_YOLO_HOME": tmpdir}
            with mock.patch.dict(os.environ, env):
                cfg = SystemConfig()
                self.assertEqual(cfg.data_dir, Path(tmpdir).resolve())
                self.assertEqual(cfg.captures_dir, Path(tmpdir).resolve())
                self.assertEqual(cfg.yolo_home, Path(tmpdir).resolve())
                # cached_property：重复访问返回同一对象
                self.assertIs(cfg.project_root, cfg.project_root)
                self.assertIs(cfg.data_dir, cfg.data_dir)

    def test_default_paths_resolve(self):
        from core.infra.config import SystemConfig, get_data_dir, get_project_root

        cfg = SystemConfig()
        self.assertTrue(cfg.project_root.is_dir())
        self.assertTrue(Path(get_project_root()).is_dir())
        self.assertTrue(Path(get_data_dir()).is_dir())
        self.assertEqual(cfg.yolo_weights.name, "best.pt")

    def test_module_level_constants(self):
        import core.infra.config as config_mod

        for name in ("PROJECT_ROOT", "YOLO_HOME", "DATA_DIR", "CAPTURES_DIR", "GALLERY_DIR", "VENV_PYTHON"):
            with self.subTest(name=name):
                self.assertTrue(hasattr(config_mod, name))


class TestGeometryTransform(unittest.TestCase):
    def setUp(self) -> None:
        from core.infra.geometry import WindowGeometry
        # 窗口 800x600，客户区 800x560，客户区原点 (100, 90)
        self.geom = WindowGeometry(
            hwnd=1,
            win_rect=(100, 50, 900, 650),
            cli_rect=(0, 0, 800, 560),
            client_origin=(100, 90),
            desktop_size=(1920, 1080),
        )

    def test_client_area_scaling(self):
        from core.infra.geometry import CoordinateTransformer
        # 捕获尺寸 = 客户区尺寸 → 走客户区映射
        self.assertEqual(
            CoordinateTransformer._to_screen(self.geom, 10, 20, cap_w=800, cap_h=560),
            (110, 110),
        )

    def test_window_framed_scaling(self):
        from core.infra.geometry import CoordinateTransformer
        # 捕获尺寸 = 窗口尺寸（含标题栏）→ 走窗口映射
        self.assertEqual(
            CoordinateTransformer._to_screen(self.geom, 10, 20, cap_w=800, cap_h=600),
            (110, 70),
        )

    def test_no_capture_size_falls_back_to_window(self):
        from core.infra.geometry import CoordinateTransformer
        self.assertEqual(CoordinateTransformer._to_screen(self.geom, 10, 20), (110, 70))

    def test_box_transform_is_normalized(self):
        from core.infra.geometry import CoordinateTransformer
        box = CoordinateTransformer._to_screen(self.geom, 0, 0, cap_w=800, cap_h=560)
        self.assertEqual(box, (100, 90))


if __name__ == "__main__":
    unittest.main()
