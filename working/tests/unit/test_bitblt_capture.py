# -*- coding: utf-8 -*-
"""Win32 BitBlt 备选截屏方式与 GUI 切换逻辑单元测试。"""
from __future__ import annotations

from dataclasses import replace
import os
import sys
import threading
import unittest
from unittest import mock

import numpy as np

from core.infra import capture as cap_mod
from core.settings import GLOBAL_SETTINGS


class TestBitBltCaptureBackend(unittest.TestCase):
    def setUp(self) -> None:
        self._orig_capture_cfg = GLOBAL_SETTINGS.capture
        self.addCleanup(self._restore_settings)

    def _restore_settings(self) -> None:
        GLOBAL_SETTINGS.capture = self._orig_capture_cfg

    def test_normalize_capture_backend(self) -> None:
        self.assertEqual(cap_mod.normalize_capture_backend(None), "wgc")
        self.assertEqual(cap_mod.normalize_capture_backend("WGC"), "wgc")
        self.assertEqual(cap_mod.normalize_capture_backend("bitblt"), "bitblt")
        self.assertEqual(cap_mod.normalize_capture_backend("Win32_BitBlt"), "bitblt")
        self.assertEqual(cap_mod.normalize_capture_backend("gdi"), "bitblt")

    def test_bitblt_start_stop_and_single_frame_without_wgc(self) -> None:
        fake_bgra = np.zeros((12, 16, 4), dtype=np.uint8)
        fake_bgra[:, :, 0] = 10   # B
        fake_bgra[:, :, 1] = 20   # G
        fake_bgra[:, :, 2] = 30   # R
        fake_bgra[:, :, 3] = 255  # A

        cap = cap_mod.StarRailCapture(backend="bitblt")
        self.addCleanup(cap.stop)

        with mock.patch.object(cap_mod, "WindowsCapture", None), \
             mock.patch.object(cap, "find_game_window", return_value=(4321, "测试窗口")), \
             mock.patch.object(cap, "check_window_status", return_value=(True, "窗口正常 (16x12)")), \
             mock.patch.object(cap, "_grab_bitblt_bgra", return_value=fake_bgra):
            # 单帧 BitBlt 捕获不依赖 WindowsCapture
            single = cap.capture_single_frame()
            self.assertIsNotNone(single)
            self.assertEqual(single.shape, (12, 16, 3))
            self.assertEqual(tuple(single[0, 0].tolist()), (10, 20, 30))

            # 后台线程启动与取帧
            self.assertTrue(cap.start())
            self.assertEqual(cap._active_backend, "bitblt")
            frame = cap.get_latest_frame(timeout=1.0)
            self.assertIsNotNone(frame)
            self.assertEqual(frame.shape, (12, 16, 3))
            self.assertEqual(tuple(frame[0, 0].tolist()), (10, 20, 30))

            cap.stop()
            self.assertFalse(cap.is_running)
            self.assertIsNone(cap._capture_thread)
            leaked = [t for t in threading.enumerate() if t is not threading.main_thread() and "Capture" in t.name]
            self.assertEqual(leaked, [])

    @unittest.skipUnless(sys.platform == "win32", "真实 Win32 GDI BitBlt 仅在 Windows 可测")
    def test_bitblt_real_desktop_window_smoke(self) -> None:
        import ctypes
        hwnd = ctypes.windll.user32.GetDesktopWindow()
        if not hwnd:
            self.skipTest("无法获取桌面窗口句柄")
        cap = cap_mod.StarRailCapture(backend="bitblt")
        try:
            bgra = cap._grab_bitblt_bgra(hwnd)
            # 无头/锁屏会话下可能返回 None，有桌面缓冲时应返回有效 4 通道图像
            if bgra is not None:
                self.assertEqual(bgra.ndim, 3)
                self.assertEqual(bgra.shape[2], 4)
                self.assertGreater(bgra.shape[0], 0)
                self.assertGreater(bgra.shape[1], 0)
        finally:
            with cap._bitblt_lock:
                if cap._bitblt_surface is not None:
                    cap._bitblt_surface.close()

    def test_settings_adapter_capture_backend_switch(self) -> None:
        from core.settings_adapter import SettingsAdapter

        adapter = SettingsAdapter(GLOBAL_SETTINGS)
        self.assertTrue(adapter.update_setting("capture", "capture_backend", "bitblt"))
        self.assertEqual(GLOBAL_SETTINGS.capture.capture_backend, "bitblt")
        self.assertTrue(adapter.update_setting("capture", "capture_backend", "wgc"))
        self.assertEqual(GLOBAL_SETTINGS.capture.capture_backend, "wgc")


if __name__ == "__main__":
    unittest.main()
