# -*- coding: utf-8 -*-
"""捕获器生命周期（F2 / F12b）：用假 WGC 实现，不依赖真实游戏窗口。"""
from __future__ import annotations

import sys
import threading
import time
import unittest
from unittest import mock

import numpy as np

from tests.support.fakes import FakeWindowsCapture

IS_WINDOWS = sys.platform == "win32"


@unittest.skipUnless(IS_WINDOWS, "WGC 捕获仅在 Windows 下可测")
class TestCaptureLifecycle(unittest.TestCase):
    def setUp(self) -> None:
        from core.infra import capture as mod

        self.mod = mod
        FakeWindowsCapture.instances.clear()
        patchers = [
            mock.patch.object(mod, "WindowsCapture", FakeWindowsCapture),
            mock.patch.object(mod.StarRailCapture, "find_game_window", lambda self: (1234, "假窗口")),
            mock.patch.object(mod.StarRailCapture, "check_window_status",
                              lambda self, hwnd=None: (True, "窗口正常 (1920x1080)")),
        ]
        for p in patchers:
            p.start()
            self.addCleanup(p.stop)

        self.cap = mod.StarRailCapture()
        self.addCleanup(self.cap.stop)

    def test_start_stop_cycle(self):
        self.assertTrue(self.cap.start())
        self.assertTrue(self.cap.is_running)
        self.assertIsNotNone(self.cap._capture_thread)
        self.assertEqual(len(FakeWindowsCapture.instances), 1)

        self.cap.stop()
        self.assertFalse(self.cap.is_running)
        self.assertIsNone(self.cap._capture_thread)
        self.assertTrue(FakeWindowsCapture.instances[0].stopped)
        # 无残留采集线程
        leaked = [t for t in threading.enumerate() if t is not threading.main_thread() and "Capture" in t.name]
        self.assertEqual(leaked, [])

    def test_repeated_start_does_not_spawn_duplicate_session(self):
        self.assertTrue(self.cap.start())
        self.assertTrue(self.cap.start())          # 已在运行：直接返回 True
        self.assertEqual(len(FakeWindowsCapture.instances), 1)
        self.cap.stop()

    def test_minimized_window_returns_false(self):
        with mock.patch.object(self.mod.StarRailCapture, "check_window_status",
                               lambda self, hwnd=None: (False, "游戏窗口处于最小化状态")):
            started = self.cap.start()
        self.assertFalse(started)
        self.assertEqual(len(FakeWindowsCapture.instances), 0)
        self.assertIsNone(self.cap._capture_thread)
        self.assertFalse(self.cap.is_running)

    def test_stop_is_idempotent(self):
        self.cap.stop()          # 未启动
        self.assertTrue(self.cap.start())
        self.cap.stop()
        self.cap.stop()          # 已停止
        self.assertFalse(self.cap.is_running)

    def test_frame_convert_and_consumer_gate(self):
        self.assertTrue(self.cap.start())
        instance = FakeWindowsCapture.instances[0]

        bright = np.full((10, 20, 4), 255, dtype=np.uint8)
        instance.emit_frame(bright)
        frame = self.cap.get_latest_frame(timeout=1.0)
        self.assertIsNotNone(frame)
        self.assertEqual(frame.shape, (10, 20, 3))
        self.assertEqual(int(frame.mean()), 255)
        self.assertIsNot(frame, self.cap._latest_frame, "get_latest_frame 必须返回副本")

        # 模拟"长时间无消费者"：后续帧应跳过整帧转换（F12b）
        self.cap._last_consumed_ts = time.time() - 1.0
        instance.emit_frame(np.zeros((10, 20, 4), dtype=np.uint8))
        self.assertEqual(int(self.cap._latest_frame.mean()), 255, "无消费者时不应重算帧")

        # 有消费者后立即恢复转换
        self.cap.get_latest_frame(timeout=1.0)
        instance.emit_frame(np.full((10, 20, 4), 100, dtype=np.uint8))
        self.assertEqual(int(self.cap._latest_frame.mean()), 100)
        self.cap.stop()


if __name__ == "__main__":
    unittest.main()
