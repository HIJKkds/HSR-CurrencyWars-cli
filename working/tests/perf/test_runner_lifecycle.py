# -*- coding: utf-8 -*-
"""Runner 线程生命周期（F8 / F5 / F12a）：用假识别器与假捕获设备，不加载模型。"""
from __future__ import annotations

import sys
import threading
import time
import unittest
from unittest import mock

from tests.support.case import LedgerCase
from tests.support.fakes import FakeExecutor, FakeRecognizer


class FakeCaptureDevice:
    def __init__(self) -> None:
        self.is_running = False
        self.started = 0
        self.stopped = 0

    def start(self) -> bool:
        self.started += 1
        return False          # 无游戏窗口 → 回退单帧捕获

    def stop(self) -> None:
        self.stopped += 1

    def get_latest_frame(self, timeout: float = 0.2):
        return None

    def capture_single_frame(self, timeout: float = 0.5):
        return None


class FakeStateMachine:
    """最小状态机：只提供 Runner 主循环用到的接口"""

    def __init__(self) -> None:
        from core.state_machine.base import StateID
        self.nodes = {}
        self.current_state = StateID.UNKNOWN

    def get_state(self, state_id):
        return None

    def check_interframe_consistency(self, ctx) -> bool:
        return True

    def step(self, ctx, executor):
        from core.state_machine.base import ActionResult
        return ActionResult(success=False, message="fake-idle")


@unittest.skipUnless(sys.platform == "win32", "Runner 依赖 Windows 输入/权限初始化")
class TestRunnerLifecycle(LedgerCase):
    def setUp(self) -> None:
        from core.state_machine import runner as runner_mod

        self.runner_mod = runner_mod
        self.capture_device = FakeCaptureDevice()
        self._patch = mock.patch.object(runner_mod, "get_shared_capture", lambda **kw: self.capture_device)
        self._patch.start()
        self.addCleanup(self._patch.stop)

        self.recognizer = FakeRecognizer(detections=[])
        from core.state_machine.runner import CurrencyWarGameRunner
        self.runner = CurrencyWarGameRunner(
            recognizer=self.recognizer,
            state_machine=FakeStateMachine(),
            executor=FakeExecutor(),
            dry_run=True,
        )
        self.addCleanup(self._safe_stop)

    def _safe_stop(self) -> None:
        try:
            self.runner.stop()
        except Exception:
            pass

    def _wait(self, predicate, timeout: float = 3.0) -> bool:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if predicate():
                return True
            time.sleep(0.05)
        return False

    def test_start_processes_ticks_and_passes_preview_flag(self):
        self.runner.start()
        self.assertTrue(self._wait(lambda: self.recognizer.process_calls >= 1),
                        "Runner 未在 3s 内进入一次识别")
        self.assertTrue(self.runner.is_running)
        self.assertTrue(self.recognizer.preview_flags, "未记录到 process_and_identify 调用")
        self.assertTrue(all(flag is False for flag in self.recognizer.preview_flags),
                        f"预览开关应传 False，实际 {self.recognizer.preview_flags}")

    def test_stop_joins_thread_and_is_restartable(self):
        self.runner.start()
        self.assertTrue(self._wait(lambda: self.runner._thread is not None and self.runner._thread.is_alive()))

        self.runner.stop()
        self.assertFalse(self.runner.is_running)
        self.assertIsNone(self.runner._thread, "停止后必须清空线程引用，避免复活")
        self.assertGreaterEqual(self.capture_device.stopped, 1, "停止时应关闭常驻捕获")

        # 重启后仍只有一个调度线程
        self.runner.start()
        self.assertTrue(self._wait(lambda: self.runner._thread is not None and self.runner._thread.is_alive()))
        alive = [t for t in threading.enumerate() if t.name == "CurrencyWarRunnerThread"]
        self.assertEqual(len(alive), 1)
        self.runner.stop()

    def test_double_start_is_ignored(self):
        self.runner.start()
        self.assertTrue(self._wait(lambda: self.runner._thread is not None))
        first_thread = self.runner._thread

        self.runner.start()          # 旧线程仍在 → 应被忽略
        self.assertIs(self.runner._thread, first_thread)
        alive = [t for t in threading.enumerate() if t.name == "CurrencyWarRunnerThread"]
        self.assertEqual(len(alive), 1, f"重复启动产生了 {len(alive)} 个调度线程")
        self.runner.stop()


if __name__ == "__main__":
    unittest.main()
