# -*- coding: utf-8 -*-
"""Web 后台捕获线程（F14）：反复开关不产生重复推理线程。"""
from __future__ import annotations

import threading
import time
import unittest
from unittest import mock


class FakePerception:
    def __init__(self) -> None:
        self.started = 0
        self.stopped = 0
        self.recognize_calls = 0

    def start(self) -> bool:
        self.started += 1
        return True

    def stop(self) -> None:
        self.stopped += 1

    def recognize_shop(self):
        self.recognize_calls += 1
        time.sleep(0.01)
        return [None] * 5

    def learn_shop_slot(self, name, slot_idx):
        return True


class TestWebCaptureThread(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        import web.server as server
        cls.server = server
        cls.app = server.app

    def setUp(self) -> None:
        self.fake = FakePerception()
        self.patch = mock.patch.object(self.server, "perception_inst", self.fake)
        self.patch.start()
        self.addCleanup(self.patch.stop)
        self.client = self.app.test_client()

    def _disable(self) -> None:
        self.client.post("/api/capture/toggle", json={"enable": False})

    def test_toggle_creates_single_thread_and_stops_cleanly(self):
        try:
            enabled = self.client.post("/api/capture/toggle", json={"enable": True})
            self.assertEqual(enabled.status_code, 200)
            self.assertTrue(enabled.get_json().get("success"))
            first = self.server.sync_thread
            self.assertIsNotNone(first)
            self.assertTrue(first.is_alive())

            self._disable()
            deadline = time.time() + 3.0
            while first.is_alive() and time.time() < deadline:
                time.sleep(0.02)
            self.assertFalse(first.is_alive(), "关闭捕获后旧线程未退出")

            # 关→开：应创建新线程，而不是复用已停止的旧线程
            again = self.client.post("/api/capture/toggle", json={"enable": True})
            self.assertEqual(again.status_code, 200)
            second = self.server.sync_thread
            self.assertIsNot(second, first)
            self.assertTrue(second.is_alive())

            # 重复 enable：不应再产生第三条线程
            duplicate = self.client.post("/api/capture/toggle", json={"enable": True})
            self.assertTrue(duplicate.get_json().get("success"))
            self.assertIs(self.server.sync_thread, second)
        finally:
            self._disable()
            deadline = time.time() + 3.0
            while self.server.is_capture_active and time.time() < deadline:
                time.sleep(0.02)
            for thread in (self.server.sync_thread,):
                if thread is not None and thread.is_alive():
                    thread.join(timeout=2.0)

    def test_disable_is_idempotent(self):
        self._disable()
        self._disable()
        self.assertFalse(self.server.is_capture_active)


if __name__ == "__main__":
    unittest.main()
