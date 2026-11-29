# -*- coding: utf-8 -*-
"""Web 路由与安全契约：20 条路由状态码、CSRF 拦截、原子写盘。"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

GET_ROUTES = [
    "/", "/strategies", "/environments", "/weights", "/equipment",
    "/api/weights", "/api/equipment", "/api/status", "/api/db",
]

# 解析 JSON 的 POST 路由：非法 JSON 必须 400（绝不 500）
POST_ROUTES_JSON = [
    "/api/save_weights", "/api/save_strategy_weights", "/api/save_environment_weights",
    "/api/save_character_equipment", "/api/save_equipment_weights",
    "/api/board/add", "/api/board/remove", "/api/shop/update",
    "/api/capture/toggle", "/api/perception/learn",
]

# 不解析请求体、幂等的 POST 路由
POST_ROUTES_NO_BODY = ["/api/board/clear"]


class TestWebRoutes(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from web.server import app
        cls.app = app

    def setUp(self) -> None:
        self.client = self.app.test_client()

    def test_get_routes_return_200(self):
        for path in GET_ROUTES:
            with self.subTest(path=path):
                response = self.client.get(path)
                self.assertEqual(response.status_code, 200, f"GET {path} -> {response.status_code}")

    def test_post_routes_reject_invalid_json(self):
        for path in POST_ROUTES_JSON:
            with self.subTest(path=path):
                response = self.client.post(path, data="{not-json", content_type="application/json")
                self.assertEqual(response.status_code, 400,
                                 f"POST {path} 非法 JSON 返回 {response.status_code}（应 400）")

    def test_board_clear_is_idempotent(self):
        for _ in range(2):
            response = self.client.post("/api/board/clear")
            self.assertEqual(response.status_code, 200)


class TestWebSecurity(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        import web.server as server
        cls.server = server
        cls.app = server.app

    def test_is_safe_origin(self):
        f = self.server.is_safe_origin
        # 回环
        self.assertTrue(f("http://127.0.0.1:5000"))
        self.assertTrue(f("http://localhost:5000"))
        self.assertTrue(f(""))
        # 局域网私有网段（当前实现主动放行）
        self.assertTrue(f("http://192.168.1.20:5000"))
        self.assertTrue(f("http://10.0.0.5:5000"))
        self.assertTrue(f("http://172.16.3.4:5000"))
        # 外部域
        self.assertFalse(f("https://evil.example.com"))
        self.assertFalse(f("http://8.8.8.8"))

    def test_untrusted_origin_is_blocked(self):
        client = self.app.test_client()
        response = client.post(
            "/api/board/add",
            json={"name": "砂金"},
            headers={"Origin": "https://evil.example.com"},
        )
        self.assertEqual(response.status_code, 403)


class TestAtomicSaveJson(unittest.TestCase):
    def test_atomic_save_creates_valid_json_and_backup(self):
        from web.server import atomic_save_json

        with tempfile.TemporaryDirectory() as tmpdir:
            path = str(Path(tmpdir) / "weights.json")
            atomic_save_json(path, {"a": 1, "b": [1, 2]})
            self.assertEqual(json.loads(Path(path).read_text(encoding="utf-8")), {"a": 1, "b": [1, 2]})

            atomic_save_json(path, {"a": 2})
            self.assertTrue(Path(path + ".bak").exists(), "覆写时应保留 .bak 备份")
            self.assertEqual(json.loads(Path(path).read_text(encoding="utf-8")), {"a": 2})
            leftovers = list(Path(tmpdir).glob("*.tmp_*"))
            self.assertEqual(leftovers, [], f"存在未清理临时文件: {leftovers}")


if __name__ == "__main__":
    unittest.main()
