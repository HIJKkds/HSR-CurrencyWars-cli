# -*- coding: utf-8 -*-
"""Web 路由与 API 契约"""

from __future__ import annotations

import unittest

import numpy as np




class TestWebApi(unittest.TestCase):
    """Web 路由与 API 契约"""
    def test_equipment_customizer_web_endpoints(self):
        """测试装备工作台 Web 路由与 API：/equipment 与 /api/equipment"""
        from web.server import app

        client = app.test_client()

        # 1. GET /equipment HTML 页面服务
        res_page = client.get("/equipment")
        self.assertEqual(res_page.status_code, 200)
        self.assertIn("角色最优进阶装备定制与装备权重工作台", res_page.data.decode("utf-8"))

        # 2. GET /api/equipment JSON 聚合数据接口
        res_api = client.get("/api/equipment")
        self.assertEqual(res_api.status_code, 200)
        data = res_api.get_json()
        self.assertTrue(data.get("success"))
        self.assertIn("character_equipment", data)
        self.assertIn("equipment", data)
        self.assertIn("synthesis_tree", data)
        self.assertIn("characters", data)
        self.assertGreaterEqual(len(data["characters"]), 60)
        self.assertIn("千冶·刃", data["character_equipment"])


if __name__ == "__main__":
    unittest.main()
