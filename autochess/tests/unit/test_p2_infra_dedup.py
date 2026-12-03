# -*- coding: utf-8 -*-
"""
tests/unit/test_p2_infra_dedup.py - P2 架构卫生与基础设施去重单元测试

覆盖：
- core.infra.game_window (窗口探测与客户区几何)
- core.infra.atomic_io (原子落盘、.bak 备份与安全读)
- core.infra.logging_setup (滚动文件与 CLI 日志初始化)
- core.season.fuzzy_matcher.best_window_ratio (中文滑窗模糊匹配)
- core.season.manager.resolve_alias (统一别名归一及消费方)
"""
from __future__ import annotations

import ctypes
import io
import json
import logging
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock


class _FakeWcharBuf:
    def __init__(self, value: str) -> None:
        self.value = value


class _FakeUser32:
    """可控假 Win32 user32 接口，用于无真实游戏窗口的确定性窗口探测测试。"""

    def __init__(self, windows: dict[int, dict], fg_hwnd: int = 0) -> None:
        self._windows = windows
        self._fg_hwnd = fg_hwnd

    def EnumWindows(self, cb, lparam):
        for hwnd in list(self._windows.keys()):
            if not cb(hwnd, lparam):
                break
        return 1

    def IsWindow(self, hwnd: int) -> int:
        return 1 if int(hwnd) in self._windows else 0

    def IsWindowVisible(self, hwnd: int) -> int:
        return 1 if self._windows.get(int(hwnd), {}).get("visible", True) else 0

    def IsIconic(self, hwnd: int) -> int:
        return 1 if self._windows.get(int(hwnd), {}).get("minimized", False) else 0

    def GetWindowTextLengthW(self, hwnd: int) -> int:
        return len(self._windows.get(int(hwnd), {}).get("title", ""))

    def GetWindowTextW(self, hwnd: int, buf, _max_len: int) -> int:
        title = self._windows.get(int(hwnd), {}).get("title", "")
        buf.value = title
        return len(title)

    def GetClassNameW(self, hwnd: int, buf, _max_len: int) -> int:
        cls_name = self._windows.get(int(hwnd), {}).get("class", "")
        buf.value = cls_name
        return len(cls_name)

    def GetClientRect(self, hwnd: int, rect_ptr) -> int:
        info = self._windows.get(int(hwnd))
        if not info:
            return 0
        w, h = info.get("client_size", (1920, 1080))
        rc = ctypes.cast(rect_ptr, ctypes.POINTER(ctypes.wintypes.RECT)).contents
        rc.left, rc.top, rc.right, rc.bottom = 0, 0, w, h
        return 1

    def GetWindowRect(self, hwnd: int, rect_ptr) -> int:
        info = self._windows.get(int(hwnd))
        if not info:
            return 0
        l, t, r, b = info.get("window_rect", (0, 0, 1920, 1080))
        rc = ctypes.cast(rect_ptr, ctypes.POINTER(ctypes.wintypes.RECT)).contents
        rc.left, rc.top, rc.right, rc.bottom = l, t, r, b
        return 1

    def ClientToScreen(self, hwnd: int, pt_ptr) -> int:
        info = self._windows.get(int(hwnd))
        if not info:
            return 0
        x, y = info.get("client_origin", (0, 0))
        pt = ctypes.cast(pt_ptr, ctypes.POINTER(ctypes.wintypes.POINT)).contents
        pt.x, pt.y = x, y
        return 1

    def GetWindowThreadProcessId(self, hwnd: int, pid_ptr) -> int:
        info = self._windows.get(int(hwnd), {})
        pid = ctypes.cast(pid_ptr, ctypes.POINTER(ctypes.wintypes.DWORD)).contents
        pid.value = int(info.get("pid", 0))
        return 1

    def GetForegroundWindow(self) -> int:
        return self._fg_hwnd


class TestGameWindow(unittest.TestCase):
    def test_constants_shared_across_consumers(self) -> None:
        from api.game_detector import GameProcessDetector
        from core.infra import game_window
        from core.infra.capture import StarRailCapture

        self.assertEqual(StarRailCapture.TARGET_TITLES, game_window.TARGET_TITLES)
        self.assertEqual(StarRailCapture.TARGET_CLASS, game_window.TARGET_CLASS)
        self.assertEqual(StarRailCapture.TARGET_PROCESS, game_window.TARGET_PROCESS)
        self.assertEqual(GameProcessDetector.TARGET_TITLES, game_window.TARGET_TITLES)
        self.assertEqual(GameProcessDetector.TARGET_CLASS, game_window.TARGET_CLASS)
        self.assertEqual(GameProcessDetector.TARGET_PROCESS, game_window.TARGET_PROCESS)

    def test_find_client_rect_geometry_and_probe_with_mock_user32(self) -> None:
        from api.game_detector import GameProcessDetector
        from core.agent_bridge.overlay import _find_star_rail_client_rect
        from core.infra import game_window
        from core.infra.high_performance_capture import GeometryCache

        fake_u32 = _FakeUser32(
            windows={
                101: {
                    "title": "其他窗口",
                    "class": "Notepad",
                    "visible": True,
                    "minimized": False,
                    "client_size": (1280, 720),
                },
                202: {
                    "title": "崩坏：星穹铁道",
                    "class": "UnityWndClass",
                    "visible": True,
                    "minimized": False,
                    "client_size": (1920, 1080),
                    "client_origin": (10, 40),
                    "window_rect": (2, 10, 1930, 1128),
                    "pid": 9527,
                },
            },
            fg_hwnd=202,
        )

        def _fake_winfunc(_restype, *_argtypes):
            return lambda fn: fn

        with mock.patch.object(game_window, "_get_user32", return_value=fake_u32), \
             mock.patch.object(ctypes, "WINFUNCTYPE", _fake_winfunc):
            hwnd, title = game_window.find_game_window()
            self.assertEqual(hwnd, 202)
            self.assertEqual(title, "崩坏：星穹铁道")

            self.assertEqual(game_window.client_rect(202), (10, 40, 1920, 1080))
            self.assertIsNone(game_window.client_rect(999))

            geom = GeometryCache().get_geometry(202)
            self.assertIsNotNone(geom)
            self.assertEqual(geom["client_origin"], (10, 40))
            self.assertEqual(geom["client_size"], (1920, 1080))

            probed = GameProcessDetector()._find_game_window_win32()
            self.assertEqual(probed["hwnd"], 202)
            self.assertEqual(probed["pid"], 9527)
            self.assertTrue(probed["is_foreground"])
            self.assertEqual(probed["w"], 1920)
            self.assertEqual(probed["h"], 1080)

            self.assertEqual(_find_star_rail_client_rect(), (10, 40, 1920, 1080))

    def test_non_win32_returns_empty_safely(self) -> None:
        from core.infra import game_window

        with mock.patch.object(game_window, "_get_user32", return_value=None):
            self.assertEqual(game_window.find_game_window(), (None, None))
            self.assertIsNone(game_window.client_rect(123))
            self.assertIsNone(game_window.get_window_geometry(123))
            self.assertIsNone(game_window.find_game_client_rect())
            self.assertIsNone(game_window.probe_game_window()["hwnd"])

    def test_cloud_star_rail_pc_client_detection_and_priority(self) -> None:
        from api.game_detector import GameProcessDetector
        from core.infra import game_window

        def _fake_winfunc(_restype, *_argtypes):
            return lambda fn: fn

        # 1. 仅开启《云·星穹铁道》PC 客户端窗口时自动识别（忽略终端/极小壳窗）
        fake_cloud_only = _FakeUser32(
            windows={
                101: {
                    "title": "云·星穹铁道 - PowerShell",
                    "class": "CASCADIA_HOSTING_WINDOW_CLASS",
                    "visible": True,
                    "minimized": False,
                    "client_size": (1200, 800),
                },
                102: {
                    "title": "云·星穹铁道",
                    "class": "Chrome_WidgetWin_1",
                    "visible": True,
                    "minimized": False,
                    "client_size": (200, 120),
                },
                303: {
                    "title": "云·星穹铁道",
                    "class": "Chrome_WidgetWin_1",
                    "visible": True,
                    "minimized": False,
                    "client_size": (1920, 1080),
                    "client_origin": (0, 0),
                    "window_rect": (0, 0, 1920, 1080),
                    "pid": 8848,
                },
            },
            fg_hwnd=303,
        )
        with mock.patch.object(game_window, "_get_user32", return_value=fake_cloud_only), \
             mock.patch.object(ctypes, "WINFUNCTYPE", _fake_winfunc):
            hwnd, title = game_window.find_game_window()
            self.assertEqual(hwnd, 303)
            self.assertEqual(title, "云·星穹铁道")
            self.assertTrue(game_window.is_cloud_game_title(title))

            probed = GameProcessDetector()._find_game_window_win32()
            self.assertEqual(probed["hwnd"], 303)
            self.assertEqual(probed["w"], 1920)
            self.assertEqual(probed["h"], 1080)

        # 2. 原生客户端与云客户端同时存在时，原生 UnityWndClass 优先
        fake_both = _FakeUser32(
            windows={
                303: {
                    "title": "云·星穹铁道",
                    "class": "Chrome_WidgetWin_1",
                    "visible": True,
                    "minimized": False,
                    "client_size": (1920, 1080),
                },
                202: {
                    "title": "崩坏：星穹铁道",
                    "class": "UnityWndClass",
                    "visible": True,
                    "minimized": False,
                    "client_size": (1920, 1080),
                },
            },
            fg_hwnd=202,
        )
        with mock.patch.object(game_window, "_get_user32", return_value=fake_both), \
             mock.patch.object(ctypes, "WINFUNCTYPE", _fake_winfunc):
            hwnd, title = game_window.find_game_window()
            self.assertEqual(hwnd, 202)
            self.assertEqual(title, "崩坏：星穹铁道")


class TestAtomicIO(unittest.TestCase):
    def test_atomic_write_json_yaml_backup_and_safe_reads(self) -> None:
        from core.infra.atomic_io import (
            atomic_write_json,
            atomic_write_yaml,
            read_json_safe,
            read_yaml_safe,
        )

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            jp = root / "nested" / "cfg.json"
            atomic_write_json(jp, {"v": 1}, backup=True)
            self.assertFalse(Path(str(jp) + ".bak").exists())
            self.assertEqual(read_json_safe(jp), {"v": 1})

            atomic_write_json(jp, {"v": 2, "中文": "测试"}, backup=True)
            self.assertTrue(Path(str(jp) + ".bak").exists())
            self.assertEqual(json.loads(Path(str(jp) + ".bak").read_text(encoding="utf-8")), {"v": 1})
            self.assertEqual(read_json_safe(jp), {"v": 2, "中文": "测试"})
            self.assertEqual(list(jp.parent.glob("*.tmp_*")), [])

            yp = root / "rules.yaml"
            atomic_write_yaml(yp, {"alpha": [1, 2], "name": "奇航"})
            self.assertEqual(read_yaml_safe(yp), {"alpha": [1, 2], "name": "奇航"})

            bad_json = root / "broken.json"
            bad_json.write_text("{bad", encoding="utf-8")
            self.assertEqual(read_json_safe(bad_json, default={"ok": False}, warn_on_error=False), {"ok": False})
            self.assertEqual(read_json_safe(root / "missing.json", default=[]), [])

    def test_atomic_write_cleans_temp_file_on_replace_failure(self) -> None:
        from core.infra.atomic_io import atomic_write_json, read_json_safe

        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "state.json"
            atomic_write_json(target, {"stable": True})
            with mock.patch("core.infra.atomic_io.os.replace", side_effect=OSError("disk locked")):
                with self.assertRaises(OSError):
                    atomic_write_json(target, {"stable": False})
            self.assertEqual(read_json_safe(target), {"stable": True})
            self.assertEqual(list(Path(td).glob("*.tmp_*")), [])

    def test_consumers_persist_via_atomic_io(self) -> None:
        import copy
        from dataclasses import fields as _dc_fields

        from api.preferences_service import PreferencesService
        from core.agent_bridge.overlay_feed import OverlayFeedStore
        from core.settings import GLOBAL_SETTINGS

        # PreferencesService 同步偏好时会按 partial schema 重建 GLOBAL_SETTINGS 的分组字段，
        # 属生产侧行为；此处快照并在结束时还原，避免污染后续用例（如 equipment.ignored_tool_items）。
        snapshot = copy.deepcopy(GLOBAL_SETTINGS)
        try:
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                svc = PreferencesService(project_root=root)
                svc.update_preferences({"theme": "light"})
                self.assertTrue((root / "data" / "desktop_preferences.json").exists())
                self.assertEqual(PreferencesService(project_root=root).get_preferences().theme, "light")

                feed_path = root / "logs" / "feed.json"
                store = OverlayFeedStore(persist_path=feed_path)
                store.push(thinking="测试思考", next_plan="下一步")
                self.assertTrue(feed_path.exists())
                snap = json.loads(feed_path.read_text(encoding="utf-8"))
                self.assertEqual(snap["latest_thinking"], "测试思考")
        finally:
            for _f in _dc_fields(snapshot):
                setattr(GLOBAL_SETTINGS, _f.name, getattr(snapshot, _f.name))


class TestLoggingSetup(unittest.TestCase):
    def test_rotating_and_cli_logging_setup(self) -> None:
        from core.infra.logging_setup import setup_cli_logging, setup_rotating_file_logging

        with tempfile.TemporaryDirectory() as td:
            log_path = Path(td) / "sub" / "app.log"
            lgr = setup_rotating_file_logging(
                log_path,
                logger_name="TestP2Rotating",
                force=True,
            )
            lgr.info("旋转日志测试")
            for h in list(lgr.handlers):
                h.flush()
                h.close()
                lgr.removeHandler(h)
            self.assertTrue(log_path.exists())
            self.assertIn("旋转日志测试", log_path.read_text(encoding="utf-8"))

            buf = io.StringIO()
            cli_lgr = setup_cli_logging(verbose=True, stream=buf, logger_name="TestP2Cli")
            cli_lgr.info("CLI_LOG_OK")
            for h in list(cli_lgr.handlers):
                h.flush()
                h.close()
                cli_lgr.removeHandler(h)
            self.assertIn("CLI_LOG_OK", buf.getvalue())


class TestBestWindowRatio(unittest.TestCase):
    def test_short_long_empty_and_normalize(self) -> None:
        from core.season.fuzzy_matcher import best_window_ratio

        self.assertEqual(best_window_ratio("", "任意文本"), 0.0)
        self.assertEqual(best_window_ratio("三月兔", ""), 0.0)
        self.assertAlmostEqual(best_window_ratio("三月兔", "三月兔"), 1.0)
        self.assertAlmostEqual(best_window_ratio("三月兔", "开局推荐选择三月兔作为伙伴提升经济"), 1.0)
        typo_score = best_window_ratio("三月兔", "开局推荐选择三目兔作为伙伴提升经济")
        self.assertGreaterEqual(typo_score, 0.66)
        self.assertLess(typo_score, 1.0)
        self.assertAlmostEqual(best_window_ratio("可可·利亚", "BOSS：可可利亚（第二阶段）", normalize=True), 1.0)

    def test_boss_preview_node_uses_best_window_ratio(self) -> None:
        from core.state_machine.nodes.boss_preview_node import _resolve_boss_name

        competitors = [
            {"group_name": "可可利亚", "boss_names": ["可可利亚"]},
            {"group_name": "史瓦罗", "boss_names": ["史瓦罗"]},
        ]
        self.assertEqual(_resolve_boss_name("强敌预览：可可莉亚阶段一", competitors), "可可利亚")


class TestResolveAlias(unittest.TestCase):
    def test_resolve_alias_across_kinds_and_consumers(self) -> None:
        from core.decision.mechanics.equipment_catalog import EquipmentCatalog
        from core.perception._recognizer.card_structural_priors import resolve_structure
        from core.season.lineup_codec import _resolve_character_alias, _resolve_equipment_alias
        from core.season.manager import get_season_manager, resolve_alias

        self.assertEqual(resolve_alias(""), "")
        self.assertEqual(resolve_alias("tp", kind="character"), "托帕&账账")
        self.assertEqual(resolve_alias("虚照", kind="character"), "星神★阿哈")
        self.assertEqual(resolve_alias("lhx", kind="equipment"), "轮滑鞋")
        self.assertEqual(resolve_alias("hzjk_v2", kind="equipment"), "幻造巨铠")
        self.assertEqual(resolve_alias("幻造巨铠·特权", kind="equipment"), "幻造巨铠")
        self.assertEqual(resolve_alias("tp", kind="auto"), "托帕&账账")
        self.assertEqual(resolve_alias("lhx", kind="auto"), "轮滑鞋")

        mgr = get_season_manager()
        self.assertEqual(_resolve_character_alias("tp", mgr), "托帕&账账")
        self.assertEqual(_resolve_equipment_alias("lhx", mgr), "轮滑鞋")
        self.assertEqual(resolve_structure("zgnqg"), (2, "前后排"))

        cat = EquipmentCatalog()
        self.assertEqual(cat.resolve_equipment_name("hzjk_v2"), "幻造巨铠")
        self.assertEqual(cat.resolve_equipment_name("幻造巨铠·特权"), "幻造巨铠")


if __name__ == "__main__":
    unittest.main()
