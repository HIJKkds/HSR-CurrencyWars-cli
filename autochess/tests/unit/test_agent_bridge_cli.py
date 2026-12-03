# -*- coding: utf-8 -*-
"""
tests/unit/test_agent_bridge_cli.py - 货币战争接口层 & CLI 插件端到端回归测试

覆盖：
1. ObservationSnapshot 结构化输出与全句柄映射（front/back/bench/shop/bag/card/mineral/buttons）；
2. 全部语义化操控指令在 dry_run 下的参数校验、坐标解析、台账同步与安全拦截（行动中禁点出战、空槽禁买、批量 batch）；
3. 赛季 SSOT 只读知识库查询（summary/role/bond/item/recipe/guides）；
4. 本地常驻守护进程 BridgeDaemonServer + BridgeHttpClient 完整 HTTP JSON 闭环；
5. CLI 子进程（cw.cmd / python -m core.agent_bridge.cli）纯 UTF-8 JSON 输出校验；
6. Antigravity 插件目录结构与 plugin.json / SKILL.md 合法性校验。
"""
from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.agent_bridge.daemon import BridgeDaemonServer, BridgeHttpClient
from core.agent_bridge.protocol import BRIDGE_SCHEMA_VERSION
from core.agent_bridge.runtime import CurrencyWarsBridge


def _mock_report() -> dict:
    return {
        "resolution": (1920, 1080),
        "detections": [
            # 场上前排 2 槽（1 占位 + 1 空）
            {"class_name": "slot_front", "name": "阿格莱雅", "star": 2, "is_empty": False, "box": [620, 360, 740, 480], "center": (680, 420), "similarity": 0.96},
            {"class_name": "slot_front", "name": "empty", "is_empty": True, "box": [780, 360, 900, 480], "center": (840, 420), "similarity": 0.0},
            # 场上后排 1 槽
            {"class_name": "slot_front", "name": "星期日", "star": 1, "is_empty": False, "box": [620, 560, 740, 680], "center": (680, 620), "similarity": 0.95},
            # 备战席 2 槽（1 英雄 + 1 进阶武装箱）
            {"class_name": "slot_bench", "name": "风堇", "star": 1, "is_empty": False, "box": [320, 860, 420, 960], "center": (370, 910), "similarity": 0.94},
            {"class_name": "slot_bench", "name": "进阶武装箱", "is_empty": False, "box": [440, 860, 540, 960], "center": (490, 910), "similarity": 0.88},
            # 商店 2 卡（1 有效 + 1 空）
            {"class_name": "slot_shop", "name": "刻律德菈", "is_empty": False, "box": [450, 500, 610, 740], "center": (530, 620), "similarity": 0.93, "ocr_text": "刻律德菈 连击 4"},
            {"class_name": "slot_shop", "name": "empty", "is_empty": True, "box": [650, 500, 810, 740], "center": (730, 620), "similarity": 0.0},
            # 右侧背包装备 1 件
            {"class_name": "slot_item", "name": "折叠小刀", "is_empty": False, "box": [1680, 320, 1740, 380], "center": (1710, 350), "similarity": 0.91},
            # 掉落晶矿
            {"class_name": "drop_mineral", "box": [920, 400, 980, 460], "center": (950, 430)},
            # 按钮
            {"class_name": "btn_battle", "box": [1680, 650, 1880, 740], "center": (1780, 695), "ocr_text": "出战"},
            {"class_name": "btn_refresh", "box": [1520, 830, 1680, 910], "center": (1600, 870)},
            {"class_name": "btn_buy_exp", "box": [220, 830, 380, 910], "center": (300, 870)},
            {"class_name": "num_gold", "box": [1680, 830, 1820, 910], "center": (1750, 870), "extracted_value": 42},
            {"class_name": "slot_special_shop", "box": [60, 120, 140, 180], "center": (100, 150), "ocr_text": "20"},
        ],
        "extra_info": {
            "gold": 42,
            "hp": 76,
            "stage_code": "2-3",
            "current_pop": 2,
            "max_pop": 5,
        },
        "all_ocr_text": "2-3 金币42 刻律德菈 连击 出战",
    }


def test_bridge_observe_and_semantic_actions_dry_run():
    bridge = CurrencyWarsBridge(dry_run=True, lazy_vision=True)
    dummy_frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    snap = bridge.observe(frame_override=dummy_frame, report_override=_mock_report(), with_hints=True)

    assert snap["ok"] is True
    assert snap["schema_version"] == BRIDGE_SCHEMA_VERSION
    assert snap["resolution"] == [1920, 1080]
    assert snap["hud"]["gold"] == 42
    assert snap["hud"]["hp"] == 76
    assert snap["hud"]["stage"] == "2-3"
    assert snap["hud"]["in_action"] is False
    assert snap["state"]["id"] != "unknown"
    assert snap["state"]["score"] > 0.5

    # 校验全部语义句柄结构
    assert len(snap["board"]["front"]) == 2
    assert snap["board"]["front"][0]["handle"] == "front:0"
    assert snap["board"]["front"][0]["name"] == "阿格莱雅"
    assert snap["board"]["front"][1]["occupied"] is False
    assert snap["board"]["back"][0]["handle"] == "back:0"
    assert snap["board"]["back"][0]["name"] == "星期日"

    assert snap["bench"][0]["handle"] == "bench:0"
    assert snap["bench"][0]["name"] == "风堇"
    assert snap["bench"][1]["handle"] == "bench:1"
    assert snap["bench"][1]["clickable_box"] is True

    assert snap["shop"][0]["handle"] == "shop:0"
    assert snap["shop"][0]["name"] == "刻律德菈"
    assert snap["shop"][1]["empty"] is True

    assert snap["bag"][0]["handle"] == "bag:0"
    assert snap["bag"][0]["name"] == "折叠小刀"
    assert snap["bag"][0]["kind"] == "equipment"
    assert snap["minerals"][0]["handle"] == "mineral:0"
    assert snap["buttons"]["battle"] is not None
    assert snap["buttons"]["refresh"] is not None
    assert snap["buttons"]["buy_exp"] is not None
    assert snap["buttons"]["gold"] is not None
    assert snap["buttons"]["special_shop"] is not None
    assert "hints" in snap and isinstance(snap["hints"]["active_bond_counts"], dict)

    # 全部语义动作 dry-run 闭环验证
    assert bridge.execute("buy", {"index": 0})["ok"] is True
    empty_buy = bridge.execute("buy", {"index": 1})
    assert empty_buy["ok"] is False and empty_buy["reason"] == "slot_empty"

    assert bridge.execute("refresh")["ok"] is True
    assert bridge.execute("buy_exp")["ok"] is True
    assert bridge.execute("toggle_shop")["ok"] is True
    assert bridge.execute("deploy", {"bench": 0, "to": "front"})["ok"] is True
    assert bridge.execute("swap", {"a": "front:0", "b": "back:0"})["ok"] is True
    assert bridge.execute("sell", {"bench": 0})["ok"] is True
    assert bridge.execute("equip", {"bag": 0, "to": "front:0"})["ok"] is True
    assert bridge.execute("click_item", {"bench": 1})["ok"] is True
    assert bridge.execute("pickup_mineral", {"index": 0})["ok"] is True
    assert bridge.execute("open_train_shop")["ok"] is True
    assert bridge.execute("safe_exit")["ok"] is True
    assert bridge.execute("battle")["ok"] is True
    assert bridge.execute("click", {"x": 0.5, "y": 0.5, "normalized": True})["ok"] is True
    assert bridge.execute("drag", {"x1": 400, "y1": 900, "x2": 700, "y2": 420})["ok"] is True
    assert bridge.execute("key", {"key": "v"})["ok"] is True
    assert bridge.execute("wait", {"seconds": 0.05})["ok"] is True

    batch_res = bridge.execute(
        "batch",
        {"actions": [{"action": "buy", "index": 0}, {"action": "refresh"}, {"action": "toggle_shop"}]},
    )
    assert batch_res["ok"] is True
    assert len(batch_res["detail"]["results"]) == 3

    # 行动中安全拦截：btn_battle 文本为「敌方行动中」时必须拒绝点击出战
    busy_rep = _mock_report()
    for d in busy_rep["detections"]:
        if d["class_name"] == "btn_battle":
            d["ocr_text"] = "敌方行动中"
    snap_busy = bridge.observe(frame_override=dummy_frame, report_override=busy_rep)
    assert snap_busy["hud"]["in_action"] is True
    blocked_battle = bridge.execute("battle")
    assert blocked_battle["ok"] is False and blocked_battle["reason"] == "in_action"

    # reset_match 清空状态
    assert bridge.execute("reset_match")["ok"] is True


def test_bridge_ssot_knowledge_queries():
    bridge = CurrencyWarsBridge(dry_run=True, lazy_vision=True)

    summary = bridge.query("summary")
    assert summary["ok"] is True and summary["characters_count"] >= 50

    role = bridge.query("role", name="阿格莱雅")
    assert role["ok"] is True
    assert role["role"]["name"] == "阿格莱雅"
    assert "连击" in role["role"]["bonds"]
    assert len(role["role"]["optimal_equipments"]) >= 3

    bond = bridge.query("bond", name="连击")
    assert bond["ok"] is True and len(bond["bond"]["members"]) >= 4

    item = bridge.query("item", name="武器大师")
    assert item["ok"] is True and item["item"]["components"] is not None

    rec = bridge.query("recipe", name="折叠小刀")
    assert rec["ok"] is True and len(rec["builds_into"]) >= 3

    guides = bridge.query("guides", bond="连击", limit=3)
    assert guides["ok"] is True and guides["count"] >= 1


def test_daemon_http_roundtrip_and_cli_subprocess():
    bridge = CurrencyWarsBridge(dry_run=True, lazy_vision=True)
    srv = BridgeDaemonServer(bridge, host="127.0.0.1", port=0, write_state_file=False)
    host, port = srv.start(blocking=False)
    try:
        client = BridgeHttpClient(host=host, port=port, timeout_s=5.0)
        health = client.health()
        assert health is not None and health["ok"] is True
        assert health["daemon"]["running"] is True

        q_res = client.post("/query", {"kind": "role", "name": "阿格莱雅"})
        assert q_res["ok"] is True and q_res["role"]["name"] == "阿格莱雅"

        cfg_res = client.post("/config", {"dry_run": True, "require_foreground": False})
        assert cfg_res["ok"] is True and cfg_res["require_foreground"] is False

        act_res = client.post("/act", {"action": "key", "params": {"key": "v"}, "dry_run": True})
        assert act_res["ok"] is True and act_res["dry_run"] is True

        # 通过真实 CLI 子进程连接该本地守护进程，验证纯 JSON stdout
        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        env["PYTHONPATH"] = str(ROOT)
        p = subprocess.run(
            [sys.executable, "-m", "core.agent_bridge.cli", "--host", host, "--port", str(port), "query", "role", "风堇"],
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",  # 子进程以 PYTHONUTF8=1 输出 UTF-8；避免父进程按 GBK 解码中文角色名失败
            timeout=15,
        )
        assert p.returncode == 0, p.stderr
        parsed = json.loads(p.stdout)
        assert parsed["ok"] is True and parsed["role"]["name"] == "风堇"
    finally:
        srv.stop()


def test_antigravity_plugin_bundle_valid():
    plugin_dir = pathlib.Path(r"C:\Users\33867.LING\.gemini\config\plugins\currency-wars-cli")
    assert plugin_dir.is_dir()
    manifest_p = plugin_dir / "plugin.json"
    assert manifest_p.is_file()
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    allowed_fields = {
        "name", "displayName", "version", "description", "logo",
        "suggestedPrompts", "author", "homepage", "repository", "disabled",
    }
    assert set(manifest.keys()).issubset(allowed_fields)
    assert manifest["name"] == "currency-wars-cli"
    assert (plugin_dir / manifest["logo"]).is_file()
    assert (plugin_dir / "scripts" / "cw.cmd").is_file()
    assert (plugin_dir / "skills" / "currency-wars-cli" / "SKILL.md").is_file()

    # 直接调用插件里的 cw.cmd 执行只读 query summary，验证零环境配置开箱即用
    p = subprocess.run(
        ["cmd", "/c", str(plugin_dir / "scripts" / "cw.cmd"), "--direct", "query", "summary"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=20,
    )
    assert p.returncode == 0, p.stderr
    data = json.loads(p.stdout)
    assert data["ok"] is True and data["characters_count"] >= 50


def test_dsh_native_cordis_plugin_installed_and_e2e_callable():
    import yaml

    dsh_home = pathlib.Path.home() / ".dsh"
    desktop_prof = dsh_home / "profiles" / "desktop"
    mod_dir = desktop_prof / "node_modules" / "dsh-currency-wars"
    assert (mod_dir / "package.json").is_file()
    assert (mod_dir / "index.js").is_file()

    # 校验 cordis.patch.yml 仍是合法 YAML 且挂载了 dsh-currency-wars
    patch_p = desktop_prof / "cordis.patch.yml"
    patch_data = yaml.safe_load(patch_p.read_text(encoding="utf-8"))
    assert isinstance(patch_data, list)
    inserted_names = [
        item.get("name")
        for entry in patch_data
        if isinstance(entry, dict) and isinstance(entry.get("insert"), list)
        for item in entry["insert"]
        if isinstance(item, dict)
    ]
    assert "dsh-currency-wars" in inserted_names

    # 校验 DSH 全局技能已同步
    dsh_skill = pathlib.Path.home() / ".agents" / "skills" / "currency-wars-cli" / "SKILL.md"
    assert dsh_skill.is_file()
    assert "cw_observe" in dsh_skill.read_text(encoding="utf-8")

    # 用真实 Node.js 导入已安装的 dsh-currency-wars 并与本地 BridgeDaemonServer 完成闭环联调
    bridge = CurrencyWarsBridge(dry_run=True, lazy_vision=True)
    srv = BridgeDaemonServer(bridge, host="127.0.0.1", port=0, write_state_file=False)
    host, port = srv.start(blocking=False)
    try:
        node_script = r"""
import { pathToFileURL } from 'node:url';
const modUrl = pathToFileURL(process.argv[1]).href;
const port = Number(process.argv[2]);
const plugin = await import(modUrl);
const tools = new Map();
const prompts = [];
const mockCtx = {
  tools: { register: (t) => tools.set(t.name, t) },
  systemPrompt: { section: (s) => prompts.push(s) },
  logger: console,
};
plugin.apply(mockCtx, { host: '127.0.0.1', port });
const names = [...tools.keys()].sort();
const st = await tools.get('cw_status').execute({});
const q = await tools.get('cw_query').execute({ kind: 'role', name: '阿格莱雅' });
const act = await tools.get('cw_act').execute({ action: 'key', params: { key: 'v' }, dry_run: true });
console.log(JSON.stringify({ names, promptCount: prompts.length, stOk: st.ok, roleName: q.role?.name, actOk: act.ok }));
"""
        p = subprocess.run(
            ["node", "--input-type=module", "-e", node_script, str(mod_dir / "index.js"), str(port)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=20,
        )
        assert p.returncode == 0, p.stderr
        res = json.loads(p.stdout.strip())
        assert res["names"] == ["cw_act", "cw_config", "cw_daemon", "cw_observe", "cw_overlay", "cw_query", "cw_status"]
        assert res["promptCount"] == 1
        assert res["stOk"] is True
        assert res["roleName"] == "阿格莱雅"
        assert res["actOk"] is True
    finally:
        srv.stop()


def test_daemon_uac_elevation_policy_and_upgrade(monkeypatch):
    from core.agent_bridge import daemon as daemon_mod

    # 1. 实机模式 (dry_run=False) 且当前非管理员 -> 自动通过官方 ShellExecuteW("runas") 提权
    uac_calls = []
    health_seq = iter([
        None,  # 初始检查：未运行
        {"ok": True, "admin": True, "daemon": {"running": True, "pid": 43210}},
    ])

    monkeypatch.setattr(daemon_mod, "is_admin", lambda: False)
    monkeypatch.setattr(
        daemon_mod,
        "_launch_elevated_uac",
        lambda exe, args, cwd, show_window=False: (uac_calls.append((exe, args, cwd, show_window)) or (True, 42)),
    )
    monkeypatch.setattr(daemon_mod.BridgeHttpClient, "health", lambda self, timeout_s=1.5: next(health_seq, None))

    res = daemon_mod.spawn_daemon_background(dry_run=False, wait_ready_s=5.0)
    assert res["ok"] is True
    assert res["elevated_via_uac"] is True
    assert res["admin"] is True
    assert res["pid"] == 43210
    assert len(uac_calls) == 1
    assert "--log-file" in uac_calls[0][1]
    assert "-X" in uac_calls[0][1] and "utf8" in uac_calls[0][1]

    # 2. 用户取消 UAC (ret <= 32) -> 清晰返回 uac_cancelled=True，绝不绕过
    monkeypatch.setattr(daemon_mod, "_launch_elevated_uac", lambda *a, **kw: (False, 5))
    monkeypatch.setattr(daemon_mod.BridgeHttpClient, "health", lambda self, timeout_s=1.5: None)
    cancelled = daemon_mod.spawn_daemon_background(dry_run=False, wait_ready_s=5.0)
    assert cancelled["ok"] is False
    assert cancelled["uac_cancelled"] is True
    assert cancelled["shell_execute_code"] == 5

    # 3. 演练模式 (dry_run=True) 默认不触发 UAC，走普通 Popen
    uac_hit = []
    popen_hit = []

    class _DummyProc:
        pid = 12345

        def poll(self):
            return None

    health_dry = iter([None, {"ok": True, "admin": False, "daemon": {"running": True, "pid": 12345}}])
    monkeypatch.setattr(daemon_mod, "_launch_elevated_uac", lambda *a, **kw: (uac_hit.append(True) or (True, 42)))
    monkeypatch.setattr(daemon_mod.subprocess, "Popen", lambda *a, **kw: (popen_hit.append(a[0]) or _DummyProc()))
    monkeypatch.setattr(daemon_mod.BridgeHttpClient, "health", lambda self, timeout_s=1.5: next(health_dry, None))

    dry_res = daemon_mod.spawn_daemon_background(dry_run=True, wait_ready_s=5.0)
    assert dry_res["ok"] is True
    assert dry_res["elevated_via_uac"] is False
    assert dry_res["admin"] is False
    assert len(uac_hit) == 0
    assert len(popen_hit) == 1

    # 4. 已有非管理员守护进程运行时，请求 elevated=True -> 先 /shutdown 旧实例再 UAC 升级
    shutdown_called = []
    uac_upgrade = []
    health_upgrade = iter([
        {"ok": True, "admin": False, "daemon": {"running": True, "pid": 11111}},  # 旧非管理员实例
        None,  # 停机完成
        {"ok": True, "admin": True, "daemon": {"running": True, "pid": 22222}},  # 新管理员实例就绪
    ])
    monkeypatch.setattr(daemon_mod.BridgeHttpClient, "health", lambda self, timeout_s=1.5: next(health_upgrade, None))
    monkeypatch.setattr(
        daemon_mod.BridgeHttpClient,
        "post",
        lambda self, ep, payload=None, timeout_s=None: (shutdown_called.append(ep) or {"ok": True}),
    )
    monkeypatch.setattr(
        daemon_mod,
        "_launch_elevated_uac",
        lambda *a, **kw: (uac_upgrade.append(True) or (True, 42)),
    )

    up_res = daemon_mod.spawn_daemon_background(dry_run=False, elevated=True, wait_ready_s=5.0)
    assert up_res["ok"] is True
    assert up_res["elevated_via_uac"] is True
    assert up_res["upgraded_from_non_admin"] is True
    assert up_res["admin"] is True
    assert shutdown_called == ["/shutdown"]
    assert len(uac_upgrade) == 1

    # 5. 一键管理员启动脚本与 DSH cw_daemon elevated 参数校验
    assert (ROOT / "cw_admin.cmd").is_file()
    plugin_admin = pathlib.Path(r"C:\Users\33867.LING\.gemini\config\plugins\currency-wars-cli\scripts\cw_admin.cmd")
    assert plugin_admin.is_file()
    dsh_index = (ROOT.parent / "cli_plugin" / "dsh" / "index.js").read_text(encoding="utf-8")
    assert "elevated" in dsh_index and "--elevate" in dsh_index


def test_overlay_feed_daemon_endpoints_and_dsh_say(tmp_path):
    import urllib.request
    from core.agent_bridge.overlay import format_entry_html
    from core.agent_bridge.overlay_feed import (
        OverlayFeedStore,
        push_file_feed_fallback,
        read_file_feed_snapshot,
    )

    # 1. OverlayFeedStore 内存 + 原子文件兜底
    feed_file = tmp_path / "cw_overlay_feed.json"
    store = OverlayFeedStore(persist_path=feed_file)
    r1 = store.push(thinking="差一张连击核心", next_plan="买下刻律德菈并留30金币吃息", output="继续连击路线")
    assert r1["ok"] is True and r1["seq"] == 1
    store.update_hud({"hud": {"stage": "2-3", "gold": 42, "hp": 76}, "state": {"id": "shop_decision"}, "admin": True})
    snap0 = store.snapshot(since=0)
    assert snap0["latest_next_plan"] == "买下刻律德菈并留30金币吃息"
    assert snap0["hud"]["gold"] == 42 and snap0["hud"]["state_id"] == "shop_decision"
    assert len(snap0["entries"]) == 1
    assert store.snapshot(since=1)["entries"] == []

    # 文件兜底读写
    r2 = push_file_feed_fallback(thinking="离线测试", next_plan="准备拉6人口", persist_path=feed_file)
    assert r2["ok"] is True and r2["seq"] == 2
    file_snap = read_file_feed_snapshot(since=1, persist_path=feed_file)
    assert file_snap is not None and len(file_snap["entries"]) == 1
    assert file_snap["latest_next_plan"] == "准备拉6人口"

    # 2. HTML 卡片渲染与转义安全
    card_html = format_entry_html({
        "time_str": "23:40:00",
        "kind": "thought",
        "thinking": "判断 <script>x</script> 经济",
        "next_plan": "升人口稳血",
        "output": "已锁阵容",
    })
    assert "&lt;script&gt;" in card_html and "升人口稳血" in card_html

    # 3. Daemon /overlay/push + /act 内联思考 + /overlay/feed + /overlay/clear 全闭环
    bridge = CurrencyWarsBridge(dry_run=True, lazy_vision=True)
    srv = BridgeDaemonServer(bridge, host="127.0.0.1", port=0, write_state_file=False)
    host, port = srv.start(blocking=False)
    try:
        client = BridgeHttpClient(host=host, port=port, timeout_s=5.0)
        p_res = client.post("/overlay/push", {"thinking": "先看商店", "next_plan": "准备凑4连击", "output": "连击开局"})
        assert p_res["ok"] is True and p_res["seq"] == 1

        # /act 内联 thought & next_plan 自动推送 + 动作记录
        a_res = client.post(
            "/act",
            {
                "action": "key",
                "params": {"key": "v"},
                "dry_run": True,
                "thought": "切自动战斗防止超时",
                "next_plan": "本回合结束后看三选一补强",
            },
        )
        assert a_res["ok"] is True

        with urllib.request.urlopen(f"http://{host}:{port}/overlay/feed?since=0", timeout=3.0) as resp:
            feed = json.loads(resp.read().decode("utf-8"))
        assert feed["ok"] is True
        assert feed["latest_next_plan"] == "本回合结束后看三选一补强"
        assert len(feed["entries"]) >= 3  # push + inline thought + action receipt

        # 验证 DSH 原生工具 cw_overlay(command="say") 端到端推送
        dsh_mod = pathlib.Path.home() / ".dsh" / "profiles" / "desktop" / "node_modules" / "dsh-currency-wars" / "index.js"
        if dsh_mod.is_file():
            node_script = r"""
import { pathToFileURL } from 'node:url';
const plugin = await import(pathToFileURL(process.argv[1]).href);
const tools = new Map();
plugin.apply({ tools: { register: (t) => tools.set(t.name, t) }, logger: console }, { host: '127.0.0.1', port: Number(process.argv[2]) });
const r = await tools.get('cw_overlay').execute({ command: 'say', thinking: 'DSH思路测试', next_plan: 'DSH下一步测试', output: 'OK' });
console.log(JSON.stringify(r));
"""
            p = subprocess.run(
                ["node", "--input-type=module", "-e", node_script, str(dsh_mod), str(port)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=15,
            )
            assert p.returncode == 0, p.stderr
            dsh_r = json.loads(p.stdout.strip())
            assert dsh_r["ok"] is True

        clr = client.post("/overlay/clear", {})
        assert clr["ok"] is True and clr["cleared"] is True
    finally:
        srv.stop()

    # 4. 启动脚本与双端 SKILL.md 引导校验
    assert (ROOT / "cw_overlay.cmd").is_file()
    assert pathlib.Path(r"C:\Users\33867.LING\.gemini\config\plugins\currency-wars-cli\scripts\cw_overlay.cmd").is_file()
    for sp in (
        ROOT.parent / "cli_plugin" / "dsh" / "SKILL.md",
        pathlib.Path(r"C:\Users\33867.LING\.gemini\config\plugins\currency-wars-cli\skills\currency-wars-cli\SKILL.md"),
    ):
        txt = sp.read_text(encoding="utf-8")
        assert "overlay" in txt.lower() and ("接下来" in txt or "what you plan to do next" in txt)


def test_port_default_split_to_18766():
    from core.agent_bridge.protocol import DEFAULT_DAEMON_HOST, DEFAULT_DAEMON_PORT

    assert DEFAULT_DAEMON_HOST == "127.0.0.1"
    assert DEFAULT_DAEMON_PORT == 18766


def test_battle_force_only_effective_in_dry_run():
    bridge = CurrencyWarsBridge(dry_run=True, lazy_vision=True)
    dummy_frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    busy_rep = _mock_report()
    for d in busy_rep["detections"]:
        if d["class_name"] == "btn_battle":
            d["ocr_text"] = "敌方行动中"
    bridge.observe(frame_override=dummy_frame, report_override=busy_rep)
    assert bridge._last_snapshot["hud"]["in_action"] is True

    # 实机模式（非 dry_run）：force=True 仍必须强制拦截（移除实机 force 后门）
    real = CurrencyWarsBridge(dry_run=False, lazy_vision=True)
    real._last_ctx = bridge._last_ctx
    real._last_snapshot = bridge._last_snapshot
    real._handle_targets = bridge._handle_targets
    blocked_real = real.execute("battle", {"force": True})
    assert blocked_real["ok"] is False and blocked_real["reason"] == "in_action"

    # dry_run 演练模式：force=True 允许绕过（仅演练生效）
    bypass = bridge.execute("battle", {"force": True})
    assert bypass["ok"] is True


def test_battle_in_action_recomputed_from_last_ctx():
    # 快照 hud 为空但 _last_ctx 中 btn_battle 实时 OCR 为「行动中」时，仍须拦截出战
    bridge = CurrencyWarsBridge(dry_run=True, lazy_vision=True)
    dummy_frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    busy_rep = _mock_report()
    for d in busy_rep["detections"]:
        if d["class_name"] == "btn_battle":
            d["ocr_text"] = "我方行动中"
    snap = bridge.observe(frame_override=dummy_frame, report_override=busy_rep)
    assert snap["hud"]["in_action"] is True
    # 清空快照 hud 以模拟过期/缺失快照，仅凭 _last_ctx 重算
    bridge._last_snapshot = {"hud": {}}
    blocked = bridge.execute("battle")
    assert blocked["ok"] is False and blocked["reason"] == "in_action"


def test_equip_random_dice_slot_not_empty_guard():
    bridge = CurrencyWarsBridge(dry_run=True, lazy_vision=True)
    bridge._handle_targets = {
        "bag:0": {"handle": "bag:0", "name": "随便骰子", "box": [1680, 320, 1740, 380], "center": (1710, 350)},
        "front:0": {"handle": "front:0", "name": "阿格莱雅", "items": ["折叠小刀"], "box": [620, 360, 740, 480], "center": (680, 420)},
        "back:0": {"handle": "back:0", "name": "星期日", "items": [], "box": [620, 560, 740, 680], "center": (680, 620)},
    }
    blocked = bridge.execute("equip", {"bag": 0, "to": "front:0"})
    assert blocked["ok"] is False and blocked["reason"] == "slot_not_empty"
    allowed = bridge.execute("equip", {"bag": 0, "to": "back:0"})
    assert allowed["ok"] is True


def test_sell_protected_unit_guard():
    bridge = CurrencyWarsBridge(dry_run=True, lazy_vision=True)
    bridge._handle_targets = {
        "bench:0": {"handle": "bench:0", "name": "杨叔", "items": [], "box": [320, 860, 420, 960], "center": (370, 910)},
        "bench:1": {"handle": "bench:1", "name": "风堇", "items": [], "box": [440, 860, 540, 960], "center": (490, 910)},
    }
    blocked = bridge.execute("sell", {"bench": 0})
    assert blocked["ok"] is False and blocked["reason"] == "protected_unit"
    allowed = bridge.execute("sell", {"bench": 1})
    assert allowed["ok"] is True


def test_focus_action_dry_run_and_semantic_handle():
    bridge = CurrencyWarsBridge(dry_run=True, lazy_vision=True)
    res = bridge.execute("focus")
    assert res["ok"] is True and res["action"] == "focus"


def test_observe_shop_open_and_buy_shop_closed():
    bridge = CurrencyWarsBridge(dry_run=True, lazy_vision=True)
    dummy_frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    open_snap = bridge.observe(frame_override=dummy_frame, report_override=_mock_report())
    assert open_snap["hud"]["shop_open"] is True

    closed_rep = _mock_report()
    closed_rep["detections"] = [
        d for d in closed_rep["detections"]
        if d["class_name"] not in ("slot_shop", "btn_buy_exp")
    ]
    closed_snap = bridge.observe(frame_override=dummy_frame, report_override=closed_rep)
    assert closed_snap["hud"]["shop_open"] is False
    buy_res = bridge.execute("buy", {"index": 0})
    assert buy_res["ok"] is False and buy_res["reason"] == "shop_closed"


def test_battle_primary_excludes_confirm_button():
    bridge = CurrencyWarsBridge(dry_run=True, lazy_vision=True)
    dummy_frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    rep = _mock_report()
    rep["detections"] = [
        d for d in rep["detections"]
        if d["class_name"] not in ("btn_battle", "btn_confirm")
    ] + [{"class_name": "btn_battle", "box": [1680, 650, 1880, 740], "center": (1780, 695), "ocr_text": "确认"}]
    snap = bridge.observe(frame_override=dummy_frame, report_override=rep)
    assert snap["buttons"]["battle"] is None
    assert snap["buttons"]["confirm"] is not None
    assert snap["buttons"]["confirm"]["ocr"] == "确认"


def test_batch_top_level_results_and_nested_batch_forbidden():
    bridge = CurrencyWarsBridge(dry_run=True, lazy_vision=True)
    res = bridge.execute(
        "batch",
        {"actions": [{"action": "wait", "seconds": 0.01}, {"action": "key", "key": "v"}]},
    )
    assert res["ok"] is True
    assert isinstance(res["results"], list) and len(res["results"]) == 2
    assert res["completed"] == 2 and res["total"] == 2
    assert len(res["detail"]["results"]) == 2

    nested = bridge.execute("batch", {"actions": [{"action": "batch", "actions": [{"action": "wait"}]}]})
    assert nested["ok"] is False
    assert nested["results"][0]["reason"] == "nested_batch_not_allowed"


def test_status_exposes_ort_providers():
    bridge = CurrencyWarsBridge(dry_run=True, lazy_vision=True)
    st = bridge.status()
    assert "ort_providers" in st and st["ort_providers"] == []

    class _FakeSess:
        def get_providers(self):
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]

    class _FakeArc:
        sess = _FakeSess()

    class _FakeRec:
        device = "cuda:0"
        arcface_classifier = _FakeArc()
        yolo_model = None
        metric_engine = None

    bridge._recognizer = _FakeRec()
    st2 = bridge.status()
    assert st2["ort_providers"] == ["CUDAExecutionProvider", "CPUExecutionProvider"]


def test_requirements_declare_pyqt6_and_plugin_port():
    req = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    assert "PyQt6" in req and "win32" in req
    dsh_index = (ROOT.parent / "cli_plugin" / "dsh" / "index.js").read_text(encoding="utf-8")
    assert "18766" in dsh_index
    assert "'focus'" in dsh_index


def test_modal_state_disambiguated_from_shop():
    bridge = CurrencyWarsBridge(dry_run=True, lazy_vision=True)
    dummy_frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    modal_rep = {
        "resolution": (1920, 1080),
        "detections": [
            {"class_name": "slot_shop", "name": "策略A", "is_empty": False, "box": [320, 340, 620, 740], "center": (470, 540), "ocr_text": "投资策略A 连击+1"},
            {"class_name": "slot_shop", "name": "策略B", "is_empty": False, "box": [800, 340, 1100, 740], "center": (950, 540), "ocr_text": "投资策略B 经济+10"},
            {"class_name": "slot_shop", "name": "策略C", "is_empty": False, "box": [1280, 340, 1580, 740], "center": (1430, 540), "ocr_text": "投资策略C 装备箱"},
            {"class_name": "btn_battle", "box": [860, 860, 1060, 930], "center": (960, 895), "ocr_text": "确认选择"},
        ],
        "extra_info": {"modal_title_text": "选择投资策略"},
        "all_ocr_text": "选择投资策略 投资策略A 投资策略B 投资策略C 确认选择",
    }
    snap = bridge.observe(frame_override=dummy_frame, report_override=modal_rep)
    assert snap["hud"]["is_modal"] is True
    assert snap["hud"]["shop_open"] is False
    assert snap["shop"] == []
    assert snap["modal"]["card_count"] == 3
    assert snap["modal"]["cards"][0]["handle"] == "card:0"

    # 弹窗态误调 buy 必须拦截并提示改用 pick_card
    bad_buy = bridge.execute("buy", {"index": 0})
    assert bad_buy["ok"] is False and bad_buy["reason"] == "modal_active"
    # 正确走 pick_card 成功
    good_pick = bridge.execute("pick_card", {"handle": "card:1", "confirm": True})
    assert good_pick["ok"] is True


def test_unified_handle_aliases_and_dry_run_observe_after_note():
    bridge = CurrencyWarsBridge(dry_run=True, lazy_vision=True)
    dummy_frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    bridge.observe(frame_override=dummy_frame, report_override=_mock_report())

    assert bridge.execute("sell", {"handle": "bench:0"})["ok"] is True
    assert bridge.execute("sell", {"from": "bench:0"})["ok"] is True
    assert bridge.execute("click_item", {"handle": "bench:1"})["ok"] is True
    assert bridge.execute("click_item", {"from": "bench:1"})["ok"] is True
    assert bridge.execute("deploy", {"handle": "bench:0", "dst": "front"})["ok"] is True
    assert bridge.execute("swap", {"src": "front:0", "dst": "back:0"})["ok"] is True
    assert bridge.execute("equip", {"handle": "bag:0", "target": "front:0"})["ok"] is True
    assert bridge.execute("pickup_mineral", {"handle": "mineral:0"})["ok"] is True

    dry_obs = bridge.execute("refresh", {}, observe_after=True)
    assert dry_obs["ok"] is True
    assert dry_obs["detail"].get("observe_after_skipped") == "dry_run"


def test_unified_skill_md_has_state_routing_and_entry_rule():
    for sp in (
        ROOT.parent / "cli_plugin" / "dsh" / "SKILL.md",
        pathlib.Path.home() / ".agents" / "skills" / "currency-wars-cli" / "SKILL.md",
        pathlib.Path(r"C:\Users\33867.LING\.gemini\config\plugins\currency-wars-cli\skills\currency-wars-cli\SKILL.md"),
    ):
        txt = sp.read_text(encoding="utf-8")
        for token in ("is_modal", "shop_open", "in_action", "focus"):
            assert token in txt, f"{sp} missing {token}"
        assert ("pick_card" in txt) or ("pick-card" in txt), f"{sp} missing pick_card/pick-card"
        assert ("reset_match" in txt) or ("reset-match" in txt), f"{sp} missing reset_match/reset-match"


def test_cli_annotated_screenshot_is_ephemeral_and_redirects_repo_paths():
    from core.agent_bridge.runtime import (
        cleanup_cli_temp_captures,
        get_cli_temp_captures_dir,
        resolve_cli_annotated_output_path,
    )

    temp_dir = get_cli_temp_captures_dir()
    p_temp = resolve_cli_annotated_output_path("temp")
    assert p_temp == temp_dir / "live_annotated.jpg"

    # 误传 autochess 仓库内路径必须重定向到系统 TEMP，严禁在主仓落盘
    in_repo = ROOT / "logs" / "debug_unknown.png"
    p_redir = resolve_cli_annotated_output_path(str(in_repo))
    assert p_redir == temp_dir / "debug_unknown.png"
    assert not in_repo.exists()

    # bridge.close() 自动清理临时截图目录
    bridge = CurrencyWarsBridge(dry_run=True, lazy_vision=True)
    dummy_frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    snap = bridge.observe(frame_override=dummy_frame, report_override=_mock_report(), save_annotated="temp")
    assert snap["ok"] is True
    assert snap["annotated_image"] == str(temp_dir / "live_annotated.jpg")
    assert pathlib.Path(snap["annotated_image"]).is_file()
    bridge.close()
    assert not temp_dir.exists()
    cleanup_cli_temp_captures()


def test_standalone_cli_plugin_package_executes_query_summary():
    cli_plugin_dir = ROOT.parent / "cli_plugin"
    assert (cli_plugin_dir / "bridge.py").is_file()
    assert (cli_plugin_dir / "cw.cmd").is_file()
    assert (cli_plugin_dir / "dsh" / "index.js").is_file()
    p = subprocess.run(
        ["cmd", "/c", str(cli_plugin_dir / "cw.cmd"), "--direct", "query", "summary"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=25,
    )
    assert p.returncode == 0, p.stderr
    data = json.loads(p.stdout)
    assert data["ok"] is True and data["characters_count"] >= 50


def test_cli_trailing_flags_batch_file_and_json_usage_error(tmp_path):
    from core.agent_bridge import cli as cli_mod

    parser = cli_mod._build_parser()

    # 1. 全局参数后置（--direct / --pretty）与裸 --save-annotated 均必须正常解析
    ns_obs = parser.parse_args(["observe", "--image", "shot.png", "--direct", "--compact", "--save-annotated", "--pretty"])
    assert ns_obs.direct is True
    assert ns_obs.compact is True
    assert ns_obs.pretty is True
    assert ns_obs.save_annotated == "temp"

    # 2. act 共享参数后置（--observe-after / --dry-run / --thought / --with-hints / --compact）必须正常解析
    ns_act = parser.parse_args([
        "act", "buy", "--index", "2", "--observe-after", "--dry-run",
        "--with-hints", "--compact", "--thought", "测试思路", "--next-plan", "下一步",
    ])
    assert ns_act.act_cmd == "buy"
    assert ns_act.index == 2
    assert ns_act.observe_after is True
    assert ns_act.dry_run is True
    assert ns_act.observe_with_hints is True
    assert ns_act.observe_compact is True
    assert ns_act.thought == "测试思路"
    assert ns_act.next_plan == "下一步"

    # 3. 前置与后置混用时，后置不得用默认值覆盖前置标志
    ns_mix = parser.parse_args(["--direct", "--pretty", "act", "--dry-run", "buy", "--index", "1", "--observe-after"])
    assert ns_mix.direct is True
    assert ns_mix.pretty is True
    assert ns_mix.dry_run is True
    assert ns_mix.observe_after is True

    # 4. batch --file 解析正常
    bf = tmp_path / "batch.json"
    bf.write_text(json.dumps([{"action": "wait", "seconds": 0.01}]), encoding="utf-8")
    ns_batch = parser.parse_args(["act", "batch", "--file", str(bf), "--dry-run"])
    cmd, params = cli_mod._act_args_to_payload(ns_batch)
    assert cmd == "batch" and len(params["actions"]) == 1

    # 5. 非法 CLI 参数必须向 stdout 输出纯 UTF-8 JSON 错误回执而非纯文本崩溃
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONPATH"] = str(ROOT)
    p = subprocess.run(
        [sys.executable, "-m", "core.agent_bridge.cli", "act", "buy", "--no-such-flag"],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=15,
    )
    assert p.returncode == 2
    err_json = json.loads(p.stdout)
    assert err_json["ok"] is False and err_json["reason"] == "cli_usage_error"


def test_compact_observe_enriched_hints_and_no_duplicate_modal_cards():
    bridge = CurrencyWarsBridge(dry_run=True, lazy_vision=True)
    dummy_frame = np.zeros((1080, 1920, 3), dtype=np.uint8)

    # 给报告加两张 1★ 刻律德菈（模拟再买 1 张触发三合一）和两件散件装备（模拟可合成配方）
    rep = _mock_report()
    rep["detections"].append(
        {"class_name": "slot_bench", "name": "刻律德菈", "star": 1, "is_empty": False, "box": [560, 860, 660, 960], "center": (610, 910), "similarity": 0.94}
    )
    rep["detections"].append(
        {"class_name": "slot_bench", "name": "刻律德菈", "star": 1, "is_empty": False, "box": [680, 860, 780, 960], "center": (730, 910), "similarity": 0.94}
    )
    rep["detections"].append(
        {"class_name": "slot_item", "name": "折叠小刀", "is_empty": False, "box": [1680, 400, 1740, 460], "center": (1710, 430), "similarity": 0.91}
    )

    full_snap = bridge.observe(frame_override=dummy_frame, report_override=rep, with_hints=True, compact=False)
    compact_snap = bridge.observe(frame_override=dummy_frame, report_override=rep, with_hints=True, compact=True)

    # 正常商店态不再重复填充 modal.cards
    assert full_snap["hud"]["is_modal"] is False
    assert full_snap["modal"]["card_count"] == 0
    assert full_snap["modal"]["cards"] == []

    # compact 模式剥离冗余 box/center 且 JSON 明显更紧凑
    assert "box" not in compact_snap["board"]["front"][0]
    assert "center" not in compact_snap["board"]["front"][0]
    assert "box" not in compact_snap["shop"][0]
    assert "center" not in compact_snap["buttons"]["battle"]
    assert len(json.dumps(compact_snap, ensure_ascii=False)) < len(json.dumps(full_snap, ensure_ascii=False))

    # compact 观测后，所有语义句柄动作仍完全可用
    assert bridge.execute("buy", {"index": 0})["ok"] is True
    assert bridge.execute("equip", {"bag": 0, "to": "front:0"})["ok"] is True

    # 丰富的只读 hints：利息、商店对子/三合一状态、可直合配方
    hints = compact_snap["hints"]
    assert hints["interest"] == {"tier": 40, "gold_above_tier": 2, "next_tier_gap": 8}
    assert len(hints["shop_info"]) == 1
    assert hints["shop_info"][0]["name"] == "刻律德菈"
    assert hints["shop_info"][0]["owned_copies"] == 2
    assert hints["shop_info"][0]["upgrades_on_buy"] is True
    assert len(hints["craftable_recipes"]) >= 1


def test_not_observed_guard_and_deploy_position_warning():
    fresh = CurrencyWarsBridge(dry_run=True, lazy_vision=True)
    res = fresh.execute("buy", {"index": 0})
    assert res["ok"] is False and res["reason"] == "not_observed"

    # 若将 FRONT_ONLY 角色部署到后排，应附带非阻塞 position_warning 提示
    dummy_frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    rep = _mock_report()
    rep["detections"][3]["name"] = "阿格莱雅"  # bench:0 设为 FRONT_ONLY 角色
    fresh.observe(frame_override=dummy_frame, report_override=rep)
    dep = fresh.execute("deploy", {"bench": 0, "to": "back"})
    assert dep["ok"] is True
    assert "FRONT_ONLY" in dep["detail"].get("position_warning", "")


def test_query_validation_listing_suggestions_and_guides_cache():
    bridge = CurrencyWarsBridge(dry_run=True, lazy_vision=True)

    # 不存在的装备必须返回 ok=False，不得静默返回 ok=True
    bad_item = bridge.query("item", name="完全不存在的虚拟装备XYZ")
    assert bad_item["ok"] is False
    assert "suggestions" in bad_item

    # 空名称支持列出全部羁绊与按羁绊筛选角色
    all_bonds = bridge.query("bond", name="")
    assert all_bonds["ok"] is True and all_bonds["count"] >= 15

    combo_roles = bridge.query("role", name="", bond="连击")
    assert combo_roles["ok"] is True and combo_roles["count"] >= 4

    # 未知角色返回模糊候选建议
    bad_role = bridge.query("role", name="阿格莱")
    assert bad_role["ok"] is True and bad_role["role"]["name"] == "阿格莱雅"
    miss_role = bridge.query("role", name="完全不存在角色ZZZ")
    assert miss_role["ok"] is False and "suggestions" in miss_role

    # guides 查询命中内存缓存
    g1 = bridge.query("guides", bond="连击", limit=3)
    assert g1["ok"] is True and bridge._guides_cache is not None
    g2 = bridge.query("guides", bond="连击", limit=3)
    assert g2 == g1


def test_http_client_graceful_error_daemon_stop_idempotent_and_click_mode(monkeypatch):
    from core.agent_bridge import daemon as daemon_mod

    bridge = CurrencyWarsBridge(dry_run=True, lazy_vision=True)
    srv = BridgeDaemonServer(bridge, host="127.0.0.1", port=0, write_state_file=False)
    host, port = srv.start(blocking=False)
    try:
        client = BridgeHttpClient(host=host, port=port, timeout_s=5.0)
        # 404 端点应返回结构化 JSON 而非抛 HTTPError
        res_404 = client.post("/does-not-exist", {})
        assert res_404["ok"] is False and res_404["http_status"] == 404
    finally:
        srv.stop()

    # 未运行端口执行 stop_daemon_gracefully 应幂等返回 ok=True, stopped=False
    idle_stop = daemon_mod.stop_daemon_gracefully(host="127.0.0.1", port=port)
    assert idle_stop["ok"] is True and idle_stop["stopped"] is False

    # spawn_daemon_background 正确透传 click_mode
    popen_cmds = []

    class _DummyProc:
        pid = 54321

        def poll(self):
            return None

    health_seq = iter([None, {"ok": True, "admin": False, "daemon": {"running": True, "pid": 54321}}])
    monkeypatch.setattr(daemon_mod, "is_admin", lambda: False)
    monkeypatch.setattr(daemon_mod.subprocess, "Popen", lambda cmd, **kw: (popen_cmds.append(cmd) or _DummyProc()))
    monkeypatch.setattr(daemon_mod.BridgeHttpClient, "health", lambda self, timeout_s=1.5: next(health_seq, None))
    boot = daemon_mod.spawn_daemon_background(dry_run=True, click_mode="fast_restore", wait_ready_s=3.0)
    assert boot["ok"] is True
    assert "--click-mode" in popen_cmds[0] and "fast_restore" in popen_cmds[0]


def test_dsh_runcli_parses_nonzero_exit_json_and_cmd_files_ascii_safe():
    # 1. DSH index.js 在无守护进程下调用返回非零退出码的 CLI 查询，应正确解析 JSON 错误而非抛异常
    dsh_index = ROOT.parent / "cli_plugin" / "dsh" / "index.js"
    node_script = r"""
import { pathToFileURL } from 'node:url';
const plugin = await import(pathToFileURL(process.argv[1]).href);
const tools = new Map();
plugin.apply({ tools: { register: (t) => tools.set(t.name, t) }, logger: console }, { host: '127.0.0.1', port: 19999 });
const res = await tools.get('cw_query').execute({ kind: 'item', name: '完全不存在装备XYZ' });
console.log(JSON.stringify(res));
"""
    p = subprocess.run(
        ["node", "--input-type=module", "-e", node_script, str(dsh_index)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=25,
    )
    assert p.returncode == 0, p.stderr
    parsed = json.loads(p.stdout.strip())
    assert parsed["ok"] is False and "suggestions" in parsed

    # 2. 所有 .cmd 启动器均不得含非 ASCII 字符（防止中文 Windows GBK cmd.exe 吞掉换行符）
    cmd_files = [
        ROOT.parent / "cli_plugin" / "cw.cmd",
        ROOT.parent / "cli_plugin" / "cw_admin.cmd",
        ROOT.parent / "cli_plugin" / "cw_overlay.cmd",
        ROOT / "cw.cmd",
        ROOT / "cw_admin.cmd",
        ROOT / "cw_overlay.cmd",
        pathlib.Path(r"C:\Users\33867.LING\.gemini\config\plugins\currency-wars-cli\scripts\cw.cmd"),
        pathlib.Path(r"C:\Users\33867.LING\.gemini\config\plugins\currency-wars-cli\scripts\cw_admin.cmd"),
        pathlib.Path(r"C:\Users\33867.LING\.gemini\config\plugins\currency-wars-cli\scripts\cw_overlay.cmd"),
    ]
    for cf in cmd_files:
        raw = cf.read_text(encoding="utf-8")
        assert raw.isascii(), f"{cf} contains non-ASCII characters that may corrupt GBK cmd.exe parsing"


def test_cli_on_demand_slow_capture_and_json_first_skill_guidance():
    import time as _time
    from core.infra.capture import StarRailCapture

    # 1. CurrencyWarsBridge 默认使用 on_demand 按需单帧截屏（不启动后台 60fps start()）并遵守最小间隔
    class _FakeCapturer:
        def __init__(self):
            self.is_running = False
            self.start_calls = 0
            self.single_calls = 0
            self.max_fps = None

        def set_max_fps_override(self, fps):
            self.max_fps = fps

        def start(self):
            self.start_calls += 1
            self.is_running = True
            return True

        def capture_single_frame(self, timeout=2.0):
            self.single_calls += 1
            return np.zeros((1080, 1920, 3), dtype=np.uint8)

        def find_game_window(self):
            return (12345, "崩坏：星穹铁道")

    fake_cap = _FakeCapturer()
    bridge = CurrencyWarsBridge(
        dry_run=True,
        lazy_vision=True,
        capturer=fake_cap,
        capture_min_interval_s=0.06,
    )
    st = bridge.status()
    assert st["capture_mode"] == "on_demand"
    assert st["capture_fps"] == 2.0
    assert st["capture_min_interval_s"] == 0.06

    t0 = _time.monotonic()
    f1, src1 = bridge._grab_live_frame()
    f2, src2 = bridge._grab_live_frame()
    elapsed = _time.monotonic() - t0
    assert f1 is not None and src1 == "live:on_demand"
    assert f2 is not None and src2 == "live:on_demand"
    assert fake_cap.start_calls == 0  # 不拉起常驻高帧率后台线程
    assert fake_cap.single_calls == 2
    assert elapsed >= 0.05  # 生效最小截屏间隔节流

    # 动态 configure 可切换 capture_mode / capture_fps / capture_min_interval_s
    st2 = bridge.configure(capture_mode="stream", capture_fps=1.5, capture_min_interval_s=0.5)
    assert st2["capture_mode"] == "stream"
    assert st2["capture_fps"] == 1.5
    assert st2["capture_min_interval_s"] == 0.5
    assert fake_cap.max_fps == 1.5

    # 2. StarRailCapture(max_fps_override=1.0) 在首帧后节流高频 BGRA 帧
    cap = StarRailCapture(max_fps_override=1.0)
    bgra = np.zeros((64, 64, 4), dtype=np.uint8)
    cap._publish_bgra_frame(bgra)
    ts1 = cap._last_frame_ts
    cap._publish_bgra_frame(bgra)  # < 1.0s 内应直接跳过
    assert cap._last_frame_ts == ts1

    # 3. SKILL.md 与 DSH systemPrompt 明确引导以结构化 JSON 为主、尽量少读图
    for sp in (
        ROOT.parent / "cli_plugin" / "dsh" / "SKILL.md",
        pathlib.Path.home() / ".agents" / "skills" / "currency-wars-cli" / "SKILL.md",
        pathlib.Path(r"C:\Users\33867.LING\.gemini\config\plugins\currency-wars-cli\skills\currency-wars-cli\SKILL.md"),
    ):
        txt = sp.read_text(encoding="utf-8")
        assert "JSON-First" in txt and "on_demand" in txt, f"{sp} missing JSON-First / on_demand guidance"

    dsh_js = (ROOT.parent / "cli_plugin" / "dsh" / "index.js").read_text(encoding="utf-8")
    assert "JSON-First" in dsh_js and "capture_mode" in dsh_js


def test_observe_default_compact_lite_fields_and_frame_dedup():
    bridge = CurrencyWarsBridge(dry_run=True, lazy_vision=True)
    dummy_frame = np.full((1080, 1920, 3), 115, dtype=np.uint8)

    # 1. 默认 compact=True（剥离 box/center），compact=False 完整保留
    default_snap = bridge.observe(frame_override=dummy_frame, report_override=_mock_report())
    assert "box" not in default_snap["board"]["front"][0]
    assert "center" not in default_snap["board"]["front"][0]
    full_snap = bridge.observe(frame_override=dummy_frame, report_override=_mock_report(), compact=False)
    assert "box" in full_snap["board"]["front"][0] and "center" in full_snap["board"]["front"][0]

    # 2. lite=True 控制在 300 字符以内，仅含 state + hud 核心字段
    lite_snap = bridge.observe(frame_override=dummy_frame, report_override=_mock_report(), lite=True)
    lite_json = json.dumps(lite_snap, ensure_ascii=False)
    assert len(lite_json) <= 300, f"lite payload too large ({len(lite_json)} chars): {lite_json}"
    assert "board" not in lite_snap and "bench" not in lite_snap and "shop" not in lite_snap
    assert lite_snap["state"]["id"] != "unknown"
    assert lite_snap["hud"]["gold"] == 42

    # 3. 点路径 fields=[...] 投影精确生效
    proj = bridge.observe(
        frame_override=dummy_frame,
        report_override=_mock_report(),
        fields=["state.id", "hud.gold", "hud.in_action"],
    )
    assert set(proj.keys()).issubset({"ok", "frame_id", "state", "hud"})
    assert proj["hud"] == {"gold": 42, "in_action": False}

    # 4. 真实相同帧连续 observe 触发 unchanged=True 去重，跳过第二次视觉推理
    class _CountingRec:
        def __init__(self):
            self.calls = 0

        def recognize(self, frame, run_ocr=True, run_metric=True):
            self.calls += 1
            return _mock_report()

    rec = _CountingRec()
    b2 = CurrencyWarsBridge(dry_run=True, lazy_vision=True, recognizer=rec)
    s1 = b2.observe(frame_override=dummy_frame, lite=True)
    s2 = b2.observe(frame_override=dummy_frame, lite=True)
    assert rec.calls == 1
    assert s1.get("unchanged") is False
    assert s2.get("unchanged") is True
    assert s2["frame_id"] == s1["frame_id"]


def test_run_ocr_false_null_hud_and_unknown_auto_diagnostics():
    bridge = CurrencyWarsBridge(dry_run=True, lazy_vision=True)
    frame = np.full((1080, 1920, 3), 90, dtype=np.uint8)

    # 1. run_ocr=False 时不得将未观测到的 gold/pop 静默回落成 0
    no_ocr_rep = {
        "resolution": (1920, 1080),
        "detections": [
            {"class_name": "btn_battle", "box": [1680, 650, 1880, 740], "center": (1780, 695)},
        ],
        "extra_info": {},
        "all_ocr_text": "",
    }
    snap_no_ocr = bridge.observe(frame_override=frame, report_override=no_ocr_rep, run_ocr=False)
    assert snap_no_ocr["hud"]["ocr"] is False
    assert snap_no_ocr["hud"]["gold"] is None
    assert snap_no_ocr["hud"]["current_pop"] is None
    assert snap_no_ocr["hud"]["max_pop"] is None

    # 2. state.id == "unknown" 自动附带像素诊断（brightness/diff_mean/dhash）
    unk_rep = {"resolution": (1920, 1080), "detections": [], "extra_info": {}, "all_ocr_text": ""}
    snap_unk = bridge.observe(frame_override=frame, report_override=unk_rep)
    assert snap_unk["state"]["id"] == "unknown"
    assert "diagnostics" in snap_unk
    assert snap_unk["diagnostics"]["brightness"] == 90.0
    assert len(snap_unk["diagnostics"]["dhash"]) == 16


def test_item_query_inlines_builds_into_and_effect():
    bridge = CurrencyWarsBridge(dry_run=True, lazy_vision=True)
    knife = bridge.query("item", name="折叠小刀")
    assert knife["ok"] is True
    assert knife["item"]["is_basic"] is True
    assert knife["item"]["effect"]
    assert isinstance(knife["item"].get("builds_into"), list) and len(knife["item"]["builds_into"]) >= 3
    assert "partner" in knife["item"]["builds_into"][0]


def test_wait_until_local_poll_and_foreground_guard_not_silent():
    # 1. wait_until 在本地轮询直到 in_action 翻 False，仅 1 次调用返回最新快照
    bridge = CurrencyWarsBridge(dry_run=False, lazy_vision=True, capture_min_interval_s=0.0)
    seq_frames = [
        (np.full((1080, 1920, 3), 20, dtype=np.uint8), "live:on_demand"),
        (np.full((1080, 1920, 3), 80, dtype=np.uint8), "live:on_demand"),
        (np.full((1080, 1920, 3), 160, dtype=np.uint8), "live:on_demand"),
    ]
    call_idx = {"i": 0}

    def _fake_grab(timeout_s=2.0):
        idx = min(call_idx["i"], len(seq_frames) - 1)
        return seq_frames[idx]

    class _SeqRec:
        def recognize(self, frame, run_ocr=True, run_metric=True):
            idx = call_idx["i"]
            call_idx["i"] += 1
            rep = _mock_report()
            if idx < 2:
                for d in rep["detections"]:
                    if d["class_name"] == "btn_battle":
                        d["ocr_text"] = "敌方行动中"
            return rep

    bridge._grab_live_frame = _fake_grab
    bridge._recognizer = _SeqRec()

    res = bridge.execute("wait_until", {"until": "ready", "timeout_s": 5.0, "poll_interval_s": 0.1})
    assert res["ok"] is True
    assert res["detail"]["matched"] is True
    assert res["detail"]["polls"] == 3
    assert res["observation"]["hud"]["in_action"] is False

    # 2. 前台守护拦截绝不静默返回 ok=True：统一返回 ok=False, skipped=True, reason="window_not_foreground"
    class _BgExec:
        dry_run = False
        require_foreground = True
        default_mode = None

        def get_game_hwnd(self):
            return 99999

        def is_game_foreground(self, hwnd=None):
            return False

    bridge._executor = _BgExec()
    for act_name, act_params in (
        ("buy", {"index": 0}),
        ("refresh", {}),
        ("key", {"key": "v"}),
        ("click", {"x": 0.5, "y": 0.5, "normalized": True}),
    ):
        blocked = bridge.execute(act_name, act_params)
        assert blocked["ok"] is False, f"{act_name} should fail when not foreground"
        assert blocked["skipped"] is True
        assert blocked["reason"] == "window_not_foreground"


def test_status_lite_wait_collapse_and_dsh_auto_output_mirror():
    import urllib.request
    from core.agent_bridge.overlay_feed import OverlayFeedStore

    # 1. OverlayFeedStore 折叠连续重复「等待」动作，不把真实思路挤出悬浮窗
    store = OverlayFeedStore()
    store.push(thinking="买刻律德菈", next_plan="进战斗")
    store.push(action="等待 2.50s", kind="action", ok=True)
    store.push(action="等待 2.50s", kind="action", ok=True)
    store.push(action="等待 2.50s", kind="action", ok=True)
    snap_feed = store.snapshot()
    assert len(snap_feed["entries"]) == 2
    assert snap_feed["entries"][-1]["repeat_count"] == 3
    assert "×3" in snap_feed["entries"][-1]["action"]

    # 2. /health?lite=1 + DSH agent/turn-stopping 自动把 Agent 回复镜像到 /overlay/push
    bridge = CurrencyWarsBridge(dry_run=True, lazy_vision=True)
    srv = BridgeDaemonServer(bridge, host="127.0.0.1", port=0, write_state_file=False, auto_overlay=False)
    host, port = srv.start(blocking=False)
    try:
        client = BridgeHttpClient(host=host, port=port, timeout_s=5.0)
        st_lite = client.health(lite=True)
        assert st_lite is not None and st_lite["ok"] is True
        assert set(st_lite.keys()) == {"ok", "admin", "dry_run", "window", "daemon"}
        assert "ort_providers" not in st_lite

        dsh_index = ROOT.parent / "cli_plugin" / "dsh" / "index.js"
        node_script = r"""
import { pathToFileURL } from 'node:url';
const plugin = await import(pathToFileURL(process.argv[1]).href);
const port = Number(process.argv[2]);
const tools = new Map();
const listeners = new Map();
const mockCtx = {
  tools: { register: (t) => tools.set(t.name, t) },
  on: (ev, fn) => { listeners.set(ev, fn); return () => listeners.delete(ev); },
  effect: (fn) => fn(),
  logger: console,
};
plugin.apply(mockCtx, { host: '127.0.0.1', port });
const events = [
  { type: 'assistant/message', data: { message: { content: [
    { type: 'thinking', thinking: '2-2有37金币，准备凑4连击' },
    { type: 'text', text: '已买下刻律德菈并给万敌合出武器大师，本回合稳赢。' },
  ] } } },
];
const fakeSession = { id: 'sess_test_1', seq: events.length, header: { origin: 'user' }, eventAt: (i) => events[i] };
await tools.get('cw_status').execute({ lite: true }, { session: fakeSession });
const onStop = listeners.get('agent/turn-stopping');
if (onStop) onStop({ agent: { id: 'sess_test_1', session: fakeSession } });
await new Promise((r) => setTimeout(r, 350));
console.log(JSON.stringify({ ok: true, hasHook: Boolean(onStop) }));
"""
        p = subprocess.run(
            ["node", "--input-type=module", "-e", node_script, str(dsh_index), str(port)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=20,
        )
        assert p.returncode == 0, p.stderr
        node_res = json.loads(p.stdout.strip())
        assert node_res["hasHook"] is True

        with urllib.request.urlopen(f"http://{host}:{port}/overlay/feed?since=0", timeout=3.0) as resp:
            feed = json.loads(resp.read().decode("utf-8"))
        assert "刻律德菈" in feed.get("latest_output", "")
        assert "4连击" in feed.get("latest_thinking", "")
    finally:
        srv.stop()









