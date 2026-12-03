# -*- coding: utf-8 -*-
"""cw_sim/tests/test_mechanics_audit.py - 代理 1 机制边界审核测试（数据独立性 + 经济/卡池/晶矿/全节点）

覆盖范围：
  A. 零外部依赖与数据独立性（禁止 autochess/core/torch/cv2，清理冗余快照与旧工具）
  B. 经济硬性不变量（Lv3 起始、人口=等级、连胜 1/2/3、利息 10G+1 上限 5 + 词缀修正）
  C. 3 合 1 级联（9 张直接 3★ / 2×2★+2×1★+1 张 / 装备与星徽迁移 / 溢出装备回背包）
  D. 9 张卡池与晶矿异步独立（双向场景 + 3★ 封池 + 商店库存不变量）
  E. 全 9 类节点 + 基础晶矿球 + 锁店 + 星徽生效 + 拆装扳手全卸
  F. effect_parser 覆盖率（72 环境 / 304 策略 / 82 光环 / 53 词缀）与高频关键词
  G. 词缀机制开关（供不应求 / 成长的烦恼 / 变宝为废）
"""
from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from cw_sim import (  # noqa: E402
    SimConfig,
    SimMineralOrb,
    SimShopSlot,
    StandaloneCurrencyWarEnv,
    load_sim_data,
)
from cw_sim.card_pool import SharedCardPool  # noqa: E402
from cw_sim.effect_parser import parse_affix_effect, parse_modal_effect  # noqa: E402
from cw_sim.nodes import resolve_modal_node  # noqa: E402

_SIM_DIR = Path(__file__).resolve().parents[1]
_DATA_DIR = _SIM_DIR / "data"
_MECHANIC_MODULES = (
    "data_loader.py", "effect_parser.py", "card_pool.py", "nodes.py",
    "environment.py", "schemas.py", "combat_model.py", "agents.py",
    "self_play.py", "self_iterate.py", "calibrator.py", "cli.py", "__init__.py",
)


class _FirstPickAgent:
    """最小确定性智能体：总是选第一个选项，不刷新，不做整备。"""

    def choose_modal_card(self, modal_kind, options, env):
        if not options:
            return {}
        if modal_kind in ("tea_break", "chimera_garden"):
            return max(options, key=lambda o: float(o.get("weight", 0.0) or 0.0))
        return options[0]

    def choose_halo_target(self, env, halo_card):
        return env.field_units[0].role_name if env.field_units else ""

    def act_prep(self, env, *, stage_id, plane, node_type):
        return []


def _make_env(seed: int = 7, **cfg) -> StandaloneCurrencyWarEnv:
    return StandaloneCurrencyWarEnv(SimConfig(seed=seed, **cfg))


class TestIndependenceAndDataLayout(unittest.TestCase):
    """A. 攻击面最小化：运行期模块零外部依赖，冗余快照与旧工具已清理。"""

    def test_runtime_modules_have_no_autochess_or_heavy_imports(self) -> None:
        forbidden = ("autochess", "core", "torch", "cv2", "numpy", "pandas")
        offenders = []
        for name in _MECHANIC_MODULES:
            path = _SIM_DIR / name
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                mods = []
                if isinstance(node, ast.Import):
                    mods = [a.name for a in node.names]
                elif isinstance(node, ast.ImportFrom):
                    mods = [node.module or ""]
                for mod in mods:
                    root = str(mod).split(".")[0]
                    if root in forbidden:
                        offenders.append(f"{name}: {mod}")
        self.assertEqual(offenders, [], f"发现外部依赖: {offenders}")

    def test_only_sync_tool_may_touch_autochess_data(self) -> None:
        for name in _MECHANIC_MODULES + ("sync_data.py",):
            text = (_SIM_DIR / name).read_text(encoding="utf-8")
            if name == "sync_data.py":
                self.assertIn("autochess", text)
                continue
            for token in ("autochess/", "autochess\\\\", "../autochess", "core.decision"):
                self.assertNotIn(token, text, f"{name} 运行期不应引用 {token}")

    def test_redundant_snapshot_and_legacy_tool_removed(self) -> None:
        self.assertFalse((_DATA_DIR / "ssot_snapshot.json").exists(), "冗余 ssot_snapshot.json 应已清理")
        self.assertFalse((_SIM_DIR / "tools").exists(), "与 sync_data.py 重复的 tools/ 应已清理")
        referenced = []
        for path in _SIM_DIR.rglob("*.py"):
            if "tests" in path.parts:
                continue
            text = path.read_text(encoding="utf-8")
            if "ssot_snapshot" in text or "cw_sim.tools" in text:
                referenced.append(str(path.relative_to(_SIM_DIR)))
        self.assertEqual(referenced, [])

    def test_data_pack_is_self_contained(self) -> None:
        bundle = load_sim_data()
        self.assertGreaterEqual(len(bundle.characters), 55)
        self.assertEqual(len(bundle.stage_flow), 23)
        self.assertEqual(len(bundle.affix_effects), 53)
        self.assertGreaterEqual(len(bundle.env_cards), 72)
        self.assertGreaterEqual(len(bundle.strategy_cards), 300)
        self.assertGreaterEqual(len(bundle.halo_cards), 82)
        self.assertGreaterEqual(len(bundle.emblems), 20)
        self.assertEqual(len(bundle.synthesis_recipes), 36)


class TestEconomyInvariants(unittest.TestCase):
    """B. 经济硬性规则：Lv3 起始、人口=等级、连胜 1/2/3、利息 10G+1 上限 5。"""

    def setUp(self) -> None:
        self.bundle = load_sim_data()

    def test_initial_level_population_and_max_level(self) -> None:
        env = _make_env()
        self.assertEqual(env.level, 3)
        self.assertEqual(env.exp, 0)
        self.assertEqual(env.max_pop, 3)
        self.assertEqual(env.current_pop, 0)
        for lvl in range(1, 11):
            env.level = lvl
            self.assertEqual(env.max_pop, lvl, f"Lv{lvl} 人口必须等于等级")
        env.level = env.max_level
        self.assertIsNone(env.exp_to_next_level())
        self.assertFalse(env.buy_exp())

    def test_extra_pop_is_capped_and_additive(self) -> None:
        env = _make_env()
        env.apply_effect_delta({"extra_pop": 1})
        self.assertEqual(env.max_pop, 4)
        for _ in range(5):
            env.apply_effect_delta({"extra_pop": 1})
        self.assertEqual(env.modifiers.extra_pop, 3, "额外人口上限应封顶 +3")
        self.assertEqual(env.max_pop, 6)

    def test_win_streak_one_two_three_and_loss_reset(self) -> None:
        env = _make_env()
        expected = {0: 0, 1: 1, 2: 2, 3: 3, 4: 3, 9: 3}
        for streak, bonus in expected.items():
            self.assertEqual(env.compute_win_streak_bonus(streak), bonus)
        self.assertIsNone(self.bundle.economy.get("loss_streak_bonus"), "不存在连败奖励")
        env.win_streak = 4
        self.assertEqual(env.compute_win_streak_bonus(), 3, "默认取当前连胜")

    def test_interest_step_and_cap_and_affix_delta(self) -> None:
        env = _make_env()
        for gold, expected in ((0, 0), (9, 0), (10, 1), (19, 1), (20, 2), (49, 4), (50, 5), (99, 5)):
            self.assertEqual(env.compute_interest(gold), expected, f"gold={gold}")
        env.modifiers.interest_cap_delta = 2
        self.assertEqual(env.compute_interest(80), 7, "利息上限 +2 后 80G 应吃到 7 息")
        self.assertEqual(env.compute_interest(50), 5)
        self.assertEqual(env.compute_interest(200), 7, "上限 = 5 + interest_cap_delta")
        env.modifiers.interest_cap_delta = -5
        self.assertEqual(env.compute_interest(90), 0, "利息上限被压到 0 后不再有息")
        # 策略/词缀文本可直接抬高利息上限
        self.assertEqual(parse_modal_effect("金融奇才", "利息上限+1").get("interest_cap_delta"), 1)

    def test_exp_table_and_level_up_cascade(self) -> None:
        env = _make_env()
        self.assertEqual(env.exp_to_next_level(3), 6)
        ups = env.add_exp(6)
        self.assertEqual(ups, 1)
        self.assertEqual(env.level, 4)
        self.assertEqual(env.add_exp(200) >= 1, True)
        self.assertLessEqual(env.level, env.max_level)


class TestMergeCascade(unittest.TestCase):
    """C. 1★→2★→3★ 级联 3 合 1 与装备/星徽迁移。"""

    def setUp(self) -> None:
        self.bundle = load_sim_data()
        self.spec = sorted(
            (s for s in self.bundle.characters.values() if s.cost == 1), key=lambda s: s.name
        )[0]

    def test_nine_copies_directly_make_three_star(self) -> None:
        env = _make_env()
        for _ in range(9):
            env.add_hero_to_roster(self.spec)
        owned = [u for u in env.bench_units + env.field_units if u.role_name == self.spec.name]
        self.assertEqual(len(owned), 1)
        self.assertEqual(owned[0].star, 3)
        self.assertEqual(owned[0].copies_consumed, 9)
        self.assertIn(self.spec.name, env.get_three_star_roles())

    def test_two_two_star_plus_two_one_star_plus_one(self) -> None:
        env = _make_env()
        for _ in range(8):
            env.add_hero_to_roster(self.spec)
        stars = sorted(u.star for u in env.bench_units if u.role_name == self.spec.name)
        self.assertEqual(stars, [1, 1, 2, 2], "8 张应构成 2×2★ + 2×1★")
        env.add_hero_to_roster(self.spec)
        owned = [u for u in env.bench_units + env.field_units if u.role_name == self.spec.name]
        self.assertEqual(len(owned), 1)
        self.assertEqual(owned[0].star, 3, "第 9 张应级联成 3★")

    def test_merge_migrates_emblem_and_keeps_bond(self) -> None:
        env = _make_env()
        env.add_hero_to_roster(self.spec)
        env.add_hero_to_roster(self.spec)
        host, cons = env.bench_units[0], env.bench_units[1]
        env.deploy_unit(host.uid)
        emblems = sorted(self.bundle.emblems)[:3]
        # 宿主 2 件（上阵 + 装备更多 → 成为合并宿主），被吃单位 1 件星徽
        for emb in emblems[:2]:
            env.bag_items = [emb]
            self.assertTrue(env.equip_bag_item(0, host.uid))
        env.bag_items = [emblems[2]]
        self.assertTrue(env.equip_bag_item(0, cons.uid), "备战席角色也应可穿装备")
        self.assertEqual(cons.equipped_items, [emblems[2]])
        self.assertEqual(cons.emblem_bonds, [self.bundle.emblems[emblems[2]]])

        env.add_hero_to_roster(self.spec)
        self.assertEqual(host.star, 2)
        self.assertIn(emblems[2], host.equipped_items, "装备应迁移到合并宿主")
        self.assertIn(self.bundle.emblems[emblems[2]], host.emblem_bonds, "星徽羁绊应同步迁移")
        self.assertNotIn(cons, env.bench_units + env.field_units)

    def test_merge_overflow_items_return_to_bag_even_when_full(self) -> None:
        env = _make_env()
        env.add_hero_to_roster(self.spec)
        env.add_hero_to_roster(self.spec)
        host, cons = env.bench_units[0], env.bench_units[1]
        env.deploy_unit(host.uid)
        # 宿主穿满 3 件（用星徽避免自动 2 合 1）
        emblems = sorted(self.bundle.emblems)[:3]
        for idx, emb in enumerate(emblems):
            env.bag_items = [emb]
            self.assertTrue(env.equip_bag_item(0, host.uid))
        self.assertEqual(len(host.equipped_items), 3)
        basic = self.bundle.basic_items[0]
        env.bag_items = [basic]
        self.assertTrue(env.equip_bag_item(0, cons.uid))
        # 背包塞满，合并时溢出装备必须回背包而不是蒸发
        env.bag_items = ["占位散件"] * env.config.max_bag_items
        env.bag_overflow = 0
        env.add_hero_to_roster(self.spec)
        self.assertEqual(host.star, 2)
        self.assertIn(basic, env.bag_items, "溢出装备必须回到背包")
        self.assertGreaterEqual(env.bag_overflow, 1)
        self.assertGreater(len(env.bag_items), env.config.max_bag_items)


class TestCardPoolAndCrystal(unittest.TestCase):
    """D. 9 张卡池 + 晶矿掉落与未刷新商店异步独立（双向场景）。"""

    def setUp(self) -> None:
        self.bundle = load_sim_data()
        self.spec = sorted(
            (s for s in self.bundle.characters.values() if s.cost == 1), key=lambda s: s.name
        )[0]

    def test_pool_defaults_and_shop_inventory_invariant(self) -> None:
        env = _make_env()
        self.assertEqual(env.pool.copies_per_card, 9)
        # 分费卡池（客观审计 P0/P1 校准）：1/2/3/4/5 费分别为 24/20/16/11/9 张，
        # 其中 5 费严格等于 SSOT 的 default_copies_per_card=9（不随低费上调）。
        caps = {cost: env.pool.copies_for_role(
            next(s.name for s in self.bundle.characters.values() if s.cost == cost)
        ) for cost in range(1, 6)}
        self.assertEqual(caps, {1: 24, 2: 20, 3: 16, 4: 11, 5: 9})
        self.assertTrue(env.pool.crystal_drop_independent_of_shop)
        for _ in range(6):
            env.refresh_shop(free=True)
        occupancy = env.pool.shop_occupancy(env.shop_slots)
        roster = {}
        for unit in env.field_units + env.bench_units:
            roster[unit.role_name] = roster.get(unit.role_name, 0) + unit.copies_consumed
        self.assertTrue(env.shop_slots, "刷新 6 次后商店不应为空")
        for slot in env.shop_slots:
            cap = env.pool.copies_for_role(slot.role_name)
            total = (env.pool.copies_left(slot.role_name) + occupancy.get(slot.role_name, 0)
                     + roster.get(slot.role_name, 0))
            self.assertLessEqual(total, cap, f"{slot.role_name} 超发: {total} > {cap}")

    def test_crystal_three_star_keeps_unrefreshed_shop_card(self) -> None:
        env = _make_env()
        hero = self.spec.name
        for _ in range(8):
            env.add_hero_to_roster(self.spec)
        env.pool.remaining[hero] = 0
        env.shop_slots = [
            SimShopSlot(slot_idx=0, role_name=hero, cost=self.spec.cost,
                        bonds=self.spec.bonds, purchased=False, drawn_from_pool=True)
        ]
        env.open_mineral_orbs([SimMineralOrb(kind="hero", value=hero)])
        self.assertIn(hero, env.get_three_star_roles(), "晶矿第 9 张应直接凑成 3★")
        self.assertEqual(env.shop_slots[0].role_name, hero, "未刷新商店必须仍保留该卡")
        self.assertFalse(env.shop_slots[0].purchased)
        # 刷新后才应封池
        env.refresh_shop(free=True)
        self.assertNotIn(hero, [s.role_name for s in env.shop_slots])

    def test_crystal_drops_card_already_held_by_shop(self) -> None:
        pool = SharedCardPool(self.bundle)
        hero = self.spec.name
        pool.remaining[hero] = 0  # 该角色 9 张已被商店/阵容占满
        import random as _random
        rng = _random.Random(2026)
        drawn = set()
        for _ in range(2000):
            spec = pool.draw_crystal_hero(1, rng, preferred_cost=self.spec.cost)
            if spec is not None:
                drawn.add(spec.name)
        self.assertIn(hero, drawn, "晶矿应独立于商店剩余张数，仍能掉出该角色")
        self.assertGreaterEqual(pool.crystal_drops_beyond_pool, 1)

    def test_three_star_role_never_enters_shop_or_crystal(self) -> None:
        env = _make_env(seed=11)
        hero = self.spec.name
        for _ in range(9):
            env.add_hero_to_roster(self.spec)
        for _ in range(10):
            env.refresh_shop(free=True)
            self.assertNotIn(hero, [s.role_name for s in env.shop_slots])
        pool = env.pool
        import random as _random
        rng = _random.Random(9)
        for _ in range(400):
            spec = pool.draw_crystal_hero(env.level, rng, preferred_cost=self.spec.cost,
                                          three_star_roles=env.get_three_star_roles())
            if spec is not None:
                self.assertNotEqual(spec.name, hero)

    def test_sell_refund_and_pool_return(self) -> None:
        env = _make_env()
        env.add_hero_to_roster(self.spec)
        unit = env.bench_units[0]
        left = env.pool.copies_left(self.spec.name)
        gold_before = env.gold
        refund = env.sell_unit(unit.uid)
        self.assertEqual(refund, self.bundle.economy["sell_refund_table"][str(self.spec.cost)]["1"])
        self.assertEqual(env.gold, gold_before + refund)
        cap = env.pool.copies_for_role(self.spec.name)
        self.assertEqual(cap, env.pool.DEFAULT_COPIES_BY_COST[self.spec.cost], "分费卡池上限")
        self.assertEqual(env.pool.copies_left(self.spec.name), min(cap, left + 1))


class TestNodesAndMechanics(unittest.TestCase):
    """E. 全 9 类节点、基础晶矿球、锁店、星徽生效与拆装扳手。"""

    def setUp(self) -> None:
        self.bundle = load_sim_data()
        self.agent = _FirstPickAgent()
        self.spec = sorted(
            (s for s in self.bundle.characters.values() if s.cost == 1), key=lambda s: s.name
        )[0]

    def test_stage_flow_uses_expected_node_and_modal_kinds(self) -> None:
        node_types = {s["node_type"] for s in self.bundle.stage_flow}
        self.assertTrue(node_types <= {"combat", "supply", "encounter", "boss"})
        modal_kinds = set()
        for stage in self.bundle.stage_flow:
            modal_kinds.update(stage.get("triggers_modal") or [])
        # S2 阶段流程：遭遇/补给节点会独立触发 encounter / supply 弹窗；
        # 奇美拉花园（chimera_garden）已不在 S2 节点流程中触发（nodes.resolve_modal_node 仍可单独调用）。
        self.assertEqual(
            modal_kinds,
            {"env_select", "strategy_select", "tea_break", "protagonist_halo",
             "boss_preview", "supply", "encounter"},
        )
        boss_stages = [s["stage_id"] for s in self.bundle.stage_flow if s["node_type"] == "boss"]
        self.assertEqual(boss_stages, ["1-9", "2-7", "3-7"])

    def test_every_modal_kind_produces_an_event(self) -> None:
        env = _make_env(seed=5)
        env.add_hero_to_roster(self.spec)
        env.deploy_unit(env.bench_units[0].uid)
        for kind in ("env_select", "strategy_select", "supply", "encounter",
                     "tea_break", "chimera_garden", "protagonist_halo", "boss_preview"):
            label, mult = resolve_modal_node(env, self.agent, kind, stage_id="2-1", plane=2)
            self.assertIsNotNone(label, f"节点 {kind} 未被处理")
            self.assertTrue(str(label).strip(), f"节点 {kind} 事件标签为空")
            self.assertGreaterEqual(float(mult), 1.0)

    def test_modal_selection_records_real_card_names(self) -> None:
        env = _make_env(seed=6)
        resolve_modal_node(env, self.agent, "env_select", stage_id="1-1", plane=1)
        self.assertTrue(env.modifiers.selected_env, "投资环境名称不能为空（title/name 兼容）")
        resolve_modal_node(env, self.agent, "strategy_select", stage_id="1-3", plane=1)
        self.assertEqual(len(env.modifiers.selected_strategies), 1)
        self.assertTrue(env.modifiers.selected_strategies[0])
        resolve_modal_node(env, self.agent, "strategy_select", stage_id="2-3", plane=2)
        self.assertEqual(len(set(env.modifiers.selected_strategies)), 2, "策略不应重复")

    def test_tea_break_chimera_and_supply_come_from_data(self) -> None:
        env = _make_env(seed=8)
        before_hp = env.hp
        env.hp = 40
        resolve_modal_node(env, self.agent, "tea_break", stage_id="1-7", plane=1)
        self.assertNotEqual(env.hp, 40, "低血时茶歇选项应带来可见收益")
        env.hp = before_hp
        gold_before = env.gold
        resolve_modal_node(env, self.agent, "chimera_garden", stage_id="1-1", plane=1)
        self.assertTrue(env.modifiers.team_dps_mult > 1.0 or env.gold > gold_before)
        bag_before = len(env.bag_items)
        resolve_modal_node(env, self.agent, "supply", stage_id="1-3", plane=1)
        self.assertTrue(len(env.bag_items) > bag_before or len(env.bench_units) > 0)

    def test_encounter_high_risk_raises_enemy_mult(self) -> None:
        env = _make_env(seed=9)

        class _HighRisk(_FirstPickAgent):
            def choose_modal_card(self, modal_kind, options, env):
                if modal_kind == "encounter":
                    for opt in options:
                        if opt.get("risk") == "high":
                            return opt
                return options[0] if options else {}

        _, mult = resolve_modal_node(env, _HighRisk(), "encounter", stage_id="1-5", plane=1)
        self.assertGreater(mult, 1.0, "高危遭遇应提高当关敌方战力")

    def test_shop_lock_keeps_slots_for_one_node(self) -> None:
        env = _make_env(seed=12)
        env.refresh_shop(free=True)
        names = [s.role_name for s in env.shop_slots]
        env.lock_shop()
        self.assertTrue(env.shop_locked)
        env.step_round(self.agent)
        self.assertEqual([s.role_name for s in env.shop_slots][: len(names)], names[: len(env.shop_slots)])
        self.assertFalse(env.shop_locked, "锁店在节点结算后应自动解锁")
        self.assertTrue(env.toggle_shop_lock())
        self.assertFalse(env.toggle_shop_lock())

    def test_emblem_grants_bond_and_wrench_detaches_all(self) -> None:
        env = _make_env(seed=13)
        env.add_hero_to_roster(self.spec)
        unit = env.bench_units[0]
        env.deploy_unit(unit.uid)
        emblems = sorted(self.bundle.emblems)[:3]
        env.bag_items = list(emblems)
        for _ in range(3):
            self.assertTrue(env.equip_bag_item(0, unit.uid))
        self.assertEqual(len(unit.equipped_items), 3)
        self.assertEqual(len(unit.emblem_bonds), 3)
        for bond in unit.emblem_bonds:
            self.assertIn(bond, unit.effective_bonds)
        env.wrench_count = 1
        env.bag_items = ["占位散件"] * env.config.max_bag_items
        env.bag_overflow = 0
        detached = env.use_wrench_detach(unit.uid)
        self.assertEqual(len(detached), 3)
        self.assertEqual(unit.equipped_items, [])
        self.assertEqual(unit.emblem_bonds, [], "扳手卸装后星徽羁绊应同步清空")
        for item in detached:
            self.assertIn(item, env.bag_items, "卸下的装备必须全部回到背包")
        self.assertGreaterEqual(env.bag_overflow, 1)

    def test_mineral_orbs_of_all_five_kinds(self) -> None:
        env = _make_env(seed=14)
        gold_before = env.gold
        basic = self.bundle.basic_items[0]
        advanced = sorted(self.bundle.advanced_items)[0]
        env.bag_items = []
        opened = env.open_mineral_orbs([
            SimMineralOrb(kind="gold", value=5),
            SimMineralOrb(kind="basic_item", value=basic),
            SimMineralOrb(kind="advanced_item", value=advanced),
            SimMineralOrb(kind="wrench", value="拆装扳手"),
            SimMineralOrb(kind="hero", value=self.spec.name),
        ])
        self.assertEqual(env.gold, gold_before + 5)
        self.assertIn(basic, env.bag_items)
        self.assertIn(advanced, env.bag_items)
        self.assertEqual(env.wrench_count, 1)
        self.assertEqual(env.total_crystal_drops, 1)
        self.assertEqual(len(opened), 5)


class TestEffectParserCoverage(unittest.TestCase):
    """F. 解析覆盖率与高频关键词。"""

    def setUp(self) -> None:
        self.modals = json.loads((_DATA_DIR / "modals.json").read_text(encoding="utf-8"))
        self.affixes = json.loads((_DATA_DIR / "affixes.json").read_text(encoding="utf-8"))["affixes"]

    def _coverage(self, kind: str):
        cards = self.modals[kind]
        total = len(cards)
        empty, approx = [], []
        for card in cards:
            eff = parse_modal_effect(card["name"], card.get("description", ""), kind=kind)
            if not eff:
                empty.append(card["name"])
            elif eff.get("approx"):
                approx.append(card["name"])
        return total, empty, approx

    def test_all_modal_cards_parse_without_silent_drop(self) -> None:
        for kind in ("env", "strategy", "halo"):
            total, empty, approx = self._coverage(kind)
            self.assertEqual(empty, [], f"{kind} 存在未解析卡片: {empty[:5]}")
        # 精确(非代理)覆盖率门槛：环境 / 策略文本必须落到具体机制键
        for kind, floor in (("env", 0.70), ("strategy", 0.85)):
            total, _, approx = self._coverage(kind)
            specific = (total - len(approx)) / total
            self.assertGreaterEqual(specific, floor, f"{kind} 精确覆盖率仅 {specific:.2%}")

        # 主角光环：个体乘区由 combat_model 对 halo_target 执行（主C DPS×1.24 / 辅助×1.12、EHP×1.16），
        # effect_parser 只解析显式数值，其余走显式代理（generic_buff + approx=True），
        # 不再对 halo 使用「全队双轴精确覆盖率」门槛，但必须满足「无静默丢弃 + 代理可执行」。
        halo_total, halo_empty, halo_approx = self._coverage("halo")
        self.assertEqual(halo_empty, [])
        self.assertLess(len(halo_approx), halo_total, "光环至少应有部分显式数值被精确解析")
        for card in self.modals["halo"]:
            eff = parse_modal_effect(card["name"], card.get("description", ""), kind="halo")
            self.assertTrue(eff, f"光环 {card['name']} 解析为空")
            self.assertTrue(
                {k: v for k, v in eff.items() if k != "approx"},
                f"光环 {card['name']} 没有任何可执行键",
            )
            if eff.get("approx"):
                self.assertIn("generic_buff", eff, f"光环 {card['name']} 代理未标注 generic_buff")

    def test_all_fifty_three_affixes_parse(self) -> None:
        self.assertEqual(len(self.affixes), 53)
        empty = [a["name"] for a in self.affixes if not parse_affix_effect(a)]
        self.assertEqual(empty, [], f"词缀未解析: {empty}")
        by_name = {a["name"]: parse_affix_effect(a) for a in self.affixes}
        self.assertEqual(by_name["融资危机"].get("refresh_cost_delta"), 1)
        self.assertEqual(by_name["开局不利"].get("initial_hp_delta"), -20)
        self.assertEqual(by_name["供不应求"].get("sold_out_chance"), 0.10)
        # S2 校准：成长的烦恼只在 8 级后生效（每买 1 次经验额外 1 金币），不再是无条件 +1
        self.assertEqual(by_name["成长的烦恼"].get("exp_cost_delta_lv8"), 1)
        self.assertNotIn("exp_cost_delta", by_name["成长的烦恼"])
        self.assertEqual(by_name["变宝为废"].get("craft_fail_chance"), 0.5)
        self.assertIn(1, by_name["第一位面强化"].get("plane_enemy_mults", {}))
        self.assertGreater(by_name["首领强化"].get("boss_enemy_mult", 1.0), 1.0)
        # 吸星魔王属于首领向词缀：30% 速度 / 30% 增伤按权重合并进 boss_enemy_mult
        self.assertGreater(by_name["吸星魔王"].get("boss_enemy_mult", 1.0), 1.0)

    def test_high_frequency_keywords(self) -> None:
        cases = {
            "立即获得8枚金币": ("instant_gold", 8),
            "每回合额外获得2金币": ("round_gold_bonus", 2),
            "获得3次免费刷新": ("free_refreshes", 3),
            "人口上限+1": ("extra_pop", 1),
            "获得2点经验": ("instant_exp", 2),
        }
        for text, (key, value) in cases.items():
            self.assertEqual(parse_modal_effect("测试", text).get(key), value, text)
        self.assertGreater(parse_modal_effect("测试", "造成伤害提高20%").get("team_dps_mult", 1.0), 1.0)
        self.assertGreater(parse_modal_effect("测试", "生命上限提高20%").get("team_ehp_mult", 1.0), 1.0)
        self.assertGreater(parse_modal_effect("测试", "护盾强度提高15%").get("team_ehp_mult", 1.0), 1.0)
        self.assertGreater(parse_modal_effect("测试", "治疗效果提高15%").get("team_ehp_mult", 1.0), 1.0)
        self.assertGreater(parse_modal_effect("测试", "小队获得15%伤害减免").get("team_ehp_mult", 1.0), 1.0)
        self.assertEqual(parse_modal_effect("测试", "获得一个【能量星微】").get("emblem_bond"), "能量")
        self.assertEqual(parse_modal_effect("测试", "随机获得2个【星徽】").get("random_emblem"), 2)
        self.assertEqual(parse_modal_effect("测试", "回复20点小队生命值").get("hp_recover"), 20)

    def test_modal_effects_are_applied_to_state(self) -> None:
        env = _make_env(seed=21)
        hp_before = env.hp - 30
        env.hp = hp_before
        env.apply_effect_delta(parse_modal_effect("茶歇", "回复20点小队生命值"))
        self.assertEqual(env.hp, hp_before + 20)
        gold_before = env.gold
        env.apply_effect_delta(parse_modal_effect("投资", "立即获得6枚金币"))
        self.assertEqual(env.gold, gold_before + 6)
        self.assertEqual(env.modifiers.free_refreshes_banked, 0)
        env.apply_effect_delta(parse_modal_effect("投资", "获得2次免费刷新"))
        self.assertEqual(env.modifiers.free_refreshes_banked, 2)
        self.assertTrue(env.refresh_shop(free=False))
        self.assertEqual(env.modifiers.free_refreshes_banked, 1, "免费刷新应被优先消耗")


class TestAffixMechanismFlags(unittest.TestCase):
    """G. 词缀机制开关在环境侧真实生效。"""

    def setUp(self) -> None:
        self.bundle = load_sim_data()

    def test_sold_out_affix_blocks_shop_slot(self) -> None:
        env = _make_env(seed=31, affixes=["供不应求"])
        self.assertAlmostEqual(env.effect_flags.get("sold_out_chance", 0.0), 0.10, places=6)
        hits = 0
        for _ in range(120):
            env.refresh_shop(free=True)
            if len(env.shop_slots) < env.config.shop_slots:
                hits += 1
        self.assertGreater(hits, 0, "供不应求应导致部分回合商店栏位被【卖掉了】占用")
        self.assertLess(hits, 120)

    def test_exp_cost_affix_increases_buy_exp_cost(self) -> None:
        env = _make_env(seed=32, affixes=["成长的烦恼"])
        # S2 校准：8 级前不额外收税
        env.gold = 20
        env.level = 5
        self.assertTrue(env.buy_exp())
        self.assertEqual(env.gold, 20 - 4, "8 级前购买经验不应被加价")
        # 达到 8 级后每次购买经验额外损失 1 金币
        env.gold = 20
        env.level = 8
        self.assertTrue(env.buy_exp())
        self.assertEqual(env.gold, 20 - (4 + 1), "8 级后购买经验应多花 1 金币")

    def test_craft_fail_affix_downgrades_first_synthesis(self) -> None:
        failures = 0
        basic = sorted(self.bundle.basic_items)[0]
        partner = None
        for idx, (pair, adv) in enumerate(sorted(self.bundle.synthesis_recipes.items())):
            if basic in pair:
                partner = pair[0] if pair[1] == basic else pair[1]
                break
        self.assertIsNotNone(partner, "需要至少一个含默认散件的配方")
        advanced = self.bundle.synthesis_recipes[tuple(sorted((basic, partner)))]
        for seed in range(24):
            env = _make_env(seed=seed, affixes=["变宝为废"])
            spec = sorted((s for s in self.bundle.characters.values() if s.cost == 1), key=lambda s: s.name)[0]
            env.add_hero_to_roster(spec)
            unit = env.bench_units[0]
            env.deploy_unit(unit.uid)
            env.bag_items = [basic, partner]
            env.equip_bag_item(0, unit.uid)
            env.equip_bag_item(0, unit.uid)
            self.assertEqual(len(unit.equipped_items), 1, "两件散件应触发自动合成")
            # S2 原文：失败时首次合成的进阶装备变成【垃圾袋】；成功时得到对应进阶装备
            if unit.equipped_items[0] == "垃圾袋":
                failures += 1
            else:
                self.assertEqual(unit.equipped_items[0], advanced)
        self.assertGreater(failures, 0, "变宝为废应让部分首次合成失败")
        self.assertLess(failures, 24)
        # 对照：没有该词缀时首次合成必须全部成功（排除合成本身失效造成的假阳性）
        for seed in range(4):
            env_ok = _make_env(seed=seed)
            spec = sorted((s for s in self.bundle.characters.values() if s.cost == 1), key=lambda s: s.name)[0]
            env_ok.add_hero_to_roster(spec)
            unit_ok = env_ok.bench_units[0]
            env_ok.deploy_unit(unit_ok.uid)
            env_ok.bag_items = [basic, partner]
            env_ok.equip_bag_item(0, unit_ok.uid)
            env_ok.equip_bag_item(0, unit_ok.uid)
            self.assertEqual(unit_ok.equipped_items, [advanced])


class TestSyncDataHardRules(unittest.TestCase):
    """H. sync_data 快照与硬性规则一致性。"""

    def test_snapshot_and_hard_rules_pass(self) -> None:
        from cw_sim import sync_data
        self.assertEqual(sync_data.check_snapshot(), [])
        self.assertEqual(sync_data.check_hard_rules(), [])

    def test_data_population_table_matches_level(self) -> None:
        odds = json.loads((_DATA_DIR / "shop_odds.json").read_text(encoding="utf-8"))
        self.assertEqual(odds["population_by_level"], {str(i): i for i in range(1, 11)})
        self.assertEqual(odds["default_copies_per_card"], 9)
        self.assertTrue(odds["crystal_drop_independent_of_shop"])

class TestAliasResolution(unittest.TestCase):
    """I. 角色名别名 / 根名解析（代理 2 发现 F6 的落地方案）。"""

    def setUp(self) -> None:
        self.bundle = load_sim_data()

    def test_root_alias_maps_to_existing_spec(self) -> None:
        cases = {
            "开拓者": "开拓者·欢愉",
            "三月七": "三月七·巡猎",
            "千冶": "千冶·刃",
        }
        raw = json.loads((_DATA_DIR / "characters.json").read_text(encoding="utf-8"))
        for alias, target in raw.get("alias_roots", {}).items():
            if alias not in self.bundle.characters:
                cases.setdefault(alias, target)
        for alias, expected in cases.items():
            spec = self.bundle.resolve_character(alias)
            self.assertIsNotNone(spec, f"{alias} 应能解析")
            self.assertEqual(spec.name, expected)
            self.assertEqual(self.bundle.resolve_character_name(alias), expected)

    def test_exact_name_wins_before_alias(self) -> None:
        for exact in ("知更鸟", "砂金", "刃"):
            spec = self.bundle.resolve_character(exact)
            self.assertEqual(spec.name, exact, "精确命中优先于别名")
        # prefer_alias=True 时才走别名表
        self.assertEqual(self.bundle.resolve_character_name("知更鸟", prefer_alias=True), "知更鸟·晴歌")
        self.assertEqual(self.bundle.resolve_character_name("砂金", prefer_alias=True), "砂金·戏浪")
        self.assertEqual(self.bundle.resolve_character_name("刃", prefer_alias=True), "千冶·刃")

    def test_middle_dot_normalization_and_unknown(self) -> None:
        self.assertEqual(self.bundle.resolve_character_name("三月七・巡猎"), "三月七·巡猎")
        self.assertEqual(self.bundle.resolve_character_name("三月七•巡猎"), "三月七·巡猎")
        self.assertIsNone(self.bundle.resolve_character("阮·梅"), "数据未收录时返回 None 而非抛错")
        self.assertIsNone(self.bundle.resolve_character(""))
        self.assertIsNone(self.bundle.resolve_character("完全不存在"))

    def test_alias_packaging_present_in_snapshot(self) -> None:
        raw = json.loads((_DATA_DIR / "characters.json").read_text(encoding="utf-8"))
        self.assertIn("aliases", raw)
        self.assertIn("alias_roots", raw)
        for alias, target in raw["aliases"].items():
            self.assertIn(target, self.bundle.characters, f"悬空别名 {alias} -> {target}")

class TestCrossProcessDeterminism(unittest.TestCase):
    """J. 跨进程 PYTHONHASHSEED 确定性（代理 2 发现 F7 的落地验证）。"""

    _SCRIPT = "import hashlib, json, sys\nsys.path.insert(0, __ROOT__)\nfrom cw_sim import HeuristicSelfPlayAgent, SimConfig, StandaloneCurrencyWarEnv\nenv = StandaloneCurrencyWarEnv(SimConfig(seed=20261201, difficulty='A8_20', affixes=['融资危机'], adventure='绯绯狐'))\nsummary = env.run_episode(HeuristicSelfPlayAgent())\nblob = json.dumps(summary.to_dict(include_traces=True), ensure_ascii=False, sort_keys=True)\nprint(hashlib.sha256(blob.encode()).hexdigest())"

    def _digest(self, hashseed: int) -> str:
        script = self._SCRIPT.replace("__ROOT__", repr(str(_REPO_ROOT)))
        child_env = dict(os.environ)
        child_env["PYTHONHASHSEED"] = str(hashseed)
        proc = subprocess.run(
            [sys.executable, "-X", "utf8", "-c", script],
            capture_output=True, text=True, env=child_env, timeout=300,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr[-800:])
        return proc.stdout.strip().splitlines()[-1]

    def test_same_seed_same_bytes_under_different_hashseed(self) -> None:
        first = self._digest(0)
        second = self._digest(987654)
        self.assertEqual(first, second, "不同 PYTHONHASHSEED 下同种子必须逐字节一致")


if __name__ == "__main__":
    unittest.main()
