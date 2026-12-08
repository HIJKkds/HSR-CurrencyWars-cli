# -*- coding: utf-8 -*-
"""Smoke, calibration, and adversarial mechanics regression suite for cw_sim (unittest + pytest)."""
from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]


class CwSimRegressionTests(unittest.TestCase):
    def test_load_and_run_episode_and_pool_conservation(self):
        from cw_sim.agents import HeuristicSelfPlayAgent
        from cw_sim.data_loader import load_sim_data
        from cw_sim.environment import SimConfig, SimEnvironment

        bundle = load_sim_data()
        self.assertGreaterEqual(len(bundle.characters), 50)
        self.assertGreaterEqual(len(bundle.bond_tiers), 20)
        for seed in (42, 43, 44):
            env = SimEnvironment(bundle, SimConfig(difficulty="standard", seed=seed))
            agent = HeuristicSelfPlayAgent()
            rounds = 0
            while not env.done and rounds < 40:
                env.step_round(agent)
                rounds += 1
            self.assertTrue(env.done and rounds > 0)
            self.assertEqual(env.pool_accounting()["delta"], 0)

    def test_combat_and_guide_prior_and_cli(self):
        from cw_sim.combat_model import CombatModel
        from cw_sim.data_loader import load_sim_data
        from cw_sim.guide_prior import build_guide_structure_prior

        bundle = load_sim_data()
        self.assertIsNotNone(CombatModel(bundle))
        self.assertTrue(callable(build_guide_structure_prior))
        res = subprocess.run(
            [sys.executable, "-m", "cw_sim.cli", "--help"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
        )
        self.assertEqual(res.returncode, 0)

    def test_scapegoat_returns_pool_copies_items_and_gold(self):
        from cw_sim.data_loader import load_sim_data
        from cw_sim.environment import SimConfig, StandaloneCurrencyWarEnv
        from cw_sim.schemas import CombatReport

        bundle = load_sim_data()
        env = StandaloneCurrencyWarEnv(SimConfig(difficulty="A8_20", seed=7), bundle=bundle)
        spec = next(iter(bundle.characters.values()))
        env.pool.consume_copy(spec.name, 3)
        victim = env._make_unit(spec, zone="front", slot_idx=0)
        victim.star = 2
        victim.equipped_items = ["折叠小刀"]
        env.field_units.append(victim)
        env.modifiers.selected_halos.append(("替罪羊", spec.name))

        class _NoopAgent:
            def act_prep(self, *a, **kw):
                return []
            def choose_modal_card(self, kind, options, e):
                return options[0]

        orig_resolve = env.combat_model.resolve_battle
        def _forced_loss(**kwargs):
            rep = orig_resolve(**kwargs)
            return CombatReport(
                won=False, hp_loss=10, win_prob=0.0, team_dps=rep.team_dps, team_ehp=rep.team_ehp,
                team_power=rep.team_power, enemy_power=rep.enemy_power, clear_time_ratio=2.0,
                active_bonds=rep.active_bonds, breakdown=rep.breakdown,
            )

        env.combat_model.resolve_battle = _forced_loss  # type: ignore[method-assign]
        gold_before = env.total_gold_earned
        env.step_round(_NoopAgent())
        self.assertEqual(env.pool_accounting()["delta"], 0)
        self.assertIn("折叠小刀", env.bag_items)
        self.assertGreater(env.total_gold_earned, gold_before)

    def test_scapegoat_not_triggered_when_victim_absent(self):
        from cw_sim.data_loader import load_sim_data
        from cw_sim.environment import SimConfig, StandaloneCurrencyWarEnv
        from cw_sim.schemas import CombatReport

        bundle = load_sim_data()
        env = StandaloneCurrencyWarEnv(SimConfig(difficulty="A8_20", seed=11), bundle=bundle)
        on_field = next(iter(bundle.characters.values()))
        off_field_role = sorted(n for n in bundle.characters if n != on_field.name)[0]
        env.field_units.append(env._make_unit(on_field, zone="front", slot_idx=0))
        env.modifiers.selected_halos.append(("替罪羊", off_field_role))
        field_before = [u.role_name for u in env.field_units]

        class _NoopAgent:
            def act_prep(self, *a, **kw):
                return []
            def choose_modal_card(self, kind, options, e):
                return options[0]

        orig_resolve = env.combat_model.resolve_battle
        def _forced_loss(**kwargs):
            rep = orig_resolve(**kwargs)
            return CombatReport(
                won=False, hp_loss=10, win_prob=0.0, team_dps=rep.team_dps, team_ehp=rep.team_ehp,
                team_power=rep.team_power, enemy_power=rep.enemy_power, clear_time_ratio=2.0,
                active_bonds=rep.active_bonds, breakdown=rep.breakdown,
            )

        env.combat_model.resolve_battle = _forced_loss  # type: ignore[method-assign]
        trace = env.step_round(_NoopAgent())
        # An absent scapegoat must not convert the loss into a free win: no halo consumption,
        # no removal, no refund — the round is a real loss.
        self.assertIsNotNone(trace.combat)
        self.assertFalse(trace.combat.won)
        self.assertEqual(trace.combat.hp_loss, 10)
        self.assertEqual(env.losses, 1)
        self.assertEqual(env.wins, 0)
        self.assertFalse(env._scapegoat_used)
        self.assertIn(("替罪羊", off_field_role), env.modifiers.selected_halos)
        self.assertEqual([u.role_name for u in env.field_units], field_before)

    def test_crystal_drop_beyond_pool_does_not_fabricate_copies(self):
        from cw_sim.data_loader import load_sim_data
        from cw_sim.environment import SimConfig, StandaloneCurrencyWarEnv
        from cw_sim.schemas import SimMineralOrb

        bundle = load_sim_data()
        env = StandaloneCurrencyWarEnv(
            SimConfig(difficulty="standard", seed=9, realism="ideal", realism_overrides={"mineral_miss_prob": 1.0}),
            bundle=bundle,
        )
        spec = next(iter(bundle.characters.values()))
        env.pool.consume_copy(spec.name, env.pool.copies_left(spec.name))
        self.assertEqual(env.pool.copies_left(spec.name), 0)
        env.open_mineral_orbs([SimMineralOrb(kind="hero", value=spec.name, drawn_from_pool=False)])
        self.assertEqual(env.pool.copies_left(spec.name), 0)

    def test_effect_parser_affix_fallback_and_modal_mult_stacking(self):
        from cw_sim.effect_parser import parse_affix_effect, parse_modal_effect

        unknown_affix = parse_affix_effect({"name": "未知测试词缀", "description": "某种未知负面效果"})
        self.assertNotIn("generic_buff", unknown_affix)
        self.assertGreater(unknown_affix.get("enemy_hp_mult", 1.0), 1.0)

        modal = parse_modal_effect("测试", "获得2个【财富宝钻】，并提高全队伤害")
        self.assertGreater(modal["team_dps_mult"], 1.06)

    def test_primary_carry_selection_is_unified_across_eval_and_affix(self):
        from cw_sim.combat_model import DualAxisCombatModel
        from cw_sim.data_loader import load_sim_data
        from cw_sim.schemas import SimActiveModifiers, SimUnit

        bundle = load_sim_data()
        cm = DualAxisCombatModel(bundle)
        carries = [s for s in bundle.characters.values() if "主c" in s.role_types or "输出" in s.role_types]
        c1, c2 = carries[0], carries[1]
        u_halo = SimUnit(uid=1, role_name=c1.name, cost=c1.cost, star=2, bonds=c1.bonds, role_types=c1.role_types, zone="front")
        u_star = SimUnit(uid=2, role_name=c2.name, cost=c2.cost, star=3, bonds=c2.bonds, role_types=c2.role_types, zone="back")
        mods = SimActiveModifiers(selected_halos=[("光环", c1.name)], active_affixes=["霸占舞台"])
        _, _, _, _, _, notes = cm.evaluate_affix_negative_penalties(
            field_units=[u_halo, u_star], active_bonds={}, modifiers=mods, plane=3, node_type="combat",
        )
        self.assertNotIn("霸占舞台:光环未给主C", notes)

    def test_calibrator_sim_obs_uses_deployed_field_units_for_pop(self):
        from cw_sim.calibrator import summarize_sim_traces

        trace = SimpleNamespace(
            plane=1, hp_after=95, hp_before=100, gold_end=10, level=6,
            field_units=[{"role": "A"}, {"role": "B"}, {"role": "C"}],
            active_bonds={"连击": 2}, combat=None,
        )
        summary = SimpleNamespace(traces=[trace], rank_grade="SSS", final_hp=95)
        report = summarize_sim_traces([summary])
        self.assertEqual(report["pop"]["mean"], 3.0)
        self.assertEqual(report["pop_cap"]["mean"], 6.0)



    def test_a8_has_4_affixes_and_stage_flow_matches_schedule(self):
        import json
        from cw_sim.data_loader import load_sim_data

        bundle = load_sim_data()
        self.assertEqual(bundle.a8_affix_count, 4)
        self.assertEqual(bundle.affix_count_for_difficulty("A8_20"), 4)
        sched = json.loads((ROOT / "autochess" / "data" / "stage_schedule.json").read_text(encoding="utf-8"))
        by_id = {st["stage_id"]: st for st in bundle.stage_flow}
        env_stages = [st["stage_id"] for st in bundle.stage_flow if "env_select" in (st.get("triggers_modal") or [])]
        self.assertEqual(env_stages, ["1-1"])
        for sid in sched["supply_stages"]:
            self.assertEqual(by_id[sid]["node_type"], "supply")
            self.assertIn("supply", by_id[sid]["triggers_modal"])
        for sid in sched["encounter_stages"]:
            self.assertEqual(by_id[sid]["node_type"], "encounter")
            self.assertIn("encounter", by_id[sid]["triggers_modal"])

    def test_defeat_hp_loss_follows_10_plus_node_times_remaining_ratio(self):
        import random
        from cw_sim.combat_model import DualAxisCombatModel
        from cw_sim.data_loader import load_sim_data
        from cw_sim.schemas import SimActiveModifiers

        bundle = load_sim_data()
        cm = DualAxisCombatModel(bundle)
        # Empty board => t_clear = inf => remaining_ratio = 1.0 => loss = 10 + node_num
        rep1 = cm.resolve_battle(stage_id="1-1", plane=1, node_type="combat", difficulty="A8_20", field_units=[], modifiers=SimActiveModifiers(), rng=random.Random(1), round_index=0)
        self.assertFalse(rep1.won)
        self.assertEqual(rep1.hp_loss, 11)
        rep23 = cm.resolve_battle(stage_id="3-7", plane=3, node_type="boss", difficulty="A8_20", field_units=[], modifiers=SimActiveModifiers(), rng=random.Random(1), round_index=22)
        self.assertFalse(rep23.won)
        self.assertEqual(rep23.hp_loss, 78)  # 15 (plane 3 base) + 23*1.0 + 40 (plane 3 boss progress < 33% x2)

    def test_random_dice_equipment_requires_empty_slots_and_blocks_more_items(self):
        from cw_sim.data_loader import load_sim_data
        from cw_sim.environment import SimConfig, StandaloneCurrencyWarEnv

        bundle = load_sim_data()
        env = StandaloneCurrencyWarEnv(SimConfig(difficulty="standard", seed=1), bundle=bundle)
        spec = next(iter(bundle.characters.values()))
        u = env._make_unit(spec, zone="front", slot_idx=0)
        env.field_units.append(u)
        env.bag_items = ["折叠小刀", "随便骰子", "反曲弓"]
        # Equipping 随便骰子 on 0-item unit succeeds, then further equips fail
        self.assertTrue(env.equip_bag_item(1, u.uid))
        self.assertFalse(env.equip_bag_item(0, u.uid))
        # Equipping 随便骰子 on non-empty unit fails
        u2 = env._make_unit(spec, zone="bench", slot_idx=0)
        u2.equipped_items = ["折叠小刀"]
        env.bench_units.append(u2)
        env.bag_items = ["随便骰子"]
        self.assertFalse(env.equip_bag_item(0, u2.uid))



    def test_rust_fast_engine_parity_and_pool_conservation(self):
        from cw_sim.data_loader import load_sim_data
        from cw_sim.rust_bridge import run_batch_rust, rust_backend_available

        if not rust_backend_available():
            self.skipTest("cw_sim_fast binary not built")
        bundle = load_sim_data()
        res = run_batch_rust(episodes=100, base_seed=77, difficulty="A8_20", realism="realistic", bundle=bundle, workers=0)
        self.assertEqual(len(res["summaries"]), 100)
        self.assertTrue(all(d == 0 for d in res["raw_pool_deltas"]))
        # Loose lower bound: CI hosts are noisy, but a real regression (Python fallback or a
        # per-episode subprocess round-trip) still lands far below this.
        self.assertGreater(res["metrics"]["episodes_per_sec"], 50.0)



    def test_sync_data_fingerprint_ignores_crlf_but_detects_drift(self):
        import tempfile
        from cw_sim import sync_data

        with tempfile.TemporaryDirectory() as tmp:
            lf, crlf = Path(tmp) / "lf.json", Path(tmp) / "crlf.json"
            lf.write_bytes(b'{"x": 1}\n{"y": 2}\n')
            crlf.write_bytes(b'{"x": 1}\r\n{"y": 2}\r\n')
            self.assertEqual(sync_data._sha256_file(lf), sync_data._sha256_file(crlf))
            drifted = Path(tmp) / "drifted.json"
            drifted.write_bytes(b'{"x": 2}\r\n{"y": 2}\r\n')
            self.assertNotEqual(sync_data._sha256_file(lf), sync_data._sha256_file(drifted))
            # A CRLF pair straddling the 1 MiB read-chunk boundary must still normalise.
            big_crlf, big_lf = Path(tmp) / "big_crlf.json", Path(tmp) / "big_lf.json"
            big_crlf.write_bytes(b"A" * ((1 << 20) - 1) + b"\r\nB")
            big_lf.write_bytes(b"A" * ((1 << 20) - 1) + b"\nB")
            self.assertEqual(sync_data._sha256_file(big_crlf), sync_data._sha256_file(big_lf))

    def test_rust_bridge_rejects_mask_domain_overflow(self):
        from cw_sim.rust_bridge import MASK_DOMAIN_LIMIT, _validate_mask_domain

        at_limit = ["角色%02d" % i for i in range(MASK_DOMAIN_LIMIT)]
        _validate_mask_domain("character names", at_limit)  # exactly 64 is representable
        with self.assertRaises(ValueError):
            _validate_mask_domain("character names", at_limit + ["溢出角色"])

    def test_rust_bridge_replaces_stale_worker_after_close(self):
        from cw_sim import rust_bridge

        class _FakeWorker:
            def __init__(self):
                self.closed = 0
            def close(self):
                self.closed += 1

        worker_bin = ROOT / "cw_sim_fast"
        bundle = object()
        key = (str(worker_bin), id(bundle))
        stale = _FakeWorker()
        rust_bridge._WORKER_POOL[key] = (object(), stale)  # different bundle instance, same key
        try:
            worker = rust_bridge._get_persistent_worker(worker_bin, bundle, {})
            self.assertEqual(stale.closed, 1)
            self.assertIs(rust_bridge._WORKER_POOL[key][1], worker)
        finally:
            rust_bridge._WORKER_POOL.pop(key, None)

    def test_rust_bridge_stderr_tail_is_bounded(self):
        from cw_sim.rust_bridge import STDERR_TAIL_LIMIT, _PersistentRustWorker

        worker = _PersistentRustWorker(ROOT / "cw_sim_fast", {"chars": []})
        try:
            for _ in range(8):
                worker._append_stderr(b"E" * 1024)
            self.assertEqual(len(worker._stderr_tail), STDERR_TAIL_LIMIT)
            self.assertIn("E" * 16, worker.stderr_tail(limit=STDERR_TAIL_LIMIT))
        finally:
            worker.close()

    def test_rust_bridge_oversized_frame_write_is_bounded(self):
        import threading
        from cw_sim.rust_bridge import INLINE_WRITE_BYTES, _WorkerFailure, _write_payload

        class _InlineStdin:
            written = b""
            flushed = 0

            def write(self, payload):
                self.written += payload

            def flush(self):
                self.flushed += 1

        inline = _InlineStdin()
        _write_payload(SimpleNamespace(stdin=inline), b"small frame\n", 1.0, "write the job")
        self.assertEqual(inline.written, b"small frame\n")
        self.assertEqual(inline.flushed, 1)

        # A frame larger than the OS pipe buffer must be written from a bounded daemon thread, so a
        # wedged worker that never drains stdin can no longer deadlock the caller.
        release = threading.Event()

        class _BlockedStdin:
            def write(self, payload):
                release.wait(5.0)

            def flush(self):
                pass

        try:
            with self.assertRaises(_WorkerFailure):
                _write_payload(
                    SimpleNamespace(stdin=_BlockedStdin()), b"x" * (INLINE_WRITE_BYTES + 1), 0.2, "write the job"
                )
        finally:
            release.set()

    def test_encounter_and_boss_low_progress_extra_hp_penalty(self):
        import random
        from cw_sim.combat_model import DualAxisCombatModel
        from cw_sim.data_loader import load_sim_data
        from cw_sim.schemas import SimActiveModifiers

        bundle = load_sim_data()
        cm = DualAxisCombatModel(bundle)
        mods = SimActiveModifiers()
        # Empty board -> t_clear=inf -> remaining_ratio=1.0 -> battle_progress=0.0 (< 0.25)
        rep_combat = cm.resolve_battle(
            stage_id="2-4", plane=2, node_type="combat", difficulty="A8_20",
            field_units=[], modifiers=mods, rng=random.Random(1), round_index=12,
        )
        rep_enc = cm.resolve_battle(
            stage_id="2-5", plane=2, node_type="encounter", difficulty="A8_20",
            field_units=[], modifiers=mods, rng=random.Random(1), round_index=12,
        )
        rep_boss_p3 = cm.resolve_battle(
            stage_id="3-7", plane=3, node_type="boss", difficulty="A8_20",
            field_units=[], modifiers=mods, rng=random.Random(1), round_index=22,
        )
        rep_boss_p2 = cm.resolve_battle(
            stage_id="2-6", plane=2, node_type="boss", difficulty="A8_20",
            field_units=[], modifiers=mods, rng=random.Random(1), round_index=13,
        )
        rep_enc_p3 = cm.resolve_battle(
            stage_id="3-5", plane=3, node_type="encounter", difficulty="A8_20",
            field_units=[], modifiers=mods, rng=random.Random(1), round_index=20,
        )
        self.assertEqual(rep_combat.hp_loss, 10 + 13)
        self.assertEqual(rep_enc.hp_loss, 10 + 13 + 15)
        self.assertEqual(rep_boss_p2.hp_loss, 10 + 14 + 20)
        self.assertEqual(rep_enc_p3.hp_loss, 15 + 21 + 30)
        self.assertEqual(rep_boss_p3.hp_loss, 15 + 23 + 40)
        self.assertEqual(rep_enc.breakdown["low_progress_penalty"], 15.0)
        self.assertEqual(rep_boss_p2.breakdown["low_progress_penalty"], 20.0)
        self.assertEqual(rep_enc_p3.breakdown["low_progress_penalty"], 30.0)
        self.assertEqual(rep_boss_p3.breakdown["low_progress_penalty"], 40.0)

    def test_dual_role_subcarry_prefers_backrow_and_front_triggers_hijack_penalty(self):
        import random
        from cw_sim.combat_model import DualAxisCombatModel
        from cw_sim.data_loader import load_sim_data
        from cw_sim.environment import SimConfig, StandaloneCurrencyWarEnv
        from cw_sim.schemas import SimActiveModifiers

        bundle = load_sim_data()
        cm = DualAxisCombatModel(bundle)
        env = StandaloneCurrencyWarEnv(SimConfig(difficulty="A8_20", seed=17), bundle=bundle)
        anaxa = env._make_unit(bundle.characters["那刻夏"], zone="bench", slot_idx=0)
        anaxa.star = 3
        jingliu = env._make_unit(bundle.characters["镜流"], zone="bench", slot_idx=1)
        jingliu.star = 2
        sunday = env._make_unit(bundle.characters["星期日"], zone="bench", slot_idx=2)
        sunday.star = 2
        bailu = env._make_unit(bundle.characters["白露"], zone="bench", slot_idx=3)
        bailu.star = 2
        env.level = 6
        env.bench_units.extend([anaxa, jingliu, sunday, bailu])
        self.assertTrue(env.deploy_unit(anaxa.uid))
        self.assertTrue(env.deploy_unit(jingliu.uid))
        self.assertEqual(anaxa.zone, "front")
        self.assertEqual(jingliu.zone, "back")

        mods = SimActiveModifiers()
        jingliu.zone = "front"
        rep_front = cm.resolve_battle(
            stage_id="3-7", plane=3, node_type="boss", difficulty="A8_20",
            field_units=[anaxa, jingliu, sunday, bailu], modifiers=mods, rng=random.Random(1),
        )
        jingliu.zone = "back"
        rep_back = cm.resolve_battle(
            stage_id="3-7", plane=3, node_type="boss", difficulty="A8_20",
            field_units=[anaxa, jingliu, sunday, bailu], modifiers=mods, rng=random.Random(1),
        )
        self.assertEqual(rep_front.breakdown["front_subcarry_hijack_count"], 1.0)
        self.assertEqual(rep_back.breakdown["front_subcarry_hijack_count"], 0.0)
        self.assertGreater(rep_back.team_dps, rep_front.team_dps)
        self.assertGreaterEqual(rep_back.team_ehp, rep_front.team_ehp)
        self.assertGreater(rep_back.team_power, rep_front.team_power)

    def test_calibrator_subcarry_positioning_and_soft_crowding_penalties(self):
        from cw_sim.agents import HeuristicSelfPlayAgent
        from cw_sim.calibrator import evaluate_calibration_suite
        from cw_sim.data_loader import load_sim_data
        from cw_sim.environment import StandaloneCurrencyWarEnv
        from cw_sim.schemas import SimConfig

        bundle = load_sim_data()
        cal = evaluate_calibration_suite(bundle, live_logs=[])
        self.assertTrue(cal["calibration_passed_without_live_logs"])
        sub_chk = cal["subcarry_positioning"]
        self.assertTrue(sub_chk["passed"])
        self.assertEqual(sub_chk["subcarry_in_front"]["front_subcarry_hijack_count"], 1.0)
        self.assertEqual(sub_chk["subcarry_in_back"]["front_subcarry_hijack_count"], 0.0)
        self.assertGreater(sub_chk["dps_gain"], 0.0)

        env = StandaloneCurrencyWarEnv(SimConfig(difficulty="A8_20", seed=17), bundle=bundle)
        env.level = 8
        anaxa = env._make_unit(bundle.characters["那刻夏"], zone="front", slot_idx=0)
        anaxa.star = 3
        jingliu = env._make_unit(bundle.characters["镜流"], zone="back", slot_idx=1)
        jingliu.star = 2
        sunday = env._make_unit(bundle.characters["星期日"], zone="back", slot_idx=2)
        sunday.star = 2
        env.field_units = [anaxa, jingliu, sunday]
        agent = HeuristicSelfPlayAgent()
        st = agent._build_env_state(env, 3)
        self.assertEqual(st.carry_count, 2)
        sc_cyrene = agent._score_role("昔涟", env, plane=3, _state=st)
        sc_feixiao = agent._score_role("飞霄", env, plane=3, _state=st)
        self.assertGreater(sc_cyrene, sc_feixiao + 50.0)




    def test_v3_sequential_step_affordance_mask_and_parity(self):
        from cw_sim.calibrator import evaluate_parity_check
        from cw_sim.environment import StandaloneCurrencyWarEnv
        env = StandaloneCurrencyWarEnv()
        obs = env.start_episode(seed=101)
        self.assertEqual(obs["affordance"], "board_prep")
        self.assertEqual(len(obs["parity_features_148"]), 148)
        mask = obs["affordance_mask"]
        self.assertTrue(any(mask["buy_slot"]))
        buy_idx = next(i for i, ok in enumerate(mask["buy_slot"]) if ok)
        obs, _r, done, info = env.step({"type": "buy_slot", "slot_idx": buy_idx})
        self.assertTrue(info["valid"])
        self.assertFalse(done)
        if any(obs["affordance_mask"]["deploy"]):
            dep_idx = next(i for i, ok in enumerate(obs["affordance_mask"]["deploy"]) if ok)
            obs, _r, _d, info = env.step({"type": "deploy", "index": dep_idx})
            self.assertTrue(info["valid"])
        obs, _r, _d, info = env.step({"type": "end_prep"})
        self.assertTrue(info["valid"])
        self.assertTrue(evaluate_parity_check(env.bundle)["passed"])

    def test_v3_special_entity_locks_and_growth_stacks(self):
        from cw_sim.environment import StandaloneCurrencyWarEnv
        from cw_sim.schemas import CharacterSpec
        env = StandaloneCurrencyWarEnv()
        env.start_episode(seed=202)
        pepe_spec = CharacterSpec(name="佩佩", cost=1, bonds=("银河学者",), role_types=("辅助",), preferred_row="back")
        pepe = env._make_unit(pepe_spec, zone="back", slot_idx=0)
        pepe.equipped_items.append("火力风暴潮")
        env.field_units.append(pepe)
        self.assertTrue(pepe.unmovable)
        self.assertTrue(pepe.equipment_locked)
        self.assertTrue(pepe.unsellable)
        self.assertEqual(env.sell_unit(pepe.uid), 0)
        self.assertFalse(env.retract_unit(pepe.uid))
        self.assertFalse(env.swap_unit_zone(pepe.uid))
        env._advance_growth_stacks(won=True)
        # In-combat growth equipment must NOT persist cross-round stacks
        self.assertEqual(pepe.item_stacks.get("火力风暴潮", 0.0), 0.0)
        # Cross-round gear (红烧狮子头) and permanent-scaling roles (那刻夏/绯英/海瑟音/白厄/飞霄) DO persist
        anaxa_spec = CharacterSpec(name="那刻夏", cost=1, bonds=("奇兽花园", "连击"), role_types=("输出",), preferred_row="back")
        anaxa = env._make_unit(anaxa_spec, zone="back", slot_idx=1)
        anaxa.equipped_items.append("红烧狮子头")
        env.field_units.append(anaxa)
        env._advance_growth_stacks(won=True)
        self.assertGreater(anaxa.item_stacks.get("红烧狮子头", 0.0), 0.0)
        self.assertGreater(anaxa.item_stacks.get("__role_growth__:那刻夏", 0.0), 0.0)

    def test_v3_account_profile_default_trial_and_custom_scaling(self):
        from cw_sim.combat_model import DualAxisCombatModel
        from cw_sim.data_loader import load_sim_data
        from cw_sim.schemas import SimActiveModifiers, SimUnit
        import random
        bundle = load_sim_data()
        cm = DualAxisCombatModel(bundle)
        u = SimUnit(uid=1, role_name="阿格莱雅", cost=5, star=2, bonds=("连击", "奇兽花园"), role_types=("主c",), preferred_row="front", zone="front")
        mods = SimActiveModifiers()
        rep_trial = cm.resolve_battle(stage_id="3-7", plane=3, node_type="boss", difficulty="A8_20", field_units=[u], modifiers=mods, rng=random.Random(1), account_profile={"preset": "trial_only"})
        rep_whale = cm.resolve_battle(stage_id="3-7", plane=3, node_type="boss", difficulty="A8_20", field_units=[u], modifiers=mods, rng=random.Random(1), account_profile={"preset": "owned_2_1"})
        self.assertGreater(rep_whale.team_power, rep_trial.team_power)

    def test_v3_unit_linkages_and_structured_bond_curves(self):
        from cw_sim.combat_model import DualAxisCombatModel, compute_bond_tier_bonus
        from cw_sim.data_loader import load_sim_data
        from cw_sim.schemas import SimUnit
        bundle = load_sim_data()
        cm = DualAxisCombatModel(bundle)
        # 1. 仙舟舰队 / 星核猎手 / 千星商会不再归零或高档倒挂
        xz6 = compute_bond_tier_bonus(bundle, {"仙舟舰队": 6}, plane=3)
        self.assertGreater(xz6[0], 1.5)
        sh3 = compute_bond_tier_bonus(bundle, {"星核猎手": 3}, plane=3)
        sh2 = compute_bond_tier_bonus(bundle, {"星核猎手": 2}, plane=3)
        self.assertGreater(sh3[0], sh2[0])
        qx4 = compute_bond_tier_bonus(bundle, {"千星商会": 4}, plane=3)
        qx3 = compute_bond_tier_bonus(bundle, {"千星商会": 3}, plane=3)
        self.assertGreater(qx4[0], qx3[0])
        # 2. 少女乐队 2 人不激活，4 人激活
        gb2 = compute_bond_tier_bonus(bundle, {"少女乐队": 2}, plane=3)
        gb4 = compute_bond_tier_bonus(bundle, {"少女乐队": 4}, plane=3)
        self.assertEqual(gb2[0], 1.0)
        self.assertGreater(gb4[0], 1.5)
        # 3. 击破不再白嫖满额 EHP
        br4 = compute_bond_tier_bonus(bundle, {"击破": 4}, plane=3)
        self.assertEqual(br4[1], 1.0)
        # 4. 三月七·巡猎拜师 + 不死途巡海游侠 + 丹恒双龙吟显式联动生效
        m7 = SimUnit(uid=1, role_name="三月七·巡猎", cost=1, star=2, bonds=("开拓银轨", "追击"), role_types=("辅助",), preferred_row="back", zone="back", equipped_items=["火力风暴潮"], item_stacks={"__role_growth__:三月七·巡猎": 4.0})
        dh = SimUnit(uid=2, role_name="丹恒·饮月", cost=5, star=2, bonds=("双龙吟", "开拓银轨"), role_types=("主c",), preferred_row="front", zone="front")
        bst = SimUnit(uid=3, role_name="不死途", cost=5, star=2, bonds=("巡海游侠", "追击"), role_types=("主c",), preferred_row="back", zone="back")
        ab = cm.compute_active_bonds([m7, dh, bst])
        self.assertEqual(ab.get("巡海游侠"), 2)
        l_dps, l_ehp, notes = cm.unit_linkage_multiplier([m7, dh, bst], ab)
        self.assertGreater(l_dps, 1.15)
        self.assertGreater(l_ehp, 1.02)
        self.assertTrue(any("三月七拜师" in n for n in notes))

    def test_v3_p2_bonds_variants_parser_encounter_teabreak_and_runtime(self):
        import json
        from pathlib import Path
        from cw_sim.data_loader import load_sim_data
        from cw_sim.effect_parser import parse_adventure_effect, parse_modal_effect
        from cw_sim.environment import SimConfig, StandaloneCurrencyWarEnv
        from cw_sim.nodes import _resolve_encounter, _resolve_tea_break
        from cw_sim.schemas import CombatReport

        # 1. sync_data 保留 variants 与 extra_rules
        bonds_raw = json.loads(Path("cw_sim/data/bonds.json").read_text(encoding="utf-8"))["by_name"]
        self.assertIn("variants", bonds_raw["幻月游戏"])
        self.assertGreaterEqual(len(bonds_raw["少女乐队"].get("extra_rules") or []), 4)
        self.assertGreaterEqual(len(bonds_raw["仙舟舰队"].get("extra_rules") or []), 6)

        # 2. effect_parser 光环非 approx 覆盖率 >= 90%，且特殊棱彩卡/冒险伙伴解析准确
        modals_raw = json.loads(Path("cw_sim/data/modals.json").read_text(encoding="utf-8"))
        halos = modals_raw.get("halo") or []
        non_approx = sum(
            1 for h in halos
            if not parse_modal_effect(h.get("name", ""), h.get("description") or h.get("effect") or "", kind="halo").get("approx")
        )
        self.assertGreaterEqual(non_approx / max(1, len(halos)), 0.90)
        eff_long = parse_modal_effect("长线利好", "花费金币进行30次刷新后，获得20金币，之后在本局游戏中，只需要1金币就能刷新。", kind="env")
        self.assertEqual(eff_long.get("refresh_milestone_count"), 30)
        self.assertEqual(eff_long.get("refresh_milestone_gold"), 20)
        self.assertEqual(eff_long.get("refresh_milestone_cost_delta"), -1)
        self.assertNotIn("instant_gold", eff_long)
        eff_sh = parse_modal_effect("二手市场", "商店刷新20次后，获得30金币和【员工投影仪】。", kind="env")
        self.assertEqual(eff_sh.get("refresh_milestone_count"), 20)
        self.assertEqual(eff_sh.get("refresh_milestone_gold"), 30)
        self.assertNotIn("basic_item_drops", eff_sh)
        eff_cap = parse_modal_effect("本金充裕+", "获得45金币。每次进入新节点时，若拥有超过50金币，每额外10金币就会获得1次免费刷新(最多3次)。", kind="strategy")
        self.assertEqual(eff_cap.get("instant_gold"), 45)
        self.assertNotIn("round_gold_bonus", eff_cap)
        self.assertIn("hero_copies", parse_adventure_effect("菇菇兔"))

        # 3. 遭遇战奖励延迟至战后胜利发放（战败不给）
        bundle = load_sim_data()
        env = StandaloneCurrencyWarEnv(SimConfig(difficulty="standard", seed=19), bundle=bundle)
        class _PickDanger:
            def choose_modal_card(self, kind, options, e):
                return options[-1]
        gold_before = env.gold
        bag_before = len(env.bag_items)
        _resolve_encounter(env, _PickDanger())
        self.assertEqual(env.gold, gold_before)
        self.assertEqual(len(env.bag_items), bag_before)
        self.assertIsNotNone(env._pending_encounter_reward)
        env._settle_pending_encounter_reward(won=False)
        self.assertEqual(env.gold, gold_before)
        self.assertEqual(len(env.bag_items), bag_before)
        _resolve_encounter(env, _PickDanger())
        env._settle_pending_encounter_reward(won=True)
        self.assertGreaterEqual(env.gold, gold_before)
        self.assertGreater(len(env.bag_items), bag_before)

        # 4. 下午茶过滤 UI 按钮“聊一聊”并最多抽 3 项
        seen_tb = []
        class _InspectTeaBreak:
            def choose_modal_card(self, kind, options, e):
                seen_tb.extend(options)
                return options[0]
        _resolve_tea_break(env, _InspectTeaBreak(), plane=1)
        self.assertLessEqual(len(seen_tb), 3)
        self.assertTrue(all("聊一聊" not in str(o.get("name", "")) for o in seen_tb))

        # 5. 黑市主理人(翡翠) 轮换补给 & 幻乐之主(星神★阿哈) 商店升阶卡池守恒
        if "翡翠" in bundle.characters:
            jade = env._make_unit(bundle.characters["翡翠"], zone="back", slot_idx=0)
            env.pool.consume_copy("翡翠", 1)
            env.field_units.append(jade)
            g0 = env.gold
            env._advance_growth_stacks(won=True)
            self.assertGreater(env.gold, g0)
        if "星神★阿哈" in bundle.characters:
            aha = env._make_unit(bundle.characters["星神★阿哈"], zone="back", slot_idx=1)
            env.pool.consume_copy("星神★阿哈", 1)
            env.field_units.append(aha)
            env.refresh_shop(free=True)
            self.assertEqual(env.pool_accounting()["delta"], 0)

if __name__ == "__main__":
    unittest.main()
