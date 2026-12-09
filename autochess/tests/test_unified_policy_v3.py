# -*- coding: utf-8 -*-
"""Stage 3 (decision decoupling & guardrails) + Stage 4 (3.0 Unified Sequential Policy & ONNX) regression tests."""
from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from core.decision.unified_v3_guard import (
    OFF_BUY_SLOT,
    OFF_EQUIP_PAIR,
    OFF_MACRO,
    OFF_MODAL_PICK,
    OFF_RETRACT,
    OFF_SELL_FIELD,
    OFF_SWAP_ZONE,
    OFF_WRENCH_DETACH,
    TOTAL_ENTITY_TOKENS,
    UNIFIED_ACTION_DIM,
    build_unified_affordance_mask,
    decode_unified_action,
    is_unified_v3_active,
    needs_frontline_fallback,
    sanitize_active_rules,
)
from core.ml.unified_policy_v3 import (
    ENTITY_FEAT_DIM,
    GLOBAL_FEAT_DIM,
    HISTORY_FEAT_DIM,
    HISTORY_LEN,
    MAX_PARAM_BUDGET,
    UnifiedPolicyV3OnnxRunner,
    UnifiedSequentialPolicyV3,
    encode_observation_to_v3_tensors,
    export_unified_policy_v3_onnx,
)
from core.settings import GLOBAL_SETTINGS, UnifiedPolicySettings


class TestUnifiedPolicyV3(unittest.TestCase):
    def test_stage3_hard_guardrails_affordance_mask(self):
        # 1. Modal mutual exclusion
        modal_obs = {
            "affordance": "card_modal_pick",
            "affordance_mask": {
                "affordance": "card_modal_pick",
                "modal_pick": [True, True, True],
                "modal_refresh": True,
                "buy_slot": [True, True, True, True, True],
                "end_prep": True,
            },
        }
        mm = build_unified_affordance_mask(modal_obs)
        self.assertEqual(sum(mm[OFF_MODAL_PICK:OFF_MODAL_PICK + 3]), 3.0)
        self.assertEqual(mm[OFF_MACRO + 3], 1.0)
        self.assertEqual(mm[OFF_MACRO + 4], 0.0)
        self.assertEqual(sum(mm[OFF_BUY_SLOT:OFF_BUY_SLOT + 5]), 0.0)

        # 2. Special entity lock + forbidden role + bag overflow wrench block + empty frontline block
        prep_obs = {
            "affordance": "board_prep",
            "field_units": [
                {"role_name": "佩佩", "zone": "back", "unmovable": True, "equipment_locked": True, "unsellable": True},
                {"role_name": "那刻夏", "zone": "back", "unmovable": False, "equipment_locked": False, "unsellable": False},
            ],
            "bench_units": [],
            "shop_slots": [{"role_name": "波提欧", "cost": 1}, {"role_name": "白露", "cost": 2}],
            "bag_items": ["折叠小刀"] * 9,  # free_bag_slots = 1 < 2 -> wrench blocked
            "affordance_mask": {
                "affordance": "board_prep",
                "buy_slot": [True, True, False, False, False],
                "sell_field": [True, True],
                "retract": [True, True],
                "swap_zone": [True, True],
                "wrench_detach": [True, True],
                "equip": [[True, True]],
                "end_prep": True,
            },
        }
        self.assertTrue(needs_frontline_fallback(prep_obs["field_units"]))
        pm = build_unified_affordance_mask(prep_obs, forbidden_roles={"波提欧"}, max_bag_slots=10)
        # Forbidden role blocked, allowed role kept
        self.assertEqual(pm[OFF_BUY_SLOT + 0], 0.0)
        self.assertEqual(pm[OFF_BUY_SLOT + 1], 1.0)
        # 佩佩 locked on sell/retract/swap/equip
        self.assertEqual(pm[OFF_SELL_FIELD + 0], 0.0)
        self.assertEqual(pm[OFF_RETRACT + 0], 0.0)
        self.assertEqual(pm[OFF_SWAP_ZONE + 0], 0.0)
        self.assertEqual(pm[OFF_EQUIP_PAIR + 0], 0.0)
        # 那刻夏 legal on swap & equip
        self.assertEqual(pm[OFF_SWAP_ZONE + 1], 1.0)
        self.assertEqual(pm[OFF_EQUIP_PAIR + 1], 1.0)
        # Bag overflow (<2 free slots) blocks wrench_detach
        self.assertEqual(pm[OFF_WRENCH_DETACH + 1], 0.0)
        # Empty frontline blocks end_prep until movable unit swaps to front
        self.assertEqual(pm[OFF_MACRO + 4], 0.0)

    def test_stage4_model_budget_onnx_parity_latency_and_sim_rollout(self):
        torch.manual_seed(7)
        model = UnifiedSequentialPolicyV3()
        n_params = model.count_parameters()
        self.assertLess(n_params, MAX_PARAM_BUDGET)
        self.assertGreater(n_params, 1_000_000)

        with tempfile.TemporaryDirectory() as td:
            onnx_path = Path(td) / "unified_policy_v3.onnx"
            export_unified_policy_v3_onnx(model, onnx_path)
            runner = UnifiedPolicyV3OnnxRunner(onnx_path)

            for bs in (1, 8):
                rng = np.random.default_rng(bs + 100)
                feed = {
                    "global_feat": rng.standard_normal((bs, GLOBAL_FEAT_DIM)).astype(np.float32),
                    "entity_feat": rng.standard_normal((bs, TOTAL_ENTITY_TOKENS, ENTITY_FEAT_DIM)).astype(np.float32),
                    "entity_present": (rng.random((bs, TOTAL_ENTITY_TOKENS)) > 0.3).astype(np.float32),
                    "history_feat": rng.standard_normal((bs, HISTORY_LEN, HISTORY_FEAT_DIM)).astype(np.float32),
                    "action_mask": (rng.random((bs, UNIFIED_ACTION_DIM)) > 0.5).astype(np.float32),
                }
                feed["action_mask"][:, 4] = 1.0
                with torch.no_grad():
                    pt_p, pt_v, pt_hp = model(
                        torch.from_numpy(feed["global_feat"]),
                        torch.from_numpy(feed["entity_feat"]),
                        torch.from_numpy(feed["entity_present"]),
                        torch.from_numpy(feed["history_feat"]),
                        torch.from_numpy(feed["action_mask"]),
                    )
                ox_p, ox_v, ox_hp = runner.predict(feed)
                max_err = max(
                    float(np.max(np.abs(pt_p.numpy() - ox_p))),
                    float(np.max(np.abs(pt_v.numpy() - ox_v))),
                    float(np.max(np.abs(pt_hp.numpy() - ox_hp))),
                )
                self.assertLess(max_err, 1e-4)
                if bs == 1:
                    for _ in range(10):
                        runner.predict(feed)
                    t0 = time.perf_counter()
                    for _ in range(40):
                        runner.predict(feed)
                    avg_ms = (time.perf_counter() - t0) * 1000.0 / 40.0
                    self.assertLess(avg_ms, 5.0)

            # Extreme input: all-empty board, 0 gold, 1 HP, single legal action
            ext = {
                "global_feat": np.zeros((1, GLOBAL_FEAT_DIM), dtype=np.float32),
                "entity_feat": np.zeros((1, TOTAL_ENTITY_TOKENS, ENTITY_FEAT_DIM), dtype=np.float32),
                "entity_present": np.zeros((1, TOTAL_ENTITY_TOKENS), dtype=np.float32),
                "history_feat": np.zeros((1, HISTORY_LEN, HISTORY_FEAT_DIM), dtype=np.float32),
                "action_mask": np.zeros((1, UNIFIED_ACTION_DIM), dtype=np.float32),
            }
            ext["action_mask"][0, 4] = 1.0
            p_ext, v_ext, hp_ext = runner.predict(ext)
            self.assertTrue(np.isfinite(p_ext).all())
            self.assertTrue(np.isfinite(v_ext).all())
            self.assertTrue(np.isfinite(hp_ext).all())
            self.assertEqual(int(np.argmax(p_ext[0])), 4)

            # End-to-end cw_sim sequential rollout
            from cw_sim.data_loader import load_sim_data
            from cw_sim.environment import SimConfig, StandaloneCurrencyWarEnv

            env = StandaloneCurrencyWarEnv(SimConfig(difficulty="standard", seed=23), bundle=load_sim_data())
            obs = env.start_episode(seed=23)
            for _ in range(30):
                if env.done:
                    break
                feed = encode_observation_to_v3_tensors(obs)
                probs, _, _ = runner.predict(feed)
                obs, _, _, _ = env.step(decode_unified_action(int(np.argmax(probs[0]))))
            self.assertEqual(env.pool_accounting()["delta"], 0)


    def test_stage6_anti_oscillation_guardrail(self):
        prep_obs = {
            "affordance": "board_prep",
            "field_units": [
                {"role_name": "那刻夏", "zone": "front", "unmovable": False, "equipment_locked": False, "unsellable": False},
            ],
            "bench_units": [],
            "bag_items": ["折叠小刀"],
            "action_history": [
                {"type": "retract", "valid": True},
                {"type": "deploy", "valid": True},
                {"type": "retract", "valid": True},
                {"type": "equip", "valid": False},
                {"type": "equip", "valid": False},
            ],
            "affordance_mask": {
                "affordance": "board_prep",
                "retract": [True],
                "equip": [[True]],
                "end_prep": True,
            },
        }
        pm = build_unified_affordance_mask(prep_obs, enforce_hard_guardrails=True)
        # 2+ retracts in same prep round -> retract masked out
        self.assertEqual(pm[OFF_RETRACT + 0], 0.0)
        # 2+ failed equips in same prep round -> equip masked out
        self.assertEqual(pm[OFF_EQUIP_PAIR + 0], 0.0)
        # end_prep remains legal
        self.assertEqual(pm[OFF_MACRO + 4], 1.0)

    def test_stage6_live_bridge_shadow_execution_and_safe_fallback(self):
        from core.infra.action import ActionExecutor
        from core.state_machine.base import StateID
        from core.state_machine.context import PerceptionContext
        from core.state_machine.unified_v3_bridge import UnifiedPolicyV3LiveBridge

        # Default global settings enable v3.1 live policy with shadow_mode off
        self.assertTrue(GLOBAL_SETTINGS.unified_policy.enabled)
        self.assertFalse(GLOBAL_SETTINGS.unified_policy.shadow_mode)

        onnx_path = Path(__file__).resolve().parents[1] / "data" / "ml" / "unified_policy_v3.onnx"
        self.assertTrue(onnx_path.is_file(), f"Exported ONNX missing at {onnx_path}")

        ctx = PerceptionContext(
            resolution=(1920, 1080),
            detections=[
                {"class_name": "slot_shop", "box": [300, 820, 480, 1000], "center": (390, 910), "role_name": "白露", "cost": 2, "conf": 0.95},
                {"class_name": "slot_shop", "box": [500, 820, 680, 1000], "center": (590, 910), "role_name": "那刻夏", "cost": 4, "conf": 0.95},
                {"class_name": "slot_front", "box": [700, 480, 820, 620], "center": (760, 550), "role_name": "符玄", "cost": 3, "star": 2, "zone": "front", "conf": 0.95},
                {"class_name": "btn_buy_exp", "box": [120, 860, 240, 940], "center": (180, 900), "conf": 0.96},
                {"class_name": "btn_refresh", "box": [120, 950, 240, 1020], "center": (180, 985), "conf": 0.96},
                {"class_name": "btn_battle", "box": [1680, 880, 1860, 980], "center": (1770, 930), "conf": 0.98},
            ],
            extra_info={"gold": 36, "current_pop": 1, "max_pop": 6, "level": 6, "hp": 88, "stage": "2-3"},
        )

        # 1. Shadow mode (enabled=False, shadow_mode=True) attaches telemetry with zero executor clicks
        shadow_cfg = SimpleNamespace(unified_policy=UnifiedPolicySettings(enabled=False, shadow_mode=True))
        bridge_shadow = UnifiedPolicyV3LiveBridge(settings=shadow_cfg, onnx_path=onnx_path)
        shadow_rec = bridge_shadow.evaluate_shadow(ctx, StateID.SHOP_DECISION)
        self.assertIsNotNone(shadow_rec)
        self.assertIn("unified_v3_shadow", ctx.extra_info)
        self.assertGreaterEqual(shadow_rec["confidence"], 0.0)
        self.assertLess(shadow_rec["latency_ms"], 20.0)
        self.assertIsNone(bridge_shadow.try_execute_live(ctx, StateID.SHOP_DECISION, ActionExecutor(dry_run=True)))

        # 2. Live grayscale mode (enabled=True) executes dry-run click & records history
        live_cfg = SimpleNamespace(unified_policy=UnifiedPolicySettings(enabled=True, min_confidence=0.05))
        bridge_live = UnifiedPolicyV3LiveBridge(settings=live_cfg, onnx_path=onnx_path)
        executor = ActionExecutor(dry_run=True)
        res = bridge_live.try_execute_live(ctx, StateID.SHOP_DECISION, executor)
        self.assertIsNotNone(res)
        self.assertTrue(res.success)
        self.assertTrue(res.action_type.startswith("v3_"))
        self.assertEqual(len(bridge_live._action_history), 1)

        # 3. Safe fallback when ONNX path is missing -> returns None without raising
        missing_bridge = UnifiedPolicyV3LiveBridge(settings=live_cfg, onnx_path=Path("/nonexistent/v3.onnx"))
        self.assertIsNone(missing_bridge.try_execute_live(ctx, StateID.SHOP_DECISION, executor))

        # 4. Safe fallback on modal card pick when modal cards are detected
        modal_ctx = PerceptionContext(
            resolution=(1920, 1080),
            detections=[
                {"class_name": "card_env", "box": [300, 300, 560, 720], "center": (430, 510), "label": "opt_a", "conf": 0.95},
                {"class_name": "card_env", "box": [700, 300, 960, 720], "center": (830, 510), "label": "opt_b", "conf": 0.95},
                {"class_name": "card_env", "box": [1100, 300, 1360, 720], "center": (1230, 510), "label": "opt_c", "conf": 0.95},
            ],
            extra_info={"gold": 20, "hp": 90, "stage": "1-3"},
        )
        mres = bridge_live.try_execute_live(modal_ctx, StateID.ENV_SELECT, executor)
        self.assertIsNotNone(mres)
        self.assertTrue(mres.success)
        self.assertTrue(mres.action_type.startswith("v3_modal_"))

    def test_stage6_live_bridge_sim_parity_and_kb_agent_query(self):
        from core.agent_bridge.coach_monitor import query_s2_knowledge_base
        from core.agent_bridge.runtime import CurrencyWarsBridge
        from core.state_machine.base import StateID
        from core.state_machine.context import PerceptionContext
        from core.state_machine.unified_v3_bridge import build_live_v3_observation

        # 1. Verify Sim-to-Real parity in build_live_v3_observation -> encode_observation_to_v3_tensors
        ctx = PerceptionContext(
            resolution=(1920, 1080),
            detections=[
                {"class_name": "btn_buy_exp", "box": [120, 900, 260, 980], "center": (190, 940), "conf": 0.96},
                {"class_name": "btn_refresh", "box": [120, 990, 260, 1060], "center": (190, 1025), "conf": 0.96},
                {"class_name": "btn_battle", "box": [1720, 900, 1880, 990], "center": (1800, 945), "conf": 0.97},
                # 5-cost card without explicit cost field must resolve via SSOT cost=5 (unaffordable at gold=2)
                {"class_name": "slot_shop", "box": [400, 900, 560, 1050], "center": (480, 975), "role_name": "白厄", "conf": 0.92},
                {"class_name": "slot_front", "box": [600, 520, 740, 680], "center": (670, 600), "role_name": "海瑟音", "star": 2, "equipped_items": ["梦境交织星徽", "火力风暴潮"], "conf": 0.94},
            ],
            extra_info={"gold": 2, "current_pop": 1, "max_pop": 5, "level": 5, "hp": 76, "stage": "2-3", "exp_progress": {"current": 8, "target": 20}},
        )
        match_state = SimpleNamespace(hp=76, stage="2-3", win_streak=3, bosses=[None, "堕神之血•亚婆离", "冥魂渡者，死龙残躯，玻吕刻斯"])
        obs, _ = build_live_v3_observation(ctx, StateID.SHOP_DECISION, match_state=match_state)

        self.assertEqual(obs["shop_slots"][0]["cost"], 5)
        self.assertFalse(obs["affordance_mask"]["buy_slot"][0])  # gold=2 < cost=5
        self.assertEqual(obs["field_units"][0]["items"], ["梦境交织星徽", "火力风暴潮"])
        self.assertGreater(obs["parity_features_148"][126], 0.0)  # field count at cw_sim index 126
        self.assertEqual(obs["parity_features_148"][134], 1.0)    # board_prep at cw_sim index 134

        feed = encode_observation_to_v3_tensors(obs)
        # Global slice checks: parity[126..136]
        self.assertAlmostEqual(float(feed["global_feat"][0, 126]), 0.1, places=5)
        # Equipped emblem & item count must be visible on field entity 0 (dims 5 and 11)
        self.assertAlmostEqual(float(feed["entity_feat"][0, 0, 5]), 2.0 / 3.0, places=5)
        self.assertAlmostEqual(float(feed["entity_feat"][0, 0, 11]), 1.0, places=5)

        # 2. Verify Agent KB & cw_query full readability (no blind spots, zero regex corruptions)
        kb_idx = query_s2_knowledge_base("index")
        self.assertTrue(kb_idx["ok"])
        avail = set(kb_idx["available_sections"])
        for expected in ("s2_trial_viable_comp_compendium", "v3_phase1_ssot_index", "v2_2_distilled_rules", "emblem_synergy", "special_entities", "equipment_scaling", "investment_conflicts"):
            self.assertIn(expected, avail)

        emb_sec = query_s2_knowledge_base("emblem_synergy")
        self.assertTrue(emb_sec["ok"])
        emb_names = [r.get("emblem") for r in emb_sec["data"].get("emblem_tech_matrix", [])]
        self.assertIn("梦境交织星徽", emb_names)
        self.assertIn("召唤星徽", emb_names)
        self.assertNotIn("召唤星徽/守护星徽/治疗星徽/击破星徽", emb_names)

        rt = CurrencyWarsBridge()
        aff_res = rt.query("affix", name="正当防卫")
        self.assertTrue(aff_res["ok"])
        self.assertTrue(any(isinstance(a.get("s2_prior"), dict) for a in aff_res.get("affixes", [])))
        prior_res = rt.query("prior", name="special_entities")
        self.assertTrue(prior_res["ok"])
        self.assertIn("special_entities", prior_res.get("s2_priors", {}))
        pb_res = rt.query("playbook", name="海瑟音")
        self.assertTrue(pb_res["ok"])
        self.assertTrue(len(pb_res.get("s2_trial_comps", [])) >= 1)

        # 3. Verify zero regex-corrupted item names / percentages across KB & priors
        data_root = Path(__file__).resolve().parents[1] / "data"
        for rel in (
            "knowledge/currency_wars_s2_kb.json",
            "boss_counters.json",
            "ml/priors/affix_priors.json",
            "ml/priors/emblem_synergy_priors.json",
            "ml/priors/equipment_scaling_curves.json",
            "ml/priors/account_power_spikes.json",
        ):
            txt = (data_root / rel).read_text(encoding="utf-8")
            for bad in ("显著热量", "极高概率热量", "行动提前极高概率", "务高优先级"):
                self.assertNotIn(bad, txt, f"Found corrupted token '{bad}' in {rel}")

    def test_stage7_v31_full_in_match_subactions_and_full_vision_features(self):
        """v3.1: Verify two-layer isolation (board_prep vs shop_overlay), all in-match sub-actions & full-vision features."""
        from unittest.mock import patch
        from core.infra.action import ActionExecutor
        from core.state_machine.base import StateID
        from core.state_machine.context import PerceptionContext
        from core.state_machine.unified_v3_bridge import UnifiedPolicyV3LiveBridge, build_live_v3_observation

        ctx_board = PerceptionContext(
            resolution=(1920, 1080),
            detections=[
                {"class_name": "btn_battle", "box": [1720, 900, 1880, 990], "center": (1800, 945), "conf": 0.97},
                {"class_name": "drop_mineral", "box": [500, 500, 540, 540], "center": (520, 520), "conf": 0.93},
                {"class_name": "drop_mineral", "box": [620, 520, 660, 560], "center": (640, 540), "conf": 0.91},
                {"class_name": "slot_front", "box": [600, 440, 740, 560], "center": (670, 500), "role_name": "海瑟音", "star": 2, "equipped_items": ["梦境交织星徽"], "conf": 0.94},
                {"class_name": "slot_bench", "box": [300, 820, 400, 920], "center": (350, 870), "role_name": "大丽花", "star": 1, "conf": 0.93},
                {"class_name": "slot_item", "box": [1755, 300, 1805, 350], "center": (1780, 325), "item_name": "精密拆装扳手", "conf": 0.95},
                {"class_name": "slot_item", "box": [1755, 370, 1805, 420], "center": (1780, 395), "item_name": "火力风暴潮", "conf": 0.95},
            ],
            extra_info={"gold": 25, "current_pop": 1, "max_pop": 5, "level": 5, "hp": 80, "stage": "2-4", "affixes": ["正当防卫"], "account_profile": {"preset": "owned_2_1"}},
        )
        match_state = SimpleNamespace(hp=80, stage="2-4", win_streak=2, affixes=["正当防卫"], bosses=[None, "堕神之血•亚婆离", "冥魂渡者，死龙残躯，玻吕刻斯"])
        obs_b, ui_b = build_live_v3_observation(ctx_board, StateID.COMBAT, match_state=match_state)
        feed = encode_observation_to_v3_tensors(obs_b)
        # Full-vision checks: affix block [0..7], dreamweave+wrench [8..15], account [16], boss [164..172], Dahlia tactical dim [bench0, 9]
        self.assertEqual(obs_b["ui_layer"], "board_prep")
        self.assertGreater(float(feed["global_feat"][0, 0]), 0.0)   # active affixes count
        self.assertEqual(float(feed["global_feat"][0, 8]), 1.0)     # has_dreamweave_emblem
        self.assertEqual(float(feed["global_feat"][0, 9]), 1.0)     # has_dahlia
        self.assertEqual(float(feed["global_feat"][0, 11]), 1.0)    # has_wrench
        self.assertEqual(float(feed["global_feat"][0, 16]), 1.0)    # owned_2_1 account tier
        self.assertEqual(float(feed["global_feat"][0, 164]), 1.0)   # active boss profile
        self.assertEqual(float(feed["entity_feat"][0, 10, 9]), 1.0) # bench[0]=大丽花 dreamweave_emblem_partner_fit=1.0
        self.assertTrue(obs_b["affordance_mask"]["wrench_detach"][0])
        self.assertTrue(obs_b["affordance_mask"]["equip"][1][0])
        self.assertFalse(obs_b["affordance_mask"]["toggle_shop_lock"])

        # Mineral pickup is owned by CombatStateNode (not blindly fired by v3_mineral_pickup_batch)
        self.assertEqual(ui_b["mineral_centers"], [])
        live_cfg = SimpleNamespace(unified_policy=UnifiedPolicySettings(enabled=True, min_confidence=0.01))
        bridge = UnifiedPolicyV3LiveBridge(settings=live_cfg, onnx_path=Path(__file__).resolve().parents[1] / "data" / "ml" / "unified_policy_v3.onnx")
        exe = ActionExecutor(dry_run=True)
        res_board_live = bridge.try_execute_live(ctx_board, StateID.COMBAT, exe, match_state=match_state)
        if res_board_live is not None:
            self.assertFalse(res_board_live.action_type.startswith("v3_mineral_pickup_batch"))

        # Verify all board-layer live sub-actions execute cleanly in COMBAT (board_prep)
        ui_no_min = dict(ui_b)
        ui_no_min["mineral_centers"] = []
        for act_dict, expected_prefix in [
            ({"type": "deploy", "index": 0}, "v3_deploy:0"),
            ({"type": "retract", "index": 0}, "v3_retract:0"),
            ({"type": "swap_zone", "index": 0}, "v3_swap_zone:0"),
            ({"type": "sell_field", "index": 0}, "v3_sell_field:0"),
            ({"type": "sell_bench", "index": 0}, "v3_sell_bench:0"),
            ({"type": "wrench_detach", "unit_idx": 0}, "v3_wrench_detach:0"),
            ({"type": "equip", "bag_idx": 1, "unit_idx": 0}, "v3_equip:1->0"),
        ]:
            fake_pred = {"state_id": "combat", "ui_layer": "board_prep", "affordance": "board_prep", "action_idx": 0, "action": act_dict,
                         "confidence": 0.9, "top3": [], "value": 0.5, "hp_delta": 0.0, "latency_ms": 1.0,
                         "obs": obs_b, "ui_targets": ui_no_min}
            with patch.object(bridge, "infer", return_value=fake_pred):
                r = bridge.try_execute_live(ctx_board, StateID.COMBAT, exe, match_state=match_state)
                self.assertIsNotNone(r, f"Failed to execute {act_dict}")
                self.assertTrue(r.success)
                self.assertEqual(r.action_type, expected_prefix)

        # Verify shop-layer actions execute cleanly in SHOP_DECISION (shop_overlay) & mask out board drag actions
        ctx_shop = PerceptionContext(
            resolution=(1920, 1080),
            detections=[
                {"class_name": "slot_shop", "box": [320, 840, 500, 1020], "center": (410, 930), "role_name": "白露", "cost": 2, "conf": 0.95},
                {"class_name": "btn_buy_exp", "box": [120, 860, 240, 940], "center": (180, 900), "conf": 0.96},
                {"class_name": "btn_refresh", "box": [120, 950, 240, 1020], "center": (180, 985), "conf": 0.96},
                {"class_name": "btn_lock", "box": [120, 800, 180, 840], "center": (150, 820), "conf": 0.92},
                {"class_name": "num_gold", "box": [1660, 940, 1780, 1010], "center": (1720, 975), "conf": 0.97},
                {"class_name": "slot_front", "box": [600, 440, 740, 560], "center": (670, 500), "role_name": "海瑟音", "star": 2, "conf": 0.94},
                {"class_name": "slot_item", "box": [1755, 370, 1805, 420], "center": (1780, 395), "item_name": "火力风暴潮", "conf": 0.95},
            ],
            extra_info={"gold": 25, "current_pop": 1, "max_pop": 5, "level": 5, "hp": 80, "stage": "2-4"},
        )
        obs_s, ui_s = build_live_v3_observation(ctx_shop, StateID.SHOP_DECISION, match_state=match_state)
        self.assertEqual(obs_s["ui_layer"], "shop_overlay")
        self.assertTrue(obs_s["affordance_mask"]["buy_slot"][0])
        self.assertTrue(obs_s["affordance_mask"]["buy_exp"])
        self.assertTrue(obs_s["affordance_mask"]["refresh_shop"])
        self.assertTrue(obs_s["affordance_mask"]["toggle_shop_lock"])
        self.assertTrue(obs_s["affordance_mask"]["end_prep"])
        self.assertFalse(any(any(row) for row in obs_s["affordance_mask"]["equip"]))
        self.assertFalse(any(obs_s["affordance_mask"]["deploy"]))
        self.assertEqual(ui_s["mineral_centers"], [])

        for act_dict, expected_prefix in [
            ({"type": "buy_slot", "slot_idx": 0}, "v3_buy_slot:0"),
            ({"type": "buy_exp"}, "v3_buy_exp"),
            ({"type": "refresh_shop"}, "v3_refresh_shop"),
            ({"type": "toggle_shop_lock"}, "v3_toggle_shop_lock"),
            ({"type": "end_prep"}, "v3_shop_close"),
        ]:
            fake_pred = {"state_id": "shop_decision", "ui_layer": "shop_overlay", "affordance": "board_prep", "action_idx": 0, "action": act_dict,
                         "confidence": 0.9, "top3": [], "value": 0.5, "hp_delta": 0.0, "latency_ms": 1.0,
                         "obs": obs_s, "ui_targets": ui_s}
            with patch.object(bridge, "infer", return_value=fake_pred):
                r = bridge.try_execute_live(ctx_shop, StateID.SHOP_DECISION, exe, match_state=match_state)
                self.assertIsNotNone(r, f"Failed to execute shop action {act_dict}")
                self.assertTrue(r.success)
                self.assertEqual(r.action_type, expected_prefix)

    def test_stage8_real_onnx_two_layer_live_adaptation(self):
        """End-to-end live bridge verification using the real exported unified_policy_v3.onnx (no mocks)."""
        from core.decision.board_ledger import BoardLedger
        from core.infra.action import ActionExecutor
        from core.state_machine.base import StateID
        from core.state_machine.context import PerceptionContext
        from core.state_machine.unified_v3_bridge import UnifiedPolicyV3LiveBridge, build_live_v3_observation

        onnx_path = Path(__file__).resolve().parents[1] / "data" / "ml" / "unified_policy_v3.onnx"
        self.assertTrue(onnx_path.is_file(), f"Real ONNX model missing: {onnx_path}")
        live_cfg = SimpleNamespace(unified_policy=UnifiedPolicySettings(enabled=True, min_confidence=0.05))
        bridge = UnifiedPolicyV3LiveBridge(settings=live_cfg, onnx_path=onnx_path)
        exe = ActionExecutor(dry_run=True)

        # 1. SHOP_DECISION with wearable items + minerals + bench visible: real ONNX MUST pick a shop action, NEVER equip/deploy/mineral!
        ledger = BoardLedger()
        ledger.current_gold = 40
        ledger.max_capacity = 5
        ctx_shop_rich = PerceptionContext(
            resolution=(1920, 1080),
            detections=[
                {"class_name": "slot_shop", "box": [320, 840, 500, 1020], "center": (410, 930), "role_name": "海瑟音", "cost": 4, "conf": 0.95},
                {"class_name": "slot_shop", "box": [520, 840, 700, 1020], "center": (610, 930), "role_name": "黑天鹅", "cost": 4, "conf": 0.95},
                {"class_name": "slot_shop", "box": [720, 840, 900, 1020], "center": (810, 930), "role_name": "卡芙卡", "cost": 3, "conf": 0.95},
                {"class_name": "btn_buy_exp", "box": [120, 860, 240, 940], "center": (180, 900), "conf": 0.96},
                {"class_name": "btn_refresh", "box": [120, 950, 240, 1020], "center": (180, 985), "conf": 0.96},
                {"class_name": "num_gold", "box": [1660, 940, 1780, 1010], "center": (1720, 975), "conf": 0.97},
                {"class_name": "slot_front", "box": [600, 440, 740, 560], "center": (670, 500), "role_name": "桑博", "star": 2, "conf": 0.94},
                {"class_name": "slot_item", "box": [1755, 370, 1805, 420], "center": (1780, 395), "item_name": "火力风暴潮", "conf": 0.95},
                {"class_name": "drop_mineral", "box": [500, 500, 540, 540], "center": (520, 520), "conf": 0.93},
            ],
            extra_info={"gold": 40, "current_pop": 1, "max_pop": 5, "level": 5, "hp": 72, "stage": "2-2"},
        )
        res_shop = bridge.try_execute_live(ctx_shop_rich, StateID.SHOP_DECISION, exe, board_ledger=ledger)
        self.assertIsNotNone(res_shop)
        self.assertTrue(res_shop.success)
        self.assertTrue(
            res_shop.action_type.startswith(("v3_buy_slot:", "v3_buy_exp", "v3_refresh_shop", "v3_toggle_shop_lock", "v3_shop_close")),
            f"SHOP_DECISION leaked non-shop action: {res_shop.action_type}",
        )
        self.assertTrue(ledger.round_shop_opened)

        # 2. SHOP_DECISION with 0 gold -> real ONNX cleanly closes shop via num_gold (v3_shop_close)
        ctx_shop_broke = PerceptionContext(
            resolution=(1920, 1080),
            detections=[
                {"class_name": "slot_shop", "box": [320, 840, 500, 1020], "center": (410, 930), "role_name": "白厄", "cost": 5, "conf": 0.95},
                {"class_name": "btn_buy_exp", "box": [120, 860, 240, 940], "center": (180, 900), "conf": 0.96},
                {"class_name": "btn_refresh", "box": [120, 950, 240, 1020], "center": (180, 985), "conf": 0.96},
                {"class_name": "num_gold", "box": [1660, 940, 1780, 1010], "center": (1720, 975), "conf": 0.97},
            ],
            extra_info={"gold": 0, "current_pop": 3, "max_pop": 5, "level": 5, "hp": 72, "stage": "2-2"},
        )
        res_close = bridge.try_execute_live(ctx_shop_broke, StateID.SHOP_DECISION, exe, board_ledger=ledger)
        self.assertIsNotNone(res_close)
        self.assertEqual(res_close.action_type, "v3_shop_close")

        # 3. COMBAT unopened shop with gold>=2 defers to CombatStateNode to open shop first
        ledger_unopened = BoardLedger()
        ledger_unopened.round_shop_opened = False
        ledger_unopened.current_gold = 20
        ctx_combat_unopened = PerceptionContext(
            resolution=(1920, 1080),
            detections=[
                {"class_name": "btn_battle", "box": [1720, 900, 1880, 990], "center": (1800, 945), "conf": 0.97},
                {"class_name": "slot_front", "box": [600, 440, 740, 560], "center": (670, 500), "role_name": "桑博", "star": 1, "conf": 0.94},
            ],
            extra_info={"gold": 20, "current_pop": 1, "max_pop": 3, "level": 3, "hp": 90, "stage": "1-2"},
        )
        self.assertIsNone(bridge.try_execute_live(ctx_combat_unopened, StateID.COMBAT, exe, board_ledger=ledger_unopened))

        # 4. COMBAT opened shop: non-wearable/unrecognized items are filtered out; real equip auto-blacklists after 2 stagnant drags
        ledger_opened = BoardLedger()
        ledger_opened.round_shop_opened = True
        ctx_non_wearable = PerceptionContext(
            resolution=(1920, 1080),
            detections=[
                {"class_name": "btn_battle", "box": [1720, 900, 1880, 990], "center": (1800, 945), "conf": 0.97},
                {"class_name": "slot_front", "box": [600, 440, 740, 560], "center": (670, 500), "role_name": "海瑟音", "star": 2, "conf": 0.94},
                {"class_name": "slot_bench", "box": [300, 820, 400, 920], "center": (350, 870), "role_name": "海瑟音", "star": 1, "conf": 0.93},
                {"class_name": "slot_item", "box": [1755, 300, 1805, 350], "center": (1780, 325), "item_name": "未知奇怪图标_xyz", "conf": 0.95},
            ],
            extra_info={"gold": 10, "current_pop": 1, "max_pop": 4, "level": 4, "hp": 85, "stage": "1-5"},
        )
        obs_nw, _ = build_live_v3_observation(ctx_non_wearable, StateID.COMBAT)
        self.assertEqual(obs_nw["bag_items"], [])                # unrecognized non-wearable item filtered out
        self.assertFalse(obs_nw["affordance_mask"]["deploy"][0]) # duplicate role_name '海瑟音' blocked from deploy

        ctx_stuck_equip = PerceptionContext(
            resolution=(1920, 1080),
            detections=[
                {"class_name": "btn_battle", "box": [1720, 900, 1880, 990], "center": (1800, 945), "conf": 0.97},
                {"class_name": "slot_front", "box": [600, 440, 740, 560], "center": (670, 500), "role_name": "海瑟音", "star": 2, "conf": 0.94},
                {"class_name": "slot_item", "box": [1755, 370, 1805, 420], "center": (1780, 395), "item_name": "火力风暴潮", "conf": 0.95},
            ],
            extra_info={"gold": 0, "current_pop": 1, "max_pop": 1, "level": 1, "hp": 85, "stage": "1-6"},
        )
        bridge.reset_history()
        seen_actions = []
        for _ in range(4):
            r = bridge.try_execute_live(ctx_stuck_equip, StateID.COMBAT, exe, board_ledger=ledger_opened)
            if r is not None:
                seen_actions.append(r.action_type)
        # Same equip pair must NEVER repeat > 2 times in the same round!
        self.assertLessEqual(seen_actions.count("v3_equip:0->0"), 2, f"Equip loop not broken: {seen_actions}")

        # 5. Lifecycle & multi-step modals + active combat + special shop cleanly passthrough (return None)
        for passthrough_state in (
            StateID.LOBBY,
            StateID.BOSS_PREVIEW,
            StateID.SETTLEMENT,
            StateID.STRATEGY_SELECT,
            StateID.PROTAGONIST_SELECT,
            StateID.SUPPLY,
            StateID.ENCOUNTER,
            StateID.ARMAMENT_BOX,
            StateID.TEA_BREAK,
            StateID.SPECIAL_MULTI_SELECT,
        ):
            self.assertIsNone(bridge.try_execute_live(ctx_shop_rich, passthrough_state, exe))
        # Live ENV_SELECT (slot_shop cards, no synthetic card_env) passes through to EnvSelectStateNode
        self.assertIsNone(bridge.try_execute_live(ctx_shop_rich, StateID.ENV_SELECT, exe))
        # Active combat (btn_auto_battle) returns None
        ctx_fighting = PerceptionContext(
            resolution=(1920, 1080),
            detections=[{"class_name": "btn_auto_battle", "box": [1700, 80, 1820, 140], "center": (1760, 110), "conf": 0.95}],
            extra_info={"gold": 10, "hp": 80, "stage": "1-6"},
        )
        self.assertIsNone(bridge.try_execute_live(ctx_fighting, StateID.COMBAT, exe, board_ledger=ledger_opened))
        # Special shop inside SHOP_DECISION passes through
        ctx_special_shop = PerceptionContext(
            resolution=(1920, 1080),
            detections=[{"class_name": "slot_special_shop", "box": [400, 400, 600, 700], "center": (500, 550), "conf": 0.95}],
            extra_info={"gold": 20, "hp": 80, "stage": "2-3"},
        )
        self.assertIsNone(bridge.try_execute_live(ctx_special_shop, StateID.SHOP_DECISION, exe, board_ledger=ledger_opened))

    def test_stage9_p0_p1_parity_coord_conversion_and_boss_preview_guard(self):
        """Verify 2560x1600 capture->screen coord conversion, skipped-action ledger safety, OCR guards, and boss_preview vs affix-ban scoring."""
        from unittest.mock import patch
        from core.decision.board_ledger import BoardLedger
        from core.state_machine.base import StateID
        from core.state_machine.context import PerceptionContext
        from core.state_machine.scorer import MultiModalScorer
        from core.state_machine.unified_v3_bridge import UnifiedPolicyV3LiveBridge, build_live_v3_observation

        class _SpyExecutor:
            def __init__(self, skip_all: bool = False):
                self.dry_run = True
                self.skip_all = skip_all
                self.click_box_calls = []
                self.raw_click_calls = []
                self.drag_calls = []

            def click_box(self, box, *, cap_w=None, cap_h=None, use_gaussian_jitter=True, **kwargs):
                self.click_box_calls.append({"box": list(box), "cap_w": cap_w, "cap_h": cap_h, "jitter": use_gaussian_jitter})
                if self.skip_all:
                    return {"skipped": True, "reason": "foreground_mismatch"}
                return {"action": "CLICK", "pos": (int((box[0] + box[2]) / 2), int((box[1] + box[3]) / 2))}

            def click(self, x, y, *, is_capture_coords=False, cap_w=None, cap_h=None, **kwargs):
                self.raw_click_calls.append({"x": x, "y": y, "is_capture_coords": is_capture_coords, "cap_w": cap_w, "cap_h": cap_h})
                if self.skip_all:
                    return {"skipped": True, "reason": "foreground_mismatch"}
                return {"action": "CLICK", "pos": (x, y)}

            def drag(self, start_x, start_y, end_x, end_y, *, is_capture_coords=True, cap_w=None, cap_h=None, **kwargs):
                self.drag_calls.append({
                    "start": (start_x, start_y),
                    "end": (end_x, end_y),
                    "is_capture_coords": is_capture_coords,
                    "cap_w": cap_w,
                    "cap_h": cap_h,
                })
                if self.skip_all:
                    return {"skipped": True, "reason": "foreground_mismatch"}
                return {"action": "DRAG", "start": (start_x, start_y), "end": (end_x, end_y)}

        onnx_path = Path(__file__).resolve().parents[1] / "data" / "ml" / "unified_policy_v3.onnx"
        self.assertTrue(onnx_path.is_file(), f"Real ONNX model missing: {onnx_path}")
        live_cfg = SimpleNamespace(unified_policy=UnifiedPolicySettings(enabled=True, min_confidence=0.05))
        bridge = UnifiedPolicyV3LiveBridge(settings=live_cfg, onnx_path=onnx_path)
        match_state = SimpleNamespace(hp=80, stage="2-4", win_streak=2, affixes=["正当防卫"])

        # 1. 2560x1600 Board-layer drags & end_prep click + no blind mineral batch
        ctx_board_2k = PerceptionContext(
            resolution=(2560, 1600),
            detections=[
                {"class_name": "btn_battle", "box": [2280, 1340, 2500, 1470], "center": (2390, 1405), "conf": 0.97},
                {"class_name": "drop_mineral", "box": [700, 740, 760, 800], "center": (730, 770), "conf": 0.95},
                {"class_name": "slot_front", "box": [800, 650, 980, 830], "center": (890, 740), "role_name": "海瑟音", "star": 2, "conf": 0.94},
                {"class_name": "slot_bench", "box": [400, 1210, 540, 1360], "center": (470, 1285), "role_name": "大丽花", "star": 1, "conf": 0.93},
                {"class_name": "slot_item", "box": [2325, 440, 2395, 510], "center": (2360, 475), "item_name": "精密拆装扳手", "conf": 0.95},
                {"class_name": "slot_item", "box": [2325, 540, 2395, 610], "center": (2360, 575), "item_name": "火力风暴潮", "conf": 0.95},
            ],
            extra_info={"gold": 25, "current_pop": 1, "max_pop": 5, "level": 5, "hp": 80, "stage": "2-4"},
        )
        # Prime two-frame bag stability for slot_item
        build_live_v3_observation(ctx_board_2k, StateID.COMBAT, match_state=match_state)
        obs_b, ui_b = build_live_v3_observation(ctx_board_2k, StateID.COMBAT, match_state=match_state)
        self.assertEqual(ui_b["mineral_centers"], [])

        spy = _SpyExecutor()
        # Real ONNX inference on 2560x1600 must route clicks/drags with cap_w=2560, cap_h=1600 and never raw click(is_capture_coords=False)
        res_real_board = bridge.try_execute_live(ctx_board_2k, StateID.COMBAT, spy, match_state=match_state)
        if res_real_board is not None:
            self.assertFalse(res_real_board.action_type.startswith("v3_mineral_pickup_batch"))
        for rc in spy.raw_click_calls:
            self.assertTrue(rc["is_capture_coords"] and rc["cap_w"] == 2560 and rc["cap_h"] == 1600, f"Raw unscaled click: {rc}")
        for cb in spy.click_box_calls:
            self.assertEqual((cb["cap_w"], cb["cap_h"]), (2560, 1600))
        for dc in spy.drag_calls:
            self.assertTrue(dc["is_capture_coords"] and (dc["cap_w"], dc["cap_h"]) == (2560, 1600), f"Unscaled drag: {dc}")

        # Exhaustively test all board drags on 2560x1600
        spy_drags = _SpyExecutor()
        for act_dict in (
            {"type": "deploy", "index": 0},
            {"type": "retract", "index": 0},
            {"type": "swap_zone", "index": 0},
            {"type": "sell_field", "index": 0},
            {"type": "sell_bench", "index": 0},
            {"type": "wrench_detach", "unit_idx": 0},
            {"type": "equip", "bag_idx": 1, "unit_idx": 0},
        ):
            fake_pred = {
                "state_id": "combat", "ui_layer": "board_prep", "affordance": "board_prep", "action_idx": 0,
                "action": act_dict, "confidence": 0.9, "top3": [], "value": 0.5, "hp_delta": 0.0, "latency_ms": 1.0,
                "obs": obs_b, "ui_targets": ui_b,
            }
            with patch.object(bridge, "infer", return_value=fake_pred):
                r = bridge.try_execute_live(ctx_board_2k, StateID.COMBAT, spy_drags, match_state=match_state)
                self.assertIsNotNone(r, f"Expected drag execution for {act_dict}")
        self.assertEqual(len(spy_drags.drag_calls), 7)
        for dc in spy_drags.drag_calls:
            self.assertTrue(dc["is_capture_coords"])
            self.assertEqual((dc["cap_w"], dc["cap_h"]), (2560, 1600))

        # 2. 2560x1600 Shop-layer clicks + skipped-action ledger safety
        ctx_shop_2k = PerceptionContext(
            resolution=(2560, 1600),
            detections=[
                {"class_name": "slot_shop", "box": [430, 1240, 670, 1510], "center": (550, 1375), "role_name": "白露", "cost": 2, "conf": 0.95},
                {"class_name": "btn_buy_exp", "box": [160, 1270, 320, 1390], "center": (240, 1330), "conf": 0.96},
                {"class_name": "btn_refresh", "box": [160, 1400, 320, 1510], "center": (240, 1455), "conf": 0.96},
                {"class_name": "btn_lock", "box": [160, 1180, 240, 1240], "center": (200, 1210), "conf": 0.92},
                {"class_name": "num_gold", "box": [2210, 1390, 2370, 1495], "center": (2290, 1442), "conf": 0.97},
            ],
            extra_info={"gold": 25, "current_pop": 1, "max_pop": 5, "level": 5, "hp": 80, "stage": "2-4"},
        )
        obs_s, ui_s = build_live_v3_observation(ctx_shop_2k, StateID.SHOP_DECISION, match_state=match_state)
        spy_clicks = _SpyExecutor()
        for act_dict in (
            {"type": "buy_slot", "slot_idx": 0},
            {"type": "buy_exp"},
            {"type": "refresh_shop"},
            {"type": "toggle_shop_lock"},
            {"type": "end_prep"},
        ):
            fake_pred = {
                "state_id": "shop_decision", "ui_layer": "shop_overlay", "affordance": "board_prep", "action_idx": 0,
                "action": act_dict, "confidence": 0.9, "top3": [], "value": 0.5, "hp_delta": 0.0, "latency_ms": 1.0,
                "obs": obs_s, "ui_targets": ui_s,
            }
            with patch.object(bridge, "infer", return_value=fake_pred):
                r = bridge.try_execute_live(ctx_shop_2k, StateID.SHOP_DECISION, spy_clicks, match_state=match_state)
                self.assertIsNotNone(r, f"Expected click execution for {act_dict}")
        self.assertEqual(len(spy_clicks.raw_click_calls), 0, f"Unexpected raw click calls: {spy_clicks.raw_click_calls}")
        self.assertEqual(len(spy_clicks.click_box_calls), 5)
        for cb in spy_clicks.click_box_calls:
            self.assertEqual((cb["cap_w"], cb["cap_h"]), (2560, 1600))

        # Skipped click must NOT mutate BoardLedger
        ledger_skip = BoardLedger()
        ledger_skip.current_gold = 25
        spy_skip = _SpyExecutor(skip_all=True)
        fake_buy = {
            "state_id": "shop_decision", "ui_layer": "shop_overlay", "affordance": "board_prep", "action_idx": 0,
            "action": {"type": "buy_slot", "slot_idx": 0}, "confidence": 0.9, "top3": [], "value": 0.5,
            "hp_delta": 0.0, "latency_ms": 1.0, "obs": obs_s, "ui_targets": ui_s,
        }
        with patch.object(bridge, "infer", return_value=fake_buy):
            self.assertIsNone(bridge.try_execute_live(ctx_shop_2k, StateID.SHOP_DECISION, spy_skip, match_state=match_state, board_ledger=ledger_skip))
        self.assertEqual(ledger_skip.current_gold, 25)

        # 3. end_prep OCR guards: 主角选择 does not advance round; 行动中 does not click
        ledger_protag = BoardLedger()
        ledger_protag.round_idx = 3
        ledger_protag.round_shop_opened = True
        ctx_protag_btn = PerceptionContext(
            resolution=(2560, 1600),
            detections=[{"class_name": "btn_battle", "box": [2280, 1340, 2500, 1470], "center": (2390, 1405), "ocr_text": "主角选择", "conf": 0.97}],
            extra_info={"gold": 10, "current_pop": 2, "max_pop": 2, "level": 3, "hp": 90, "stage": "1-3"},
        )
        obs_p, ui_p = build_live_v3_observation(ctx_protag_btn, StateID.COMBAT)
        spy_protag = _SpyExecutor()
        fake_end = {
            "state_id": "combat", "ui_layer": "board_prep", "affordance": "board_prep", "action_idx": 0,
            "action": {"type": "end_prep"}, "confidence": 0.9, "top3": [], "value": 0.5, "hp_delta": 0.0, "latency_ms": 1.0,
            "obs": obs_p, "ui_targets": ui_p,
        }
        with patch.object(bridge, "infer", return_value=fake_end):
            res_protag = bridge.try_execute_live(ctx_protag_btn, StateID.COMBAT, spy_protag, board_ledger=ledger_protag)
        self.assertIsNotNone(res_protag)
        self.assertEqual(res_protag.action_type, "enter_protagonist_select")
        self.assertEqual(res_protag.next_state, StateID.PROTAGONIST_SELECT)
        self.assertEqual(ledger_protag.round_idx, 3)

        ctx_in_action = PerceptionContext(
            resolution=(2560, 1600),
            detections=[{"class_name": "btn_battle", "box": [2280, 1340, 2500, 1470], "center": (2390, 1405), "ocr_text": "行动中", "conf": 0.97}],
            extra_info={"gold": 10, "current_pop": 2, "max_pop": 2, "level": 3, "hp": 90, "stage": "1-3"},
        )
        obs_a, ui_a = build_live_v3_observation(ctx_in_action, StateID.COMBAT)
        spy_action = _SpyExecutor()
        fake_end_a = {
            "state_id": "combat", "ui_layer": "board_prep", "affordance": "board_prep", "action_idx": 0,
            "action": {"type": "end_prep"}, "confidence": 0.9, "top3": [], "value": 0.5, "hp_delta": 0.0, "latency_ms": 1.0,
            "obs": obs_a, "ui_targets": ui_a,
        }
        with patch.object(bridge, "infer", return_value=fake_end_a):
            res_action = bridge.try_execute_live(ctx_in_action, StateID.COMBAT, spy_action)
        self.assertIsNone(res_action)
        self.assertEqual(len(spy_action.click_box_calls), 0)
        self.assertEqual(len(spy_action.raw_click_calls), 0)

        # 4. MultiModalScorer: boss_preview with 敌人词缀 / 随从强化 must NOT be preempted by SPECIAL_MULTI_SELECT,
        # while genuine 苍龙灌世 affix-ban modal must still score SPECIAL_MULTI_SELECT.
        ctx_boss_preview = PerceptionContext(
            resolution=(2560, 1600),
            detections=[
                {"class_name": "bossck", "box": [320, 360, 820, 1180], "center": (570, 770), "conf": 0.95},
                {"class_name": "bossck", "box": [1020, 360, 1520, 1180], "center": (1270, 770), "conf": 0.94},
                {"class_name": "bossck", "box": [1720, 360, 2220, 1180], "center": (1970, 770), "conf": 0.93},
            ],
            ocr_tokens=[{"text": t} for t in ("首领预览", "敌人词缀", "随从强化", "堕神之血•亚婆离")],
            extra_info={"stage": "1-1"},
        )
        scores_bp = {sid: float(MultiModalScorer.evaluate_state(sid, ctx_boss_preview)) for sid in StateID}
        self.assertGreaterEqual(scores_bp[StateID.BOSS_PREVIEW], 0.98)
        self.assertEqual(scores_bp[StateID.SPECIAL_MULTI_SELECT], 0.0)
        best_bp = max(scores_bp.items(), key=lambda kv: kv[1])[0]
        self.assertEqual(best_bp, StateID.BOSS_PREVIEW)

        ctx_affix_ban = PerceptionContext(
            resolution=(2560, 1600),
            detections=[
                {"class_name": "slot_bench", "box": [400, 1210, 540, 1360], "center": (470, 1285), "conf": 0.92},
                {"class_name": "slot_front", "box": [800, 650, 980, 830], "center": (890, 740), "conf": 0.93},
            ],
            ocr_tokens=[{"text": t} for t in ("苍龙灌世", "选择禁用", "冲洗掉一个敌人词缀")],
            extra_info={"stage": "2-3"},
        )
        scores_ab = {sid: float(MultiModalScorer.evaluate_state(sid, ctx_affix_ban)) for sid in StateID}
        self.assertGreaterEqual(scores_ab[StateID.SPECIAL_MULTI_SELECT], 0.985)
        self.assertEqual(scores_ab[StateID.BOSS_PREVIEW], 0.0)
        best_ab = max(scores_ab.items(), key=lambda kv: kv[1])[0]
        self.assertEqual(best_ab, StateID.SPECIAL_MULTI_SELECT)



    def test_stage10_p0_p1_audit_fixes_and_zero_hardcode(self) -> None:
        """Verify occupied-slot filtering before slicing, drag_blocks end_prep safety, free_refresh, and zero hardcode."""
        from types import SimpleNamespace
        from core.state_machine.base import StateID
        from core.state_machine.context import PerceptionContext
        from core.state_machine.unified_v3_bridge import UnifiedPolicyV3LiveBridge, build_live_v3_observation

        # 1. P0-1: 11 empty slots followed by occupied back-row unit must NOT be truncated
        empty_slots = [
            SimpleNamespace(is_occupied=False, is_placeholder=False, role_name="", star=1, cost=1, zone="front", equipped_items=(), center=None)
            for _ in range(11)
        ]
        back_unit = SimpleNamespace(
            is_occupied=True, is_placeholder=False, role_name="白露", star=2, cost=2, zone="back",
            equipped_items=(), bonds=(), unmovable=False, equipment_locked=False, unsellable=False, center=(960, 720),
        )
        fake_ledger = SimpleNamespace(
            field_slots=empty_slots + [back_unit],
            bench_slots=[],
            current_gold=10,
            current_pop=1,
            max_capacity=4,
            current_exp=0,
        )
        ctx = PerceptionContext(resolution=(1920, 1080), detections=[], extra_info={"gold": 10, "hp": 90, "stage": "1-3"})
        obs, _ = build_live_v3_observation(ctx, StateID.COMBAT, board_ledger=fake_ledger)
        self.assertEqual(len(obs["field_units"]), 1)
        self.assertEqual(obs["field_units"][0]["role_name"], "白露")

        # 2. P0-2: blacklisted bench unit (drag_blocks) must NOT cause end_prep to fall back to legacy deploy_drag
        bridge = UnifiedPolicyV3LiveBridge()
        ctx_dp = PerceptionContext(
            resolution=(1920, 1080),
            detections=[
                {"class_name": "slot_bench", "role_name": "瓦尔特", "center": (500, 900), "conf": 0.95},
                {"class_name": "btn_battle", "center": (1750, 960), "ocr_text": "出战", "conf": 0.96},
            ],
            extra_info={"gold": 10, "hp": 90, "current_pop": 1, "max_pop": 3, "stage": "1-4"},
        )
        obs_dp, ui_dp = build_live_v3_observation(ctx_dp, StateID.COMBAT, blocked_drag_keys={"deploy:0"})
        self.assertFalse(any(obs_dp["affordance_mask"]["deploy"]))
        fake_end = {
            "state_id": "combat", "ui_layer": "board_prep", "affordance": "board_prep", "action_idx": 4,
            "action": {"type": "end_prep"}, "confidence": 0.9, "top3": [], "value": 0.5, "hp_delta": 0.0, "latency_ms": 1.0,
            "obs": obs_dp, "ui_targets": ui_dp,
        }
        clicks = []
        spy_exec = SimpleNamespace(
            click=lambda *a, **kw: (clicks.append((a, kw)) or True),
            click_box=lambda *a, **kw: (clicks.append((a, kw)) or True),
        )
        fake_ledger2 = SimpleNamespace(
            field_slots=[], bench_slots=[], current_gold=10, current_pop=1, max_capacity=3,
            round_shop_opened=True, sync_from_perception=lambda *a, **kw: None,
        )
        with unittest.mock.patch.object(bridge, "infer", return_value=fake_end):
            res_ep = bridge.try_execute_live(ctx_dp, StateID.COMBAT, spy_exec, board_ledger=fake_ledger2)
        self.assertIsNotNone(res_ep)
        self.assertEqual(res_ep.action_type, "v3_end_prep")

        # 3. P1-5: free_refreshes > 0 allows refresh_shop even when gold == 0
        ctx_fr = PerceptionContext(
            resolution=(1920, 1080),
            detections=[
                {"class_name": "btn_refresh", "center": (400, 980), "conf": 0.95},
                {"class_name": "num_gold", "center": (200, 980), "conf": 0.95},
            ],
            extra_info={"gold": 0, "hp": 90, "free_refreshes": 2, "stage": "1-5"},
        )
        obs_fr, _ = build_live_v3_observation(ctx_fr, StateID.SHOP_DECISION)
        self.assertTrue(obs_fr["affordance_mask"]["refresh_shop"])

        # 4. Zero hardcoded unit/emblem names in ML policy & AWR files
        for rel in ("autochess/core/ml/unified_policy_v3.py", "autochess/core/ml/iterative_awr_v3.py"):
            src = (Path(__file__).resolve().parents[2] / rel).read_text(encoding="utf-8")
            for forbidden_tok in ("梦境交织星徽", "大丽花", "花火", "三月七", "三月兔", "佩佩"):
                self.assertNotIn(forbidden_tok, src, f"{forbidden_tok} leaked into {rel}")

    def test_stage11_equipped_slot_item_never_leaks_into_bag_items(self):
        """Regression: YOLO `slot_item` icons attached to deployed/benched heroes must NEVER enter wearable `bag_items`."""
        from core.state_machine.base import StateID
        from core.state_machine.context import PerceptionContext
        from core.state_machine.unified_v3_bridge import build_live_v3_observation

        # Case A: Equipped icons on center hero (x=670), rightmost hero inside right_zone (x=1510),
        # stray left icon (x=105), plus ONE genuine right-side bag item (x=1780).
        ctx_mix = PerceptionContext(
            resolution=(1920, 1080),
            detections=[
                {"class_name": "btn_battle", "box": [1720, 900, 1880, 990], "center": (1800, 945), "conf": 0.97},
                {"class_name": "slot_front", "box": [600, 440, 740, 560], "center": (670, 500), "role_name": "那刻夏", "star": 2, "equipped_items": ["火力风暴潮"], "conf": 0.95},
                {"class_name": "slot_item", "box": [650, 540, 690, 580], "center": (670, 560), "item_name": "火力风暴潮", "conf": 0.94},
                {"class_name": "slot_front", "box": [1440, 440, 1580, 560], "center": (1510, 500), "role_name": "知更鸟", "star": 2, "equipped_items": ["永动机"], "conf": 0.95},
                {"class_name": "slot_item", "box": [1490, 540, 1530, 580], "center": (1510, 560), "item_name": "永动机", "conf": 0.94},
                {"class_name": "slot_item", "box": [80, 370, 130, 420], "center": (105, 395), "item_name": "星航履", "conf": 0.93},
                {"class_name": "slot_item", "box": [1755, 360, 1805, 410], "center": (1780, 385), "item_name": "胜利之旗", "conf": 0.95},
            ],
            extra_info={"gold": 10, "current_pop": 2, "max_pop": 4, "level": 4, "hp": 90, "stage": "1-6"},
        )
        obs_mix, ui_mix = build_live_v3_observation(ctx_mix, StateID.COMBAT)
        self.assertEqual(obs_mix["bag_items"], ["胜利之旗"])
        self.assertEqual(ui_mix["bag_centers"], [(1780, 385)])

        # Case B: Only hero-equipped slot_items visible -> bag_items & equip affordance MUST be empty
        ctx_equipped_only = PerceptionContext(
            resolution=(1920, 1080),
            detections=[
                {"class_name": "btn_battle", "box": [1720, 900, 1880, 990], "center": (1800, 945), "conf": 0.97},
                {"class_name": "slot_front", "box": [600, 440, 740, 560], "center": (670, 500), "role_name": "那刻夏", "star": 2, "equipped_items": ["火力风暴潮"], "conf": 0.95},
                {"class_name": "slot_item", "box": [650, 540, 690, 580], "center": (670, 560), "item_name": "火力风暴潮", "conf": 0.94},
            ],
            extra_info={"gold": 10, "current_pop": 1, "max_pop": 4, "level": 4, "hp": 90, "stage": "1-6"},
        )
        obs_eq, _ = build_live_v3_observation(ctx_equipped_only, StateID.COMBAT)
        self.assertEqual(obs_eq["bag_items"], [])
        self.assertEqual(obs_eq["affordance_mask"]["equip"], [])

    def test_stage12_live_bridge_anti_thrash_direct_shop_and_field_wiring(self):
        """Verify direct v3_shop_open, sell_field guard, record_retract, bounce/buy_exp suppression, and match_bosses/enemy_affixes/characters wiring."""
        from unittest.mock import patch
        from core.decision.board_ledger import BoardLedger
        from core.infra.action import ActionExecutor
        from core.state_machine.base import StateID
        from core.state_machine.context import PerceptionContext
        from core.state_machine.unified_v3_bridge import UnifiedPolicyV3LiveBridge, build_live_v3_observation

        onnx_path = Path(__file__).resolve().parents[1] / "data" / "ml" / "unified_policy_v3.onnx"
        live_cfg = SimpleNamespace(unified_policy=UnifiedPolicySettings(enabled=True, min_confidence=0.05))
        bridge = UnifiedPolicyV3LiveBridge(settings=live_cfg, onnx_path=onnx_path)
        exe = ActionExecutor(dry_run=True)

        # 1. COMBAT with unopened shop + num_gold visible -> direct v3_shop_open (no legacy CombatStateNode split-brain)
        ledger_unopened = BoardLedger()
        ledger_unopened.round_shop_opened = False
        ledger_unopened.current_gold = 18
        ctx_open = PerceptionContext(
            resolution=(1920, 1080),
            detections=[
                {"class_name": "btn_battle", "box": [1720, 900, 1880, 990], "center": (1800, 945), "conf": 0.97},
                {"class_name": "num_gold", "box": [1660, 940, 1780, 1010], "center": (1720, 975), "conf": 0.96},
                {"class_name": "slot_front", "box": [600, 440, 740, 560], "center": (670, 500), "role_name": "那刻夏", "star": 1, "conf": 0.94},
            ],
            extra_info={"gold": 18, "current_pop": 1, "max_pop": 4, "level": 4, "hp": 90, "stage": "1-3"},
        )
        res_open = bridge.try_execute_live(ctx_open, StateID.COMBAT, exe, board_ledger=ledger_unopened)
        self.assertIsNotNone(res_open)
        self.assertEqual(res_open.action_type, "v3_shop_open")
        self.assertEqual(res_open.next_state, StateID.SHOP_DECISION)
        self.assertEqual(ledger_unopened.shop_open_attempts, 1)

        # 2. sell_field blocked in live board_prep when bench has open space & board is not over-cap; guard caps at 1/round
        ctx_board_safe = PerceptionContext(
            resolution=(1920, 1080),
            detections=[
                {"class_name": "btn_battle", "box": [1720, 900, 1880, 990], "center": (1800, 945), "conf": 0.97},
                {"class_name": "slot_front", "box": [600, 440, 740, 560], "center": (670, 500), "role_name": "那刻夏", "star": 2, "conf": 0.95},
                {"class_name": "slot_front", "box": [800, 440, 940, 560], "center": (870, 500), "role_name": "知更鸟", "star": 1, "conf": 0.95},
            ],
            extra_info={"gold": 10, "current_pop": 2, "max_pop": 4, "level": 4, "hp": 90, "stage": "1-5"},
        )
        obs_safe, _ = build_live_v3_observation(ctx_board_safe, StateID.COMBAT)
        self.assertFalse(any(obs_safe["affordance_mask"]["sell_field"]))
        guard_obs = {
            "affordance": "board_prep",
            "max_pop": 4,
            "field_units": [{"role_name": "那刻夏", "zone": "front"}, {"role_name": "知更鸟", "zone": "front"}],
            "bench_units": [],
            "shop_slots": [],
            "bag_items": [],
            "action_history": [{"type": "sell_field", "valid": True}],
            "affordance_mask": {"affordance": "board_prep", "sell_field": [True, True], "end_prep": True},
        }
        gm = build_unified_affordance_mask(guard_obs, enforce_hard_guardrails=True)
        self.assertEqual(gm[OFF_SELL_FIELD + 0], 0.0)
        self.assertEqual(gm[OFF_SELL_FIELD + 1], 0.0)

        # 3. BoardLedger.record_retract moves unit from field to bench and updates current_pop
        ledger_ret = BoardLedger()
        ledger_ret.update_field_slot(0, "那刻夏", star=2, is_occupied=True, center=(670, 500))
        ledger_ret.update_bench_slot(0, "", star=1, is_occupied=False, center=(350, 870))
        self.assertTrue(ledger_ret.record_retract("那刻夏", from_pos=(670, 500), to_pos=(350, 870)))
        self.assertFalse(ledger_ret.field_slots.get_by_id(0).is_occupied)
        self.assertTrue(ledger_ret.bench_slots.get_by_id(0).is_occupied)
        self.assertEqual(ledger_ret.bench_slots.get_by_id(0).role_name, "那刻夏")

        # 4. Single-frame bounced equip is immediately suppressed on next frame (<=1 attempt)
        bridge.reset_history()
        ledger_eq = BoardLedger()
        ledger_eq.round_shop_opened = True
        ctx_eq = PerceptionContext(
            resolution=(1920, 1080),
            detections=[
                {"class_name": "btn_battle", "box": [1720, 900, 1880, 990], "center": (1800, 945), "conf": 0.97},
                {"class_name": "slot_front", "box": [600, 440, 740, 560], "center": (670, 500), "role_name": "海瑟音", "star": 2, "conf": 0.94},
                {"class_name": "slot_item", "box": [1755, 370, 1805, 420], "center": (1780, 395), "item_name": "火力风暴潮", "conf": 0.95},
            ],
            extra_info={"gold": 0, "current_pop": 1, "max_pop": 1, "level": 1, "hp": 85, "stage": "1-6"},
        )
        obs_e1, ui_e1 = build_live_v3_observation(ctx_eq, StateID.COMBAT, board_ledger=ledger_eq)
        fake_eq = {
            "state_id": "combat", "ui_layer": "board_prep", "affordance": "board_prep", "action_idx": 73,
            "action": {"type": "equip", "bag_idx": 0, "unit_idx": 0}, "confidence": 0.95, "top3": [],
            "value": 0.5, "hp_delta": 0.0, "latency_ms": 1.0, "obs": obs_e1, "ui_targets": ui_e1,
        }
        with patch.object(bridge, "infer", return_value=fake_eq):
            r_eq = bridge.try_execute_live(ctx_eq, StateID.COMBAT, exe, board_ledger=ledger_eq)
        self.assertIsNotNone(r_eq)
        self.assertEqual(r_eq.action_type, "v3_equip:0->0")
        # Next frame with identical bag item still sitting there -> immediately blocked!
        bridge._check_stagnant_feedback(ctx_eq, StateID.COMBAT, board_ledger=ledger_eq)
        obs_e2, _ = build_live_v3_observation(
            ctx_eq, StateID.COMBAT, board_ledger=ledger_eq,
            blocked_drag_keys=bridge._get_blocked_drag_keys(),
            blocked_equip_item_roles=bridge._round_blocked_equip_item_roles,
        )
        self.assertFalse(obs_e2["affordance_mask"]["equip"][0][0])

        # 5. Single-frame stagnant buy_exp is immediately suppressed for rest of round
        bridge.reset_history()
        ctx_exp = PerceptionContext(
            resolution=(1920, 1080),
            detections=[
                {"class_name": "btn_buy_exp", "box": [120, 860, 240, 940], "center": (180, 900), "conf": 0.96},
                {"class_name": "num_gold", "box": [1660, 940, 1780, 1010], "center": (1720, 975), "conf": 0.97},
            ],
            extra_info={"gold": 12, "current_pop": 3, "max_pop": 4, "level": 4, "hp": 90, "stage": "1-6"},
        )
        obs_x1, ui_x1 = build_live_v3_observation(ctx_exp, StateID.SHOP_DECISION)
        fake_exp = {
            "state_id": "shop_decision", "ui_layer": "shop_overlay", "affordance": "board_prep", "action_idx": 0,
            "action": {"type": "buy_exp"}, "confidence": 0.99, "top3": [],
            "value": 0.5, "hp_delta": 0.0, "latency_ms": 1.0, "obs": obs_x1, "ui_targets": ui_x1,
        }
        with patch.object(bridge, "infer", return_value=fake_exp):
            r_exp = bridge.try_execute_live(ctx_exp, StateID.SHOP_DECISION, exe)
        self.assertIsNotNone(r_exp)
        self.assertEqual(r_exp.action_type, "v3_buy_exp")
        # Next frame: gold still 12, level still 4 -> buy_exp suppressed!
        bridge._check_stagnant_feedback(ctx_exp, StateID.SHOP_DECISION)
        self.assertTrue(bridge._round_buy_exp_blocked)
        obs_x2, _ = build_live_v3_observation(ctx_exp, StateID.SHOP_DECISION, blocked_buy_exp=bridge._round_buy_exp_blocked)
        self.assertFalse(obs_x2["affordance_mask"]["buy_exp"])

        # 6. Real GLOBAL_MATCH_STATE attributes (match_bosses / enemy_affixes) + user_account_profile.json "characters"
        ms_real = SimpleNamespace(
            hp=82, stage="2-3", win_streak=1,
            match_bosses=(None, "堕神之血•亚婆离", "冥魂渡者，死龙残躯，玻吕刻斯"),
            enemy_affixes=("正当防卫",),
        )
        ctx_wire = PerceptionContext(
            resolution=(1920, 1080),
            detections=[
                {"class_name": "slot_bench", "box": [300, 820, 400, 920], "center": (350, 870), "role_name": "大黑塔", "star": 1, "conf": 0.95},
            ],
            extra_info={
                "gold": 20, "current_pop": 0, "max_pop": 5, "level": 5, "hp": 82, "stage": "2-3",
                "account_profile": {"enabled": True, "characters": {"大黑塔": {"owned": True, "eidolon": 2, "signature_lightcone": True}}},
            },
        )
        obs_w, _ = build_live_v3_observation(ctx_wire, StateID.COMBAT, match_state=ms_real)
        self.assertIn("堕神之血•亚婆离", obs_w["match_bosses"])
        self.assertIn("正当防卫", obs_w["affixes"])
        feed_w = encode_observation_to_v3_tensors(obs_w)
        self.assertEqual(float(feed_w["global_feat"][0, 164]), 1.0)  # boss profile active
        self.assertGreater(float(feed_w["global_feat"][0, 0]), 0.0)  # affix active
        self.assertGreater(float(feed_w["entity_feat"][0, 10, 6]), 0.5)  # 大黑塔 owned E2S1 account_power_signal > 0.5


if __name__ == "__main__":
    unittest.main()
