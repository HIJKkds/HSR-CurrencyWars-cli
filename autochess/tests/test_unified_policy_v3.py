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

from core.decision.boss_counter import BossCounterProfile, MatchBossCounterPlan
from core.decision.match_rule_bus import ActiveMatchRules
from core.decision.special_overrides import ResolvedSpecialOverrides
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
    def test_stage3_subjective_override_stripping_and_feature_vectors(self):
        self.assertTrue(is_unified_v3_active(GLOBAL_SETTINGS))
        raw_ov = ResolvedSpecialOverrides(
            role_score_multipliers={"遐蝶": 1.8},
            role_score_bonuses={"白厄": 25.0},
            preferred_roles={"遐蝶"},
            forbidden_roles={"波提欧"},
            gold_floor_override=30,
            interest_cap_override=7,
            reroll_cost_override=1,
            target_level_override=9,
            suppress_reroll_below_target=True,
            buy_exp_weight_mult=1.5,
            matched_rule_ids=["r1"],
        )
        rules = ActiveMatchRules(
            override_patch=raw_ov,
            roll_weight_mult=1.4,
            unit_pop_costs={"佩佩": 0},
            locked_bench_roles=frozenset({"佩佩"}),
            bond_biases={"追击": 20.0},
            cost_tier_bonuses={5: 15.0},
            item_weight_bonuses={"折叠小刀": 10.0},
            force_front_roles=frozenset({"白厄"}),
            priority_slot_1_carry=True,
            matched_rule_ids=("r1",),
        )
        v3_settings = SimpleNamespace(unified_policy=UnifiedPolicySettings(enabled=True, disable_subjective_overrides=True))
        self.assertTrue(is_unified_v3_active(v3_settings))
        clean = sanitize_active_rules(rules, v3_settings)
        # Objective rules preserved
        self.assertEqual(clean.override_patch.forbidden_roles, {"波提欧"})
        self.assertEqual(clean.override_patch.interest_cap_override, 7)
        self.assertEqual(clean.override_patch.reroll_cost_override, 1)
        self.assertEqual(dict(clean.unit_pop_costs), {"佩佩": 0})
        self.assertIn("白厄", clean.force_front_roles)
        # Subjective play-style overrides stripped
        self.assertEqual(clean.override_patch.role_score_multipliers, {})
        self.assertEqual(clean.override_patch.role_score_bonuses, {})
        self.assertEqual(clean.override_patch.preferred_roles, set())
        self.assertIsNone(clean.override_patch.target_level_override)
        self.assertIsNone(clean.override_patch.suppress_reroll_below_target)
        self.assertIsNone(clean.override_patch.buy_exp_weight_mult)
        self.assertEqual(clean.roll_weight_mult, 1.0)
        self.assertEqual(dict(clean.bond_biases), {})
        self.assertEqual(dict(clean.cost_tier_bonuses), {})
        self.assertFalse(clean.priority_slot_1_carry)

        vec16 = clean.to_objective_feature_vector()
        self.assertEqual(len(vec16), 16)
        self.assertTrue(all(np.isfinite(x) for x in vec16))

        prof = BossCounterProfile(boss_name="呼雷", active=True, severity="critical", weight=0.9, need_healer=True, need_cleanse=True, counter_bonds=("反击",))
        plan = MatchBossCounterPlan(bosses=("呼雷", None, None), profiles=((2, prof),), counter_bonds=("反击",), need_healer=True, need_cleanse=True)
        bvec = plan.to_feature_vector()
        self.assertEqual(len(bvec), 8)
        self.assertEqual(bvec[0], 1.0)
        self.assertEqual(bvec[2], 1.0)
        self.assertEqual(bvec[3], 1.0)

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
        rules = ActiveMatchRules(
            override_patch=ResolvedSpecialOverrides(interest_cap_override=7, reroll_cost_override=1, matched_rule_ids=["r_test"]),
            matched_rule_ids=("r_test",),
        )
        match_state = SimpleNamespace(hp=76, stage="2-3", win_streak=3, bosses=[None, "堕神之血•亚婆离", "冥魂渡者，死龙残躯，玻吕刻斯"])
        obs, _ = build_live_v3_observation(ctx, StateID.SHOP_DECISION, match_state=match_state, active_rules=rules)

        self.assertEqual(obs["shop_slots"][0]["cost"], 5)
        self.assertFalse(obs["affordance_mask"]["buy_slot"][0])  # gold=2 < cost=5
        self.assertEqual(obs["field_units"][0]["items"], ["梦境交织星徽", "火力风暴潮"])
        self.assertGreater(obs["parity_features_148"][126], 0.0)  # field count at cw_sim index 126
        self.assertEqual(obs["parity_features_148"][134], 1.0)    # board_prep at cw_sim index 134

        feed = encode_observation_to_v3_tensors(obs)
        # Global slice checks: parity[126..136], objective_rule_vec[148..164], boss_feature_vec[164..172]
        self.assertAlmostEqual(float(feed["global_feat"][0, 126]), 0.1, places=5)
        self.assertAlmostEqual(float(feed["global_feat"][0, 148]), 1.0, places=5)  # has_interest_cap_override
        self.assertAlmostEqual(float(feed["global_feat"][0, 164]), 1.0, places=5)  # has active boss profile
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
        """v3.1: Verify all in-match sub-actions (mineral batch, deploy, retract, swap, sell, wrench, lock, equip, modal) & full-vision features."""
        from unittest.mock import patch
        from core.infra.action import ActionExecutor
        from core.state_machine.base import StateID
        from core.state_machine.context import PerceptionContext
        from core.state_machine.unified_v3_bridge import UnifiedPolicyV3LiveBridge, build_live_v3_observation

        ctx_min = PerceptionContext(
            resolution=(1920, 1080),
            detections=[
                {"class_name": "btn_battle", "box": [1720, 900, 1880, 990], "center": (1800, 945), "conf": 0.97},
                {"class_name": "drop_mineral", "box": [500, 500, 540, 540], "center": (520, 520), "conf": 0.93},
                {"class_name": "drop_mineral", "box": [620, 520, 660, 560], "center": (640, 540), "conf": 0.91},
                {"class_name": "slot_front", "box": [600, 440, 740, 560], "center": (670, 500), "role_name": "海瑟音", "star": 2, "equipped_items": ["梦境交织星徽"], "conf": 0.94},
                {"class_name": "slot_bench", "box": [300, 820, 400, 920], "center": (350, 870), "role_name": "大丽花", "star": 1, "conf": 0.93},
                {"class_name": "slot_item", "box": [80, 300, 130, 350], "center": (105, 325), "item_name": "精密拆装扳手", "conf": 0.95},
                {"class_name": "slot_item", "box": [80, 370, 130, 420], "center": (105, 395), "item_name": "火力风暴潮", "conf": 0.95},
                {"class_name": "btn_lock", "box": [120, 840, 180, 880], "center": (150, 860), "conf": 0.90},
            ],
            extra_info={"gold": 25, "current_pop": 1, "max_pop": 5, "level": 5, "hp": 80, "stage": "2-4", "affixes": ["正当防卫"], "account_profile": {"preset": "owned_2_1"}},
        )
        match_state = SimpleNamespace(hp=80, stage="2-4", win_streak=2, affixes=["正当防卫"], bosses=[None, "堕神之血•亚婆离", "冥魂渡者，死龙残躯，玻吕刻斯"])
        obs, ui = build_live_v3_observation(ctx_min, StateID.SHOP_DECISION, match_state=match_state)
        feed = encode_observation_to_v3_tensors(obs)
        # Full-vision checks: affix block [0..7], dreamweave+wrench [8..15], account [16], boss [164..172], Dahlia tactical dim [bench0, 9]
        self.assertGreater(float(feed["global_feat"][0, 0]), 0.0)   # active affixes count
        self.assertEqual(float(feed["global_feat"][0, 8]), 1.0)     # has_dreamweave_emblem
        self.assertEqual(float(feed["global_feat"][0, 9]), 1.0)     # has_dahlia
        self.assertEqual(float(feed["global_feat"][0, 11]), 1.0)    # has_wrench
        self.assertEqual(float(feed["global_feat"][0, 16]), 1.0)    # owned_2_1 account tier
        self.assertEqual(float(feed["global_feat"][0, 164]), 1.0)   # active boss profile
        self.assertEqual(float(feed["entity_feat"][0, 10, 9]), 1.0) # bench[0]=大丽花 dreamweave_emblem_partner_fit=1.0
        self.assertTrue(obs["affordance_mask"]["wrench_detach"][0])
        self.assertTrue(obs["affordance_mask"]["toggle_shop_lock"])

        # Pre-step batch mineral pickup executes before policy actions
        live_cfg = SimpleNamespace(unified_policy=UnifiedPolicySettings(enabled=True, min_confidence=0.01))
        bridge = UnifiedPolicyV3LiveBridge(settings=live_cfg, onnx_path=Path(__file__).resolve().parents[1] / "data" / "ml" / "unified_policy_v3.onnx")
        exe = ActionExecutor(dry_run=True)
        res_min = bridge.try_execute_live(ctx_min, StateID.SHOP_DECISION, exe, match_state=match_state)
        self.assertIsNotNone(res_min)
        self.assertEqual(res_min.action_type, "v3_mineral_pickup_batch:x2")

        # Verify all newly added live sub-actions execute cleanly when predicted by policy
        ui_no_min = dict(ui)
        ui_no_min["mineral_centers"] = []
        for act_dict, expected_prefix in [
            ({"type": "deploy", "index": 0}, "v3_deploy:0"),
            ({"type": "retract", "index": 0}, "v3_retract:0"),
            ({"type": "swap_zone", "index": 0}, "v3_swap_zone:0"),
            ({"type": "sell_field", "index": 0}, "v3_sell_field:0"),
            ({"type": "sell_bench", "index": 0}, "v3_sell_bench:0"),
            ({"type": "wrench_detach", "unit_idx": 0}, "v3_wrench_detach:0"),
            ({"type": "toggle_shop_lock"}, "v3_toggle_shop_lock"),
            ({"type": "equip", "bag_idx": 1, "unit_idx": 0}, "v3_equip:1->0"),
        ]:
            fake_pred = {"state_id": "shop_decision", "affordance": "board_prep", "action_idx": 0, "action": act_dict,
                         "confidence": 0.9, "top3": [], "value": 0.5, "hp_delta": 0.0, "latency_ms": 1.0,
                         "obs": obs, "ui_targets": ui_no_min}
            with patch.object(bridge, "infer", return_value=fake_pred):
                r = bridge.try_execute_live(ctx_min, StateID.SHOP_DECISION, exe, match_state=match_state)
                self.assertIsNotNone(r, f"Failed to execute {act_dict}")
                self.assertTrue(r.success)
                self.assertEqual(r.action_type, expected_prefix)


if __name__ == "__main__":
    unittest.main()
