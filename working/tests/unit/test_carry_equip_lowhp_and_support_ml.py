# -*- coding: utf-8 -*-
"""
tests/unit/test_carry_equip_lowhp_and_support_ml.py - 2026-11-28 实机战力提升专项回归
1. 主 C 装备保留与集中策略：主 C 未满 3 件或尚未到场（背包未满）时，核心成装/散件不随手塞给纯辅助/生存；
   纯辅助装/星徽或背包快满 (>=6) 时允许正常穿给辅助。
2. 低生命值积极花钱锁血：hp=30/20 时有效保底金币显著压低、低人口刷店抑制解除、刷店意愿显著高于健康血量。
3. 40 维账号无关推理模型：在已有主 C 的棋盘上，高共现功能辅助的 ONNX 评分显著高于同羁绊不触发新档位的冗余凑羁绊挂件。
"""
from __future__ import annotations

import json
import pathlib
import statistics
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.decision.board_ledger import BoardLedger, FieldSlotState, ItemSlotState
from core.decision.currency_war_policy import CurrencyWarPolicyEngine
from core.decision.economy_willingness import (
    check_refresh_intention,
    classify_hp_tier,
    get_spend_willingness,
    resolve_effective_min_gold,
)
from core.decision.equipment_engine import EquipmentManager
from core.infra.config import get_data_dir
from core.ml.feature_extractor import FEATURE_NAMES


def test_carry_first_equipment_reserve_blocks_support_stealing_carry_gear() -> None:
    pe = CurrencyWarPolicyEngine()
    pe.main_bond = "连击"
    pe.lineup_commitment.commit_guide(
        "g_aglaea_test",
        main_bond="连击",
        carry_roles=["阿格莱雅"],
        final_roles=["阿格莱雅", "星期日", "风堇", "刻律德菈", "藿藿"],
    )
    mgr = EquipmentManager(policy_engine=pe)
    carry_opts = mgr.get_character_optimal_equipments("阿格莱雅")
    assert carry_opts, "阿格莱雅应有最优成装配置"
    carry_top_adv = carry_opts[0]
    carry_comps = mgr.get_advanced_item_components(carry_top_adv)
    assert carry_comps and len(carry_comps) == 2

    # 场景 1：锁定主 C 阿格莱雅尚未搜到上场，场上仅有纯辅助/生存（风堇、星期日），背包只有 2 件主 C 核心散件/成装 -> 留给主 C，绝不乱穿给纯辅助
    ledger_wait = BoardLedger()
    ledger_wait.round_num = 3
    ledger_wait.field_slots.extend([
        FieldSlotState(slot_id=1, role_name="星期日", is_occupied=True, center=(500, 450)),
        FieldSlotState(slot_id=2, role_name="风堇", is_occupied=True, center=(700, 450)),
    ])
    ledger_wait.unassigned_items = [
        ItemSlotState(slot_id=0, item_name=carry_top_adv, center=(1550, 300)),
        ItemSlotState(slot_id=1, item_name=carry_comps[0], center=(1550, 400)),
    ]
    acts_wait = mgr.plan_equipment_actions(ledger_wait, policy_engine=pe)
    assert acts_wait is None, f"主 C 未上场且背包未满时不应把主 C 核心装塞给纯辅助: {acts_wait}"

    # 场景 2：星徽不受保留阻断，可立刻穿给场上角色激活羁绊
    ledger_emblem = BoardLedger()
    ledger_emblem.round_num = 4
    ledger_emblem.field_slots.append(
        FieldSlotState(slot_id=1, role_name="星期日", is_occupied=True, center=(500, 450))
    )
    ledger_emblem.unassigned_items = [
        ItemSlotState(slot_id=0, item_name="连击星徽", center=(1550, 300)),
    ]
    acts_emblem = mgr.plan_equipment_actions(ledger_emblem, policy_engine=pe)
    assert acts_emblem is not None and acts_emblem[0]["item_name"] == "连击星徽"

    # 场景 3：背包濒临溢出 (>=6 件穿戴装) 时放开保留，允许给辅助穿戴防溢出
    ledger_overflow = BoardLedger()
    ledger_overflow.round_num = 5
    ledger_overflow.field_slots.append(
        FieldSlotState(slot_id=1, role_name="星期日", is_occupied=True, center=(500, 450))
    )
    ledger_overflow.unassigned_items = [
        ItemSlotState(slot_id=i, item_name=carry_top_adv, center=(1550, 200 + i * 60))
        for i in range(6)
    ]
    acts_overflow = mgr.plan_equipment_actions(ledger_overflow, policy_engine=pe)
    assert acts_overflow is not None and acts_overflow[0]["target_role"] == "星期日"


def test_low_hp_raises_gold_spending_willingness_and_drops_floor() -> None:
    assert classify_hp_tier(70) == "healthy"
    assert classify_hp_tier(48) == "warning"
    assert classify_hp_tier(32) == "danger"
    assert classify_hp_tier(20) == "critical"

    assert resolve_effective_min_gold(hp=70, stage="2-2") == 10
    assert resolve_effective_min_gold(hp=32, stage="2-2", min_gold_override=30) == 5
    assert resolve_effective_min_gold(hp=20, stage="2-2") == 0

    w_healthy = get_spend_willingness(30, hp=80, stage="2-4", max_pop=6, intent="roll")
    w_warn = get_spend_willingness(30, hp=48, stage="2-4", max_pop=6, intent="roll")
    w_danger = get_spend_willingness(30, hp=32, stage="2-4", max_pop=6, intent="roll")
    w_crit = get_spend_willingness(30, hp=18, stage="2-4", max_pop=6, intent="roll")

    assert w_healthy < w_warn < w_danger < w_crit
    # 危险血量 (hp=32) 在 6 人口握 30G 时应必然高意愿刷牌稳血，而不再被 0.45 低人口惩罚压死
    assert w_danger >= 1.0
    assert check_refresh_intention(30, hp=32, stage="2-4", max_pop=6) is True
    assert check_refresh_intention(8, hp=18, stage="2-4", max_pop=6) is True


def test_40d_onnx_ranks_high_cooccur_functional_support_above_redundant_bond_filler() -> None:
    assert len(FEATURE_NAMES) == 40
    for f in (
        "global_guide_flex_rate",
        "is_functional_support_or_sustain",
        "is_redundant_bond_filler",
        "carry_support_cooccur_rate",
    ):
        assert f in FEATURE_NAMES

    meta_p = pathlib.Path(get_data_dir()) / "ml" / "models" / "lineup_ranker.meta.json"
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    assert int(meta["feature_dim"]) == 40
    assert float(meta["val_metrics"]["ndcg3"]) >= 0.95
    assert float(meta["val_metrics"]["trap_avoid_rate"]) >= 0.99
    assert float(meta["onnx_max_abs_diff"]) < 1e-4

    pe = CurrencyWarPolicyEngine()
    pe.main_bond = "连击"
    assert pe.enable_lineup_model() is True
    scorer = pe.lineup_model_scorer
    assert scorer is not None

    # 场上已有主 C 阿格莱雅 + 那刻夏（连击 2 已激活，加一个连击非辅助卡不会触发 4 连击新档位）
    # 比较：高共现功能辅助（星期日 / 风堇 / 刻律德菈） vs 同主羁绊但非辅助的冗余凑数挂件（镜流 / 乱破等）
    board = ["阿格莱雅", "那刻夏"]
    cands = ["星期日", "风堇", "刻律德菈", "藿藿", "镜流"]
    scores = scorer.score_candidates(
        board_roles=board,
        bench_roles=[],
        candidate_roles=cands,
        stage_plane=2,
        gold=35,
        current_pop=2,
        max_pop=6,
        main_bond="连击",
        support_bond="奇兽花园",
    )
    assert scores["星期日"] > scores["镜流"], f"高共现核心辅助应高于非辅助挂件: {scores}"
    assert scores["风堇"] > scores["镜流"], f"高共现生存辅助应高于非辅助挂件: {scores}"

    # 推理延迟自检 (< 1 ms CPU)
    feats = scorer._extractor.extract_batch(board, [], cands, stage_plane=2, main_bond="连击")
    assert feats.shape == (len(cands), 40)
    scorer._session.run(["scores"], {"features": feats})
    lat = []
    for _ in range(80):
        t0 = time.perf_counter()
        scorer._session.run(["scores"], {"features": feats})
        lat.append((time.perf_counter() - t0) * 1000.0)
    assert statistics.median(lat) < 1.0
