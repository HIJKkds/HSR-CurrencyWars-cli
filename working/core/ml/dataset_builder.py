# -*- coding: utf-8 -*-
"""
core/ml/dataset_builder.py - 基于官方三阶段阵容攻略（前期/中期/最终）构造轻量排序训练/验证样本集

设计原则：
1. 按 `post_id` 维度严格切分训练/验证集（默认 80/20），防止同一攻略不同遮蔽切片泄漏到验证集。
2. 对每套攻略在 Early (位面1)、Mid (位面2)、Final (位面3) 三个阶段分别模拟半成品棋盘：
   - 正样本：该阶段被遮蔽的攻略核心角色（主 C 与桥梁角色权重上浮）；
   - 困难负样本：同费段非攻略角色、命中用户标注【陷阱】羁绊的角色、导致三职责（主c/辅助/生存）失衡的冗余卡。
3. 同时构造「开局契合（带推荐投资环境/策略）」与「中性开局」双视角样本，提升对局泛化能力。
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from core.decision.mechanics.lineup_commitment import LineupCommitmentManager
from core.ml.feature_extractor import FEATURE_NAMES, LineupFeatureExtractor
from core.ml.schema import GuideLineupRecord

ACHIEVEMENT_FARM_KEYWORDS: Tuple[str, ...] = (
    "星琼",
    "星穹奖励",
    "逃课图鉴",
    "速刷羁绊",
    "解锁16羁绊",
    "解锁7羁绊",
    "17链路",
    "三星五费胡局",
    "三星翡翠",
    "两把拿完",
)


def is_achievement_farm_guide(rec: GuideLineupRecord) -> bool:
    """判定是否为三星五费胡局/速刷羁绊星琼图鉴攻略（对常规通关决策无实质帮助，训练与推荐阶段默认排除）。"""
    blob = f"{getattr(rec, 'title', '') or ''} {getattr(rec, 'description', '') or ''}"
    return any(k in blob for k in ACHIEVEMENT_FARM_KEYWORDS)


@dataclass
class RankingGroup:
    """单个商店决策场景组（1~K 个正样本 + M 个困难负样本，供 Pairwise/Listwise 排序训练与 NDCG 评估）。"""

    group_id: str
    source_post_id: str
    stage_plane: int
    row_indices: List[int] = field(default_factory=list)
    pos_indices: List[int] = field(default_factory=list)
    neg_indices: List[int] = field(default_factory=list)
    trap_neg_indices: List[int] = field(default_factory=list)


@dataclass
class LineupRankingDataset:
    """可直接送入 PyTorch 训练器的 train / val 特征矩阵、标签、样本权重与排序分组。"""

    feature_names: Tuple[str, ...]
    X_train: np.ndarray
    y_train: np.ndarray
    w_train: np.ndarray
    groups_train: List[RankingGroup]
    X_val: np.ndarray
    y_val: np.ndarray
    w_val: np.ndarray
    groups_val: List[RankingGroup]
    train_guide_ids: List[str] = field(default_factory=list)
    val_guide_ids: List[str] = field(default_factory=list)
    rel_train: Optional[np.ndarray] = None
    rel_val: Optional[np.ndarray] = None


class LineupDatasetBuilder:
    """将官方三阶段阵容攻略转换为成对/分组排序训练数据集。"""

    def __init__(
        self,
        policy_engine: Optional[Any] = None,
        *,
        seed: int = 42,
        samples_per_stage: int = 6,
        negatives_per_group: int = 5,
    ) -> None:
        if policy_engine is None:
            from core.decision.currency_war_policy import CurrencyWarPolicyEngine

            policy_engine = CurrencyWarPolicyEngine()
        self.policy_engine = policy_engine
        self.seed = int(seed)
        self.samples_per_stage = max(2, int(samples_per_stage))
        self.negatives_per_group = max(2, int(negatives_per_group))

        # 收集所有在役 S2 普通可购角色（排除星神★阿哈等特殊不可买实体）
        from core.decision.mechanics.traits import get_trait_registry

        treg = get_trait_registry()
        self._all_roles: List[str] = sorted(
            r for r in (getattr(policy_engine, "_char_costs", {}) or {}).keys()
            if r and not treg.is_protected_from_sell(r)
        )
        self._roles_by_cost: Dict[int, List[str]] = {}
        self._trap_roles: List[str] = []
        for r in self._all_roles:
            c = int(policy_engine._char_costs.get(r, 1) or 1)
            self._roles_by_cost.setdefault(c, []).append(r)
            bonds = policy_engine.get_character_bonds(r)
            if any(policy_engine.is_trap_bond(b) for b in bonds):
                self._trap_roles.append(r)

    def _split_guides(
        self,
        guides: Sequence[GuideLineupRecord],
        val_ratio: float = 0.2,
    ) -> Tuple[List[GuideLineupRecord], List[GuideLineupRecord]]:
        items = list(guides)
        rng = random.Random(self.seed)
        rng.shuffle(items)
        if len(items) <= 2:
            return items, list(items)
        val_n = max(1, int(round(len(items) * float(val_ratio))))
        val_n = min(val_n, len(items) - 1)
        return items[val_n:], items[:val_n]

    def _sample_hard_negatives(
        self,
        rng: random.Random,
        exclude_set: Set[str],
        pos_roles: Sequence[str],
        missing_role_types: Tuple[str, ...],
        count: int,
        *,
        main_bond: str = "",
        support_bonds: Sequence[str] = (),
    ) -> Tuple[List[str], Set[str], Set[str]]:
        eng = self.policy_engine
        negs: List[str] = []
        trap_negs: Set[str] = set()
        filler_negs: Set[str] = set()
        used = set(exclude_set)

        # 1. 至少抽 1 个命中用户标注【陷阱】羁绊的困难负样本
        trap_pool = [r for r in self._trap_roles if r not in used]
        if trap_pool and len(negs) < count:
            pick = rng.choice(trap_pool)
            negs.append(pick)
            trap_negs.add(pick)
            used.add(pick)

        # 1b. 显式注入 1~2 个「同主/辅助羁绊但不属于终局阵容的非辅助冗余凑羁绊挂件」困难负样本，
        # 让模型学会「强力功能辅助/生存 > 同羁绊冗余凑数挂件」
        target_bonds = {b for b in [main_bond, *list(support_bonds or ())] if b}
        if target_bonds and len(negs) < count:
            filler_pool = []
            for r in self._all_roles:
                if r in used:
                    continue
                rtypes = set(eng.get_character_role_types(r) or ())
                if "辅助" in rtypes or "生存" in rtypes:
                    continue
                rbonds = set(eng.get_character_bonds(r) or ())
                if rbonds & target_bonds:
                    filler_pool.append(r)
            rng.shuffle(filler_pool)
            for cand in filler_pool[:2]:
                if len(negs) >= count:
                    break
                negs.append(cand)
                filler_negs.add(cand)
                used.add(cand)

        # 2. 抽 1~2 个同费段非攻略角色（迫使模型学会按羁绊/职责区分，而非只看费用）
        pos_costs = {int(eng._char_costs.get(r, 1) or 1) for r in pos_roles}
        same_cost_pool = [
            r for c in pos_costs for r in self._roles_by_cost.get(c, ())
            if r not in used
        ]
        rng.shuffle(same_cost_pool)
        for cand in same_cost_pool[:2]:
            if len(negs) >= count:
                break
            negs.append(cand)
            used.add(cand)

        # 3. 若当前半成品棋盘缺某职责（如缺生存），刻意混入 1 个无法补齐缺口的非攻略角色
        if missing_role_types and len(negs) < count:
            non_fill = [
                r for r in self._all_roles
                if r not in used
                and not any(t in missing_role_types for t in eng.get_character_role_types(r))
            ]
            if non_fill:
                pick = rng.choice(non_fill)
                negs.append(pick)
                used.add(pick)

        # 4. 补足剩余负样本
        rem_pool = [r for r in self._all_roles if r not in used]
        rng.shuffle(rem_pool)
        for cand in rem_pool:
            if len(negs) >= count:
                break
            negs.append(cand)
            used.add(cand)

        return negs, trap_negs, filler_negs

    def _build_split(
        self,
        guides: Sequence[GuideLineupRecord],
        extractor: LineupFeatureExtractor,
        rng: random.Random,
        prefix: str,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[RankingGroup]]:
        X_rows: List[np.ndarray] = []
        y_rows: List[float] = []
        w_rows: List[float] = []
        rel_rows: List[float] = []
        groups: List[RankingGroup] = []
        eng = self.policy_engine
        idx_triggers_bp = FEATURE_NAMES.index("triggers_new_breakpoint")
        idx_is_func_sup = FEATURE_NAMES.index("is_functional_support_or_sustain")
        idx_is_filler = FEATURE_NAMES.index("is_redundant_bond_filler")

        for g_idx, rec in enumerate(guides):
            all_final = set(
                eng.resolve_role_name(r) or r
                for r in (rec.get_stage_roles(3) or rec.roles)
                if r
            )
            carries_set = {eng.resolve_role_name(r) or r for r in rec.main_carries if r}
            g_weight = max(0.5, min(6.0, float(rec.quality_weight or 1.0)))

            # 单主 C 锁定上下文：完全从本套攻略的 carry_roles / final_stage 派生（零泄露、零账号特征）
            # 保持攻略声明的主 C 优先级顺序（不排序），与运行时锁定逻辑一致
            ordered_carries = list(dict.fromkeys(
                (eng.resolve_role_name(r) or r) for r in (rec.main_carries or ()) if r
            ))
            locked_primary = LineupCommitmentManager.select_primary_carry(
                ordered_carries,
                sorted(all_final),
                is_carry_role=lambda n: "主c" in (eng.get_character_role_types(n) or ()),
                role_position=lambda n: eng.get_role_position_type(n),
            )
            lock_core_roles = sorted(set(ordered_carries) | set(all_final))

            for plane in (1, 2, 3):
                stage_roles_raw = rec.get_stage_roles(plane)
                stage_roles = list(dict.fromkeys(
                    (eng.resolve_role_name(r) or r) for r in stage_roles_raw if r
                ))
                stage_roles = [r for r in stage_roles if r in eng._char_costs]
                if len(stage_roles) < 3:
                    continue

                for s_idx in range(self.samples_per_stage):
                    # 模拟半成品棋盘：按阶段合理保留部分角色并遮蔽 1~3 个待搜角色
                    n_total = len(stage_roles)
                    max_mask = min(3, max(1, n_total - 2))
                    n_mask = rng.randint(1, max_mask)
                    shuffled = list(stage_roles)
                    rng.shuffle(shuffled)
                    pos_roles = shuffled[:n_mask]
                    kept_roles = shuffled[n_mask:]
                    if not kept_roles or not pos_roles:
                        continue

                    # 拆分为场上与备战席
                    bench_cnt = rng.randint(0, min(2, max(0, len(kept_roles) - 1)))
                    board_roles = kept_roles[bench_cnt:]
                    bench_roles = kept_roles[:bench_cnt]

                    # 模拟阶段对应的真实人口/金币与开局环境/策略上下文
                    if plane == 1:
                        max_pop = rng.randint(3, 5)
                        gold = rng.randint(6, 28)
                    elif plane == 2:
                        max_pop = rng.randint(6, 8)
                        gold = rng.randint(15, 55)
                    else:
                        max_pop = rng.randint(8, 10)
                        gold = rng.randint(10, 60)
                    cur_pop = min(max_pop, len(board_roles))

                    use_matched_opening = (s_idx % 2 == 0)
                    oc = rec.opening_conditions
                    env_pool = list(dict.fromkeys(
                        list(rec.recommended_environments or ())
                        + list((oc.favorable_environments if oc else ()) or ())
                    ))
                    strat_pool = list(dict.fromkeys(
                        list(rec.preferred_strategies or ())
                        + list((oc.favorable_strategies if oc else ()) or ())
                    ))
                    item_pool = list(dict.fromkeys(
                        list((oc.key_starting_items if oc else ()) or ())
                        + list(rec.basic_equip_priority or ())
                    ))
                    env_ctx = rng.choice(env_pool) if (use_matched_opening and env_pool) else ""
                    strat_ctx = [rng.choice(strat_pool)] if (use_matched_opening and strat_pool) else []
                    item_ctx = item_pool[:3] if (use_matched_opening and item_pool) else []

                    # 多辅助羁绊软加权上下文：汇总当前阶段/最终阶段与开局过渡中的非陷阱辅助羁绊，与运行时 derive_support_bonds 对齐
                    stage_snap = (
                        rec.early_stage if plane == 1 else (rec.mid_stage if plane == 2 else rec.final_stage)
                    ) or rec.final_stage
                    raw_bond_candidates: List[str] = []
                    if stage_snap is not None and getattr(stage_snap, "active_bonds", None):
                        raw_bond_candidates.extend(stage_snap.active_bonds.keys())
                    if rec.final_stage is not None and getattr(rec.final_stage, "active_bonds", None):
                        raw_bond_candidates.extend(rec.final_stage.active_bonds.keys())
                    if oc is not None and getattr(oc, "opening_transition_bonds", None):
                        raw_bond_candidates.extend(oc.opening_transition_bonds.keys())
                    if rec.support_bond:
                        raw_bond_candidates.append(rec.support_bond)
                    sup_bonds_list: List[str] = []
                    for b_name in raw_bond_candidates:
                        bn = str(b_name or "").strip()
                        if not bn or bn == (rec.main_bond or "") or bn in sup_bonds_list:
                            continue
                        if hasattr(eng, "is_support_bond") and eng.is_support_bond(bn) and not eng.is_trap_bond(bn):
                            sup_bonds_list.append(bn)
                    if not sup_bonds_list and rec.support_bond:
                        sup_bonds_list.append(rec.support_bond)

                    exclude_for_neg = set(stage_roles) | all_final
                    missing_types = eng.get_missing_lineup_role_types(board_roles + bench_roles)
                    neg_roles, trap_neg_set, filler_neg_set = self._sample_hard_negatives(
                        rng,
                        exclude_set=exclude_for_neg,
                        pos_roles=pos_roles,
                        missing_role_types=missing_types,
                        count=self.negatives_per_group,
                        main_bond=str(rec.main_bond or ""),
                        support_bonds=sup_bonds_list,
                    )
                    if not neg_roles:
                        continue

                    # 混合冷启动样本（约 1/4~1/2），让模型在「尚未锁定攻略」时同样稳健
                    if self.samples_per_stage >= 4:
                        use_lock_context = (s_idx % 4) != 3
                    else:
                        use_lock_context = (s_idx % 2) == 0
                    lock_context: Optional[Dict[str, Any]] = None
                    if use_lock_context:
                        lock_context = {
                            "primary_carry": locked_primary,
                            "final_roles": sorted(all_final),
                            "stage_roles": list(stage_roles),
                            "main_bond": str(rec.main_bond or ""),
                            "core_roles": lock_core_roles,
                        }

                    candidates = list(pos_roles) + list(neg_roles)
                    feats = extractor.extract_batch(
                        board_roles=board_roles,
                        bench_roles=bench_roles,
                        candidate_roles=candidates,
                        stage_plane=plane,
                        gold=gold,
                        current_pop=cur_pop,
                        max_pop=max_pop,
                        main_bond=rec.main_bond or None,
                        support_bond=sup_bonds_list[0] if sup_bonds_list else None,
                        support_bonds=tuple(sup_bonds_list) if sup_bonds_list else None,
                        environment=env_ctx,
                        strategies=strat_ctx,
                        items=item_ctx,
                        lock_context=lock_context,
                    )

                    base_idx = len(X_rows)
                    pos_indices: List[int] = []
                    neg_indices: List[int] = []
                    trap_indices: List[int] = []
                    for ci, cname in enumerate(candidates):
                        row_idx = base_idx + ci
                        f_vec = feats[ci]
                        X_rows.append(f_vec)
                        is_func_sup = float(f_vec[idx_is_func_sup]) > 0.5
                        triggers_bp = float(f_vec[idx_triggers_bp]) > 0.5
                        is_red_filler = float(f_vec[idx_is_filler]) > 0.5
                        if ci < len(pos_roles):
                            y_rows.append(1.0)
                            if cname == locked_primary:
                                rel_val = 3.6
                                mult = 1.40
                            elif is_func_sup and cname in all_final:
                                rel_val = 3.0
                                mult = 1.30
                            elif triggers_bp and cname in all_final:
                                rel_val = 2.3
                                mult = 1.15
                            elif cname in carries_set:
                                rel_val = 2.5
                                mult = 1.25
                            else:
                                rel_val = 1.5
                                mult = 1.0
                            rel_rows.append(rel_val)
                            w_rows.append(g_weight * mult)
                            pos_indices.append(row_idx)
                        else:
                            y_rows.append(0.0)
                            if cname in trap_neg_set:
                                rel_val = -2.0
                                mult = 1.50
                                trap_indices.append(row_idx)
                            elif cname in filler_neg_set or is_red_filler:
                                rel_val = -0.35
                                mult = 1.40
                            else:
                                rel_val = 0.0
                                mult = 1.0
                            rel_rows.append(rel_val)
                            w_rows.append(g_weight * mult)
                            neg_indices.append(row_idx)

                    groups.append(
                        RankingGroup(
                            group_id=f"{prefix}_{g_idx}_p{plane}_s{s_idx}",
                            source_post_id=rec.post_id,
                            stage_plane=plane,
                            row_indices=list(range(base_idx, base_idx + len(candidates))),
                            pos_indices=pos_indices,
                            neg_indices=neg_indices,
                            trap_neg_indices=trap_indices,
                        )
                    )

        if not X_rows:
            empty_x = np.zeros((0, len(FEATURE_NAMES)), dtype=np.float32)
            empty_1d = np.zeros((0,), dtype=np.float32)
            return empty_x, empty_1d, empty_1d, empty_1d, []

        return (
            np.vstack(X_rows).astype(np.float32, copy=False),
            np.array(y_rows, dtype=np.float32),
            np.array(w_rows, dtype=np.float32),
            np.array(rel_rows, dtype=np.float32),
            groups,
        )

    def build(
        self,
        guides: Sequence[GuideLineupRecord],
        *,
        val_ratio: float = 0.2,
        exclude_achievement_farm: bool = True,
    ) -> LineupRankingDataset:
        """构造防泄漏的训练/验证排序数据集（训练集特征提取器仅索引训练攻略，防止验证集先验泄漏）。"""
        valid_guides = [g for g in guides if len(g.roles) >= 3 or g.final_stage is not None]
        if exclude_achievement_farm:
            non_farm = [g for g in valid_guides if not is_achievement_farm_guide(g)]
            if len(non_farm) >= 3:
                valid_guides = non_farm
        if not valid_guides:
            raise ValueError("没有可用的有效阵容攻略记录，无法构造训练数据集")

        train_guides, val_guides = self._split_guides(valid_guides, val_ratio=val_ratio)
        # 严格防泄漏：训练特征仅看 train_guides；验证特征看 train_guides（模拟未知新对局推理）
        train_ext = LineupFeatureExtractor(policy_engine=self.policy_engine, guide_records=train_guides)
        val_ext = LineupFeatureExtractor(policy_engine=self.policy_engine, guide_records=train_guides)

        rng_train = random.Random(self.seed)
        rng_val = random.Random(self.seed + 997)

        X_tr, y_tr, w_tr, rel_tr, g_tr = self._build_split(train_guides, train_ext, rng_train, "tr")
        X_va, y_va, w_va, rel_va, g_va = self._build_split(val_guides, val_ext, rng_val, "va")

        return LineupRankingDataset(
            feature_names=FEATURE_NAMES,
            X_train=X_tr,
            y_train=y_tr,
            w_train=w_tr,
            groups_train=g_tr,
            X_val=X_va,
            y_val=y_va,
            w_val=w_va,
            groups_val=g_va,
            train_guide_ids=[g.post_id for g in train_guides],
            val_guide_ids=[g.post_id for g in val_guides],
            rel_train=rel_tr,
            rel_val=rel_va,
        )


__all__ = [
    "RankingGroup",
    "LineupRankingDataset",
    "LineupDatasetBuilder",
]
