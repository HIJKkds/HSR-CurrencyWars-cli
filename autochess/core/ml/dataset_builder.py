# -*- coding: utf-8 -*-
"""core/ml/dataset_builder.py - 基于官方三阶段阵容攻略构造防泄漏的轻量排序训练/验证样本集。"""
from __future__ import annotations
import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from core.decision.mechanics.lineup_commitment import LineupCommitmentManager
from core.ml.feature_extractor import FEATURE_NAMES, LineupFeatureExtractor
from core.ml.schema import GuideLineupRecord

ACHIEVEMENT_FARM_KEYWORDS: Tuple[str, ...] = (
    "星琼", "星穹奖励", "逃课图鉴", "速刷羁绊", "解锁16羁绊", "解锁7羁绊",
    "17链路", "三星五费胡局", "三星翡翠", "两把拿完",
)

DEFAULT_PREMIUM_SUPPORTS: Tuple[str, ...] = ("花火", "昔涟", "千冶·刃", "缇宝")
DEFAULT_PREMIUM_SUSTAIN: Tuple[str, ...] = ("风堇",)
DEFAULT_EXTRA_PENALIZED_CARRIES: Tuple[str, ...] = ("银狼LV.999",)
DEFAULT_EXEMPT_LOW_COST_CARRIES: Tuple[str, ...] = ("瓦尔特", "那刻夏", "景元", "绯英", "大黑塔", "遐蝶")


def _norm_dot_name(name: Any) -> str:
    return str(name or "").strip().replace("•", "·").replace("・", "·")


@dataclass
class DistilledKnowledgePrior:
    """解析自 llm_distilled_knowledge.json 的结构化蒸馏先验（用于分组难负例与分级相关性监督）。"""
    role_weights: Dict[str, float] = field(default_factory=dict)  # role -> [0.0, 1.0]
    premium_supports: Set[str] = field(default_factory=lambda: set(DEFAULT_PREMIUM_SUPPORTS))
    premium_sustain: Set[str] = field(default_factory=lambda: set(DEFAULT_PREMIUM_SUSTAIN))
    weak_carries: Set[str] = field(default_factory=set)
    extra_penalized: Set[str] = field(default_factory=lambda: set(DEFAULT_EXTRA_PENALIZED_CARRIES))
    carry_partners: Dict[str, Set[str]] = field(default_factory=dict)
    transition_bridges: Set[str] = field(default_factory=set)
    trap_bonds: Set[str] = field(default_factory=lambda: {"幻月游戏", "奇兽花园"})


def parse_distilled_knowledge(payload: Optional[Mapping[str, Any]]) -> Optional[DistilledKnowledgePrior]:
    """将 llm_distilled_knowledge.json 载荷解析为强类型 DistilledKnowledgePrior。"""
    if not isinstance(payload, Mapping) or not payload:
        return None
    prior = DistilledKnowledgePrior()
    rpw = payload.get("role_prior_weights")
    if isinstance(rpw, Mapping):
        for item in (rpw.get("premium_supports") or ()):
            n = _norm_dot_name(item.get("name") if isinstance(item, Mapping) else item)
            if n: prior.premium_supports.add(n)
        ps = rpw.get("premium_sustain")
        if isinstance(ps, Mapping) and ps.get("name"):
            prior.premium_sustain.add(_norm_dot_name(ps.get("name")))
        elif isinstance(ps, (list, tuple)):
            for item in ps:
                n = _norm_dot_name(item.get("name") if isinstance(item, Mapping) else item)
                if n: prior.premium_sustain.add(n)
        roles_map = rpw.get("roles")
        if isinstance(roles_map, Mapping):
            exempt_set = set(DEFAULT_EXEMPT_LOW_COST_CARRIES)
            for rname, info in roles_map.items():
                rn = _norm_dot_name(rname)
                if not rn or not isinstance(info, Mapping): continue
                w_raw = info.get("weight")
                if isinstance(w_raw, (int, float)):
                    prior.role_weights[rn] = float(np.clip(float(w_raw) / 100.0, 0.0, 1.0))
                cls_name = str(info.get("role_class") or "").strip().lower()
                cost_v = int(info.get("cost") or 3)
                sim_b = float(info.get("sim_role_bias") or 0.0)
                if cls_name == "carry" and cost_v <= 3 and rn not in exempt_set:
                    prior.weak_carries.add(rn)
                elif sim_b <= -5.0 and cls_name == "carry":
                    prior.weak_carries.add(rn)
        for wn in (rpw.get("weak_late_carry_roles") or ()):
            n = _norm_dot_name(wn)
            if n: prior.weak_carries.add(n)
    prior.weak_carries.update(prior.extra_penalized)

    ec = payload.get("essential_combos")
    if isinstance(ec, Mapping) and isinstance(ec.get("by_carry"), Mapping):
        for cname, cfg in ec["by_carry"].items():
            cn = _norm_dot_name(cname)
            if not cn or not isinstance(cfg, Mapping): continue
            pset: Set[str] = set()
            for field_k in ("mandatory_partners", "core_partners", "recommended_supports", "preferred_sustain", "partners", "essential_allies"):
                vals = cfg.get(field_k)
                if isinstance(vals, str) and vals.strip():
                    pset.add(_norm_dot_name(vals))
                elif isinstance(vals, (list, tuple)):
                    for v in vals:
                        vn = _norm_dot_name(v.get("name") if isinstance(v, Mapping) else v)
                        if vn and vn != cn: pset.add(vn)
            if pset: prior.carry_partners[cn] = pset

    tr = payload.get("early_to_late_transitions")
    if isinstance(tr, Mapping):
        for tpl in (tr.get("templates") or ()):
            if not isinstance(tpl, Mapping): continue
            for fk in ("early_carry", "early_core", "early_roles", "bridge_roles", "mid_roles"):
                vals = tpl.get(fk)
                if isinstance(vals, str) and vals.strip():
                    prior.transition_bridges.add(_norm_dot_name(vals))
                elif isinstance(vals, (list, tuple)):
                    for v in vals:
                        vn = _norm_dot_name(v.get("name") if isinstance(v, Mapping) else v)
                        if vn: prior.transition_bridges.add(vn)

    ot = payload.get("official_guide_traps")
    if isinstance(ot, Mapping):
        for tb in (ot.get("trap_bond_blacklist") or ()):
            tbn = str(tb or "").strip()
            if tbn: prior.trap_bonds.add(tbn)
    return prior

def is_achievement_farm_guide(rec: GuideLineupRecord) -> bool:
    """判定是否为三星五费胡局/速刷羁绊星琼图鉴攻略（对常规通关决策无帮助，训练与推荐默认排除）。"""
    blob = f"{getattr(rec, 'title', '') or ''} {getattr(rec, 'description', '') or ''}"
    return any(k in blob for k in ACHIEVEMENT_FARM_KEYWORDS)

@dataclass
class RankingGroup:
    """单个商店决策场景组（1~K 个正样本 + M 个困难负样本，供 Pairwise/Listwise 排序训练与 NDCG 评估）。"""
    group_id: str; source_post_id: str; stage_plane: int
    row_indices: List[int] = field(default_factory=list); pos_indices: List[int] = field(default_factory=list)
    neg_indices: List[int] = field(default_factory=list); trap_neg_indices: List[int] = field(default_factory=list)

@dataclass
class LineupRankingDataset:
    """可直接送入训练器的 train / val 特征矩阵、标签、样本权重与排序分组。"""
    feature_names: Tuple[str, ...]; X_train: np.ndarray; y_train: np.ndarray; w_train: np.ndarray
    groups_train: List[RankingGroup]; X_val: np.ndarray; y_val: np.ndarray; w_val: np.ndarray
    groups_val: List[RankingGroup]; train_guide_ids: List[str] = field(default_factory=list)
    val_guide_ids: List[str] = field(default_factory=list)
    rel_train: Optional[np.ndarray] = None; rel_val: Optional[np.ndarray] = None

class LineupDatasetBuilder:
    """将官方三阶段阵容攻略及可选大模型蒸馏知识/自博弈对局转换为成对/分组排序训练数据集。"""

    def __init__(self, policy_engine: Optional[Any] = None, *, seed: int = 42, samples_per_stage: int = 6,
                 negatives_per_group: int = 5, distilled_knowledge: Optional[Mapping[str, Any]] = None) -> None:
        if policy_engine is None:
            from core.decision.currency_war_policy import CurrencyWarPolicyEngine
            policy_engine = CurrencyWarPolicyEngine()
        self.policy_engine = policy_engine
        self.seed = int(seed); self.samples_per_stage = max(2, int(samples_per_stage)); self.negatives_per_group = max(2, int(negatives_per_group))
        self.knowledge: Optional[DistilledKnowledgePrior] = parse_distilled_knowledge(distilled_knowledge)
        from core.decision.mechanics.traits import get_trait_registry  # 排除星神等特殊不可买实体
        treg = get_trait_registry()
        self._all_roles: List[str] = sorted(r for r in (getattr(policy_engine, "_char_costs", {}) or {}).keys()
                                            if r and not treg.is_protected_from_sell(r))
        self._roles_by_cost: Dict[int, List[str]] = {}; self._trap_roles: List[str] = []
        self._weak_carry_roles: List[str] = []
        for r in self._all_roles:
            self._roles_by_cost.setdefault(int(policy_engine._char_costs.get(r, 1) or 1), []).append(r)
            if any(policy_engine.is_trap_bond(b) for b in policy_engine.get_character_bonds(r)): self._trap_roles.append(r)
            if self.knowledge is not None and _norm_dot_name(r) in self.knowledge.weak_carries:
                self._weak_carry_roles.append(r)
        from core.decision.rules.synergy_and_role_rules import SynergyAndRoleRules  # 与推理端 derive_support_bonds 同口径
        self._support_bond_pool: Set[str] = set(SynergyAndRoleRules.get_support_bonds(policy_engine))

    def _split_guides(self, guides: Sequence[GuideLineupRecord], val_ratio: float = 0.2) -> Tuple[List[GuideLineupRecord], List[GuideLineupRecord]]:
        items = list(guides); rng = random.Random(self.seed); rng.shuffle(items)
        if len(items) <= 2: return items, list(items)
        val_n = min(max(1, int(round(len(items) * float(val_ratio)))), len(items) - 1)
        return items[val_n:], items[:val_n]

    def _sample_hard_negatives(self, rng: random.Random, exclude_set: Set[str], pos_roles: Sequence[str],
                               missing_role_types: Tuple[str, ...], count: int, *, main_bond: str = "",
                               support_bonds: Sequence[str] = ()) -> Tuple[List[str], Set[str], Set[str]]:
        eng = self.policy_engine
        negs: List[str] = []; trap_negs: Set[str] = set(); filler_negs: Set[str] = set(); used = set(exclude_set)
        # 1. 至少抽 1 个命中【陷阱】羁绊的困难负样本
        trap_pool = [r for r in self._trap_roles if r not in used]
        if trap_pool and len(negs) < count:
            pick = rng.choice(trap_pool)
            negs.append(pick); trap_negs.add(pick); used.add(pick)
        # 1a. 若启用蒸馏先验，额外混入 1~2 个被惩罚的非豁免<=3费主C / 银狼LV.999 困难负样本
        if self._weak_carry_roles and len(negs) < count:
            weak_pool = [r for r in self._weak_carry_roles if r not in used]
            if weak_pool:
                rng.shuffle(weak_pool)
                # 优先确保银狼LV.999 等重点惩罚角色获得高频反例覆盖
                if self.knowledge is not None:
                    extra_hits = [r for r in weak_pool if _norm_dot_name(r) in self.knowledge.extra_penalized]
                    if extra_hits and rng.random() < 0.45:
                        pick = extra_hits[0]; negs.append(pick); used.add(pick)
                for cand in weak_pool:
                    if len(negs) >= min(count, 3): break
                    if cand in used: continue
                    negs.append(cand); used.add(cand)
        # 1b. 注入「同主/辅助羁绊但不属于终局阵容的非辅助冗余凑羁绊挂件」困难负样本
        target_bonds = {b for b in [main_bond, *list(support_bonds or ())] if b}
        if target_bonds and len(negs) < count:
            filler_pool = [r for r in self._all_roles if r not in used
                           and not ({"辅助", "生存"} & set(eng.get_character_role_types(r) or ()))
                           and (set(eng.get_character_bonds(r) or ()) & target_bonds)]
            rng.shuffle(filler_pool)
            for cand in filler_pool[:2]:
                if len(negs) >= count: break
                negs.append(cand); filler_negs.add(cand); used.add(cand)
        # 2. 抽 1~2 个同费段非攻略角色（迫使模型按羁绊/职责区分，而非只看费用）
        pos_costs = {int(eng._char_costs.get(r, 1) or 1) for r in pos_roles}
        same_cost_pool = [r for c in pos_costs for r in self._roles_by_cost.get(c, ()) if r not in used]
        rng.shuffle(same_cost_pool)
        for cand in same_cost_pool[:2]:
            if len(negs) >= count: break
            negs.append(cand); used.add(cand)
        # 3. 若当前半成品棋盘缺某职责，刻意混入 1 个无法补齐缺口的非攻略角色
        if missing_role_types and len(negs) < count:
            non_fill = [r for r in self._all_roles if r not in used
                        and not any(t in missing_role_types for t in eng.get_character_role_types(r))]
            if non_fill: negs.append(rng.choice(non_fill)); used.add(negs[-1])
        # 4. 补足剩余负样本
        rem_pool = [r for r in self._all_roles if r not in used]
        rng.shuffle(rem_pool)
        for cand in rem_pool:
            if len(negs) >= count: break
            negs.append(cand); used.add(cand)
        return negs, trap_negs, filler_negs

    def _build_split(self, guides: Sequence[GuideLineupRecord], extractor: LineupFeatureExtractor, rng: random.Random,
                     prefix: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[RankingGroup]]:
        X_rows: List[np.ndarray] = []; y_rows: List[float] = []; w_rows: List[float] = []; rel_rows: List[float] = []
        groups: List[RankingGroup] = []
        eng = self.policy_engine
        kp = self.knowledge
        idx_triggers_bp = FEATURE_NAMES.index("triggers_new_breakpoint")
        idx_is_func_sup = FEATURE_NAMES.index("is_functional_support_or_sustain")
        idx_is_filler = FEATURE_NAMES.index("is_redundant_bond_filler")
        for g_idx, rec in enumerate(guides):
            all_final = set(eng.resolve_role_name(r) or r for r in (rec.get_stage_roles(3) or rec.roles) if r)
            carries_set = {eng.resolve_role_name(r) or r for r in rec.main_carries if r}
            raw_qw = float(rec.quality_weight or 1.0)
            g_weight = max(0.5, min(8.0, raw_qw if kp is None else (0.75 + 0.45 * raw_qw)))
            # 单主 C 锁定上下文：完全从本套攻略的 carry_roles / final_stage 派生（零泄露、零账号特征）
            ordered_carries = list(dict.fromkeys((eng.resolve_role_name(r) or r) for r in (rec.main_carries or ()) if r))
            locked_primary = LineupCommitmentManager.select_primary_carry(
                ordered_carries, sorted(all_final), is_carry_role=lambda n: "主c" in (eng.get_character_role_types(n) or ()),
                role_position=lambda n: eng.get_role_position_type(n))
            lock_core_roles = sorted(set(ordered_carries) | set(all_final))
            lp_norm = _norm_dot_name(locked_primary)
            essential_partners = (kp.carry_partners.get(lp_norm, set()) if (kp is not None and lp_norm) else set())
            for plane in (1, 2, 3):
                stage_roles = list(dict.fromkeys((eng.resolve_role_name(r) or r) for r in rec.get_stage_roles(plane) if r))
                stage_roles = [r for r in stage_roles if r in eng._char_costs]
                if len(stage_roles) < 3: continue
                for s_idx in range(self.samples_per_stage):
                    # 模拟半成品棋盘：按阶段合理保留部分角色并遮蔽 1~3 个待搜角色
                    n_mask = rng.randint(1, min(3, max(1, len(stage_roles) - 2)))
                    shuffled = list(stage_roles); rng.shuffle(shuffled)
                    pos_roles = shuffled[:n_mask]; kept_roles = shuffled[n_mask:]
                    if not kept_roles or not pos_roles: continue
                    bench_cnt = rng.randint(0, min(2, max(0, len(kept_roles) - 1)))
                    board_roles = kept_roles[bench_cnt:]; bench_roles = kept_roles[:bench_cnt]
                    # 模拟阶段对应的真实人口/金币
                    if plane == 1: max_pop = rng.randint(3, 5); gold = rng.randint(6, 28)
                    elif plane == 2: max_pop = rng.randint(6, 8); gold = rng.randint(15, 55)
                    else: max_pop = rng.randint(8, 10); gold = rng.randint(10, 60)
                    cur_pop = min(max_pop, len(board_roles))
                    use_matched_opening = (s_idx % 2 == 0)
                    oc = rec.opening_conditions
                    env_pool = list(dict.fromkeys(list(rec.recommended_environments or ()) + list((oc.favorable_environments if oc else ()) or ())))
                    strat_pool = list(dict.fromkeys(list(rec.preferred_strategies or ()) + list((oc.favorable_strategies if oc else ()) or ())))
                    item_pool = list(dict.fromkeys(list((oc.key_starting_items if oc else ()) or ()) + list(rec.basic_equip_priority or ())))
                    env_ctx = rng.choice(env_pool) if (use_matched_opening and env_pool) else ""
                    strat_ctx = [rng.choice(strat_pool)] if (use_matched_opening and strat_pool) else []
                    item_ctx = item_pool[:3] if (use_matched_opening and item_pool) else []  # 多辅助羁绊软加权上下文：与运行时 derive_support_bonds 对齐
                    stage_snap = (rec.early_stage if plane == 1 else (rec.mid_stage if plane == 2 else rec.final_stage)) or rec.final_stage
                    raw_bond_candidates: List[str] = []
                    if stage_snap is not None and getattr(stage_snap, "active_bonds", None): raw_bond_candidates.extend(stage_snap.active_bonds.keys())
                    if rec.final_stage is not None and getattr(rec.final_stage, "active_bonds", None): raw_bond_candidates.extend(rec.final_stage.active_bonds.keys())
                    if oc is not None and getattr(oc, "opening_transition_bonds", None): raw_bond_candidates.extend(oc.opening_transition_bonds.keys())
                    if rec.support_bond: raw_bond_candidates.append(rec.support_bond)
                    sup_bonds_list: List[str] = []
                    for b_name in raw_bond_candidates:
                        bn = str(b_name or "").strip()
                        if not bn or bn == (rec.main_bond or "") or bn in sup_bonds_list: continue
                        if bn not in self._support_bond_pool: continue  # 辅助定位 + 非陷阱 + 基础权重 > 0
                        sup_bonds_list.append(bn)
                    if not sup_bonds_list and rec.support_bond: sup_bonds_list.append(rec.support_bond)
                    missing_types = eng.get_missing_lineup_role_types(board_roles + bench_roles)
                    neg_roles, trap_neg_set, filler_neg_set = self._sample_hard_negatives(
                        rng, exclude_set=set(stage_roles) | all_final, pos_roles=pos_roles, missing_role_types=missing_types,
                        count=self.negatives_per_group, main_bond=str(rec.main_bond or ""), support_bonds=sup_bonds_list)
                    if not neg_roles: continue
                    # 混合冷启动样本（约 1/4~1/2），让模型在「尚未锁定攻略」时同样稳健
                    use_lock_context = ((s_idx % 4) != 3) if self.samples_per_stage >= 4 else ((s_idx % 2) == 0)
                    lock_context: Optional[Dict[str, Any]] = None
                    if use_lock_context:
                        lock_context = {"primary_carry": locked_primary, "final_roles": sorted(all_final), "stage_roles": list(stage_roles),
                                        "main_bond": str(rec.main_bond or ""), "core_roles": lock_core_roles}
                    candidates = list(pos_roles) + list(neg_roles)
                    feats = extractor.extract_batch(
                        board_roles=board_roles, bench_roles=bench_roles, candidate_roles=candidates, stage_plane=plane,
                        gold=gold, current_pop=cur_pop, max_pop=max_pop, main_bond=rec.main_bond or None,
                        support_bond=sup_bonds_list[0] if sup_bonds_list else None,
                        support_bonds=tuple(sup_bonds_list) if sup_bonds_list else None,
                        environment=env_ctx, strategies=strat_ctx, items=item_ctx, lock_context=lock_context)
                    base_idx = len(X_rows)
                    pos_indices: List[int] = []; neg_indices: List[int] = []; trap_indices: List[int] = []
                    for ci, cname in enumerate(candidates):
                        row_idx = base_idx + ci; f_vec = feats[ci]; X_rows.append(f_vec)
                        cn_norm = _norm_dot_name(cname)
                        is_func_sup = float(f_vec[idx_is_func_sup]) > 0.5; triggers_bp = float(f_vec[idx_triggers_bp]) > 0.5
                        is_red_filler = float(f_vec[idx_is_filler]) > 0.5
                        if ci < len(pos_roles):
                            y_rows.append(1.0); pos_indices.append(row_idx)
                            if kp is not None:
                                rw = kp.role_weights.get(cn_norm, 0.55)
                                if cname == locked_primary: rel_val, mult = 4.0, 1.50
                                elif cn_norm in essential_partners and cname in all_final: rel_val, mult = 3.55, 1.42
                                elif cn_norm in kp.premium_sustain and cname in all_final: rel_val, mult = 3.50, 1.40
                                elif cn_norm in kp.premium_supports and cname in all_final: rel_val, mult = 3.40, 1.38
                                elif is_func_sup and cname in all_final: rel_val, mult = 3.05, 1.30
                                elif plane <= 2 and cn_norm in kp.transition_bridges: rel_val, mult = 2.60, 1.22
                                elif triggers_bp and cname in all_final: rel_val, mult = 2.35, 1.15
                                elif cname in carries_set: rel_val, mult = 2.45, 1.20
                                else: rel_val, mult = 1.60, 1.0
                                rel_val = float(np.clip(rel_val + 0.30 * (rw - 0.55), 0.8, 4.3))
                            else:
                                if cname == locked_primary: rel_val, mult = 3.6, 1.40
                                elif is_func_sup and cname in all_final: rel_val, mult = 3.0, 1.30
                                elif triggers_bp and cname in all_final: rel_val, mult = 2.3, 1.15
                                elif cname in carries_set: rel_val, mult = 2.5, 1.25
                                else: rel_val, mult = 1.5, 1.0
                        else:
                            y_rows.append(0.0); neg_indices.append(row_idx)
                            if cname in trap_neg_set:
                                rel_val, mult = (-2.2 if kp is not None else -2.0), (1.60 if kp is not None else 1.50)
                                trap_indices.append(row_idx)
                            elif kp is not None and cn_norm in kp.extra_penalized:
                                rel_val, mult = -2.0, 1.65
                            elif kp is not None and cn_norm in kp.weak_carries:
                                rel_val, mult = -1.35, 1.45
                            elif cname in filler_neg_set or is_red_filler:
                                rel_val, mult = (-0.50 if kp is not None else -0.35), 1.40
                            else:
                                rel_val, mult = 0.0, 1.0
                        rel_rows.append(rel_val); w_rows.append(g_weight * mult)
                    groups.append(RankingGroup(group_id=f"{prefix}_{g_idx}_p{plane}_s{s_idx}", source_post_id=rec.post_id,
                                               stage_plane=plane, row_indices=list(range(base_idx, base_idx + len(candidates))),
                                               pos_indices=pos_indices, neg_indices=neg_indices, trap_neg_indices=trap_indices))
        if not X_rows:
            empty = np.zeros((0,), dtype=np.float32)
            return np.zeros((0, len(FEATURE_NAMES)), dtype=np.float32), empty, empty, empty, []
        return (np.vstack(X_rows).astype(np.float32, copy=False), np.array(y_rows, dtype=np.float32),
                np.array(w_rows, dtype=np.float32), np.array(rel_rows, dtype=np.float32), groups)

    def build_self_play_pair_split(
        self,
        pairs_path: Path,
        extractor: LineupFeatureExtractor,
        *,
        val_ratio: float = 0.2,
        pair_weight: float = 1.15,
    ) -> Tuple[
        Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[RankingGroup]],
        Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[RankingGroup]],
    ]:
        """将 cw_sim 导出的同阶段胜负棋盘对转为严格防泄漏、经蒸馏先验门控的排序训练/验证分组。"""
        empty_f = np.zeros((0,), dtype=np.float32)
        empty_x = np.zeros((0, len(FEATURE_NAMES)), dtype=np.float32)
        empty_res = (empty_x, empty_f, empty_f, empty_f, [])
        p = Path(pairs_path)
        if not p.is_file():
            return empty_res, empty_res

        raw_pairs: List[Dict[str, Any]] = []
        for raw in p.read_text(encoding="utf-8").splitlines():
            s = raw.strip()
            if not s: continue
            try: obj = json.loads(s)
            except ValueError: continue
            if isinstance(obj, dict): raw_pairs.append(obj)
        if not raw_pairs:
            return empty_res, empty_res

        rng = random.Random(self.seed + 1337)
        rng.shuffle(raw_pairs)
        val_n = min(max(1, int(round(len(raw_pairs) * float(val_ratio)))), max(1, len(raw_pairs) - 1)) if len(raw_pairs) > 2 else 0
        val_raw = raw_pairs[:val_n]
        train_raw = raw_pairs[val_n:]
        eng = self.policy_engine
        kp = self.knowledge
        valid_set = set(self._all_roles)

        def _convert(items: Sequence[Dict[str, Any]], pref: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[RankingGroup]]:
            X_r: List[np.ndarray] = []; y_r: List[float] = []; w_r: List[float] = []; rel_r: List[float] = []
            grps: List[RankingGroup] = []
            for idx, item in enumerate(items):
                plane = max(1, min(3, int(item.get("plane") or 2)))
                win_roles = list(dict.fromkeys(
                    (eng.resolve_role_name(u.get("role")) or str(u.get("role") or ""))
                    for u in (item.get("winner_board") or ()) if isinstance(u, Mapping) and u.get("role")
                ))
                lose_roles = list(dict.fromkeys(
                    (eng.resolve_role_name(u.get("role")) or str(u.get("role") or ""))
                    for u in (item.get("loser_board") or ()) if isinstance(u, Mapping) and u.get("role")
                ))
                win_roles = [r for r in win_roles if r in valid_set]
                lose_roles = [r for r in lose_roles if r in valid_set]
                if len(win_roles) < 2 or len(lose_roles) < 2: continue
                win_set, lose_set = set(win_roles), set(lose_roles)
                common = sorted(win_set & lose_set)
                raw_pos = [r for r in win_roles if r not in lose_set]
                raw_neg = [r for r in lose_roles if r not in win_set]
                # 蒸馏门控：严禁将原始仿真噪声中的银狼LV.999 / 非豁免<=3费主C / 陷阱羁绊核心提拔为正样本
                pos_cands: List[str] = []
                for r in raw_pos:
                    rn = _norm_dot_name(r)
                    if kp is not None and (rn in kp.extra_penalized or rn in kp.weak_carries):
                        continue
                    if any(eng.is_trap_bond(b) for b in eng.get_character_bonds(r)):
                        continue
                    pos_cands.append(r)
                if not pos_cands or not raw_neg: continue
                pos_cands = pos_cands[:3]
                neg_cands = raw_neg[:5]
                board_ctx = common if len(common) >= 2 else [r for r in win_roles if r not in set(pos_cands)]
                if not board_ctx: continue
                # 从胜方羁绊推导主攻羁绊（排除陷阱与纯辅助羁绊）
                wb = item.get("winner_bonds") if isinstance(item.get("winner_bonds"), Mapping) else {}
                main_bond = None; best_bc = 0
                for bn, cnt in wb.items():
                    bns = str(bn or "").strip()
                    if not bns or eng.is_trap_bond(bns) or bns in self._support_bond_pool: continue
                    if kp is not None and bns in kp.trap_bonds: continue
                    if int(cnt or 0) > best_bc: best_bc = int(cnt or 0); main_bond = bns
                sup_bonds = tuple(str(bn).strip() for bn in wb.keys() if str(bn).strip() in self._support_bond_pool and str(bn).strip() != main_bond)
                max_pop = max(len(win_roles), 4 if plane == 1 else (7 if plane == 2 else 9))
                cur_pop = min(max_pop, len(board_ctx))
                gold = int(item.get("gold") or (15 if plane == 1 else (30 if plane == 2 else 25)))
                env_ctx = str(item.get("environment") or "").strip()
                strat_ctx = list(item.get("strategies") or ()) if isinstance(item.get("strategies"), (list, tuple)) else []
                candidates = pos_cands + neg_cands
                feats = extractor.extract_batch(
                    board_roles=board_ctx, bench_roles=[], candidate_roles=candidates, stage_plane=plane,
                    gold=gold, current_pop=cur_pop, max_pop=max_pop, main_bond=main_bond,
                    support_bond=sup_bonds[0] if sup_bonds else None, support_bonds=sup_bonds or None,
                    environment=env_ctx, strategies=strat_ctx, items=(), lock_context=None)
                base_idx = len(X_r)
                p_idx: List[int] = []; n_idx: List[int] = []; t_idx: List[int] = []
                for ci, cname in enumerate(candidates):
                    ridx = base_idx + ci; X_r.append(feats[ci])
                    cn_norm = _norm_dot_name(cname)
                    is_trap = any(eng.is_trap_bond(b) for b in eng.get_character_bonds(cname))
                    if ci < len(pos_cands):
                        y_r.append(1.0); p_idx.append(ridx)
                        if kp is not None and cn_norm in (kp.premium_supports | kp.premium_sustain):
                            rel_v, mult = 3.1, 1.30
                        elif "主c" in (eng.get_character_role_types(cname) or ()):
                            rel_v, mult = 2.8, 1.25
                        else:
                            rel_v, mult = 2.0, 1.05
                    else:
                        y_r.append(0.0); n_idx.append(ridx)
                        if is_trap:
                            rel_v, mult = -2.0, 1.50; t_idx.append(ridx)
                        elif kp is not None and cn_norm in kp.extra_penalized:
                            rel_v, mult = -2.0, 1.60
                        elif kp is not None and cn_norm in kp.weak_carries:
                            rel_v, mult = -1.2, 1.35
                        else:
                            rel_v, mult = 0.0, 1.0
                    rel_r.append(rel_v); w_r.append(pair_weight * mult)
                grps.append(RankingGroup(
                    group_id=f"{pref}_{idx}_p{plane}", source_post_id=str(item.get("pair_id") or f"sp_{idx}"),
                    stage_plane=plane, row_indices=list(range(base_idx, base_idx + len(candidates))),
                    pos_indices=p_idx, neg_indices=n_idx, trap_neg_indices=t_idx))
            if not X_r: return empty_res
            return (np.vstack(X_r).astype(np.float32, copy=False), np.array(y_r, dtype=np.float32),
                    np.array(w_r, dtype=np.float32), np.array(rel_r, dtype=np.float32), grps)

        return _convert(train_raw, "sp_tr"), _convert(val_raw, "sp_va")

    def build(self, guides: Sequence[GuideLineupRecord], *, val_ratio: float = 0.2,
              exclude_achievement_farm: bool = True,
              self_play_pairs_path: Optional[Path] = None,
              self_play_pair_weight: float = 1.15) -> LineupRankingDataset:
        """构造防泄漏的训练/验证排序数据集（训练集特征提取器仅索引训练攻略，防止验证集先验泄漏）。"""
        valid_guides = [g for g in guides if len(g.roles) >= 3 or g.final_stage is not None]
        if exclude_achievement_farm:
            non_farm = [g for g in valid_guides if not is_achievement_farm_guide(g)]
            if len(non_farm) >= 3: valid_guides = non_farm
        if not valid_guides: raise ValueError("没有可用的有效阵容攻略记录，无法构造训练数据集")
        train_guides, val_guides = self._split_guides(valid_guides, val_ratio=val_ratio)
        train_ext = LineupFeatureExtractor(policy_engine=self.policy_engine, guide_records=train_guides)
        val_ext = LineupFeatureExtractor(policy_engine=self.policy_engine, guide_records=train_guides)
        X_tr, y_tr, w_tr, rel_tr, g_tr = self._build_split(train_guides, train_ext, random.Random(self.seed), "tr")
        X_va, y_va, w_va, rel_va, g_va = self._build_split(val_guides, val_ext, random.Random(self.seed + 997), "va")
        if self_play_pairs_path is not None and Path(self_play_pairs_path).is_file():
            (sp_x_tr, sp_y_tr, sp_w_tr, sp_rel_tr, sp_g_tr), _ = self.build_self_play_pair_split(
                Path(self_play_pairs_path), train_ext, val_ratio=val_ratio, pair_weight=self_play_pair_weight)
            if len(sp_x_tr) > 0 and sp_g_tr:
                offset = len(X_tr)
                for grp in sp_g_tr:
                    grp.row_indices = [i + offset for i in grp.row_indices]
                    grp.pos_indices = [i + offset for i in grp.pos_indices]
                    grp.neg_indices = [i + offset for i in grp.neg_indices]
                    grp.trap_neg_indices = [i + offset for i in grp.trap_neg_indices]
                X_tr = np.vstack([X_tr, sp_x_tr]).astype(np.float32, copy=False) if len(X_tr) > 0 else sp_x_tr
                y_tr = np.concatenate([y_tr, sp_y_tr]) if len(y_tr) > 0 else sp_y_tr
                w_tr = np.concatenate([w_tr, sp_w_tr]) if len(w_tr) > 0 else sp_w_tr
                rel_tr = np.concatenate([rel_tr, sp_rel_tr]) if len(rel_tr) > 0 else sp_rel_tr
                g_tr = list(g_tr) + list(sp_g_tr)
        return LineupRankingDataset(feature_names=FEATURE_NAMES, X_train=X_tr, y_train=y_tr, w_train=w_tr, groups_train=g_tr,
                                    X_val=X_va, y_val=y_va, w_val=w_va, groups_val=g_va,
                                    train_guide_ids=[g.post_id for g in train_guides], val_guide_ids=[g.post_id for g in val_guides],
                                    rel_train=rel_tr, rel_val=rel_va)

__all__ = ["RankingGroup", "LineupRankingDataset", "LineupDatasetBuilder", "DistilledKnowledgePrior", "parse_distilled_knowledge"]
