# -*- coding: utf-8 -*-
"""core/ml/dataset_builder.py - v2.0 跨源上下文对齐、防泄漏分组切分与保利息监督数据集构造器。"""
from __future__ import annotations

import json
import random
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np

from core.decision.mechanics.lineup_commitment import LineupCommitmentManager
from core.ml.feature_extractor import FEATURE_NAMES, LineupFeatureExtractor
from core.ml.priors_loader import DistilledPriorsStore, get_priors_store, norm_dot
from core.ml.schema import GuideLineupRecord

ACHIEVEMENT_FARM_KEYWORDS: Tuple[str, ...] = (
    "星琼", "星穹奖励", "逃课图鉴", "速刷羁绊", "解锁16羁绊", "解锁7羁绊",
    "17链路", "三星五费胡局", "三星翡翠", "两把拿完",
)

DEFAULT_PREMIUM_SUPPORTS: Tuple[str, ...] = ("花火", "昔涟", "千冶·刃", "缇宝", "寒鸦", "赛飞儿")
DEFAULT_PREMIUM_SUSTAIN: Tuple[str, ...] = ("风堇", "丹恒·腾荒")
DEFAULT_EXTRA_PENALIZED_CARRIES: Tuple[str, ...] = ("银狼LV.999", "帕姆王", "星神★阿哈")


def _norm_dot_name(name: Any) -> str:
    return norm_dot(name)


@dataclass
class DistilledKnowledgePrior:
    """统一先验容器（优先融合 v2.0 三张 SSOT 先验表，兼容旧 llm_distilled_knowledge.json）。"""
    role_weights: Dict[str, float] = field(default_factory=dict)
    premium_supports: Set[str] = field(default_factory=lambda: set(DEFAULT_PREMIUM_SUPPORTS))
    premium_sustain: Set[str] = field(default_factory=lambda: set(DEFAULT_PREMIUM_SUSTAIN))
    weak_carries: Set[str] = field(default_factory=set)
    extra_penalized: Set[str] = field(default_factory=lambda: set(DEFAULT_EXTRA_PENALIZED_CARRIES))
    carry_partners: Dict[str, Set[str]] = field(default_factory=dict)
    transition_bridges: Set[str] = field(default_factory=set)
    trap_bonds: Set[str] = field(default_factory=lambda: {"幻月游戏", "奇兽花园"})


def parse_distilled_knowledge(
    payload: Optional[Mapping[str, Any]],
    priors_store: Optional[DistilledPriorsStore] = None,
) -> Optional[DistilledKnowledgePrior]:
    prior = DistilledKnowledgePrior()
    store = priors_store if priors_store is not None else get_priors_store()
    tier_w = {"S": 0.92, "A": 0.74, "B": 0.55, "C": 0.35, "TRAP": 0.15}
    for rn, rinfo in store.roles.items():
        tier = str(rinfo.get("community_tier") or "B").strip().upper()
        prior.role_weights[rn] = tier_w.get(tier, 0.55)
        rtypes = set(str(t).strip() for t in (rinfo.get("ssot_role_types") or ()))
        if tier == "S":
            if "辅助" in rtypes:
                prior.premium_supports.add(rn)
            if "生存" in rtypes:
                prior.premium_sustain.add(rn)
        elif tier == "TRAP":
            prior.weak_carries.add(rn)
        if float(rinfo.get("early_tempo_power") or 0.0) >= 0.75 and int(rinfo.get("cost") or 3) <= 2:
            prior.transition_bridges.add(rn)

    if isinstance(payload, Mapping) and payload:
        ec = payload.get("essential_combos")
        if isinstance(ec, Mapping) and isinstance(ec.get("by_carry"), Mapping):
            for cname, cfg in ec["by_carry"].items():
                cn = _norm_dot_name(cname)
                if not cn or not isinstance(cfg, Mapping):
                    continue
                pset: Set[str] = set()
                for fk in ("mandatory_partners", "core_partners", "recommended_supports", "preferred_sustain", "partners"):
                    vals = cfg.get(fk)
                    if isinstance(vals, str) and vals.strip():
                        pset.add(_norm_dot_name(vals))
                    elif isinstance(vals, (list, tuple)):
                        for v in vals:
                            vn = _norm_dot_name(v.get("name") if isinstance(v, Mapping) else v)
                            if vn and vn != cn:
                                pset.add(vn)
                if pset:
                    prior.carry_partners[cn] = pset
        ot = payload.get("official_guide_traps")
        if isinstance(ot, Mapping):
            for tb in (ot.get("trap_bond_blacklist") or ()):
                if str(tb or "").strip():
                    prior.trap_bonds.add(str(tb).strip())
    prior.weak_carries.update(prior.extra_penalized)
    return prior


def is_achievement_farm_guide(rec: GuideLineupRecord) -> bool:
    blob = f"{getattr(rec, 'title', '') or ''} {getattr(rec, 'description', '') or ''}"
    return any(k in blob for k in ACHIEVEMENT_FARM_KEYWORDS)


@dataclass
class RankingGroup:
    """单个商店决策场景组（支持正负排序组与保利息全负组）。"""
    group_id: str
    source_post_id: str
    stage_plane: int
    row_indices: List[int] = field(default_factory=list)
    pos_indices: List[int] = field(default_factory=list)
    neg_indices: List[int] = field(default_factory=list)
    trap_neg_indices: List[int] = field(default_factory=list)
    is_pass_group: bool = False


@dataclass
class LineupRankingDataset:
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
    sp_X_val: Optional[np.ndarray] = None
    sp_y_val: Optional[np.ndarray] = None
    sp_groups_val: List[RankingGroup] = field(default_factory=list)


class LineupDatasetBuilder:
    """构造 v2.0 跨源对齐、严格按 guide_id / episode_id 分组切分的训练/验证排序数据集。"""

    def __init__(
        self, policy_engine: Optional[Any] = None, *, seed: int = 42, samples_per_stage: int = 8,
        negatives_per_group: int = 6, distilled_knowledge: Optional[Mapping[str, Any]] = None,
    ) -> None:
        if policy_engine is None:
            from core.decision.currency_war_policy import CurrencyWarPolicyEngine
            policy_engine = CurrencyWarPolicyEngine()
        self.policy_engine = policy_engine
        self.seed = int(seed)
        self.samples_per_stage = max(2, int(samples_per_stage))
        self.negatives_per_group = max(2, int(negatives_per_group))
        self.priors: DistilledPriorsStore = get_priors_store()
        self.knowledge: Optional[DistilledKnowledgePrior] = parse_distilled_knowledge(distilled_knowledge, self.priors)

        from core.decision.mechanics.traits import get_trait_registry
        treg = get_trait_registry()
        self._all_roles: List[str] = sorted(
            r for r in (getattr(policy_engine, "_char_costs", {}) or {}).keys()
            if r and not treg.is_protected_from_sell(r)
        )
        self._roles_by_cost: Dict[int, List[str]] = {}
        self._trap_roles: List[str] = []
        self._weak_carry_roles: List[str] = []
        for r in self._all_roles:
            self._roles_by_cost.setdefault(int(policy_engine._char_costs.get(r, 1) or 1), []).append(r)
            if any(policy_engine.is_trap_bond(b) for b in policy_engine.get_character_bonds(r)):
                self._trap_roles.append(r)
            if self.knowledge is not None and _norm_dot_name(r) in self.knowledge.weak_carries:
                self._weak_carry_roles.append(r)
        from core.decision.rules.synergy_and_role_rules import SynergyAndRoleRules
        self._support_bond_pool: Set[str] = set(SynergyAndRoleRules.get_support_bonds(policy_engine))
        self._affix_pool: List[str] = sorted({str(v.get("affix_name") or k) for k, v in self.priors.affixes.items() if isinstance(v, Mapping)})
        self._boss_pool: List[str] = sorted(self.priors.bosses.keys())
        self._normal_item_pool: List[str] = sorted(
            k for k, v in self.priors.items.items() if str(v.get("category") or "") == "normal" and float(v.get("confidence") or 0.0) >= 0.6
        )
        self._tool_item_pool: List[str] = sorted(
            k for k, v in self.priors.items.items() if str(v.get("consumable_role") or "") in ("wrench", "reforge")
        )

    def _split_guides(self, guides: Sequence[GuideLineupRecord], val_ratio: float = 0.2) -> Tuple[List[GuideLineupRecord], List[GuideLineupRecord]]:
        items = list(guides)
        rng = random.Random(self.seed)
        rng.shuffle(items)
        if len(items) <= 2:
            return items, list(items)
        val_n = min(max(1, int(round(len(items) * float(val_ratio)))), len(items) - 1)
        return items[val_n:], items[:val_n]

    def _sample_hard_negatives(
        self, rng: random.Random, exclude_set: Set[str], pos_roles: Sequence[str],
        missing_role_types: Tuple[str, ...], count: int, *, main_bond: str = "", support_bonds: Sequence[str] = (),
    ) -> Tuple[List[str], Set[str], Set[str]]:
        eng = self.policy_engine
        negs: List[str] = []
        trap_negs: Set[str] = set()
        filler_negs: Set[str] = set()
        used = set(exclude_set)
        trap_pool = [r for r in self._trap_roles if r not in used]
        if trap_pool and len(negs) < count:
            pick = rng.choice(trap_pool)
            negs.append(pick); trap_negs.add(pick); used.add(pick)
        if self._weak_carry_roles and len(negs) < count:
            weak_pool = [r for r in self._weak_carry_roles if r not in used]
            if weak_pool:
                rng.shuffle(weak_pool)
                for cand in weak_pool[:2]:
                    if len(negs) >= min(count, 3):
                        break
                    negs.append(cand); used.add(cand)
        target_bonds = {b for b in [main_bond, *list(support_bonds or ())] if b}
        if target_bonds and len(negs) < count:
            filler_pool = [
                r for r in self._all_roles if r not in used
                and not ({"辅助", "生存"} & set(eng.get_character_role_types(r) or ()))
                and (set(eng.get_character_bonds(r) or ()) & target_bonds)
            ]
            rng.shuffle(filler_pool)
            for cand in filler_pool[:2]:
                if len(negs) >= count:
                    break
                negs.append(cand); filler_negs.add(cand); used.add(cand)
        pos_costs = {int(eng._char_costs.get(r, 1) or 1) for r in pos_roles}
        same_cost_pool = [r for c in pos_costs for r in self._roles_by_cost.get(c, ()) if r not in used]
        rng.shuffle(same_cost_pool)
        for cand in same_cost_pool[:2]:
            if len(negs) >= count:
                break
            negs.append(cand); used.add(cand)
        if missing_role_types and len(negs) < count:
            non_fill = [r for r in self._all_roles if r not in used and not any(t in missing_role_types for t in eng.get_character_role_types(r))]
            if non_fill:
                pick = rng.choice(non_fill); negs.append(pick); used.add(pick)
        rem_pool = [r for r in self._all_roles if r not in used]
        rng.shuffle(rem_pool)
        for cand in rem_pool:
            if len(negs) >= count:
                break
            negs.append(cand); used.add(cand)
        return negs, trap_negs, filler_negs

    def _synthesize_board_units(self, roles: Sequence[str], plane: int, rng: random.Random) -> List[Dict[str, Any]]:
        eng = self.policy_engine
        out: List[Dict[str, Any]] = []
        for r in roles:
            pos_t = eng.get_role_position_type(r) if hasattr(eng, "get_role_position_type") else "前后排"
            zone = "front" if pos_t == "前排" else ("back" if pos_t == "后排" else rng.choice(["front", "back"]))
            if plane == 1:
                star = 2 if rng.random() < 0.25 else 1
            elif plane == 2:
                star = 2 if rng.random() < 0.55 else 1
            else:
                star = 3 if rng.random() < 0.12 else (2 if rng.random() < 0.72 else 1)
            out.append({"role": r, "star": star, "zone": zone, "items": []})
        return out

    def _build_split(
        self, guides: Sequence[GuideLineupRecord], extractor: LineupFeatureExtractor, rng: random.Random, prefix: str,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[RankingGroup]]:
        X_rows: List[np.ndarray] = []
        y_rows: List[float] = []
        w_rows: List[float] = []
        rel_rows: List[float] = []
        groups: List[RankingGroup] = []
        eng = self.policy_engine
        kp = self.knowledge
        idx_triggers_bp = FEATURE_NAMES.index("field_triggers_useful_bp")
        idx_is_sup = FEATURE_NAMES.index("is_role_support")
        idx_is_sus = FEATURE_NAMES.index("is_role_sustain")
        idx_is_filler = FEATURE_NAMES.index("is_redundant_bond_filler")

        for g_idx, rec in enumerate(guides):
            all_final = set(eng.resolve_role_name(r) or r for r in (rec.get_stage_roles(3) or rec.roles) if r)
            carries_set = {eng.resolve_role_name(r) or r for r in rec.main_carries if r}
            raw_qw = float(rec.quality_weight or 1.0)
            g_weight = max(0.5, min(6.0, 0.75 + 0.45 * raw_qw))
            ordered_carries = list(dict.fromkeys((eng.resolve_role_name(r) or r) for r in (rec.main_carries or ()) if r))
            locked_primary = LineupCommitmentManager.select_primary_carry(
                ordered_carries, sorted(all_final),
                is_carry_role=lambda n: "主c" in (eng.get_character_role_types(n) or ()),
                role_position=lambda n: eng.get_role_position_type(n),
            )
            lp_norm = _norm_dot_name(locked_primary)
            # 按审计分级软降权：v1 高权 Trap 单核 ×0.20，一般 Trap 主 C ×0.30，不删除以保留辅助/过渡结构
            if lp_norm and lp_norm in self.priors.trap_roles:
                src_tag = str(getattr(rec, "source", "") or "")
                g_weight *= 0.20 if ("selfplay" in src_tag or raw_qw >= 8.0) else 0.30
            lock_core_roles = sorted(set(ordered_carries) | set(all_final))
            essential_partners = (kp.carry_partners.get(lp_norm, set()) if (kp is not None and lp_norm) else set())

            for plane in (1, 2, 3):
                stage_roles = list(dict.fromkeys((eng.resolve_role_name(r) or r) for r in rec.get_stage_roles(plane) if r))
                stage_roles = [r for r in stage_roles if r in eng._char_costs]
                if len(stage_roles) < 3:
                    continue
                for s_idx in range(self.samples_per_stage):
                    n_mask = rng.randint(1, min(3, max(1, len(stage_roles) - 2)))
                    shuffled = list(stage_roles); rng.shuffle(shuffled)
                    pos_roles = shuffled[:n_mask]; kept_roles = shuffled[n_mask:]
                    if not kept_roles or not pos_roles:
                        continue
                    bench_cnt = rng.randint(0, min(2, max(0, len(kept_roles) - 1)))
                    board_raw = kept_roles[bench_cnt:]; bench_roles = kept_roles[:bench_cnt]
                    board_units = self._synthesize_board_units(board_raw, plane, rng)
                    if plane == 1:
                        max_pop = rng.randint(3, 5); gold = rng.randint(6, 28); hp = rng.randint(72, 100); r_num = rng.randint(1, 7)
                    elif plane == 2:
                        max_pop = rng.randint(6, 8); gold = rng.randint(15, 55); hp = rng.randint(40, 95); r_num = rng.randint(1, 7)
                    else:
                        max_pop = rng.randint(8, 10); gold = rng.randint(10, 60); hp = rng.randint(15, 88); r_num = rng.randint(1, 8)
                    stage_code = f"{plane}-{r_num}"
                    cur_pop = min(max_pop, len(board_units))
                    oc = rec.opening_conditions
                    env_pool = list(dict.fromkeys(list(rec.recommended_environments or ()) + list((oc.favorable_environments if oc else ()) or ())))
                    strat_pool = list(dict.fromkeys(list(rec.preferred_strategies or ()) + list((oc.favorable_strategies if oc else ()) or ())))
                    item_pool = list(dict.fromkeys(list((oc.key_starting_items if oc else ()) or ()) + list(rec.basic_equip_priority or ())))
                    use_matched = (s_idx % 2 == 0)
                    env_ctx = rng.choice(env_pool) if (use_matched and env_pool) else ""
                    strat_ctx = [rng.choice(strat_pool)] if (use_matched and strat_pool) else []
                    bag_items = list(item_pool[:2]) if (use_matched and item_pool) else (rng.sample(self._normal_item_pool, k=min(2, len(self._normal_item_pool))) if (self._normal_item_pool and rng.random() < 0.65) else [])
                    if self._tool_item_pool and rng.random() < 0.25:
                        bag_items.append(rng.choice(self._tool_item_pool))
                    affixes_ctx = rng.sample(self._affix_pool, k=min(rng.randint(1, 3), len(self._affix_pool))) if (self._affix_pool and rng.random() < 0.75) else []
                    bosses_ctx = [rng.choice(self._boss_pool)] if (self._boss_pool and rng.random() < 0.60) else []

                    stage_snap = (rec.early_stage if plane == 1 else (rec.mid_stage if plane == 2 else rec.final_stage)) or rec.final_stage
                    raw_b: List[str] = []
                    for snap in (stage_snap, rec.final_stage):
                        if snap is not None and getattr(snap, "active_bonds", None):
                            raw_b.extend(snap.active_bonds.keys())
                    if oc is not None and getattr(oc, "opening_transition_bonds", None):
                        raw_b.extend(oc.opening_transition_bonds.keys())
                    if rec.support_bond:
                        raw_b.append(rec.support_bond)
                    sup_bonds_list: List[str] = []
                    for bn in raw_b:
                        bns = str(bn or "").strip()
                        if bns and bns != (rec.main_bond or "") and bns not in sup_bonds_list and bns in self._support_bond_pool:
                            sup_bonds_list.append(bns)
                    if not sup_bonds_list and rec.support_bond:
                        sup_bonds_list.append(rec.support_bond)
                    missing_types = eng.get_missing_lineup_role_types(board_raw + bench_roles)
                    neg_roles, trap_neg_set, filler_neg_set = self._sample_hard_negatives(
                        rng, exclude_set=set(stage_roles) | all_final, pos_roles=pos_roles,
                        missing_role_types=missing_types, count=self.negatives_per_group,
                        main_bond=str(rec.main_bond or ""), support_bonds=sup_bonds_list,
                    )
                    if not neg_roles:
                        continue
                    use_lock = ((s_idx % 4) != 3) if self.samples_per_stage >= 4 else ((s_idx % 2) == 0)
                    lock_ctx = {"primary_carry": locked_primary, "final_roles": sorted(all_final), "stage_roles": list(stage_roles),
                                "main_bond": str(rec.main_bond or ""), "core_roles": lock_core_roles} if use_lock else None
                    candidates = list(pos_roles) + list(neg_roles)
                    feats = extractor.extract_batch(
                        board_roles=board_units, bench_roles=bench_roles, candidate_roles=candidates,
                        stage_plane=plane, stage_code=stage_code, gold=gold, hp=hp,
                        current_pop=cur_pop, max_pop=max_pop, main_bond=rec.main_bond or None,
                        support_bond=sup_bonds_list[0] if sup_bonds_list else None,
                        support_bonds=tuple(sup_bonds_list) if sup_bonds_list else None,
                        environment=env_ctx, strategies=strat_ctx, items=bag_items, bag_items=bag_items,
                        affixes=affixes_ctx, bosses=bosses_ctx, lock_context=lock_ctx,
                    )
                    base_idx = len(X_rows)
                    pos_indices: List[int] = []; neg_indices: List[int] = []; trap_indices: List[int] = []
                    for ci, cname in enumerate(candidates):
                        row_idx = base_idx + ci; f_vec = feats[ci]; X_rows.append(f_vec)
                        cn_norm = _norm_dot_name(cname)
                        is_func_sup = float(f_vec[idx_is_sup]) > 0.5 or float(f_vec[idx_is_sus]) > 0.5
                        triggers_bp = float(f_vec[idx_triggers_bp]) > 0.5
                        is_red_filler = float(f_vec[idx_is_filler]) > 0.5
                        if ci < len(pos_roles):
                            y_rows.append(1.0); pos_indices.append(row_idx)
                            rw = kp.role_weights.get(cn_norm, 0.55) if kp is not None else 0.55
                            if cname == locked_primary: rel_val, mult = 4.0, 1.50
                            elif cn_norm in essential_partners and cname in all_final: rel_val, mult = 3.55, 1.42
                            elif kp is not None and cn_norm in kp.premium_sustain and cname in all_final: rel_val, mult = 3.50, 1.40
                            elif kp is not None and cn_norm in kp.premium_supports and cname in all_final: rel_val, mult = 3.40, 1.38
                            elif is_func_sup and cname in all_final: rel_val, mult = 3.05, 1.30
                            elif plane <= 2 and kp is not None and cn_norm in kp.transition_bridges: rel_val, mult = 2.65, 1.22
                            elif triggers_bp: rel_val, mult = 2.60, 1.22
                            elif cname in carries_set: rel_val, mult = 2.45, 1.20
                            else: rel_val, mult = 1.60, 1.0
                            rel_val = float(np.clip(rel_val + 0.30 * (rw - 0.55), 0.8, 4.3))
                        else:
                            y_rows.append(0.0); neg_indices.append(row_idx)
                            if cname in trap_neg_set:
                                rel_val, mult = -2.2, 1.60; trap_indices.append(row_idx)
                            elif kp is not None and cn_norm in kp.extra_penalized:
                                rel_val, mult = -2.0, 1.65
                            elif kp is not None and cn_norm in kp.weak_carries:
                                rel_val, mult = -1.35, 1.45
                            elif cname in filler_neg_set or is_red_filler:
                                rel_val, mult = -0.50, 1.40
                            else:
                                rel_val, mult = 0.0, 1.0
                        rel_rows.append(rel_val); w_rows.append(g_weight * mult)
                    groups.append(RankingGroup(
                        group_id=f"{prefix}_{g_idx}_p{plane}_s{s_idx}", source_post_id=rec.post_id, stage_plane=plane,
                        row_indices=list(range(base_idx, base_idx + len(candidates))),
                        pos_indices=pos_indices, neg_indices=neg_indices, trap_neg_indices=trap_indices,
                    ))
        if not X_rows:
            empty = np.zeros((0,), dtype=np.float32)
            return np.zeros((0, len(FEATURE_NAMES)), dtype=np.float32), empty, empty, empty, []
        return (np.vstack(X_rows).astype(np.float32, copy=False), np.array(y_rows, dtype=np.float32),
                np.array(w_rows, dtype=np.float32), np.array(rel_rows, dtype=np.float32), groups)

    def build_self_play_pair_split(
        self,
        pairs_paths: Union[Path, Sequence[Path]],
        extractor: LineupFeatureExtractor,
        *,
        val_ratio: float = 0.2,
        pair_weight: float = 1.15,
    ) -> Tuple[
        Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[RankingGroup]],
        Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[RankingGroup]],
    ]:
        """将多源 cw_sim 富上下文胜负对按 episode_id 严格分组切分，不篡改真实胜负标签。"""
        empty_f = np.zeros((0,), dtype=np.float32)
        empty_x = np.zeros((0, len(FEATURE_NAMES)), dtype=np.float32)
        empty_res = (empty_x, empty_f, empty_f, empty_f, [])
        paths = [Path(pairs_paths)] if isinstance(pairs_paths, (str, Path)) else [Path(x) for x in pairs_paths]

        raw_by_ep: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for p in paths:
            if not p.is_file():
                continue
            for raw in p.read_text(encoding="utf-8").splitlines():
                s = raw.strip()
                if not s:
                    continue
                try:
                    obj = json.loads(s)
                except ValueError:
                    continue
                if not isinstance(obj, dict):
                    continue
                wm = obj.get("winner_meta") if isinstance(obj.get("winner_meta"), Mapping) else {}
                ep_key = str(
                    obj.get("episode_id") or obj.get("winner_seed") or wm.get("episode_seed") or obj.get("pair_id") or ""
                ).strip() or f"ep_{len(raw_by_ep)}"
                raw_by_ep[ep_key].append(obj)
        if not raw_by_ep:
            return empty_res, empty_res

        ep_keys = sorted(raw_by_ep.keys())
        rng = random.Random(self.seed + 1337)
        rng.shuffle(ep_keys)
        val_n = min(max(1, int(round(len(ep_keys) * float(val_ratio)))), max(1, len(ep_keys) - 1)) if len(ep_keys) > 2 else 0
        val_keys = set(ep_keys[:val_n])
        train_raw = [item for k in ep_keys[val_n:] for item in raw_by_ep[k]]
        val_raw = [item for k in ep_keys[:val_n] for item in raw_by_ep[k]]

        eng = self.policy_engine
        valid_set = set(self._all_roles)

        def _convert(items: Sequence[Dict[str, Any]], pref: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[RankingGroup]]:
            X_r: List[np.ndarray] = []; y_r: List[float] = []; w_r: List[float] = []; rel_r: List[float] = []
            grps: List[RankingGroup] = []
            for idx, item in enumerate(items):
                plane = max(1, min(3, int(item.get("plane") or 2)))
                win_units_raw = [u for u in (item.get("winner_board") or ()) if isinstance(u, Mapping) and u.get("role")]
                lose_units_raw = [u for u in (item.get("loser_board") or ()) if isinstance(u, Mapping) and u.get("role")]
                win_roles: List[str] = []
                win_unit_by_role: Dict[str, Dict[str, Any]] = {}
                for u in win_units_raw:
                    rn = eng.resolve_role_name(u.get("role")) or str(u.get("role") or "")
                    if rn in valid_set and rn not in win_unit_by_role:
                        win_roles.append(rn)
                        win_unit_by_role[rn] = dict(u, role=rn)
                lose_roles: List[str] = []
                for u in lose_units_raw:
                    rn = eng.resolve_role_name(u.get("role")) or str(u.get("role") or "")
                    if rn in valid_set and rn not in lose_roles:
                        lose_roles.append(rn)
                if len(win_roles) < 2 or len(lose_roles) < 2:
                    continue
                win_set, lose_set = set(win_roles), set(lose_roles)
                pos_cands = [r for r in win_roles if r not in lose_set][:3]
                neg_cands = [r for r in lose_roles if r not in win_set][:5]
                if not pos_cands or not neg_cands:
                    continue
                common = sorted(win_set & lose_set)
                # 仅在双方确有共同棋盘（>=2 名共享角色）时把共享角色作为棋盘上下文；
                # 当两套阵容毫无交集（common < 2）时不再把 winner 剩余角色泄漏进上下文，避免自对弈噪声污染特征分布。
                board_role_names = common if len(common) >= 2 else []
                board_ctx_units = [win_unit_by_role.get(r, {"role": r, "star": 1}) for r in board_role_names]
                bench_ctx = list(item.get("winner_bench") or ())
                bag_ctx = list(item.get("winner_bag_items") or item.get("items") or ())
                wm = item.get("winner_meta") if isinstance(item.get("winner_meta"), Mapping) else {}
                wb = item.get("winner_bonds") if isinstance(item.get("winner_bonds"), Mapping) else {}
                main_bond = None; best_bc = 0
                for bn, cnt in wb.items():
                    bns = str(bn or "").strip()
                    if not bns or eng.is_trap_bond(bns) or bns in self._support_bond_pool:
                        continue
                    if int(cnt or 0) > best_bc:
                        best_bc = int(cnt or 0); main_bond = bns
                sup_bonds = tuple(str(bn).strip() for bn in wb.keys() if str(bn).strip() in self._support_bond_pool and str(bn).strip() != main_bond)
                max_pop = max(len(win_roles), int(wm.get("level") or (4 if plane == 1 else (7 if plane == 2 else 9))))
                cur_pop = min(max_pop, len(board_ctx_units) if board_ctx_units else max(1, len(win_roles) - len(pos_cands)))
                gold = int(wm.get("gold") if wm.get("gold") is not None else (item.get("gold") or (15 if plane == 1 else 28)))
                hp = int(wm.get("hp") if wm.get("hp") is not None else 85)
                stage_code = str(item.get("stage_id") or "")
                affixes_ctx = list(item.get("affixes") or ())
                env_ctx = str(item.get("environment") or "").strip()
                strat_ctx = list(item.get("strategies") or ()) if isinstance(item.get("strategies"), (list, tuple)) else []
                margin = float(item.get("reward_margin") or 0.35)
                margin_w = float(np.clip(0.75 + margin, 0.75, 1.65))

                candidates = pos_cands + neg_cands
                feats = extractor.extract_batch(
                    board_roles=board_ctx_units, bench_roles=bench_ctx, candidate_roles=candidates,
                    stage_plane=plane, stage_code=stage_code, gold=gold, hp=hp,
                    current_pop=cur_pop, max_pop=max_pop, main_bond=main_bond,
                    support_bond=sup_bonds[0] if sup_bonds else None, support_bonds=sup_bonds or None,
                    environment=env_ctx, strategies=strat_ctx, items=bag_ctx, bag_items=bag_ctx,
                    affixes=affixes_ctx, lock_context=None,
                )
                base_idx = len(X_r)
                p_idx: List[int] = []; n_idx: List[int] = []; t_idx: List[int] = []
                for ci, cname in enumerate(candidates):
                    ridx = base_idx + ci; X_r.append(feats[ci])
                    is_trap = any(eng.is_trap_bond(b) for b in eng.get_character_bonds(cname))
                    if ci < len(pos_cands):
                        y_r.append(1.0); p_idx.append(ridx)
                        rel_v = float(np.clip(2.0 + 1.5 * margin, 1.8, 3.6))
                        mult = margin_w
                    else:
                        y_r.append(0.0); n_idx.append(ridx)
                        if is_trap:
                            rel_v, mult = -1.8, 1.35 * margin_w; t_idx.append(ridx)
                        else:
                            rel_v, mult = 0.0, margin_w
                    rel_r.append(rel_v); w_r.append(pair_weight * mult)
                grps.append(RankingGroup(
                    group_id=f"{pref}_{idx}_p{plane}", source_post_id=str(item.get("pair_id") or f"sp_{idx}"),
                    stage_plane=plane, row_indices=list(range(base_idx, base_idx + len(candidates))),
                    pos_indices=p_idx, neg_indices=n_idx, trap_neg_indices=t_idx,
                ))
            if not X_r:
                return empty_res
            return (np.vstack(X_r).astype(np.float32, copy=False), np.array(y_r, dtype=np.float32),
                    np.array(w_r, dtype=np.float32), np.array(rel_r, dtype=np.float32), grps)

        return _convert(train_raw, "sp_tr"), _convert(val_raw, "sp_va")

    def build_pass_group_split(
        self,
        pass_path: Optional[Union[Path, Sequence[Path]]],
        extractor: LineupFeatureExtractor,
        *,
        pass_weight: float = 0.85,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[RankingGroup]]:
        """加载「保利息 / Pass」全负组监督样本（支持多文件合并，y=0 用于 Pointwise BCE 校准绝对买/不买阈值）。"""
        empty_f = np.zeros((0,), dtype=np.float32)
        empty_x = np.zeros((0, len(FEATURE_NAMES)), dtype=np.float32)
        if pass_path is None:
            return empty_x, empty_f, empty_f, empty_f, []
        paths = [Path(pass_path)] if isinstance(pass_path, (str, Path)) else [Path(x) for x in pass_path]
        raw_lines: List[str] = []
        for pp in paths:
            if pp.is_file():
                raw_lines.extend(pp.read_text(encoding="utf-8").splitlines())
        if not raw_lines:
            return empty_x, empty_f, empty_f, empty_f, []
        X_r: List[np.ndarray] = []; y_r: List[float] = []; w_r: List[float] = []; rel_r: List[float] = []
        grps: List[RankingGroup] = []
        for idx, raw in enumerate(raw_lines):
            s = raw.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except ValueError:
                continue
            cands = [str(c.get("role") or c.get("name") or "").strip() if isinstance(c, Mapping) else str(c).strip() for c in (obj.get("candidates") or ())] 
            cands = [c for c in cands if c]
            if len(cands) < 2:
                continue
            plane = max(1, min(3, int(obj.get("plane") or 2)))
            feats = extractor.extract_batch(
                board_roles=obj.get("board_units") or (),
                bench_roles=obj.get("bench_units") or (),
                candidate_roles=cands,
                stage_plane=plane,
                stage_code=str(obj.get("stage_id") or ""),
                gold=int(obj.get("gold") or 30),
                hp=int(obj.get("hp") or 80),
                current_pop=len(obj.get("board_units") or ()),
                max_pop=int(obj.get("level") or max(4, len(obj.get("board_units") or ()))),
                main_bond=obj.get("main_bond"),
                support_bonds=obj.get("support_bonds") or (),
                environment=str(obj.get("environment") or ""),
                strategies=obj.get("strategies") or (),
                bag_items=obj.get("bag_items") or (),
                affixes=obj.get("affixes") or (),
            )
            base_idx = len(X_r)
            n_idx: List[int] = []
            for ci in range(len(cands)):
                ridx = base_idx + ci
                X_r.append(feats[ci]); y_r.append(0.0); rel_r.append(-0.5); w_r.append(pass_weight)
                n_idx.append(ridx)
            grps.append(RankingGroup(
                group_id=f"pass_{idx}_p{plane}", source_post_id=str(obj.get("group_id") or f"pass_{idx}"),
                stage_plane=plane, row_indices=list(range(base_idx, base_idx + len(cands))),
                pos_indices=[], neg_indices=n_idx, trap_neg_indices=[], is_pass_group=True,
            ))
        if not X_r:
            return empty_x, empty_f, empty_f, empty_f, []
        return (np.vstack(X_r).astype(np.float32, copy=False), np.array(y_r, dtype=np.float32),
                np.array(w_r, dtype=np.float32), np.array(rel_r, dtype=np.float32), grps)

    def build(
        self,
        guides: Sequence[GuideLineupRecord],
        *,
        val_ratio: float = 0.2,
        exclude_achievement_farm: bool = True,
        self_play_pairs_path: Optional[Union[Path, Sequence[Path]]] = None,
        pass_groups_path: Optional[Union[Path, Sequence[Path]]] = None,
        self_play_pair_weight: float = 1.15,
        guide_to_sp_ratio: Tuple[float, float] = (0.55, 0.45),
    ) -> LineupRankingDataset:
        """构造防泄漏的训练/验证排序数据集（含 55:45 攻略与自博弈权重均衡 + 保利息全负组）。"""
        valid_guides = [g for g in guides if len(g.roles) >= 3 or g.final_stage is not None]
        if exclude_achievement_farm:
            non_farm = [g for g in valid_guides if not is_achievement_farm_guide(g)]
            if len(non_farm) >= 3:
                valid_guides = non_farm
        if not valid_guides:
            raise ValueError("没有可用的有效阵容攻略记录，无法构造训练数据集")
        train_guides, val_guides = self._split_guides(valid_guides, val_ratio=val_ratio)
        train_ext = LineupFeatureExtractor(policy_engine=self.policy_engine, guide_records=train_guides, priors=self.priors)
        val_ext = LineupFeatureExtractor(policy_engine=self.policy_engine, guide_records=train_guides, priors=self.priors)
        X_tr, y_tr, w_tr, rel_tr, g_tr = self._build_split(train_guides, train_ext, random.Random(self.seed), "tr")
        X_va, y_va, w_va, rel_va, g_va = self._build_split(val_guides, val_ext, random.Random(self.seed + 997), "va")

        sp_x_va: Optional[np.ndarray] = None
        sp_y_va: Optional[np.ndarray] = None
        sp_g_va: List[RankingGroup] = []

        if self_play_pairs_path is not None:
            (sp_x_tr, sp_y_tr, sp_w_tr, sp_rel_tr, sp_g_tr), (sxv, syv, _, _, sgv) = self.build_self_play_pair_split(
                self_play_pairs_path, train_ext, val_ratio=val_ratio, pair_weight=self_play_pair_weight,
            )
            if len(sxv) > 0 and sgv:
                sp_x_va, sp_y_va, sp_g_va = sxv, syv, sgv
            if len(sp_x_tr) > 0 and sp_g_tr:
                # 严格按 55 : 45 总权重配比缩放攻略样本与自博弈样本
                if len(w_tr) > 0 and float(w_tr.sum()) > 0 and float(sp_w_tr.sum()) > 0:
                    g_share, sp_share = guide_to_sp_ratio
                    total_rows = float(len(w_tr) + len(sp_w_tr))
                    w_tr = w_tr * (total_rows * g_share / float(w_tr.sum()))
                    sp_w_tr = sp_w_tr * (total_rows * sp_share / float(sp_w_tr.sum()))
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

        if pass_groups_path is not None:
            px, py, pw, prel, pgrps = self.build_pass_group_split(pass_groups_path, train_ext, pass_weight=0.85)
            if len(px) > 0 and pgrps:
                offset = len(X_tr)
                for grp in pgrps:
                    grp.row_indices = [i + offset for i in grp.row_indices]
                    grp.neg_indices = [i + offset for i in grp.neg_indices]
                X_tr = np.vstack([X_tr, px]).astype(np.float32, copy=False)
                y_tr = np.concatenate([y_tr, py])
                w_tr = np.concatenate([w_tr, pw])
                rel_tr = np.concatenate([rel_tr, prel])
                g_tr = list(g_tr) + list(pgrps)

        # v22_account_signal_aug: 对 15% 训练集样本随机模拟用户高星魂/奇缘星魂增益，使模型学会动态响应账号配置
        if len(X_tr) > 0 and "account_power_signal" in FEATURE_NAMES:
            _acct_idx = FEATURE_NAMES.index("account_power_signal")
            _ban_idx = FEATURE_NAMES.index("is_banned_auto_role") if "is_banned_auto_role" in FEATURE_NAMES else -1
            _rng_a = np.random.default_rng(self.seed + 2202)
            _mask = _rng_a.random(len(X_tr)) < 0.15
            if _ban_idx >= 0:
                _mask = _mask & (X_tr[:, _ban_idx] < 0.5)
            _boosts = _rng_a.uniform(0.30, 0.90, size=int(_mask.sum())).astype(np.float32)
            X_tr = X_tr.copy(); y_tr = y_tr.copy(); rel_tr = rel_tr.copy()
            X_tr[_mask, _acct_idx] = _boosts
            rel_tr[_mask] = np.clip(rel_tr[_mask] + _boosts * 1.15, -1.0, 4.5)
            y_tr[_mask] = np.clip(y_tr[_mask] + (_boosts >= 0.45).astype(np.float32) * 0.45, 0.0, 1.0)
        # v22_plane2_hp_pivot_align: 2 位面低血量止血/止损先验标签对齐（含负向低血量止损对称样本，覆盖 hp<40 区间）
        if len(X_tr) > 0 and "plane2_hp_pivot_urgency" in FEATURE_NAMES:
            _piv_idx = FEATURE_NAMES.index("plane2_hp_pivot_urgency")
            _plane_idx = FEATURE_NAMES.index("stage_plane_norm") if "stage_plane_norm" in FEATURE_NAMES else -1
            _piv_vals = X_tr[:, _piv_idx]
            _piv_mask = np.abs(_piv_vals) > 1e-4
            if np.any(_piv_mask):
                X_tr = X_tr.copy()
                y_tr = y_tr.copy()
                rel_tr = rel_tr.copy()
                rel_tr[_piv_mask] = np.clip(rel_tr[_piv_mask] + _piv_vals[_piv_mask] * 1.5, -1.5, 4.5)
                y_tr[_piv_mask] = np.clip(y_tr[_piv_mask] + _piv_vals[_piv_mask] * 0.45, 0.0, 1.0)
                if _plane_idx >= 0:
                    _rng_p = np.random.default_rng(self.seed + 2203)
                    _p2_zero = (np.abs(X_tr[:, _plane_idx] - (2.0 / 3.0)) < 0.05) & (~_piv_mask)
                    _neg_aug = _p2_zero & (_rng_p.random(len(X_tr)) < 0.06)
                    if np.any(_neg_aug):
                        _neg_v = -_rng_p.uniform(0.25, 0.85, size=int(_neg_aug.sum())).astype(np.float32)
                        X_tr[_neg_aug, _piv_idx] = _neg_v
                        rel_tr[_neg_aug] = np.clip(rel_tr[_neg_aug] + _neg_v * 1.8, -1.8, 4.5)
                        y_tr[_neg_aug] = np.clip(y_tr[_neg_aug] + _neg_v * 0.55, 0.0, 1.0)
        return LineupRankingDataset(
            feature_names=FEATURE_NAMES, X_train=X_tr, y_train=y_tr, w_train=w_tr, groups_train=g_tr,
            X_val=X_va, y_val=y_va, w_val=w_va, groups_val=g_va,
            train_guide_ids=[g.post_id for g in train_guides], val_guide_ids=[g.post_id for g in val_guides],
            rel_train=rel_tr, rel_val=rel_va, sp_X_val=sp_x_va, sp_y_val=sp_y_va, sp_groups_val=sp_g_va,
        )


__all__ = [
    "RankingGroup", "LineupRankingDataset", "LineupDatasetBuilder",
    "DistilledKnowledgePrior", "parse_distilled_knowledge", "is_achievement_farm_guide",
]
