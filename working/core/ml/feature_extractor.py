# -*- coding: utf-8 -*-
"""
core/ml/feature_extractor.py - 候选角色稠密特征工程器 (30 维 float32)

将当前阵容（场上/备战席）、候选角色、羁绊断点进度与社区攻略先验统一映射为固定顺序的
`np.float32` 稠密特征向量，供轻量级 MLP/Ranker 与 ONNX 推理使用。
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from core.decision.rules.synergy_and_role_rules import normalize_name_key
from core.ml.schema import GuideLineupRecord
from core.season.repository import get_data_repository
from core.settings import extract_slot_role_name

FEATURE_NAMES: Tuple[str, ...] = (
    "cost_norm",
    "base_score_norm",
    "is_front_only",
    "is_back_only",
    "is_flex_pos",
    "is_role_carry",
    "is_role_support",
    "is_role_sustain",
    "fills_missing_carry",
    "fills_missing_support",
    "fills_missing_sustain",
    "missing_role_type_ratio",
    "in_main_bond",
    "in_support_bond",
    "is_dual_bond_bridge",
    "is_main_bond_carry",
    "has_trap_bond",
    "triggers_new_breakpoint",
    "min_breakpoint_gap_norm",
    "already_on_field",
    "copy_count_norm",
    "is_pair_upgrade",
    "guide_max_jaccard",
    "guide_weighted_support",
    "guide_stage_match",
    "guide_opening_compat",
    "guide_is_recommended_carry",
    "stage_plane_norm",
    "gold_norm",
    "pop_fill_ratio",
)


class LineupFeatureExtractor:
    """将对局上下文与候选角色映射为 `len(FEATURE_NAMES)` 维 `np.float32` 特征向量的提取器。"""

    def __init__(
        self,
        policy_engine: Optional[Any] = None,
        guide_records: Optional[Sequence[Any]] = None,
    ) -> None:
        if policy_engine is None:
            from core.decision.currency_war_policy import CurrencyWarPolicyEngine

            policy_engine = CurrencyWarPolicyEngine()
        self.policy_engine = policy_engine

        # 在 __init__ 缓存 bonds.json 羁绊断点配置（通过 DataRepository SSOT）
        repo = get_data_repository(getattr(policy_engine, "data_path", None))
        raw_bonds = repo.get_json("bonds.json", default=[])
        bp_map: Dict[str, Tuple[int, ...]] = {}
        if isinstance(raw_bonds, dict) and "bonds" in raw_bonds:
            raw_bonds = raw_bonds["bonds"]
        if isinstance(raw_bonds, list):
            for entry in raw_bonds:
                if not isinstance(entry, dict):
                    continue
                bname = str(entry.get("name") or "").strip()
                if not bname:
                    continue
                bps = sorted(
                    {
                        int(x)
                        for x in (entry.get("breakpoints") or ())
                        if isinstance(x, (int, float)) and int(x) > 0
                    }
                )
                if bps:
                    bp_map[bname] = tuple(bps)
        self._bond_breakpoints: Dict[str, Tuple[int, ...]] = bp_map

        # 预处理攻略先验索引（含前/中/后期三阶段角色集、主 C 与量化开局条件）
        self._guide_index: List[Tuple[GuideLineupRecord, frozenset[str], Dict[int, frozenset[str]], frozenset[str], float]] = []
        self._total_guide_weight: float = 0.0
        self.set_guide_records(guide_records or ())

    def set_guide_records(self, guide_records: Sequence[Any]) -> None:
        """更新并预索引攻略阵容先验记录（支持三阶段前期/中期/最终阵容与开局条件匹配）。"""
        indexed: List[Tuple[GuideLineupRecord, frozenset[str], Dict[int, frozenset[str]], frozenset[str], float]] = []
        total_w = 0.0
        for item in guide_records or ():
            rec = (
                item
                if isinstance(item, GuideLineupRecord)
                else GuideLineupRecord.from_dict(item)
            )
            resolved_roles = frozenset(
                r for r in (self._resolve_role(role) for role in rec.roles) if r
            )
            stage_sets: Dict[int, frozenset[str]] = {}
            for pl in (1, 2, 3):
                sr = frozenset(
                    r for r in (self._resolve_role(role) for role in rec.get_stage_roles(pl)) if r
                )
                stage_sets[pl] = sr if sr else resolved_roles
            all_ref = resolved_roles or stage_sets.get(3, frozenset())
            if not all_ref:
                continue
            carries = frozenset(
                r for r in (self._resolve_role(role) for role in rec.main_carries) if r
            )
            w = max(0.0, float(rec.quality_weight))
            if w <= 0.0:
                continue
            indexed.append((rec, all_ref, stage_sets, carries, w))
            total_w += w
        self._guide_index = indexed
        self._total_guide_weight = total_w

    def _resolve_role(self, unit_or_name: Any) -> str:
        raw = (
            unit_or_name
            if isinstance(unit_or_name, str)
            else extract_slot_role_name(unit_or_name)
        )
        clean = str(raw or "").strip().replace("•", "·").replace("・", "·")
        if not clean or clean.lower() == "empty":
            return ""
        eng = self.policy_engine
        if hasattr(eng, "is_non_character_label") and eng.is_non_character_label(clean):
            return ""
        resolved = eng.resolve_role_name(clean) or clean
        return str(resolved).strip().replace("•", "·").replace("・", "·")

    def _resolve_units(self, units: Optional[Sequence[Any]]) -> List[str]:
        out: List[str] = []
        for u in units or ():
            r = self._resolve_role(u)
            if r:
                out.append(r)
        return out

    def _get_role_bonds(self, role_std: str, raw_name: str = "") -> List[str]:
        eng = self.policy_engine
        if hasattr(eng, "_get_effective_role_bonds"):
            return list(eng._get_effective_role_bonds(role_std, raw_input=raw_name or role_std))
        if hasattr(eng, "get_character_bonds"):
            return list(eng.get_character_bonds(role_std))
        return []

    def _is_main_bond_carry_for_bond(self, role_std: str, target_main_bond: str) -> bool:
        if not target_main_bond or not role_std:
            return False
        eng = self.policy_engine
        carries = eng.get_main_bond_carries(target_main_bond) if hasattr(eng, "get_main_bond_carries") else ()
        if not carries:
            return False
        role_norm = normalize_name_key(role_std)
        for c in carries:
            c_std = eng.resolve_role_name(c) or c
            if role_std == c_std or (role_norm and role_norm == normalize_name_key(c_std)):
                return True
        return False

    def _build_lineup_context(
        self,
        board_roles: Sequence[Any],
        bench_roles: Sequence[Any],
        *,
        stage_plane: int,
        gold: int,
        current_pop: int,
        max_pop: int,
        main_bond: Optional[str],
        support_bond: Optional[str],
        support_bonds: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        eng = self.policy_engine
        board_resolved = self._resolve_units(board_roles)
        bench_resolved = self._resolve_units(bench_roles)
        all_resolved = board_resolved + bench_resolved
        unique_owned = set(all_resolved)

        eff_main_bond = (
            str(main_bond).strip()
            if main_bond is not None
            else str(getattr(eng, "main_bond", "") or "").strip()
        )
        eff_support_bonds: Set[str] = set()
        if support_bonds is not None:
            eff_support_bonds.update(str(b).strip() for b in support_bonds if str(b).strip())
        elif support_bond is not None:
            if str(support_bond).strip():
                eff_support_bonds.add(str(support_bond).strip())
        else:
            if hasattr(eng, "get_active_support_bonds"):
                eff_support_bonds.update(str(b).strip() for b in (eng.get_active_support_bonds() or ()) if str(b).strip())
            else:
                for b in getattr(eng, "support_bonds", None) or ():
                    if str(b).strip():
                        eff_support_bonds.add(str(b).strip())
                sb_single = str(getattr(eng, "support_bond", "") or "").strip()
                if sb_single:
                    eff_support_bonds.add(sb_single)
        if support_bond and str(support_bond).strip():
            eff_support_bonds.add(str(support_bond).strip())
        eff_support_bonds.discard(eff_main_bond)
        eff_support_bond = next(iter(eff_support_bonds), "")

        # 当前拥有角色的去重羁绊计数
        bond_counts: Dict[str, int] = {}
        for role_std in unique_owned:
            for b in set(self._get_role_bonds(role_std)):
                bond_counts[b] = bond_counts.get(b, 0) + 1

        # 当前缺失职责（主c / 辅助 / 生存）
        missing_types: Set[str] = set()
        if hasattr(eng, "get_missing_lineup_role_types"):
            missing_types = set(eng.get_missing_lineup_role_types(all_resolved))

        field_counts: Dict[str, int] = {}
        for r in board_resolved:
            field_counts[r] = field_counts.get(r, 0) + 1

        total_counts: Dict[str, int] = dict(field_counts)
        for r in bench_resolved:
            total_counts[r] = total_counts.get(r, 0) + 1

        stage_plane_norm = float(np.clip(float(stage_plane) / 3.0, 0.0, 1.0))
        gold_norm = float(np.clip(float(max(0, int(gold))) / 50.0, 0.0, 2.0))
        safe_max_pop = max(1, int(max_pop))
        pop_fill_ratio = float(np.clip(float(max(0, int(current_pop))) / float(safe_max_pop), 0.0, 1.5))

        return {
            "unique_owned": unique_owned,
            "eff_main_bond": eff_main_bond,
            "eff_support_bond": eff_support_bond,
            "eff_support_bonds": eff_support_bonds,
            "bond_counts": bond_counts,
            "missing_types": missing_types,
            "field_counts": field_counts,
            "total_counts": total_counts,
            "stage_plane_norm": stage_plane_norm,
            "gold_norm": gold_norm,
            "pop_fill_ratio": pop_fill_ratio,
        }

    def _extract_one(self, candidate_role: Any, ctx: Dict[str, Any]) -> np.ndarray:
        eng = self.policy_engine
        raw_cand = (
            candidate_role
            if isinstance(candidate_role, str)
            else extract_slot_role_name(candidate_role)
        )
        cand_std = self._resolve_role(candidate_role)

        # 1. 费用与基础分
        cost = float(eng.get_character_cost(cand_std)) if cand_std else 0.0
        cost_norm = float(np.clip(cost / 5.0, 0.0, 1.0))

        base_score = float(getattr(eng, "_char_base_scores", {}).get(cand_std, 100.0)) if cand_std else 0.0
        base_score_norm = float(np.clip(base_score / 100.0, 0.0, 3.0))

        # 2. 站位类型
        pos_type = eng.get_role_position_type(cand_std) if cand_std else "前后排"
        is_front_only = 1.0 if pos_type == "前排" else 0.0
        is_back_only = 1.0 if pos_type == "后排" else 0.0
        is_flex_pos = 1.0 if pos_type == "前后排" else 0.0

        # 3. 职责类型与补缺判断
        cand_role_types = set(eng.get_character_role_types(cand_std)) if cand_std else set()
        is_role_carry = 1.0 if "主c" in cand_role_types else 0.0
        is_role_support = 1.0 if "辅助" in cand_role_types else 0.0
        is_role_sustain = 1.0 if "生存" in cand_role_types else 0.0

        missing_types: Set[str] = ctx["missing_types"]
        fills_missing_carry = 1.0 if ("主c" in missing_types and "主c" in cand_role_types) else 0.0
        fills_missing_support = 1.0 if ("辅助" in missing_types and "辅助" in cand_role_types) else 0.0
        fills_missing_sustain = 1.0 if ("生存" in missing_types and "生存" in cand_role_types) else 0.0
        missing_role_type_ratio = float(len(missing_types)) / 3.0

        # 4. 羁绊归属与陷阱识别
        cand_bonds = self._get_role_bonds(cand_std, raw_name=str(raw_cand or "")) if cand_std else []
        cand_bond_set = set(cand_bonds)
        eff_main = ctx["eff_main_bond"]
        eff_sups: Set[str] = ctx.get("eff_support_bonds") or ({ctx["eff_support_bond"]} if ctx.get("eff_support_bond") else set())

        in_main_bond = 1.0 if (eff_main and eff_main in cand_bond_set) else 0.0
        in_support_bond = 1.0 if bool(eff_sups and (eff_sups & cand_bond_set)) else 0.0
        is_dual_bond_bridge = 1.0 if (in_main_bond > 0.5 and in_support_bond > 0.5) else 0.0
        is_main_bond_carry = 1.0 if self._is_main_bond_carry_for_bond(cand_std, eff_main) else 0.0
        has_trap_bond = 1.0 if any(eng.is_trap_bond(b) for b in cand_bonds) else 0.0

        # 5. 羁绊断点推进
        unique_owned: Set[str] = ctx["unique_owned"]
        bond_counts: Dict[str, int] = ctx["bond_counts"]
        already_unique = bool(cand_std and cand_std in unique_owned)
        triggers_new_breakpoint = 0.0
        best_gap: Optional[int] = None

        for b in cand_bond_set:
            bps = self._bond_breakpoints.get(b)
            if not bps:
                continue
            old_cnt = bond_counts.get(b, 0)
            new_cnt = old_cnt if already_unique else (old_cnt + 1)
            if not already_unique and any(old_cnt < bp <= new_cnt for bp in bps):
                triggers_new_breakpoint = 1.0
            next_bps = [bp for bp in bps if bp >= new_cnt]
            gap = (min(next_bps) - new_cnt) if next_bps else 0
            if best_gap is None or gap < best_gap:
                best_gap = gap

        min_breakpoint_gap_norm = (
            1.0 if best_gap is None else float(np.clip(float(best_gap) / 9.0, 0.0, 1.0))
        )

        # 6. 场上与备战席重复卡 / 升星对子
        on_field_cnt = ctx["field_counts"].get(cand_std, 0) if cand_std else 0
        total_copies = ctx["total_counts"].get(cand_std, 0) if cand_std else 0
        already_on_field = 1.0 if on_field_cnt > 0 else 0.0
        copy_count_norm = float(np.clip(float(total_copies) / 9.0, 0.0, 1.0))
        is_pair_upgrade = 1.0 if (total_copies >= 1 and (total_copies % 3) == 2) else 0.0

        # 7. 官方专题攻略先验匹配（按当前位面匹配前期/中期/最终三阶段阵容 + 量化开局契合度 + 推荐主 C）
        guide_max_jaccard = 0.0
        guide_weighted_support = 0.0
        guide_stage_match = 0.0
        guide_opening_compat = 0.0
        guide_is_recommended_carry = 0.0
        if cand_std and self._guide_index and self._total_guide_weight > 0.0:
            proposed = unique_owned | {cand_std}
            cur_plane = int(ctx.get("stage_plane", 1) or 1)
            cur_env = str(ctx.get("environment", "") or "")
            cur_strats = tuple(ctx.get("strategies", ()) or ())
            cur_items = tuple(ctx.get("items", ()) or ())
            weighted_acc = 0.0
            stage_acc = 0.0
            opening_acc = 0.0
            carry_acc = 0.0
            hit_weight_sum = 0.0
            for rec, g_roles, stage_sets, carries, g_weight in self._guide_index:
                stage_roles = stage_sets.get(cur_plane, g_roles)
                in_final = cand_std in g_roles
                in_stage = cand_std in stage_roles
                if not in_final and not in_stage:
                    continue
                op_compat = rec.compute_opening_compatibility(
                    owned_roles=unique_owned,
                    environment=cur_env,
                    strategies=cur_strats,
                    items=cur_items,
                )
                ref_set = stage_roles if in_stage else g_roles
                union_sz = len(proposed | ref_set)
                jac = (len(proposed & ref_set) / float(union_sz)) if union_sz > 0 else 0.0
                if jac > guide_max_jaccard:
                    guide_max_jaccard = jac
                eff_w = g_weight * (0.5 + op_compat)
                weighted_acc += eff_w * (0.25 + 0.75 * jac)
                if in_stage:
                    stage_acc += eff_w
                opening_acc += g_weight * op_compat
                hit_weight_sum += g_weight
                if cand_std in carries:
                    carry_acc += eff_w
            norm_denom = self._total_guide_weight * 1.5
            guide_weighted_support = float(np.clip(weighted_acc / norm_denom, 0.0, 1.0))
            guide_stage_match = float(np.clip(stage_acc / norm_denom, 0.0, 1.0))
            guide_opening_compat = float(np.clip(opening_acc / hit_weight_sum, 0.0, 1.0)) if hit_weight_sum > 0.0 else 0.0
            guide_is_recommended_carry = float(np.clip(carry_acc / norm_denom, 0.0, 1.0))

        vec = np.array(
            [
                cost_norm,
                base_score_norm,
                is_front_only,
                is_back_only,
                is_flex_pos,
                is_role_carry,
                is_role_support,
                is_role_sustain,
                fills_missing_carry,
                fills_missing_support,
                fills_missing_sustain,
                missing_role_type_ratio,
                in_main_bond,
                in_support_bond,
                is_dual_bond_bridge,
                is_main_bond_carry,
                has_trap_bond,
                triggers_new_breakpoint,
                min_breakpoint_gap_norm,
                already_on_field,
                copy_count_norm,
                is_pair_upgrade,
                guide_max_jaccard,
                guide_weighted_support,
                guide_stage_match,
                guide_opening_compat,
                guide_is_recommended_carry,
                ctx["stage_plane_norm"],
                ctx["gold_norm"],
                ctx["pop_fill_ratio"],
            ],
            dtype=np.float32,
        )
        return np.nan_to_num(vec, nan=0.0, posinf=1.0, neginf=0.0)

    def extract_candidate_features(
        self,
        board_roles: Sequence[Any],
        bench_roles: Sequence[Any],
        candidate_role: Any,
        *,
        stage_plane: int = 1,
        gold: int = 20,
        current_pop: int = 4,
        max_pop: int = 6,
        main_bond: Optional[str] = None,
        support_bond: Optional[str] = None,
        support_bonds: Optional[Sequence[str]] = None,
        environment: str = "",
        strategies: Sequence[str] = (),
        items: Sequence[str] = (),
    ) -> np.ndarray:
        """为单个候选角色提取 1D `np.float32` 特征向量（长度等于 `len(FEATURE_NAMES)`）。"""
        ctx = self._build_lineup_context(
            board_roles,
            bench_roles,
            stage_plane=stage_plane,
            gold=gold,
            current_pop=current_pop,
            max_pop=max_pop,
            main_bond=main_bond,
            support_bond=support_bond,
            support_bonds=support_bonds,
        )
        ctx["stage_plane"] = max(1, min(3, int(stage_plane or 1)))
        ctx["environment"] = str(environment or "").strip()
        ctx["strategies"] = tuple(str(s).strip() for s in (strategies or ()) if str(s).strip())
        ctx["items"] = tuple(str(it).strip() for it in (items or ()) if str(it).strip())
        return self._extract_one(candidate_role, ctx)

    def extract_batch(
        self,
        board_roles: Sequence[Any],
        bench_roles: Sequence[Any],
        candidate_roles: Sequence[Any],
        **kwargs: Any,
    ) -> np.ndarray:
        """批量提取多个候选角色特征矩阵，返回形状 `(N, len(FEATURE_NAMES))` 的 `np.float32`。"""
        candidates = list(candidate_roles or ())
        if not candidates:
            return np.zeros((0, len(FEATURE_NAMES)), dtype=np.float32)

        stage_plane = int(kwargs.get("stage_plane", 1))
        ctx = self._build_lineup_context(
            board_roles,
            bench_roles,
            stage_plane=stage_plane,
            gold=int(kwargs.get("gold", 20)),
            current_pop=int(kwargs.get("current_pop", 4)),
            max_pop=int(kwargs.get("max_pop", 6)),
            main_bond=kwargs.get("main_bond"),
            support_bond=kwargs.get("support_bond"),
            support_bonds=kwargs.get("support_bonds"),
        )
        ctx["stage_plane"] = max(1, min(3, stage_plane))
        ctx["environment"] = str(kwargs.get("environment", "") or "").strip()
        ctx["strategies"] = tuple(str(s).strip() for s in (kwargs.get("strategies") or ()) if str(s).strip())
        ctx["items"] = tuple(str(it).strip() for it in (kwargs.get("items") or ()) if str(it).strip())
        rows = [self._extract_one(cand, ctx) for cand in candidates]
        return np.vstack(rows).astype(np.float32, copy=False)


__all__ = ["FEATURE_NAMES", "LineupFeatureExtractor"]
