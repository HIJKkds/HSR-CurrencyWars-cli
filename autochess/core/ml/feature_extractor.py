# -*- coding: utf-8 -*-
"""core/ml/feature_extractor.py - 候选角色稠密特征工程器 v2.0 (51 维 float32，账号无关，同源复用)。"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from core.decision.mechanics.lineup_commitment import LineupCommitmentManager
from core.decision.rules.synergy_and_role_rules import normalize_name_key
from core.ml.priors_loader import DistilledPriorsStore, get_priors_store, norm_dot
from core.ml.schema import GuideLineupRecord
from core.season.repository import get_data_repository
from core.settings import extract_slot_role_name

_STAGE_RE = re.compile(r"([1-3])\s*[-－—]\s*(\d+)")
_TIER_SCORE_MAP: Dict[str, float] = {"S": 0.90, "A": 0.65, "B": 0.40, "C": 0.15, "TRAP": -0.65}

FEATURE_NAMES: Tuple[str, ...] = (
    # --- 保留的高信噪比核心特征 (29 维) ---
    "cost_norm", "is_role_carry", "is_role_support", "is_role_sustain",
    "fills_missing_carry", "fills_missing_support", "fills_missing_sustain",
    "in_main_bond", "in_support_bond", "is_main_bond_carry", "has_trap_bond",
    "already_on_field", "copy_count_norm", "is_pair_upgrade",
    "guide_weighted_support", "guide_stage_match", "guide_is_recommended_carry",
    "stage_plane_norm", "gold_norm", "pop_fill_ratio",
    "is_locked_primary_carry", "in_locked_guide_final", "in_locked_guide_stage",
    "shares_bond_with_primary_carry", "is_unrelated_external_carry", "board_carry_saturation",
    "global_guide_flex_rate", "is_redundant_bond_filler", "carry_support_cooccur_rate",
    # --- v2.0 新增: 有用羁绊即时激活 (3 维) ---
    "field_triggers_useful_bp", "useful_bp_tier_gain", "has_emblem_for_cand_bond",
    # --- v2.0 新增: 棋盘空间、星级质量与经济约束 (8 维) ---
    "pos_slot_fit", "breaks_interest_tier", "completes_2star", "completes_3star",
    "avg_board_star_norm", "has_2star_frontline", "bench_fill_ratio", "has_free_pop_slot",
    # --- v2.0 新增: 血量与精细回合节奏 (2 维) ---
    "hp_norm", "stage_round_norm",
    # --- v2.0 新增: 普通装备分层 vs 消耗装弹性 (5 维) ---
    "scaling_equip_fit", "rare_mult_equip_fit", "normal_equip_fit",
    "has_wrench_or_reclaim", "has_reforge_furnace",
    # --- v2.0 新增: 词缀 / Boss / 环境统一先验 (4 维) ---
    "affix_mechanic_synergy", "affix_pressure_x_early_power", "boss_counter_fit", "env_strat_partner_affinity",
    # --- v2.2 新增: 账号星魂动态增益、羁绊解耦可行性、白厄禁选、生存/拉条/装备顺位与二位面转阵 (7 维) ---
    "account_power_signal", "bond_viability_score", "is_banned_auto_role",
    "sustain_need_match", "aa_synergy_match", "equip_priority_match", "plane2_hp_pivot_urgency",
)

# 训练期 Modality Dropout 作用列（装备/词缀/Boss/环境上下文缺失时保持推理稳健）
CONTEXT_DROPOUT_FEATURES: Tuple[str, ...] = (
    "scaling_equip_fit", "rare_mult_equip_fit", "normal_equip_fit",
    "has_wrench_or_reclaim", "has_reforge_furnace",
    "affix_mechanic_synergy", "affix_pressure_x_early_power", "boss_counter_fit", "env_strat_partner_affinity",
)
CONTEXT_DROPOUT_INDICES: Tuple[int, ...] = tuple(FEATURE_NAMES.index(f) for f in CONTEXT_DROPOUT_FEATURES)

ECONOMY_ACTIONS: Tuple[str, ...] = (
    "hold_close",
    "buy_exp",
    "refresh_shop",
    "open_shop",
    "buy_card",
)

ECONOMY_FEATURE_NAMES: Tuple[str, ...] = (
    "gold_norm",
    "gold_mod_10_norm",
    "interest_tier_norm",
    "excess_above_interest_norm",
    "can_buy_exp",
    "can_refresh",
    "reroll_cost_norm",
    "free_refresh_avail",
    "hp_norm",
    "hp_danger",
    "hp_critical",
    "stage_plane_norm",
    "stage_round_norm",
    "level_norm",
    "is_boss_or_final",
    "pop_fill_ratio",
    "has_free_pop_slot",
    "bench_fill_ratio",
    "bench_waiting",
    "avg_board_star_norm",
    "carry_star_norm",
    "pair_count_norm",
    "shop_open",
    "round_shop_opened",
    "shop_best_card_score_norm",
    "shop_buyable_good_ratio",
)


def extract_economy_macro_features(
    *,
    gold: int,
    hp: int = 100,
    stage_plane: int = 1,
    stage_code: str = "",
    current_pop: int = 0,
    max_pop: int = 5,
    max_level: int = 10,
    exp_cost: int = 4,
    reroll_cost: int = 2,
    bench_count: int = 0,
    deployable_bench_count: int = 0,
    avg_board_star: float = 1.0,
    primary_carry_star: int = 1,
    pair_count: int = 0,
    is_boss_or_final: bool = False,
    is_encounter: bool = False,
    shop_open: bool = True,
    round_shop_opened: bool = False,
    shop_best_card_margin: float = 0.0,
    shop_buyable_good_count: int = 0,
) -> np.ndarray:
    """Single-source-of-truth 26-dim macro economy feature vector shared by cw_sim and live runtime."""
    g = max(0, int(gold))
    h = max(0, min(100, int(hp)))
    plane = max(1, min(3, int(stage_plane or 1)))
    cur_p = max(0, int(current_pop))
    max_p = max(1, int(max_pop))
    max_lv = max(max_p, int(max_level or 10))
    e_cost = max(0, int(exp_cost))
    r_cost = max(0, int(reroll_cost))

    gold_norm = float(np.clip(g / 50.0, 0.0, 2.0))
    gold_mod_10_norm = float((g % 10) / 9.0)
    interest_tier = min(5, g // 10)
    interest_tier_norm = float(interest_tier / 5.0)
    interest_base = interest_tier * 10
    excess_above_interest_norm = float(np.clip((g - interest_base) / 10.0, 0.0, 1.0))
    can_buy_exp = 1.0 if (g >= e_cost and max_p < max_lv and not is_boss_or_final_stage_code(stage_code)) else 0.0
    can_refresh = 1.0 if g >= r_cost else 0.0
    reroll_cost_norm = float(np.clip(r_cost / 4.0, 0.0, 1.5))
    free_refresh_avail = 1.0 if r_cost == 0 else 0.0

    hp_norm = float(np.clip(h / 100.0, 0.0, 1.0))
    hp_danger = 1.0 if h <= 39 else 0.0
    hp_critical = 1.0 if h <= 20 else 0.0
    stage_plane_norm = float(np.clip(plane / 3.0, 0.0, 1.0))
    stage_round_norm = _parse_stage_round_norm(stage_code, plane)
    level_norm = float(np.clip(max_p / 10.0, 0.0, 1.2))
    boss_flag = 1.0 if is_boss_or_final else (0.5 if is_encounter else 0.0)

    pop_fill_ratio = float(np.clip(cur_p / float(max_p), 0.0, 1.5))
    has_free_pop_slot = 1.0 if cur_p < max_p else 0.0
    bench_fill_ratio = float(np.clip(max(0, int(bench_count)) / 9.0, 0.0, 1.0))
    bench_waiting = 1.0 if (int(deployable_bench_count) > 0 and cur_p >= max_p) else 0.0
    avg_star_n = float(np.clip((float(avg_board_star or 1.0) - 1.0) / 2.0, 0.0, 1.0))
    carry_star_n = float(np.clip((max(1, int(primary_carry_star or 1)) - 1.0) / 2.0, 0.0, 1.0))
    pair_cnt_n = float(np.clip(max(0, int(pair_count)) / 4.0, 0.0, 1.0))

    s_open = 1.0 if shop_open else 0.0
    r_opened = 1.0 if round_shop_opened else 0.0
    best_margin = float(np.clip(float(shop_best_card_margin), -1.0, 1.5)) if shop_open else 0.0
    good_ratio = float(np.clip(max(0, int(shop_buyable_good_count)) / 5.0, 0.0, 1.0)) if shop_open else 0.0

    vec = np.array([
        gold_norm, gold_mod_10_norm, interest_tier_norm, excess_above_interest_norm,
        can_buy_exp, can_refresh, reroll_cost_norm, free_refresh_avail,
        hp_norm, hp_danger, hp_critical, stage_plane_norm, stage_round_norm, level_norm, boss_flag,
        pop_fill_ratio, has_free_pop_slot, bench_fill_ratio, bench_waiting,
        avg_star_n, carry_star_n, pair_cnt_n,
        s_open, r_opened, best_margin, good_ratio,
    ], dtype=np.float32)
    return np.nan_to_num(vec, nan=0.0, posinf=1.0, neginf=-1.0)


def is_boss_or_final_stage_code(stage_code: Any) -> bool:
    s = str(stage_code or "").strip().replace("－", "-").replace("—", "-")
    return s in ("3-7", "3-8")


def _extract_item_names(raw_items: Any) -> List[str]:
    out: List[str] = []
    if not raw_items:
        return out
    for it in raw_items:
        if isinstance(it, str):
            s = it.strip()
        elif isinstance(it, Mapping):
            s = str(it.get("item_name") or it.get("name") or "").strip()
        else:
            s = str(getattr(it, "item_name", getattr(it, "name", "")) or "").strip()
        if s and s.lower() not in ("empty", "none", "null", "空", "未知"):
            out.append(s)
    return out


def _extract_unit_meta(unit: Any) -> Tuple[int, str, List[str]]:
    """从棋盘/备战席单位中提取 (star, zone, equipped_items)，兼容 str/dict/UnitSlot。"""
    if isinstance(unit, str) or unit is None:
        return 1, "", []
    if isinstance(unit, Mapping):
        star = max(1, min(3, int(unit.get("star") or unit.get("star_level") or 1)))
        zone = str(unit.get("zone") or unit.get("row") or unit.get("slot_type") or "").strip().lower()
        items = _extract_item_names(unit.get("items") or unit.get("equipments") or unit.get("equipped_items"))
        return star, zone, items
    star = max(1, min(3, int(getattr(unit, "star", getattr(unit, "star_level", 1)) or 1)))
    zone = str(getattr(unit, "zone", getattr(unit, "row", getattr(unit, "slot_type", ""))) or "").strip().lower()
    raw_eqs = getattr(unit, "items", None) or getattr(unit, "equipments", None) or getattr(unit, "equipped_items", None)
    items = _extract_item_names(raw_eqs)
    return star, zone, items


def _parse_stage_round_norm(stage_code: Any, stage_plane: int) -> float:
    m = _STAGE_RE.search(str(stage_code or "").strip())
    if m:
        p = max(1, min(3, int(m.group(1))))
        r = max(1, min(8, int(m.group(2))))
        return float(np.clip(((p - 1) * 8 + (r - 1)) / 23.0, 0.0, 1.0))
    return float(np.clip((max(1, min(3, int(stage_plane or 1))) - 0.5) / 3.0, 0.0, 1.0))


def _compute_guide_opening_compat(extractor: "LineupFeatureExtractor", ctx: Mapping[str, Any]) -> Dict[int, float]:
    out: Dict[int, float] = {}
    guide_index = getattr(extractor, "_guide_index", ()) or ()
    total_weight = float(getattr(extractor, "_total_guide_weight", 0.0) or 0.0)
    if not guide_index or total_weight <= 0.0:
        return out
    owned = frozenset(ctx.get("unique_owned") or ())
    env = str(ctx.get("environment", "") or "").strip()
    strats = tuple(str(s).strip() for s in (ctx.get("strategies", ()) or ()) if str(s).strip())
    items = tuple(str(it).strip() for it in (ctx.get("items", ()) or ()) if str(it).strip())
    for gi, entry in enumerate(guide_index):
        try:
            out[gi] = float(entry[0].compute_opening_compatibility(owned_roles=owned, environment=env, strategies=strats, items=items))
        except Exception:
            continue
    return out


class LineupFeatureExtractor:
    """将对局上下文与候选角色映射为 `len(FEATURE_NAMES)` 维 `np.float32` 特征向量的提取器。"""

    def __init__(self, policy_engine: Optional[Any] = None, guide_records: Optional[Sequence[Any]] = None,
                 priors: Optional[DistilledPriorsStore] = None) -> None:
        if policy_engine is None:
            from core.decision.currency_war_policy import CurrencyWarPolicyEngine
            policy_engine = CurrencyWarPolicyEngine()
        self.policy_engine = policy_engine
        self.priors: DistilledPriorsStore = priors if priors is not None else get_priors_store()
        repo = get_data_repository(getattr(policy_engine, "data_path", None))
        raw_bonds = repo.get_json("bonds.json", default=[])
        if isinstance(raw_bonds, dict) and "bonds" in raw_bonds:
            raw_bonds = raw_bonds["bonds"]
        bp_map: Dict[str, Tuple[int, ...]] = {}
        for entry in (raw_bonds if isinstance(raw_bonds, list) else ()):
            bname = str(entry.get("name") or "").strip() if isinstance(entry, dict) else ""
            bps = sorted({int(x) for x in (entry.get("breakpoints") or ()) if isinstance(x, (int, float)) and int(x) > 0}) if bname else []
            if bname and bps:
                bp_map[bname] = tuple(bps)
        self._bond_breakpoints = bp_map
        self._known_bond_set: Set[str] = set(bp_map.keys())
        self._guide_index: List[Tuple[GuideLineupRecord, frozenset[str], Dict[int, frozenset[str]], frozenset[str], float]] = []
        self._total_guide_weight: float = 0.0
        self._role_flex_rate: Dict[str, float] = {}
        self._carry_cooccur_rate: Dict[str, Dict[str, float]] = {}
        self._commitment_predicate = LineupCommitmentManager()
        self.set_guide_records(guide_records or ())

    def set_guide_records(self, guide_records: Sequence[Any]) -> None:
        indexed: List[Tuple[GuideLineupRecord, frozenset[str], Dict[int, frozenset[str]], frozenset[str], float]] = []
        total_w = 0.0
        presence: Dict[str, float] = {}
        carry_w: Dict[str, float] = {}
        pair_w: Dict[str, Dict[str, float]] = {}
        for item in guide_records or ():
            rec = item if isinstance(item, GuideLineupRecord) else GuideLineupRecord.from_dict(item)
            resolved = frozenset(r for r in (self._resolve_role(x) for x in rec.roles) if r)
            stage_sets: Dict[int, frozenset[str]] = {}
            for pl in (1, 2, 3):
                sr = frozenset(r for r in (self._resolve_role(x) for x in rec.get_stage_roles(pl)) if r)
                stage_sets[pl] = sr if sr else resolved
            all_ref = resolved or stage_sets.get(3, frozenset())
            if not all_ref:
                continue
            carries = frozenset(r for r in (self._resolve_role(x) for x in rec.main_carries) if r)
            w = max(0.0, float(rec.quality_weight))
            if w <= 0.0:
                continue
            indexed.append((rec, all_ref, stage_sets, carries, w))
            total_w += w
            final_ref = stage_sets.get(3, all_ref) or all_ref
            for r in final_ref:
                presence[r] = presence.get(r, 0.0) + w
            for c in carries:
                carry_w[c] = carry_w.get(c, 0.0) + w
                cmap = pair_w.setdefault(c, {})
                for r in final_ref:
                    if r != c:
                        cmap[r] = cmap.get(r, 0.0) + w
        self._guide_index = indexed
        self._total_guide_weight = total_w
        max_pres = max(presence.values()) if presence else 0.0
        self._role_flex_rate = ({r: float(np.clip(v / max_pres, 0.0, 1.0)) for r, v in presence.items()} if max_pres > 0.0 else {})
        self._carry_cooccur_rate = {
            c: {r: float(np.clip(pw / cw, 0.0, 1.0)) for r, pw in pair_w.get(c, {}).items()}
            for c, cw in carry_w.items() if cw > 0.0
        }

    def _resolve_role(self, unit_or_name: Any) -> str:
        if isinstance(unit_or_name, str):
            raw = unit_or_name
        else:
            raw = extract_slot_role_name(unit_or_name)
            if not raw:
                if isinstance(unit_or_name, Mapping):
                    raw = str(unit_or_name.get("role") or "").strip()
                else:
                    raw = str(getattr(unit_or_name, "role", "") or "").strip()
        clean = norm_dot(raw)
        if not clean or clean.lower() == "empty":
            return ""
        eng = self.policy_engine
        if hasattr(eng, "is_non_character_label") and eng.is_non_character_label(clean):
            return ""
        return norm_dot(eng.resolve_role_name(clean) or clean)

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

    def _prepare_lock_context(self, explicit: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
        if explicit is None:
            state = getattr(getattr(self.policy_engine, "lineup_commitment", None), "state", None)
            if state is None:
                return {"active": False, "lock_bonds": frozenset()}
            primary_raw = str(getattr(state, "locked_primary_carry", "") or "")
            main_bond = str(getattr(state, "locked_main_bond", "") or "")
            final_roles = tuple(getattr(state, "target_core_roles", ()) or ())
            stage_roles = tuple(getattr(state, "stage_roles", ()) or ())
            core_roles = final_roles + stage_roles
        else:
            primary_raw = str(explicit.get("primary_carry") or "")
            main_bond = str(explicit.get("main_bond") or "")
            final_roles = tuple(explicit.get("final_roles") or ())
            stage_roles = tuple(explicit.get("stage_roles") or ())
            core_roles = tuple(explicit.get("core_roles") or ()) or (final_roles + stage_roles)
        primary = self._resolve_role(primary_raw) if str(primary_raw).strip() else ""
        final_names = tuple(r for r in (self._resolve_role(x) for x in final_roles) if r)
        stage_names = tuple(r for r in (self._resolve_role(x) for x in stage_roles) if r)
        core_names = tuple(r for r in (self._resolve_role(x) for x in core_roles) if r)
        primary_bonds = frozenset(self._get_role_bonds(primary)) if primary else frozenset()
        lock_bonds: Set[str] = set(primary_bonds)
        if main_bond:
            lock_bonds.add(main_bond)
        return {
            "active": bool(primary or final_names or stage_names or core_names),
            "primary_carry": primary, "primary_key": normalize_name_key(primary) if primary else "",
            "main_bond": main_bond, "primary_bonds": primary_bonds, "lock_bonds": frozenset(lock_bonds),
            "final_keys": frozenset(normalize_name_key(x) for x in final_names),
            "stage_keys": frozenset(normalize_name_key(x) for x in stage_names),
            "core_roles": core_names,
        }

    def _build_lineup_context(
        self, board_roles: Sequence[Any], bench_roles: Sequence[Any], *, stage_plane: int, stage_code: str,
        gold: int, hp: int, current_pop: int, max_pop: int, main_bond: Optional[str], support_bond: Optional[str],
        support_bonds: Optional[Sequence[str]], environment: str, strategies: Sequence[str],
        items: Sequence[Any], bag_items: Optional[Sequence[Any]], affixes: Sequence[str], bosses: Sequence[str],
    ) -> Dict[str, Any]:
        eng = self.policy_engine
        board_resolved: List[str] = []
        board_stars: List[int] = []
        board_equipped_items: List[str] = []
        front_occ = back_occ = 0
        has_2star_front = 0.0
        for u in board_roles or ():
            r = self._resolve_role(u)
            if not r:
                continue
            board_resolved.append(r)
            star, zone, eqs = _extract_unit_meta(u)
            board_stars.append(star)
            board_equipped_items.extend(eqs)
            if not zone:
                pos_t = eng.get_role_position_type(r) if hasattr(eng, "get_role_position_type") else "前后排"
                zone = "front" if pos_t == "前排" else ("back" if pos_t == "后排" else ("front" if front_occ <= back_occ else "back"))
            if "front" in zone or "前" in zone:
                front_occ += 1
                if star >= 2:
                    has_2star_front = 1.0
            else:
                back_occ += 1

        bench_resolved: List[str] = []
        for u in bench_roles or ():
            r = self._resolve_role(u)
            if r:
                bench_resolved.append(r)

        all_resolved = board_resolved + bench_resolved
        unique_owned = set(all_resolved)
        unique_board = set(board_resolved)
        eff_main_bond = str(main_bond).strip() if main_bond is not None else str(getattr(eng, "main_bond", "") or "").strip()
        eff_sups: Set[str] = set()
        if support_bonds is not None:
            eff_sups.update(str(b).strip() for b in support_bonds if str(b).strip())
        elif support_bond is not None:
            if str(support_bond).strip():
                eff_sups.add(str(support_bond).strip())
        elif hasattr(eng, "get_active_support_bonds"):
            eff_sups.update(str(b).strip() for b in (eng.get_active_support_bonds() or ()) if str(b).strip())
        else:
            eff_sups.update(str(b).strip() for b in (getattr(eng, "support_bonds", None) or ()) if str(b).strip())
            if str(getattr(eng, "support_bond", "") or "").strip():
                eff_sups.add(str(getattr(eng, "support_bond", "")).strip())
        if support_bond and str(support_bond).strip():
            eff_sups.add(str(support_bond).strip())
        eff_sups.discard(eff_main_bond)

        bag_clean = _extract_item_names(bag_items if bag_items is not None else items)
        all_items = tuple(bag_clean + board_equipped_items)
        emblem_bonds = self.priors.extract_emblem_bonds(all_items, known_bonds=self._known_bond_set)

        # 仅按「场上棋子 + 已持有转职星徽」统计即时点亮羁绊计数
        field_bond_counts: Dict[str, int] = {}
        for role_std in unique_board:
            for b in set(self._get_role_bonds(role_std)):
                field_bond_counts[b] = field_bond_counts.get(b, 0) + 1
        for eb in emblem_bonds:
            field_bond_counts[eb] = field_bond_counts.get(eb, 0) + 1

        missing_types: Set[str] = set(eng.get_missing_lineup_role_types(all_resolved)) if hasattr(eng, "get_missing_lineup_role_types") else set()
        field_counts: Dict[str, int] = {}
        for r in board_resolved:
            field_counts[r] = field_counts.get(r, 0) + 1
        total_counts: Dict[str, int] = dict(field_counts)
        for r in bench_resolved:
            total_counts[r] = total_counts.get(r, 0) + 1
        board_carries: List[str] = []
        for role_std in unique_board:
            try:
                if "主c" in (eng.get_character_role_types(role_std) or ()):
                    board_carries.append(role_std)
            except Exception:
                continue

        avg_star = (sum(board_stars) / float(len(board_stars))) if board_stars else 1.0
        eff_plane = max(1, min(3, int(stage_plane or 1)))
        eff_gold = max(0, int(gold))
        eff_hp = max(0, min(100, int(hp if hp is not None else 100)))
        eff_cur_pop = max(0, int(current_pop))
        eff_max_pop = max(1, int(max_pop))

        ctx: Dict[str, Any] = {
            "unique_owned": unique_owned, "unique_board": unique_board,
            "eff_main_bond": eff_main_bond, "eff_support_bonds": eff_sups,
            "field_bond_counts": field_bond_counts, "emblem_bonds": emblem_bonds,
            "missing_types": missing_types, "field_counts": field_counts, "total_counts": total_counts,
            "board_carries": tuple(board_carries), "board_carry_count": len(board_carries),
            "front_occ": front_occ, "back_occ": back_occ,
            "avg_board_star_norm": float(np.clip((avg_star - 1.0) / 2.0, 0.0, 1.0)),
            "has_2star_frontline": has_2star_front,
            "bench_fill_ratio": float(np.clip(len(bench_resolved) / 9.0, 0.0, 1.0)),
            "has_free_pop_slot": 1.0 if eff_cur_pop < eff_max_pop else 0.0,
            "stage_plane": eff_plane, "stage_plane_norm": float(np.clip(eff_plane / 3.0, 0.0, 1.0)),
            "stage_round_norm": _parse_stage_round_norm(stage_code, eff_plane),
            "gold": eff_gold, "gold_norm": float(np.clip(eff_gold / 50.0, 0.0, 2.0)),
            "hp": eff_hp, "hp_norm": float(np.clip(eff_hp / 100.0, 0.0, 1.0)),
            "pop_fill_ratio": float(np.clip(eff_cur_pop / float(eff_max_pop), 0.0, 1.5)),
            "environment": str(environment or "").strip(),
            "strategies": tuple(str(s).strip() for s in (strategies or ()) if str(s).strip()),
            "items": all_items, "bag_items": tuple(bag_clean), "board_items": tuple(board_equipped_items),
            "affixes": tuple(str(a).strip() for a in (affixes or ()) if str(a).strip()),
            "bosses": tuple(str(b).strip() for b in (bosses or ()) if str(b).strip()),
        }
        ctx["guide_opening_compat_by_id"] = _compute_guide_opening_compat(self, ctx)
        return ctx

    def _compute_env_strat_affinity(self, cand_std: str, cand_bonds: Sequence[str], ctx: Mapping[str, Any]) -> float:
        rinfo = self.priors.get_role(cand_std)
        tier_str = str(rinfo.get("community_tier") or "B").strip().upper()
        base = _TIER_SCORE_MAP.get(tier_str, 0.35) * 0.45
        env = str(ctx.get("environment") or "")
        strats = ctx.get("strategies") or ()
        if env or strats:
            blob = env + " " + " ".join(strats)
            for b in cand_bonds:
                if b and b in blob:
                    base += 0.40
                    break
        sba = rinfo.get("special_bond_affinity")
        if isinstance(sba, Mapping) and sba:
            best_sb = max((float(v) for v in sba.values() if isinstance(v, (int, float))), default=0.0)
            base += float(np.clip(best_sb, -0.5, 0.5)) * 0.25
        return float(np.clip(base, -1.0, 1.0))

    def _extract_one(self, candidate_role: Any, ctx: Dict[str, Any]) -> np.ndarray:
        eng = self.policy_engine
        raw_cand = candidate_role if isinstance(candidate_role, str) else extract_slot_role_name(candidate_role)
        cand_std = self._resolve_role(candidate_role)
        cost_val = int(eng.get_character_cost(cand_std)) if cand_std else 0
        cost_norm = float(np.clip(cost_val / 5.0, 0.0, 1.0))

        # 职责与补缺
        cand_role_types = set(eng.get_character_role_types(cand_std)) if cand_std else set()
        is_role_carry = 1.0 if "主c" in cand_role_types else 0.0
        is_role_support = 1.0 if "辅助" in cand_role_types else 0.0
        is_role_sustain = 1.0 if "生存" in cand_role_types else 0.0
        missing_types: Set[str] = ctx["missing_types"]
        fills_missing_carry = 1.0 if ("主c" in missing_types and "主c" in cand_role_types) else 0.0
        fills_missing_support = 1.0 if ("辅助" in missing_types and "辅助" in cand_role_types) else 0.0
        fills_missing_sustain = 1.0 if ("生存" in missing_types and "生存" in cand_role_types) else 0.0

        # 羁绊归属与陷阱识别
        cand_bonds = self._get_role_bonds(cand_std, raw_name=str(raw_cand or "")) if cand_std else []
        cand_bond_set = set(cand_bonds)
        eff_main = ctx["eff_main_bond"]
        eff_sups: Set[str] = ctx["eff_support_bonds"]
        in_main_bond = 1.0 if (eff_main and eff_main in cand_bond_set) else 0.0
        in_support_bond = 1.0 if bool(eff_sups and (eff_sups & cand_bond_set)) else 0.0
        is_main_bond_carry = 1.0 if self._is_main_bond_carry_for_bond(cand_std, eff_main) else 0.0
        has_trap_bond = 1.0 if any(eng.is_trap_bond(b) for b in cand_bonds) else 0.0

        # 升星与重复卡
        on_field_cnt = ctx["field_counts"].get(cand_std, 0) if cand_std else 0
        total_copies = ctx["total_counts"].get(cand_std, 0) if cand_std else 0
        already_on_field = 1.0 if on_field_cnt > 0 else 0.0
        copy_count_norm = float(np.clip(total_copies / 9.0, 0.0, 1.0))
        is_pair_upgrade = 1.0 if (total_copies >= 1 and (total_copies % 3) == 2) else 0.0
        completes_2star = 1.0 if (total_copies == 2) else 0.0
        completes_3star = 1.0 if (7 <= total_copies <= 8) else 0.0

        # 攻略先验匹配（精简去共线）
        guide_weighted_support = guide_stage_match = guide_is_recommended_carry = 0.0
        unique_owned: Set[str] = ctx["unique_owned"]
        cur_plane = int(ctx["stage_plane"])
        if cand_std and self._guide_index and self._total_guide_weight > 0.0:
            proposed = unique_owned | {cand_std}
            compat_by_id = ctx["guide_opening_compat_by_id"]
            weighted_acc = stage_acc = carry_acc = 0.0
            for gi, (_rec, g_roles, stage_sets, carries, g_weight) in enumerate(self._guide_index):
                stage_roles = stage_sets.get(cur_plane, g_roles)
                in_final, in_stage = cand_std in g_roles, cand_std in stage_roles
                if not in_final and not in_stage:
                    continue
                op_compat = float(compat_by_id.get(gi, 0.0))
                ref_set = stage_roles if in_stage else g_roles
                union_sz = len(proposed | ref_set)
                jac = (len(proposed & ref_set) / float(union_sz)) if union_sz > 0 else 0.0
                eff_w = g_weight * (0.5 + op_compat)
                weighted_acc += eff_w * (0.25 + 0.75 * jac)
                if in_stage:
                    stage_acc += eff_w
                if cand_std in carries:
                    carry_acc += eff_w
            norm_denom = self._total_guide_weight * 1.5
            guide_weighted_support = float(np.clip(weighted_acc / norm_denom, 0.0, 1.0))
            guide_stage_match = float(np.clip(stage_acc / norm_denom, 0.0, 1.0))
            guide_is_recommended_carry = float(np.clip(carry_acc / norm_denom, 0.0, 1.0))

        # 锁定一致性
        lock = ctx.get("lock") or {}
        lock_active = bool(lock.get("active"))
        pri = str(lock.get("primary_key") or "")
        cand_key = normalize_name_key(cand_std) if cand_std else ""
        is_locked_primary_carry = 1.0 if (cand_key and pri and cand_key == pri) else 0.0
        in_locked_guide_final = 1.0 if (lock_active and cand_key and cand_key in lock["final_keys"]) else 0.0
        in_locked_guide_stage = 1.0 if (lock_active and cand_key and cand_key in lock["stage_keys"]) else 0.0
        primary_bonds: Set[str] = set(lock.get("primary_bonds") or ())
        shares_bond_with_primary_carry = 1.0 if (
            lock_active and primary_bonds and cand_bond_set and (primary_bonds & cand_bond_set) and not is_locked_primary_carry
        ) else 0.0
        is_unrelated_external_carry = 0.0
        if lock_active and cand_std and "主c" in cand_role_types:
            try:
                is_unrelated_external_carry = 1.0 if self._commitment_predicate.is_unrelated_external_carry(
                    cand_std, is_carry_role=True, role_bonds=cand_bonds, primary_carry_bonds=sorted(primary_bonds),
                    main_bond=str(lock.get("main_bond") or eff_main or ""), core_roles=lock.get("core_roles") or (),
                    primary_carry=str(lock.get("primary_carry") or ""),
                ) else 0.0
            except Exception:
                is_unrelated_external_carry = 0.0
        emblem_bonds_set: Set[str] = set(ctx["emblem_bonds"] or ())
        has_emblem_for_cand_bond = 1.0 if bool(emblem_bonds_set & cand_bond_set) else 0.0
        # 持有某羁绊转职星徽（如梦境交织星徽）且候选卡兼具辅助职能并能凑出该星徽羁绊时，不视为无关外挂主 C
        if is_unrelated_external_carry > 0.5 and has_emblem_for_cand_bond > 0.5 and is_role_support > 0.5:
            is_unrelated_external_carry = 0.0
        board_carry_saturation = float(np.clip(float(ctx["board_carry_count"]) / 3.0, 0.0, 1.0))

        # 有用羁绊即时激活（按场上 + 已持有转职星徽，过滤陷阱与无关杂羁绊）
        useful_bonds: Set[str] = set(eff_sups)
        if eff_main:
            useful_bonds.add(eff_main)
        useful_bonds.update(lock.get("lock_bonds") or ())
        useful_bonds.update(emblem_bonds_set)
        useful_bonds = {b for b in useful_bonds if b and not eng.is_trap_bond(b)}
        already_on_board_unique = bool(cand_std and cand_std in ctx["unique_board"])
        field_bond_counts: Dict[str, int] = ctx["field_bond_counts"]
        field_triggers_useful_bp = 0.0
        useful_bp_tier_gain = 0.0
        if cand_std and not already_on_board_unique:
            for b in cand_bond_set:
                if eng.is_trap_bond(b):
                    continue
                if useful_bonds and b not in useful_bonds:
                    continue
                bps = self._bond_breakpoints.get(b)
                if not bps:
                    continue
                old_c = field_bond_counts.get(b, 0)
                new_c = old_c + 1
                for tidx, bp in enumerate(bps):
                    if old_c < bp <= new_c:
                        field_triggers_useful_bp = 1.0
                        tier_w = (tidx + 1.0) / float(max(1, len(bps)))
                        useful_bp_tier_gain += 0.35 + 0.65 * tier_w
        useful_bp_tier_gain = float(np.clip(useful_bp_tier_gain, 0.0, 1.0))

        # 泛用辅助率与冗余挂件
        global_guide_flex_rate = float(self._role_flex_rate.get(cand_std, 0.0)) if cand_std else 0.0
        is_func_sup = (is_role_support > 0.5) or (is_role_sustain > 0.5)
        is_redundant_bond_filler = 1.0 if (
            cand_std and is_locked_primary_carry < 0.5 and is_main_bond_carry < 0.5
            and not is_func_sup and field_triggers_useful_bp < 0.5
            and cand_std not in unique_owned and (in_main_bond > 0.5 or in_support_bond > 0.5)
            and in_locked_guide_final < 0.5
        ) else 0.0
        carry_support_cooccur_rate = 0.0
        if cand_std and self._carry_cooccur_rate:
            ref_carries: List[str] = [str(lock.get("primary_carry") or "").strip()] if str(lock.get("primary_carry") or "").strip() else []
            for bc in ctx["board_carries"]:
                if bc and bc not in ref_carries:
                    ref_carries.append(bc)
            for rc in ref_carries:
                if rc == cand_std:
                    continue
                carry_support_cooccur_rate = max(carry_support_cooccur_rate, float(self._carry_cooccur_rate.get(rc, {}).get(cand_std, 0.0)))

        # 站位空间适配度 + 利息线约束
        pos_type = eng.get_role_position_type(cand_std) if cand_std else "前后排"
        f_occ, b_occ = int(ctx["front_occ"]), int(ctx["back_occ"])
        if pos_type == "前排":
            pos_slot_fit = float(np.clip(1.0 - max(0, f_occ - 3) * 0.25, 0.1, 1.0))
        elif pos_type == "后排":
            pos_slot_fit = float(np.clip(1.0 - max(0, b_occ - 3) * 0.25, 0.1, 1.0))
        else:
            pos_slot_fit = 0.90 if min(f_occ, b_occ) < 4 else 0.55

        cur_gold = int(ctx["gold"])
        breaks_interest_tier = 1.0 if (cost_val > 0 and cur_gold >= cost_val and min(5, cur_gold // 10) > min(5, (cur_gold - cost_val) // 10)) else 0.0

        # 装备分层 vs 消耗装弹性
        scale_fit, rare_fit, norm_fit, has_wrench, has_reforge = self.priors.compute_equip_signals(
            cand_std, ctx["bag_items"], ctx["board_items"], cur_plane
        )

        # 词缀 / Boss / 环境统一先验
        affix_syn, affix_press = self.priors.compute_affix_signals(cand_std, cand_bonds, pos_type, ctx["affixes"], cur_plane)
        rinfo = self.priors.get_role(cand_std)
        early_pwr = float(rinfo.get("early_tempo_power", 0.50) or 0.50)
        hp_urgency = 1.0 + max(0.0, 0.5 - float(ctx["hp_norm"])) * 1.2
        affix_press_x_early = float(np.clip(affix_press * early_pwr * hp_urgency, 0.0, 1.5))
        boss_fit = self.priors.compute_boss_counter_fit(cand_std, cand_bonds, cand_role_types, ctx["bosses"])
        env_aff = self._compute_env_strat_affinity(cand_std, cand_bonds, ctx)
        acct_prof = ctx.get("account_profile") if ctx.get("account_profile") is not None else getattr(eng, "account_profile", None)
        acct_sig, bv_score, banned_flag, sustain_match, aa_match, eq_match, pivot_urg = self.priors.compute_v22_role_features(
            cand_std, cand_bonds, board_roles=list(ctx.get("unique_board") or ()), bag_items=ctx["bag_items"],
            board_items=ctx["board_items"], stage_plane=cur_plane, hp=int(ctx.get("hp", 100)),
            primary_carry=str((ctx.get("lock") or {}).get("primary_carry") or ""), account_profile=acct_prof,
        )

        vec = np.array([
            cost_norm, is_role_carry, is_role_support, is_role_sustain,
            fills_missing_carry, fills_missing_support, fills_missing_sustain,
            in_main_bond, in_support_bond, is_main_bond_carry, has_trap_bond,
            already_on_field, copy_count_norm, is_pair_upgrade,
            guide_weighted_support, guide_stage_match, guide_is_recommended_carry,
            ctx["stage_plane_norm"], ctx["gold_norm"], ctx["pop_fill_ratio"],
            is_locked_primary_carry, in_locked_guide_final, in_locked_guide_stage,
            shares_bond_with_primary_carry, is_unrelated_external_carry, board_carry_saturation,
            global_guide_flex_rate, is_redundant_bond_filler, carry_support_cooccur_rate,
            field_triggers_useful_bp, useful_bp_tier_gain, has_emblem_for_cand_bond,
            pos_slot_fit, breaks_interest_tier, completes_2star, completes_3star,
            ctx["avg_board_star_norm"], ctx["has_2star_frontline"], ctx["bench_fill_ratio"], ctx["has_free_pop_slot"],
            ctx["hp_norm"], ctx["stage_round_norm"],
            scale_fit, rare_fit, norm_fit, has_wrench, has_reforge,
            affix_syn, affix_press_x_early, boss_fit, env_aff,
            acct_sig, bv_score, banned_flag, sustain_match, aa_match, eq_match, pivot_urg,
        ], dtype=np.float32)
        return np.nan_to_num(vec, nan=0.0, posinf=1.0, neginf=-1.0)

    def extract_candidate_features(
        self, board_roles: Sequence[Any], bench_roles: Sequence[Any], candidate_role: Any, *,
        stage_plane: int = 1, stage_code: str = "", gold: int = 20, hp: int = 100,
        current_pop: int = 4, max_pop: int = 6, main_bond: Optional[str] = None,
        support_bond: Optional[str] = None, support_bonds: Optional[Sequence[str]] = None,
        environment: str = "", strategies: Sequence[str] = (), items: Sequence[Any] = (),
        bag_items: Optional[Sequence[Any]] = None, affixes: Sequence[str] = (),
        bosses: Sequence[str] = (), lock_context: Optional[Mapping[str, Any]] = None,
        account_profile: Optional[Any] = None,
    ) -> np.ndarray:
        ctx = self._build_lineup_context(
            board_roles, bench_roles, stage_plane=stage_plane, stage_code=stage_code,
            gold=gold, hp=hp, current_pop=current_pop, max_pop=max_pop,
            main_bond=main_bond, support_bond=support_bond, support_bonds=support_bonds,
            environment=environment, strategies=strategies, items=items, bag_items=bag_items,
            affixes=affixes, bosses=bosses,
        )
        ctx["lock"] = self._prepare_lock_context(lock_context)
        if account_profile is not None: ctx["account_profile"] = account_profile
        return self._extract_one(candidate_role, ctx)

    def extract_batch(self, board_roles: Sequence[Any], bench_roles: Sequence[Any], candidate_roles: Sequence[Any],
                      **kwargs: Any) -> np.ndarray:
        candidates = list(candidate_roles or ())
        if not candidates:
            return np.zeros((0, len(FEATURE_NAMES)), dtype=np.float32)
        ctx = self._build_lineup_context(
            board_roles, bench_roles,
            stage_plane=int(kwargs.get("stage_plane", 1) or 1),
            stage_code=str(kwargs.get("stage_code", "") or ""),
            gold=int(kwargs.get("gold", 20) if kwargs.get("gold") is not None else 20),
            hp=int(kwargs.get("hp", 100) if kwargs.get("hp") is not None else 100),
            current_pop=int(kwargs.get("current_pop", 4) if kwargs.get("current_pop") is not None else 4),
            max_pop=int(kwargs.get("max_pop", 6) if kwargs.get("max_pop") is not None else 6),
            main_bond=kwargs.get("main_bond"), support_bond=kwargs.get("support_bond"),
            support_bonds=kwargs.get("support_bonds"),
            environment=str(kwargs.get("environment", "") or ""),
            strategies=kwargs.get("strategies") or (), items=kwargs.get("items") or (),
            bag_items=kwargs.get("bag_items"), affixes=kwargs.get("affixes") or (),
            bosses=kwargs.get("bosses") or (),
        )
        ctx["lock"] = self._prepare_lock_context(kwargs.get("lock_context"))
        if "account_profile" in kwargs: ctx["account_profile"] = kwargs.get("account_profile")
        return np.vstack([self._extract_one(cand, ctx) for cand in candidates]).astype(np.float32, copy=False)


__all__ = [
    "FEATURE_NAMES",
    "CONTEXT_DROPOUT_FEATURES",
    "CONTEXT_DROPOUT_INDICES",
    "ECONOMY_ACTIONS",
    "ECONOMY_FEATURE_NAMES",
    "extract_economy_macro_features",
    "LineupFeatureExtractor",
]
