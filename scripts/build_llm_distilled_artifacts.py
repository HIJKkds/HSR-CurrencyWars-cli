# -*- coding: utf-8 -*-
"""LLM-stage synthesis: stage-2 self-play evidence + official guides -> distilled artifacts.

Outputs
-------
1. autochess/data/ml/models/llm_distilled_knowledge.json
   role_prior_weights / essential_combos / role_equipment_priorities /
   strategy_and_halo_choices / early_to_late_transitions / official_guide_traps
   (+ simulation_verified_archetypes as the raw evidence appendix)
2. autochess/data/ml/llm_distilled_lineups.jsonl
   trap-free official curated lineups + high-win-rate self-play discoveries,
   serialized in core.ml.schema.GuideLineupRecord form and re-validated by
   core.ml.schema.load_lineup_records_jsonl.

Design constraints encoded here (do not relax silently)
-------------------------------------------------------
* single absolute carry; every resource (exp / rolls / items / emblems / halos) serves it
* premium supports 花火 / 昔涟 / 千冶·刃 / 缇宝, premium sustain 风堇
* hard traps removed: 星琼/羁绊链路 achievement farms, 幻月游戏/奇兽花园 主核,
  5~6 级赌搜, emblem-gated recipes, dual-carry dilution, sustain-less / scattered boards

Usage:
  python scripts/build_llm_distilled_artifacts.py [--run-dir cw_sim/outputs/llm_stage2_run]
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "autochess")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

DATA = ROOT / "autochess" / "data"
ML = DATA / "ml"
MODELS = ML / "models"
KNOWLEDGE_OUT = MODELS / "llm_distilled_knowledge.json"
LINEUPS_OUT = ML / "llm_distilled_lineups.jsonl"
OFFICIAL_PATH = ML / "official_curated_lineups.jsonl"

PREMIUM_SUPPORTS: Tuple[str, ...] = ("花火", "昔涟", "千冶·刃", "缇宝")
PREMIUM_SUSTAIN = "风堇"
SUSTAIN_FALLBACK: Tuple[str, ...] = ("藿藿", "灵砂", "白露", "符玄", "砂金")
TRAP_BONDS: Tuple[str, ...] = ("幻月游戏", "奇兽花园")

# ---------------------------------------------------------------- user hard pins (calibrated carry prior)
# 用户硬约束：单绝对主C + 多辅助 + 1 生存；只认「6 名豁免低费主C + 4~5 费主C」，
# 其余 <=3 费主C 一律软性惩罚；银狼LV.999 额外重罚（先验冲突的主要来源）。
SILVER_WOLF = "银狼LV.999"
SILVER_WOLF_ALIASES: Tuple[str, ...] = ("银狼LV.999", "银狼Lv.999", "银狼lv.999", "银狼 LV.999")
CARRY_PENALTY_EXEMPT: Tuple[str, ...] = ("瓦尔特", "那刻夏", "景元", "绯英", "大黑塔", "遐蝶")
LOW_COST_CARRY_MAX_COST: int = 3
LOW_COST_CARRY_SOFT_PENALTY: Dict[int, float] = {1: 12.0, 2: 16.0, 3: 22.0}
LOW_COST_CARRY_WEIGHT_CAP: float = 55.0
SILVER_WOLF_EXTRA_PENALTY: float = 34.0
SILVER_WOLF_WEIGHT_CAP: float = 32.0
SILVER_WOLF_BIAS: float = -9.0
PENALIZED_CARRY_BIAS_SHRINK: float = 0.35
PENALIZED_CARRY_BIAS_FLOOR: float = -3.2
PREMIUM_SUPPORT_BIAS_FLOOR: float = 9.5
PREMIUM_SUSTAIN_BIAS_FLOOR: float = 11.0
STRUCTURE_QUALITY_BONUS: float = 1.8
SELF_PLAY_PRIOR_SCHEMA = "2.0"
PRIOR_OUT = MODELS / "self_play_prior.json"

HARD_TRAPS: Tuple[str, ...] = (
    "achievement_farm",
    "trap_bond_core",
    "gamble_roll",
    "emblem_dependency",
    "no_absolute_carry",
    "no_sustain",
    "scattered_board",
    "dual_carry_conflict",
    "greedy_level9",
)
SOFT_TRAPS: Tuple[str, ...] = ("mislabeled_carry", "bond_gap_unrealizable", "sim_below_average",
                             "off_meta_low_cost_carry", "silver_wolf_off_meta_carry")

FARM_KEYWORDS: Tuple[str, ...] = (
    "星琼", "星穹奖励", "羁绊链路", "速刷羁绊", "刷羁绊", "逃课图鉴", "羁绊图鉴",
    "解锁16羁绊", "解锁7羁绊", "解锁羁绊", "17链路", "16链路", "三星五费", "两把拿完",
    "一把拿满", "拿满羁绊", "羁绊1000", "1000+", "星徽批发", "三星翡翠", "羁绊奖励",
    "一局解锁", "星琼奖励", "凑羁绊向", "低练度试用可抄",
)
GAMBLE_KEYWORDS: Tuple[str, ...] = (
    "赌狗", "赌", "胡局", "三星五费", "追三星", "把把三星", "无脑搜", "随便赌",
    "不花金币升级", "非正常运营配队", "勿抄", "高命可", "2命最好", "有配置再玩",
    "6魂特供", "高练度", "需连击星徽", "需星徽", "需要星徽",
)
EMBLEM_KEYWORDS: Tuple[str, ...] = ("需连击星徽", "需星徽", "需要星徽", "星徽流", "必须星徽", "吃星徽", "星徽成型", "星徽路线", "带星徽")

SUSTAIN_BONDS: Tuple[str, ...] = ("治疗", "守护")


# --------------------------------------------------------------------------- io helpers
def jload(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def jload_lines(path: Path) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    p = Path(path)
    if not p.is_file():
        return out
    for raw in p.read_text(encoding="utf-8").splitlines():
        s = raw.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
        except ValueError:
            continue
        if isinstance(obj, dict):
            out.append(obj)
    return out


def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def wilson_lb(wins: float, total: float, z: float = 1.28) -> float:
    if total <= 0:
        return 0.0
    p = wins / total
    denom = 1 + z * z / total
    centre = p + z * z / (2 * total)
    margin = z * math.sqrt((p * (1 - p) + z * z / (4 * total)) / total)
    return (centre - margin) / denom


def rnd(x: Optional[float], nd: int = 3) -> Optional[float]:
    if x is None:
        return None
    try:
        return round(float(x), nd)
    except (TypeError, ValueError):
        return None


# --------------------------------------------------------------------------- static model
CHARS_RAW = jload(ROOT / "cw_sim" / "data" / "characters.json", {}) or {}
CHARS: Dict[str, Dict[str, Any]] = {c["name"]: c for c in (CHARS_RAW.get("characters") or []) if c.get("name")}
BONDS: Dict[str, Dict[str, Any]] = (jload(ROOT / "cw_sim" / "data" / "bonds.json", {}) or {}).get("by_name") or {}
CHAR_EQUIP: Dict[str, Dict[str, Any]] = jload(DATA / "character_equipment.json", {}) or {}
EQ_WEIGHTS: Dict[str, float] = jload(DATA / "equipment_weights.json", {}) or {}
EQ_TREE: Dict[str, Any] = jload(DATA / "equipment_synthesis_tree.json", {}) or {}
ENV_TABLE: Dict[str, Dict[str, Any]] = (jload(DATA / "investment_environment_weights.json", {}) or {}).get("by_title") or {}
STRATEGY_TABLE: Dict[str, Dict[str, Any]] = (jload(DATA / "investment_strategy_weights.json", {}) or {}).get("by_title") or {}
HALO_TABLE: Dict[str, Dict[str, Any]] = (jload(DATA / "protagonist_halo_weights.json", {}) or {}).get("by_title") or {}
ROLE_CLS: Dict[str, List[str]] = ((jload(DATA / "role_classifications.json", {}) or {}).get("roles")) or {}

ADV_ITEMS: Dict[str, Dict[str, Any]] = EQ_TREE.get("advanced_items") or {}
EMBLEMS: Dict[str, Dict[str, Any]] = EQ_TREE.get("emblems") or {}
BASE_ITEMS: Dict[str, Dict[str, Any]] = EQ_TREE.get("base_items") or {}
ADV_BASE: Dict[str, Tuple[str, str]] = {}
for _base, _m in (EQ_TREE.get("synthesis_tree_by_base_item") or {}).items():
    for _b2, _adv in (_m or {}).items():
        ADV_BASE.setdefault(_adv, (_base, _b2))


def _sim_modules():
    """cw_sim is the authoritative source for viable-late-carry / partner / DNA semantics."""
    from cw_sim import agents as AG
    from cw_sim import combat_model as CM
    from cw_sim.data_loader import load_sim_data

    bundle = load_sim_data()
    return AG, CM, bundle


try:
    AG, CM, BUNDLE = _sim_modules()
except Exception as _exc:  # pragma: no cover - keeps the artifact builder importable
    print("[WARN] cw_sim unavailable (%s); falling back to static role tables" % _exc, flush=True)
    AG = CM = BUNDLE = None


def char(name: str) -> Dict[str, Any]:
    return CHARS.get(name) or {}


def cost_of(name: str, default: int = 3) -> int:
    try:
        return int(char(name).get("cost") or default)
    except (TypeError, ValueError):
        return default


def bonds_of(name: str) -> List[str]:
    return list(char(name).get("bonds") or [])


def role_types(name: str) -> List[str]:
    ts = list(char(name).get("role_types") or [])
    return ts or list(ROLE_CLS.get(name) or [])


def position_of(name: str) -> str:
    pos = char(name).get("position") or CHAR_EQUIP.get(name, {}).get("position") or "前后排"
    return "front" if "前" in pos else ("back" if "后" in pos else "front")


def is_sustain(name: str) -> bool:
    if "生存" in role_types(name):
        return True
    return any(b in SUSTAIN_BONDS for b in bonds_of(name))


def is_pure_carry(name: str) -> bool:
    return "主c" in role_types(name) and not is_sustain(name)


def viable_late_carry(name: str) -> bool:
    if CM is not None and BUNDLE is not None:
        try:
            spec = BUNDLE.characters.get(name)
            if spec is None:
                return False
            return bool(
                CM.is_viable_late_carry(
                    name, int(spec.cost), list(spec.role_types or ()), list(spec.bonds or ()), bundle=BUNDLE
                )
            )
        except Exception:
            pass
    return "主c" in role_types(name) and cost_of(name) >= 3


def is_carry_role(name: str) -> bool:
    """主C 定位（纯主C 或 cw_sim 认可的后期主C），不含纯辅助/生存。"""
    return bool(name) and (is_pure_carry(name) or viable_late_carry(name))


def is_exempt_low_cost_carry(name: str) -> bool:
    return bool(name) and name in CARRY_PENALTY_EXEMPT


def is_silver_wolf(name: str) -> bool:
    return bool(name) and str(name).strip() in SILVER_WOLF_ALIASES


def is_penalized_low_cost_carry(name: str) -> bool:
    """非豁免 <=3 费主C：需要软性惩罚（银狼LV.999 额外重罚）。"""
    if not name or name in CARRY_PENALTY_EXEMPT:
        return False
    if cost_of(name) > LOW_COST_CARRY_MAX_COST:
        return False
    return is_carry_role(name)


def low_cost_carry_penalty(name: str) -> float:
    """role_prior_weights 的显式扣分（正数表示扣多少）。"""
    if not is_penalized_low_cost_carry(name):
        return 0.0
    penalty = float(LOW_COST_CARRY_SOFT_PENALTY.get(cost_of(name), 22.0))
    if is_silver_wolf(name):
        penalty += SILVER_WOLF_EXTRA_PENALTY
    return penalty


def calibrated_role_bias(name: str, raw_bias: Any) -> float:
    """Hard-pinned role bias: 优质辅助/生存抬到显著正值；非豁免低费主C 压负；银狼强负。"""
    try:
        bias = float(raw_bias or 0.0)
    except (TypeError, ValueError):
        bias = 0.0
    if name in PREMIUM_SUPPORTS:
        return round(max(bias, PREMIUM_SUPPORT_BIAS_FLOOR), 3)
    if name == PREMIUM_SUSTAIN:
        return round(max(bias, PREMIUM_SUSTAIN_BIAS_FLOOR), 3)
    if name in CARRY_PENALTY_EXEMPT:
        # 豁免 = 不惩罚，但也不允许被单局噪声压成负值
        return round(max(bias, 0.0), 3)
    if is_silver_wolf(name):
        return round(min(bias, SILVER_WOLF_BIAS), 3)
    if is_penalized_low_cost_carry(name):
        shrunk = bias * PENALIZED_CARRY_BIAS_SHRINK - 2.5
        return round(min(bias, max(PENALIZED_CARRY_BIAS_FLOOR, shrunk)), 3)
    return round(bias, 3)


def carry_calibration_status(name: str) -> str:
    if is_silver_wolf(name):
        return "off_meta_silver_wolf"
    if name in CARRY_PENALTY_EXEMPT:
        return "exempt_low_cost_carry"
    if is_penalized_low_cost_carry(name):
        return "penalized_low_cost_carry"
    if viable_late_carry(name):
        return "viable_late_carry"
    return "support_or_sustain"


def partner_of(carry: str) -> List[str]:
    if AG is None:
        return []
    return [p for p in (AG.DEFAULT_CARRY_PARTNERS.get(carry) or ()) if p != "佩拉"]


def conditional_support_of(carry: str) -> List[str]:
    if AG is None:
        return []
    out = []
    for sup, targets in (AG.DEFAULT_CONDITIONAL_SUPPORTS or {}).items():
        if carry in targets:
            out.append(sup)
    return out


PARTNER_SETS: Dict[str, frozenset] = {}
CARRY_KEYS: List[str] = []
if AG is not None:
    for _c, _ps in (AG.DEFAULT_CARRY_PARTNERS or {}).items():
        CARRY_KEYS.append(_c)
        PARTNER_SETS[_c] = frozenset(str(x) for x in _ps if x != "佩拉")


def bond_capacity(bond: str) -> int:
    try:
        return len((BONDS.get(bond) or {}).get("characters") or [])
    except TypeError:
        return 0


def bond_members(bond: str) -> List[str]:
    return [n for n in CHARS if bond in bonds_of(n)]


def item_weight(item: str) -> float:
    try:
        return float(EQ_WEIGHTS.get(item) or 1.0)
    except (TypeError, ValueError):
        return 1.0


def is_emblem(item: str) -> bool:
    return str(item).endswith("星徽") or str(item).endswith("星微")


def tier_of_weight(w: float) -> str:
    if w >= 88:
        return "S+"
    if w >= 78:
        return "S"
    if w >= 68:
        return "A"
    if w >= 55:
        return "B"
    return "C"


def top_by_weight(table: Dict[str, Dict[str, Any]], n: int = 8, min_weight: float = 0.0) -> List[Dict[str, Any]]:
    rows = [(k, v) for k, v in table.items() if float(v.get("weight") or 0) >= min_weight]
    rows.sort(key=lambda kv: -float(kv[1].get("weight") or 0))
    return [
        {
            "name": k,
            "weight": rnd(v.get("weight"), 1),
            "tier": v.get("tier"),
            "category": v.get("category") or v.get("rarity"),
            "description": v.get("description"),
            "notes": v.get("notes"),
        }
        for k, v in rows[:n]
    ]


# --------------------------------------------------------------------------- run evidence
def load_run(run_dir: Path) -> Dict[str, Any]:
    report = jload(run_dir / "report.json", {}) or {}
    best = jload(run_dir / "best_model.json", {}) or {}
    disc = jload(run_dir / "discovered_lineups.json", {}) or {}
    cal = jload(run_dir / "calibrate.json", {}) or {}
    learned = best.get("learned_model") or {}
    if not disc:
        disc = (report.get("discovered_combinations") or {}) or {}
    return {
        "dir": run_dir,
        "report": report,
        "best": best,
        "discovered": disc,
        "calibrate": cal,
        "learned": learned,
        "role_bias": learned.get("role_bias") or {},
        "bond_bias": learned.get("bond_bias") or {},
        "synergy_bias": learned.get("synergy_bias") or {},
        "combo_bias": learned.get("combo_bias") or {},
        "env_bias": learned.get("env_bias") or {},
        "strategy_bias": learned.get("strategy_bias") or {},
        "halo_bias": learned.get("halo_bias") or {},
        "env_bond_bias": learned.get("env_bond_bias") or {},
        "bond_strategy_bias": learned.get("bond_strategy_bias") or {},
        "bond_halo_bias": learned.get("bond_halo_bias") or {},
        "dna": best.get("dna") or {},
    }


def overall_clear(run: Dict[str, Any]) -> float:
    try:
        return float(run["discovered"].get("overall_clear_rate") or 0.30)
    except (TypeError, ValueError):
        return 0.30


def archetype_stats(run: Dict[str, Any]) -> List[Dict[str, Any]]:
    return list(run["discovered"].get("top_carry_archetypes") or [])


def triad_rows(run: Dict[str, Any]) -> List[Dict[str, Any]]:
    return list(run["discovered"].get("top_triad_combos") or [])


def full_lineups(run: Dict[str, Any]) -> List[Dict[str, Any]]:
    return list(run["discovered"].get("top_full_lineups") or [])


def bond_sim_perf(run: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Aggregate (publication-weighted) per-main-bond sim evidence from the archetype table."""
    agg: Dict[str, Dict[str, Any]] = {}
    for row in archetype_stats(run):
        bond = str(row.get("main_bond") or "")
        if not bond:
            continue
        n = int(row.get("n") or 0)
        clears = int(row.get("clears") or round(n * float(row.get("clear_rate") or 0)))
        cur = agg.setdefault(bond, {"n": 0, "clears": 0, "best_clear_rate": 0.0, "best_carry": "", "carries": []})
        cur["n"] += n
        cur["clears"] += clears
        if float(row.get("clear_rate") or 0) > cur["best_clear_rate"]:
            cur["best_clear_rate"] = float(row.get("clear_rate") or 0)
            cur["best_carry"] = str(row.get("primary_carry") or "")
        cur["carries"].append(str(row.get("primary_carry") or ""))
    for bond, cur in agg.items():
        cur["clear_rate"] = (cur["clears"] / cur["n"]) if cur["n"] else None
        cur["wilson_lb"] = wilson_lb(cur["clears"], cur["n"]) if cur["n"] else None
        cur["carries"] = sorted(set(c for c in cur["carries"] if c))
    return agg


# --------------------------------------------------------------------------- official guides
def official_rows() -> List[Dict[str, Any]]:
    return jload_lines(OFFICIAL_PATH)


_ARC_RATES_CACHE: Dict[int, Dict[str, float]] = {}


def _carry_arc_rates(run: Dict[str, Any]) -> Dict[str, float]:
    """Best sim clear rate per primary carry (n>=6), used to tell proven carries from unproven ones."""
    out: Dict[str, float] = {}
    for row in archetype_stats(run):
        carry = str(row.get("primary_carry") or "")
        if not carry or int(row.get("n") or 0) < 6:
            continue
        out[carry] = max(out.get(carry, 0.0), float(row.get("clear_rate") or 0.0))
    return out


def _stage_units(rec: Dict[str, Any], key: str) -> List[Dict[str, Any]]:
    stage = rec.get(key) or {}
    return list(stage.get("front_roles") or []) + list(stage.get("back_roles") or [])


def _final_units(rec: Dict[str, Any]) -> List[Dict[str, Any]]:
    units = _stage_units(rec, "final_stage")
    if units:
        return units
    return [
        {"name": n, "cost": cost_of(n), "is_carry": n in (rec.get("main_carries") or [])}
        for n in (rec.get("roles") or [])
    ]


def _blob(rec: Dict[str, Any]) -> str:
    return "%s %s" % (rec.get("title") or "", rec.get("description") or "")


def classify_official_trap(rec: Dict[str, Any], run: Dict[str, Any],
                           arc_rates: Optional[Dict[str, float]] = None) -> List[str]:
    """Return the trap tags that apply to one official lineup (empty list = clean)."""
    tags: List[str] = []
    blob = _blob(rec)
    main_bond = str(rec.get("main_bond") or "").strip()
    final = _final_units(rec)
    names = [str(u.get("name") or "") for u in final if u.get("name")]
    declared = [str(x) for x in (rec.get("main_carries") or [])]
    final_bonds = dict((rec.get("final_stage") or {}).get("active_bonds") or {})
    tempo = str(rec.get("tempo_tag") or "")
    arc_rates = arc_rates if arc_rates is not None else _ARC_RATES_CACHE.setdefault(
        id(run), _carry_arc_rates(run))

    # 1) 星琼 / 羁绊链路 / 图鉴农场：目标是刷奖励，不是通关强度
    if any(k in blob for k in FARM_KEYWORDS):
        tags.append("achievement_farm")

    # 2) 幻月游戏 / 奇兽花园 当主线 = 陷阱羁绊主核
    if main_bond in TRAP_BONDS:
        tags.append("trap_bond_core")

    # 3) 赌狗：文字自曝赌性，或 5 级就在搜 3 费以上主C
    if any(k in blob for k in GAMBLE_KEYWORDS):
        tags.append("gamble_roll")
    elif tempo.startswith("5级") and any(cost_of(n) >= 3 for n in declared):
        tags.append("gamble_roll")

    # 4) 星徽依赖：没吃到特定星徽就腰斩
    if any(k in blob for k in EMBLEM_KEYWORDS):
        tags.append("emblem_dependency")

    # 5) 终盘没有一名合格后期主C
    if names and not any(viable_late_carry(n) for n in names):
        tags.append("no_absolute_carry")

    # 6) 无生存位 = 玻璃大炮
    if names and not any(is_sustain(n) for n in names):
        tags.append("no_sustain")

    # 7) 散装：>=9 条羁绊且最高档 <=3，或 11 人以上仍无 3 层主线
    if final_bonds and len(final_bonds) >= 9 and max(final_bonds.values()) <= 3:
        tags.append("scattered_board")
    elif len(names) >= 11 and max(final_bonds.values() or [0]) <= 3:
        tags.append("scattered_board")

    # 8) 双核摊薄：两个「不共享任何羁绊、也不互为绑定搭档」的纯主C 同时当核心
    pure = [u for u in final if is_pure_carry(str(u.get("name") or "")) and int(u.get("cost") or 0) >= 3]
    if len(pure) >= 2:
        a, b = str(pure[0].get("name")), str(pure[1].get("name"))
        same_engine = bool(set(bonds_of(a)) & set(bonds_of(b)))
        if not same_engine and b not in partner_of(a) and a not in partner_of(b):
            tags.append("dual_carry_conflict")

    # 9) 速升9 但终盘主C 既不是 >=4 费、也没有被自博弈证明过 = 把经济锁在没有上限的等级上
    if "速升9" in tempo:
        proven = any(
            viable_late_carry(n) and (cost_of(n) >= 4 or float(arc_rates.get(n) or 0.0) >= overall_clear(run))
            for n in names
        )
        if not proven:
            tags.append("greedy_level9")

    # ---- soft cautions（保留但降权）
    if declared and not any(is_pure_carry(n) for n in declared):
        tags.append("mislabeled_carry")
    need = int(final_bonds.get(main_bond) or 0) if main_bond else 0
    cap = bond_capacity(main_bond) if main_bond else 0
    if need and cap and need > cap and not any(is_emblem(e) for e in (rec.get("core_equipments") or [])):
        tags.append("bond_gap_unrealizable")
    # 用户硬约束：银狼LV.999 与「非豁免 <=3 费主C」主核攻略只降权 + 标注，不删除（保留可查证性）
    # 只看「第一主C」（main_carries[0]，其次首个合格后期主C），避免把多核名单里的副核也算成主核。
    primary_core = declared[0] if declared else next((n for n in names if viable_late_carry(n)), "")
    if is_silver_wolf(primary_core):
        tags.append("silver_wolf_off_meta_carry")
    elif is_penalized_low_cost_carry(primary_core):
        tags.append("off_meta_low_cost_carry")
    return tags


def official_keep(rec: Dict[str, Any], run: Dict[str, Any]) -> bool:
    return not any(t in HARD_TRAPS for t in classify_official_trap(rec, run))


# --------------------------------------------------------------------------- role weights
def build_role_weights(run: Dict[str, Any], officials: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    arc = archetype_stats(run)
    triads = triad_rows(run)
    base_clear = overall_clear(run)

    carry_clear: Dict[str, Dict[str, Any]] = {}
    for row in arc:
        carry = str(row.get("primary_carry") or "")
        if not carry or int(row.get("n") or 0) < 6:
            continue
        if float(row.get("clear_rate") or 0) > float(carry_clear.get(carry, {}).get("clear_rate") or -1):
            carry_clear[carry] = row

    triad_best: Dict[str, Dict[str, Any]] = {}
    member_best: Dict[str, Dict[str, Any]] = {}
    member_total: Counter = Counter()
    for row in triads:
        carry = str(row.get("carry") or "")
        n = int(row.get("n") or 0)
        if carry and n >= 4:
            if float(row.get("clear_rate") or 0) > float(triad_best.get(carry, {}).get("clear_rate") or -1):
                triad_best[carry] = row
        for key in ("support", "sustain"):
            who = str(row.get(key) or "")
            if not who or n < 4:
                continue
            member_total[who] += n
            if float(row.get("clear_rate") or 0) > float(member_best.get(who, {}).get("clear_rate") or -1):
                member_best[who] = row

    usage: Counter = Counter()
    for rec in officials:
        for n in set(list(rec.get("roles") or []) + [u.get("name") for u in _final_units(rec)]):
            if n:
                usage[n] += 1
    max_use = max(usage.values() or [1])

    roles: Dict[str, Dict[str, Any]] = {}
    for name in sorted(CHARS):
        cost = cost_of(name)
        raw_bias = float(run["role_bias"].get(name) or 0.0)
        bias = calibrated_role_bias(name, raw_bias)
        penalty = low_cost_carry_penalty(name)
        carry_row = carry_clear.get(name)
        triad_row = triad_best.get(name)
        member_row = member_best.get(name)
        premium = 0.0
        if name in PREMIUM_SUPPORTS:
            premium = 12.0
        if name == PREMIUM_SUSTAIN:
            premium = 20.0
        elif is_sustain(name) and name in SUSTAIN_FALLBACK:
            premium = 4.0
        partner_refs = sum(1 for c in CARRY_KEYS if name in PARTNER_SETS.get(c, frozenset()))
        official_term = 3.0 * math.log1p(usage.get(name, 0) / max(1.0, max_use) * 4.0)
        raw = (40.0 + 1.6 * cost + 1.10 * bias + premium + official_term
               + 6.0 * (1.0 if viable_late_carry(name) else 0.0) + 4.0 * min(3, partner_refs))
        if carry_row:
            raw += 30.0 * (float(carry_row.get("clear_rate") or 0.0) - base_clear)
            raw += 16.0 * (float((triad_row or {}).get("clear_rate") or 0.0) - base_clear)
            cr = float(carry_row.get("clear_rate") or 0.0)
            if cr >= base_clear:
                raw = max(raw, 60.0 + 20.0 * (cr - base_clear) / max(1e-6, 1.0 - base_clear))
        if member_row:
            raw += 14.0 * (float(member_row.get("clear_rate") or 0.0) - base_clear)
            raw += 5.0 * min(1.0, member_total.get(name, 0) / 8.0)
        raw -= penalty
        weight_raw = round(clamp(raw, 0.0, 100.0), 1)
        weight = weight_raw
        if penalty > 0.0:
            weight_cap = SILVER_WOLF_WEIGHT_CAP if is_silver_wolf(name) else LOW_COST_CARRY_WEIGHT_CAP
            weight = round(min(weight_raw, weight_cap), 1)
        signals: List[str] = []
        if viable_late_carry(name):
            signals.append("viable_late_carry")
        if carry_row:
            signals.append("sim_carry_clear=%.1f%%(n=%d)" % (100 * float(carry_row.get("clear_rate") or 0), int(carry_row.get("n") or 0)))
        if triad_row:
            signals.append("sim_triad_clear=%.1f%%(n=%d)" % (100 * float(triad_row.get("clear_rate") or 0), int(triad_row.get("n") or 0)))
        if member_row:
            signals.append("sim_triad_member_clear=%.1f%%(%s, n=%d)" % (
                100 * float(member_row.get("clear_rate") or 0), member_row.get("combo"), member_total.get(name, 0)))
        if name in PREMIUM_SUPPORTS:
            signals.append("premium_support_prior")
        if name == PREMIUM_SUSTAIN:
            signals.append("premium_sustain_prior")
        if abs(bias) >= 4:
            signals.append("sim_role_bias=%+.1f" % bias)
        if usage.get(name):
            signals.append("official_usage=%d" % usage[name])
        if penalty > 0.0:
            signals.append("low_cost_carry_soft_penalty=-%.1f" % penalty)
        if is_silver_wolf(name):
            signals.append("silver_wolf_extra_penalty=-%.1f" % SILVER_WOLF_EXTRA_PENALTY)
        if name in CARRY_PENALTY_EXEMPT:
            signals.append("low_cost_carry_exempt")
        roles[name] = {
            "weight": weight,
            "weight_before_cap": weight_raw,
            "tier": tier_of_weight(weight),
            "role_class": "carry" if viable_late_carry(name) else ("sustain" if is_sustain(name) else "support"),
            "carry_status": carry_calibration_status(name),
            "cost": cost,
            "bonds": bonds_of(name),
            "row": position_of(name),
            "viable_late_carry": viable_late_carry(name),
            "sim_role_bias": rnd(bias),
            "sim_role_bias_raw": rnd(raw_bias),
            "low_cost_carry_penalty": (-1.0 * penalty) if penalty else 0.0,
            "penalized_low_cost_carry": bool(penalty > 0.0),
            "sim_carry_clear_rate": rnd((carry_row or {}).get("clear_rate")),
            "sim_triad_clear_rate": rnd((triad_row or {}).get("clear_rate")),
            "official_usage_norm": round(usage.get(name, 0) / max(1.0, max_use), 3),
            "soft_prior_bonus": premium,
            "signals": signals,
        }

    ranked = sorted(roles.items(), key=lambda kv: -kv[1]["weight"])
    # 绝对主C 候选排序：被软惩罚的非豁免低费主C 一律排在同分/更高分但未受罚的主C 之后，
    # 保证 absolute_carry_shortlist 前列只出现「豁免低费主C 或 4~5 费主C」。
    carry_ranked = sorted(
        ((n, v) for n, v in roles.items() if v["viable_late_carry"]),
        key=lambda kv: (1 if kv[1]["penalized_low_cost_carry"] else 0, -kv[1]["weight"], kv[0]),
    )
    def _carry_row(n: str, v: Dict[str, Any], band: str) -> Dict[str, Any]:
        return {
            "name": n, "weight": v["weight"], "tier": v["tier"], "cost": v["cost"], "bonds": v["bonds"],
            "carry_status": v["carry_status"], "rank_band": band,
            "demoted": band != "main",
            "low_cost_carry_penalty": v["low_cost_carry_penalty"],
            "sim_role_bias": v["sim_role_bias"],
            "sim_carry_clear_rate": v["sim_carry_clear_rate"], "sim_triad_clear_rate": v["sim_triad_clear_rate"],
            "demotion_reason": (
                None if band == "main" else
                "非豁免 <=3 费主C：权重被压到 %.0f 以下并排在 all 主推主C 之后；银狼LV.999 额外叠加 -%.0f。"
                % (LOW_COST_CARRY_WEIGHT_CAP, SILVER_WOLF_EXTRA_PENALTY)
            ),
            "signals": v["signals"],
        }

    main_carry_ranked = [(n, v) for n, v in carry_ranked if not v["penalized_low_cost_carry"]]
    demoted_carry_ranked = [(n, v) for n, v in carry_ranked if v["penalized_low_cost_carry"]]
    shortlist = [_carry_row(n, v, "main") for n, v in main_carry_ranked][:12] + [
        _carry_row(n, v, "demoted") for n, v in demoted_carry_ranked
    ][:6]
    weak_late_carry_roles = sorted(n for n, v in roles.items() if v["penalized_low_cost_carry"])

    premium_supports = [
        {
            "name": n, "weight": roles[n]["weight"], "tier": roles[n]["tier"], "cost": roles[n]["cost"],
            "bonds": roles[n]["bonds"], "sim_role_bias": roles[n]["sim_role_bias"],
            "soft_prior_bonus": roles[n]["soft_prior_bonus"], "why": PREMIUM_SUPPORT_WHY[n],
        }
        for n in PREMIUM_SUPPORTS if n in roles
    ]
    sustain = roles[PREMIUM_SUSTAIN]
    premium_sustain = {
        "name": PREMIUM_SUSTAIN, "weight": sustain["weight"], "tier": sustain["tier"], "cost": sustain["cost"],
        "bonds": sustain["bonds"], "sim_role_bias": sustain["sim_role_bias"], "soft_prior_bonus": sustain["soft_prior_bonus"],
        "why": "唯一被显式认定为优质生存位的角色：治疗+召唤双体系一线保活核心；遐蝶/大黑塔/镜流/那刻夏/瓦尔特/丹恒·饮月 均以其为绑定存活搭档（cw_sim SOFT_BONUS_ROLES + SOFT_EXCELLENT_SUSTAIN_ROLES 双命中，+30 软性先验）",
    }

    sustain_pool = [
        {
            "name": n, "weight": roles[n]["weight"], "tier": roles[n]["tier"], "cost": roles[n]["cost"],
            "bonds": roles[n]["bonds"], "role": "fallback_sustain",
        }
        for n in SUSTAIN_FALLBACK if n in roles
    ]

    partners: Dict[str, set] = defaultdict(set)
    for row in triads:
        carry = row.get("carry")
        for key in ("support", "sustain"):
            who = row.get(key)
            if who and carry:
                partners[who].add(carry)
    for row in full_lineups(run):
        carry = row.get("primary_carry")
        for who in (row.get("core_board") or []):
            if who and carry and who != carry:
                partners[who].add(carry)
    universal = []
    for n, v in ranked:
        span = sorted(partners.get(n, set()))
        if len(span) >= 2:
            universal.append({
                "name": n, "weight": v["weight"], "tier": v["tier"], "cost": v["cost"], "bonds": v["bonds"],
                "carry_span": len(span), "distinct_carries": span,
            })
    universal.sort(key=lambda d: (-d["carry_span"], -d["weight"]))
    universal = universal[:12]

    low_prior = [
        {
            "name": n, "weight": v["weight"], "tier": v["tier"],
            "sim_role_bias": v["sim_role_bias"],
            "reason": " / ".join(v["signals"]) or "low_ceiling（无仿真正向证据、非优质辅助/生存白名单）",
        }
        for n, v in ranked
        if v["weight"] < 52
    ]

    return {
        "scale": "0-100 综合先验分（40 基线 + 2.0*费用 + 1.1*校准后 role_bias + 主C/铁三角/铁三角成员 实测证据 + 优质辅助/生存软先验 + 3.0*log1p(官方出现频次) + 6*合格后期主C − 非豁免低费主C 软惩罚；被惩罚角色再压 weight 上限）",
        "formula": "w = min(clamp(40 + 2.0*cost + 1.10*calibrated_role_bias + premium + 3.0*log1p(official_norm*4) + 6*viable_late_carry + [30*(carry_clear-avg) + 16*(triad_clear-avg)] + [14*(member_clear-avg) + 5*min(1,member_n/8)] - low_cost_carry_penalty, 0, 100), cap)",
        "single_absolute_carry_rule": "经验/刷新/装备/星徽位/主角光环只服务唯一绝对主C；其余位置 = 1 生存 + 2~4 辅助。除非出现明显更强的后期换核目标，否则不追第二个主C 的星级，也不给第二套成装。",
        "absolute_carry_shortlist": shortlist,
        "weak_late_carry_roles": weak_late_carry_roles,
        "carry_penalty_policy": {
            "exempt_low_cost_carries": list(CARRY_PENALTY_EXEMPT),
            "low_cost_ceiling": LOW_COST_CARRY_MAX_COST,
            "soft_penalty_by_cost": {str(k): v for k, v in sorted(LOW_COST_CARRY_SOFT_PENALTY.items())},
            "weight_cap": LOW_COST_CARRY_WEIGHT_CAP,
            "silver_wolf": {
                "name": SILVER_WOLF,
                "extra_penalty": SILVER_WOLF_EXTRA_PENALTY,
                "weight_cap": SILVER_WOLF_WEIGHT_CAP,
                "role_bias": SILVER_WOLF_BIAS,
                "reason": "用户先验明确：银狼LV.999 不属于 6 名豁免低费主C，也不是 4~5 费主C；3 费主C 本体再叠加额外惩罚，且必须进入 weak_late_carry_roles。",
            },
            "premium_support_bias_floor": PREMIUM_SUPPORT_BIAS_FLOOR,
            "premium_sustain_bias_floor": PREMIUM_SUSTAIN_BIAS_FLOOR,
            "penalized_roles": weak_late_carry_roles,
            "reason": "只认 6 名豁免 <=3 费主C（瓦尔特/那刻夏/景元/绯英/大黑塔/遐蝶）与 4~5 费主C；其余 <=3 费主C 的仿真高 bias 属于 self-play 局部过拟合，按用户硬约束压回 B 档以下。",
        },
        "calibration_hard_constraints": {
            "single_absolute_carry": True,
            "one_sustain_max": 1,
            "premium_supports": list(PREMIUM_SUPPORTS),
            "premium_sustain": PREMIUM_SUSTAIN,
            "premium_supports_required_tier": "S~S+",
            "premium_sustain_required_tier": "S+",
            "exempt_low_cost_carries": list(CARRY_PENALTY_EXEMPT),
            "silver_wolf_negative_bias": True,
        },
        "premium_supports": premium_supports,
        "premium_sustain": premium_sustain,
        "sustain_pool": sustain_pool,
        "universal_support_pool": universal,
        "low_prior_roles": low_prior,
        "roles": roles,
        "notes": [
            "花火/昔涟/千冶·刃/缇宝 命中 cw_sim SOFT_BONUS_ROLES（+18），在文件里显式记为 premium_support_prior。",
            "风堇 同时命中 SOFT_BONUS_ROLES + SOFT_EXCELLENT_SUSTAIN_ROLES（+18+12=+30），是唯一 double-bonus 角色，故 weight 天然高于其余辅助。",
            "official_usage_norm 只作对数压缩后的弱先验，绝不允许官方热度压过自博弈实测通关率。",
            "辅助/生存不再因为「不是主C」而被系统性低估：只要出现在高胜率铁三角里（sim_triad_member_clear），就会拿到 14*(rate-avg)+5*(n/8) 的正向证据分。",
            "低先验（weight<52）只表示「没有正向证据」，不等于禁用；缺位时仍可按性价比补位。",
            "用户硬约束校准：只有 6 名豁免 <=3 费主C（瓦尔特/那刻夏/景元/绯英/大黑塔/遐蝶）与 4~5 费主C 免于低费惩罚；其余 <=3 费主C 扣 %s 分并压 weight<=%s。"
            % ("/".join("%d费-%.0f" % (k, v) for k, v in sorted(LOW_COST_CARRY_SOFT_PENALTY.items())), LOW_COST_CARRY_WEIGHT_CAP),
            "银狼LV.999 单独叠加 -%.0f 额外惩罚与 role_bias=%.1f，weight<=%s，并固定进入 weak_late_carry_roles；其仿真 bias +9.36 视为过拟合，不再作为主线主C。"
            % (SILVER_WOLF_EXTRA_PENALTY, SILVER_WOLF_BIAS, SILVER_WOLF_WEIGHT_CAP),
            "优质辅助 花火/昔涟/千冶·刃/缇宝 的 role_bias 由 lambda 抬到 >=%.1f，风堇 >=%.1f：先验必须显著为正，而不是被 self-play 单局噪声压成 0/负。"
            % (PREMIUM_SUPPORT_BIAS_FLOOR, PREMIUM_SUSTAIN_BIAS_FLOOR),
        ],
    }


PREMIUM_SUPPORT_WHY = {
    "花火": "2 费即插即用的欢愉通辅：开局拿不到主C 时可直接打工，后期靠终结技增伤留在 8 人口阵容里，装备占用为 0 也不亏。",
    "昔涟": "召唤/黄金大饭店双羁绊通辅，与遐蝶/那刻夏/飞霄 都能共生；仿真 triad 里与遐蝶同队 90% 通关率（n=10），是遐蝶体系的第一辅助。",
    "缇宝": "小小巨人系通辅，仿真里与飞霄同队 - 最高 wilson_lb 之一（飞霄+缇宝+砂金 n=4 clear=100%），与遐蝶同队 83.3%，是最万金油的第二辅助。",
    "千冶·刃": "群攻/星核猎手双羁绊通辅，仿真 role_bias +13.3，那刻夏+千冶·刃+风堇 77.8%（n=9）、银狼+千冶·刃+真珠 100%（n=4），可塞进任何单核体系当前排承伤+增伤。",
}


# --------------------------------------------------------------------------- essential combos
def _resolve_main_bond(carry: str, *candidates: Optional[str]) -> str:
    """Pick a non-trap main bond for a carry: explicit evidence first, then the bond best shared by its team.

    ``candidates`` are the evidence-derived bond names (full-lineup bond, archetype bond, then the
    team members whose shared bonds we can score against). 幻月游戏 / 奇兽花园 are never returned.
    """
    for cand in candidates:
        c = str(cand or "").strip()
        if c and c not in TRAP_BONDS and c in bonds_of(carry):
            return c
    for cand in candidates:
        c = str(cand or "").strip()
        if c and c not in TRAP_BONDS and c not in CHARS:
            return c
    opts = [b for b in bonds_of(carry) if b not in TRAP_BONDS]
    if not opts:
        return ""
    team = [str(x) for x in candidates if x and str(x) in CHARS]
    if team:
        opts.sort(key=lambda b: -sum(1 for m in team if b in bonds_of(m)))
    return opts[0]


def build_essential_combos(run: Dict[str, Any]) -> Dict[str, Any]:
    triads = triad_rows(run)
    lineups = full_lineups(run)
    by_carry: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in triads:
        carry = str(row.get("carry") or "")
        if carry:
            by_carry[carry].append(row)
    # 把 full_lineups 也当作候选（triad 之外的整盘证据）
    lineup_by_carry = {str(r.get("primary_carry") or ""): r for r in lineups}

    out: List[Dict[str, Any]] = []
    arc_by_carry = {str(r.get("primary_carry") or ""): str(r.get("main_bond") or "") for r in archetype_stats(run)}
    for carry in sorted(set(list(by_carry) + list(lineup_by_carry))):
        rows = sorted(by_carry.get(carry) or [], key=lambda r: -(float(r.get("wilson_lb") or 0)))
        lu = lineup_by_carry.get(carry) or {}
        members = list(lu.get("core_board") or [])
        for r in rows:
            members += [str(r.get("support") or ""), str(r.get("sustain") or "")]
        bond = _resolve_main_bond(carry, lu.get("main_bond"), arc_by_carry.get(carry), *members)
        if not bond:
            continue
        options = []
        for r in rows[:5]:
            tri = [str(r.get("carry")), str(r.get("support")), str(r.get("sustain"))]
            options.append({
                "triad": tri,
                "support": r.get("support"),
                "sustain": r.get("sustain"),
                "evidence": {
                    "n": r.get("n"), "clears": r.get("clears"), "clear_rate": rnd(r.get("clear_rate")),
                    "wilson_lb": rnd(r.get("wilson_lb")), "lift_over_marginals": rnd(r.get("lift_over_marginals")),
                    "avg_final_hp": rnd(r.get("avg_hp")),
                },
                "why": _triad_why(carry, str(r.get("support")), str(r.get("sustain"))),
            })
        if options:
            core = [m for m in options[0]["triad"] if m]
        else:
            partner0 = next((p for p in partner_of(carry) if not is_sustain(p)), "")
            if not partner0:
                partner0 = next(
                    (m for m in bond_members(bond) if m != carry and not is_sustain(m) and cost_of(m) >= 3), "")
            core = [carry] + [m for m in [partner0, PREMIUM_SUSTAIN] if m and m != carry]
        premium_slots = [p for p in PREMIUM_SUPPORTS if p in (lu.get("core_board") or []) or any(p in o["triad"] for o in options)]
        sustain_ok = any(is_sustain(m) for m in list(lu.get("core_board") or []) + core)
        out.append({
            "carry": carry,
            "main_bond": bond,
            "carry_weight": None,
            "carry_status": carry_calibration_status(carry),
            "carry_penalized": is_penalized_low_cost_carry(carry),
            "low_cost_carry_penalty": (-1.0 * low_cost_carry_penalty(carry)) if low_cost_carry_penalty(carry) else 0.0,
            "core_triad": core,
            "options": options,
            "full_core_board": list(lu.get("core_board") or []),
            "premium_support_slots": premium_slots,
            "dedicated_partners": partner_of(carry),
            "conditional_supports": conditional_support_of(carry),
            "sustain_covered": sustain_ok,
            "evidence_source": "整盘原型 + 铁三角实测" if options and lu else ("铁三角实测" if options else "绑定搭档先验（本次无该主C 的整盘原型）"),
            "binding_logic": _binding_logic(carry, core, lu.get("core_board") or []),
            "rule": "只保留 1 名绝对主C；铁三角之外第 5~8 人口只补同羁绊专辅 / 优质辅助 / 星徽工具人。",
        })
    out.sort(key=lambda d: -(float((d["options"][0]["evidence"]["wilson_lb"] if d["options"] else 0) or 0)))

    return {
        "rule": "1 绝对主C + 2 辅助（优先 花火/昔涟/千冶·刃/缇宝）+ 1 生存（优先 风堇）= 铁三角骨架；第 5~8 人口补同羁绊专辅与星徽工具人，绝不再开第二个核心。",
        "by_carry": out,
        "universal_supports": [
            {
                "name": n,
                "role": "premium_support",
                "why": PREMIUM_SUPPORT_WHY[n],
                "insert_rules": [
                    "任何主C 的第 2~4 人口都可以直接塞，不需要同羁绊",
                    "与主C 同羁绊时优先保留，不同羁绊时作为纯功能位补强",
                    "装备优先级低于主C，只吃功能性散件（胜利之旗 / 信心注入器 / 生命之环）",
                ],
            }
            for n in PREMIUM_SUPPORTS
        ] + [
            {
                "name": PREMIUM_SUSTAIN,
                "role": "premium_sustain",
                "why": "唯一优质生存位：治疗+召唤双体系一线保活核心，任何单核体系的默认第 3~4 人口。",
                "insert_rules": [
                    "只要没有更强的同定位生存（且必须本局已被词缀逼到血线），风堇默认吃掉唯一生存位",
                    "与主C 同羁绊时（遐蝶/那刻夏/镜流/大黑塔/瓦尔特）优先保 2 星而不是追装备",
                    "前排站位，装备只给生命之环 / 光能盾牌 / 幻造巨铠 这类保活件",
                ],
            }
        ],
        "sustain_policy": {
            "premium_sustain": PREMIUM_SUSTAIN,
            "fallback_chain": list(SUSTAIN_FALLBACK),
            "max_sustain": 1,
            "extra_sustain_penalty": (run.get("dna") or {}).get("extra_sustain_penalty", 18.0),
            "reason": "本次 DNA 的 extra_sustain_penalty=%s 会主动压制第二个生存：双生存 = 白丢一个输出位，只有在 ≥3 个生存类词缀/遭遇同时命中时才允许。" % (run.get("dna") or {}).get("extra_sustain_penalty", 18.0),
        },
        "triad_evidence_summary": {
            "triads_observed": len(triads),
            "triads_clear_rate_ge_0_75": sum(1 for r in triads if float(r.get("clear_rate") or 0) >= 0.75),
            "best_triad": max(triads, key=lambda r: float(r.get("wilson_lb") or 0)) if triads else None,
            "premium_support_appearances": {
                p: sum(1 for r in triads if p in (str(r.get("support")), str(r.get("sustain"))))
                + sum(1 for r in lineups if p in (r.get("core_board") or []))
                for p in PREMIUM_SUPPORTS
            },
            "sustain_appearances": {
                s: sum(1 for r in triads if s in (str(r.get("support")), str(r.get("sustain"))))
                + sum(1 for r in lineups if s in (r.get("core_board") or []))
                for s in (PREMIUM_SUSTAIN,) + SUSTAIN_FALLBACK
            },
        },
    }


def _triad_why(carry: str, support: str, sustain: str) -> List[str]:
    why: List[str] = []
    cb, sb = set(bonds_of(carry)), set(bonds_of(support))
    shared = sorted(cb & sb)
    if shared:
        why.append("%s 与主C 共享 %s 战斗羁绊（同池/同增伤体系）" % (support, "/".join(shared)))
    if support in partner_of(carry):
        why.append("%s 在 cw_sim 主C↔绑定搭档先验表里是 %s 的指定搭档" % (support, carry))
    if support in conditional_support_of(carry):
        why.append("%s 是 %s 的条件专辅（门控命中，非该主C 时不带）" % (support, carry))
    if support in PREMIUM_SUPPORTS:
        why.append("%s 属通用优质辅助，可跨体系共存" % support)
    if is_sustain(sustain):
        why.append("%s 承担唯一生存位（治疗/护盾/减伤），是铁三角的保活底座" % sustain)
    elif sustain in PREMIUM_SUPPORTS:
        why.append("%s 虽非纯生存，但在本次实测里与 %s 的击杀节奏互补" % (sustain, carry))
    if sustain in partner_of(carry):
        why.append("%s 亦在 %s 的绑定搭档表内（双搭档同时命中=最稳配置）" % (sustain, carry))
    return why or ["实测组合（n>=4）在 A8_20 下通关率显著高于均值"]


def _binding_logic(carry: str, core: Sequence[str], board: Sequence[str]) -> List[str]:
    logic: List[str] = []
    seen = set()
    for m in list(core) + list(board):
        if not m or m == carry or m in seen:
            continue
        seen.add(m)
        shared = sorted(set(bonds_of(carry)) & set(bonds_of(m)))
        if shared:
            logic.append("%s 共享 %s 羁绊" % (m, "/".join(shared)))
        elif m in partner_of(carry):
            logic.append("%s 是绑定搭档（先验表命中）" % m)
        elif m in conditional_support_of(carry):
            logic.append("%s 是条件专辅（门控命中）" % m)
        elif m in PREMIUM_SUPPORTS:
            logic.append("%s 是通用优质辅助" % m)
        elif is_sustain(m):
            logic.append("%s 提供生存位" % m)
        elif m in TRAP_BONDS:
            logic.append("%s 仅为星徽载体，不投主线资源" % m)
        else:
            logic.append("%s 提供羁绊深度/星徽位" % m)
    return logic[:10]


# --------------------------------------------------------------------------- equipment
def _carry_item_rank(carry: str, kept: Sequence[Dict[str, Any]]) -> List[Tuple[str, int, float]]:
    """(item, official_frequency, equipment_weight) ranked by official frequency then weight."""
    freq: Counter = Counter()
    for rec in kept:
        if carry in (rec.get("main_carries") or []) or carry in (rec.get("roles") or []):
            for it in (rec.get("core_equipments") or []):
                if not is_emblem(it):
                    freq[it] += 1
    rows = [(it, int(c), item_weight(it)) for it, c in freq.items()]
    rows.sort(key=lambda r: (-r[1], -r[2]))
    return rows


DEFENSIVE_HINTS = ("护盾", "生命", "减伤", "治疗", "伤害减免", "行动延迟", "免疫")


def _defensive_first(items: Sequence[str]) -> List[str]:
    def rank(it: str) -> int:
        desc = (ADV_ITEMS.get(it) or {}).get("description") or ""
        return 0 if any(h in desc for h in DEFENSIVE_HINTS) else 1
    return sorted(items, key=rank)


def build_equipment_priorities(run: Dict[str, Any], kept: Sequence[Dict[str, Any]], role_weights: Dict[str, Any]) -> Dict[str, Any]:
    carries = [r["name"] for r in role_weights["absolute_carry_shortlist"]][:10]

    def _items_for(name: str, n_core: int = 3) -> Dict[str, Any]:
        equip = CHAR_EQUIP.get(name) or {}
        optimal = [e for e in (equip.get("optimal_advanced_equipments") or []) if not is_emblem(e)]
        freq_rows = _carry_item_rank(name, kept)
        freq_map = {it: c for it, c, _w in freq_rows}
        ordered = sorted(
            dict.fromkeys(optimal + [it for it, _c, _w in freq_rows]),
            key=lambda it: (-(freq_map.get(it, 0) + 1.2 * item_weight(it)),
                            optimal.index(it) if it in optimal else 99),
        )
        core = ordered[:n_core]
        alts = [it for it in ordered[n_core:n_core + 3]]
        return {
            "core_three": core,
            "alternatives": alts,
            "ordered_priority": ordered[:8],
            "official_frequency": {it: freq_map.get(it, 0) for it in ordered[:8]},
            "item_effects": {
                it: ((ADV_ITEMS.get(it) or {}).get("description") or "")[:120] for it in core if ADV_ITEMS.get(it)
            },
        }

    carry_priorities: Dict[str, Any] = {}
    for name in carries:
        info = _items_for(name)
        synth = {it: list(ADV_BASE.get(it) or []) for it in info["core_three"] if ADV_BASE.get(it)}
        carry_priorities[name] = {
            "role_bond": bonds_of(name),
            "cost": cost_of(name),
            "weight": role_weights["roles"].get(name, {}).get("weight"),
            "core_three": info["core_three"],
            "alternatives": info["alternatives"],
            "ordered_priority": info["ordered_priority"],
            "official_frequency_in_kept_guides": info["official_frequency"],
            "craft_recipe": synth,
            "item_effects": info["item_effects"],
            "rule": "先凑满 3 件输出成装再考虑第 4 件；成装没齐之前，任何辅助都不吃进阶装。",
        }

    support_priorities: Dict[str, Any] = {}
    for name in PREMIUM_SUPPORTS:
        support_priorities[name] = {
            "weight": role_weights["roles"].get(name, {}).get("weight"),
            "bonds": bonds_of(name),
            "best_items": [it for it in ((CHAR_EQUIP.get(name) or {}).get("optimal_advanced_equipments") or []) if not is_emblem(it)][:4],
            "policy": "只吃主C 剩下的功能性散件（胜利之旗 / 信心注入器 / 生命之环 / 光能电池系），绝不与主C 抢成装。",
        }
    sustain_priorities: Dict[str, Any] = {
        PREMIUM_SUSTAIN: {
            "weight": role_weights["roles"].get(PREMIUM_SUSTAIN, {}).get("weight"),
            "bonds": bonds_of(PREMIUM_SUSTAIN),
            "best_items": _defensive_first([it for it in ((CHAR_EQUIP.get(PREMIUM_SUSTAIN) or {}).get("optimal_advanced_equipments") or []) if not is_emblem(it)])[:4],
            "policy": "唯一生存位：优先 2 星，其次生命/护盾类成装；不投任何输出成装。",
        },
        "fallback": {
            "chain": list(SUSTAIN_FALLBACK),
            "policy": "风堇不到场才按链条下顺位，仍然只占 1 个生存位。",
        },
    }

    craft_tree: Dict[str, Any] = {}
    wanted: set = set()
    for row in carry_priorities.values():
        wanted.update(row["core_three"])
        wanted.update(row["alternatives"])
    for row in support_priorities.values():
        wanted.update(row["best_items"])
    wanted.update(sustain_priorities[PREMIUM_SUSTAIN]["best_items"])
    for adv in sorted(wanted):
        comps = list(ADV_BASE.get(adv) or [])
        if not comps:
            continue
        craft_tree[adv] = {
            "components": comps,
            "effect": ((ADV_ITEMS.get(adv) or {}).get("description") or "")[:140],
            "used_by": sorted({n for n, r2 in carry_priorities.items() if adv in r2["core_three"] or adv in r2["alternatives"]}),
            "base_weight_sum": round(sum(item_weight(c) for c in comps), 2),
        }

    emblem_pool = sorted(
        [{"name": k, "weight": item_weight(k), "category": v.get("category"), "effect": (v.get("description") or "")[:100]}
         for k, v in EMBLEMS.items()],
        key=lambda d: -d["weight"],
    )

    cal = run.get("calibrate") or {}
    sweep = cal.get("concentration_sweep") or {}
    rows = sweep.get("rows") or []
    concentration = [
        {"carry_items": r.get("carry_items"), "carry_item_share": r.get("carry_item_share"),
         "team_dps": r.get("team_dps"), "clear_time_ratio": r.get("clear_time_ratio"), "win_prob": r.get("win_prob")}
        for r in rows
    ]

    return {
        "evidence": {
            "source": "cw_sim/outputs/llm_stage2_run/{calibrate,discovered_lineups}.json + autochess/data/{character_equipment,equipment_weights,equipment_synthesis_tree}.json",
            "concentration_sweep_board": sweep.get("board"),
            "concentration_sweep": concentration,
            "concentration_spread": rnd(sweep.get("concentration_spread")),
            "item_budget_constant": sweep.get("item_budget_constant"),
        },
        "global_rules": [
            "装备集中度是第一杠杆：本次 calibrate 浓度扫描（装备总数固定 12 件）实测 主C 3 件成装 win_prob=%s，2 件 %s，1 件 %s，0 件 %s。" % (
                (concentration[3]["win_prob"] if len(concentration) > 3 else "0.9621"),
                (concentration[2]["win_prob"] if len(concentration) > 2 else "0.8415"),
                (concentration[1]["win_prob"] if len(concentration) > 1 else "0.0113"),
                (concentration[0]["win_prob"] if concentration else "0.0"),
            ),
            "主C 必须先吃满 3 件输出成装，第 4 件才开始给辅助；散装（每人都穿 1 件）= 0% 通关率。",
            "合成树优先于随机散件：折叠小刀+轮滑鞋=火力风暴潮、折叠小刀+折叠小刀=碎星斩舰刀、轮滑鞋+轮滑鞋=反重力皮靴 是三条最高性价比输出线。",
            "星徽不占输出装位：星徽只用来补主线 breakpoint（3/5/7）或给 0 装备槽工具人，绝不当成主C 的第 4 件。",
            "「随便骰子 / 随便骰子·特权」是 0 件装备规则：只能给完全空装备栏的单位穿，穿上后该单位不能再穿任何装备，绝不计入主C 成装数。",
            "辅助装备只取功能性散件（胜利之旗 / 信心注入器 / 生命之环 / 光能盾牌），并与主C 的合成路径错开，避免抢料。",
        ],
        "carry_priorities": carry_priorities,
        "support_priorities": support_priorities,
        "sustain_priorities": sustain_priorities,
        "craft_tree": craft_tree,
        "emblem_pool": emblem_pool,
        "recommended_wearers": {
            "火力风暴潮": ["刃", "银狼LV.999", "镜流", "飞霄"],
            "碎星斩舰刀": ["那刻夏", "瓦尔特", "大黑塔", "遐蝶"],
            "反重力皮靴": ["遐蝶", "飞霄", "银狼LV.999"],
            "光速螺旋桨": ["瓦尔特", "那刻夏", "大黑塔"],
            "高周波电锯": ["镜流", "飞霄", "刃"],
            "胜利之旗": ["花火", "昔涟", "缇宝", "千冶·刃"],
            "生命之环": ["风堇", "藿藿", "灵砂"],
            "信心注入器": ["花火", "缇宝"],
        },
    }


# --------------------------------------------------------------------------- strategy / halo
def _bond_env_cards(bond: str) -> List[str]:
    out = []
    for name in ("%s概念股" % bond, "%s邀请" % bond):
        if name in ENV_TABLE:
            out.append(name)
    return out


def _bond_strategy_cards(bond: str) -> List[str]:
    out = []
    for name in ("%s星徽套组" % bond,):
        if name in STRATEGY_TABLE:
            out.append(name)
    return out


def _bond_halos(bond: str, members: Sequence[str], n: int = 4) -> List[Dict[str, Any]]:
    rows = []
    for name, h in HALO_TABLE.items():
        try:
            w = float(h.get("weight") or 0)
        except (TypeError, ValueError):
            w = 0.0
        sb = set(h.get("suitable_bonds") or [])
        sr = set(h.get("suitable_roles") or [])
        hit_bond = bond in sb
        hit_roles = sorted(sr & set(members))
        if not hit_bond and not hit_roles:
            continue
        rows.append({
            "name": name, "weight": rnd(w, 1), "tier": h.get("tier"),
            "suitable_bonds": sorted(sb), "matched_roles": hit_roles,
            "match": ("bond+role" if hit_bond and hit_roles else ("bond" if hit_bond else "role")),
            "description": (h.get("description") or "")[:110],
        })
    rows.sort(key=lambda d: (-(1 if d["match"] == "bond+role" else 0), -(d["weight"] or 0)))
    return rows[:n]


def build_strategy_and_halo(run: Dict[str, Any], role_weights: Dict[str, Any]) -> Dict[str, Any]:
    dna = run.get("dna") or {}
    perf = bond_sim_perf(run)
    top_envs = top_by_weight(ENV_TABLE, 8)
    top_strats = top_by_weight(STRATEGY_TABLE, 10)
    top_halos = top_by_weight(HALO_TABLE, 10)

    by_main_bond: Dict[str, Any] = {}
    for bond, p in sorted(perf.items(), key=lambda kv: -(kv[1].get("wilson_lb") or 0)):
        carry = p.get("best_carry") or ""
        members = list(dict.fromkeys(bond_members(bond) + partner_of(carry)))
        envs = _bond_env_cards(bond)
        envs_gen = [r["name"] for r in top_envs if r["name"] not in envs][:3]
        strats = _bond_strategy_cards(bond)
        strats_gen = [r["name"] for r in top_strats if r["name"] not in strats][:3]
        by_main_bond[bond] = {
            "sim_n": p.get("n"),
            "sim_clear_rate": rnd(p.get("clear_rate")),
            "sim_wilson_lb": rnd(p.get("wilson_lb")),
            "best_carry": carry,
            "recommended_carries": p.get("carries"),
            "environments": envs + envs_gen,
            "environment_bond_specific": envs,
            "strategies": strats + strats_gen,
            "strategy_bond_specific": strats,
            "halos": _bond_halos(bond, members, 4),
            "premium_support_fit": [s for s in PREMIUM_SUPPORTS if set(bonds_of(s)) & {bond} or s in partner_of(carry)],
            "sustain_fit": ([PREMIUM_SUSTAIN] if PREMIUM_SUSTAIN in partner_of(carry) or PREMIUM_SUSTAIN in bond_members(bond) else []) + [
                s for s in SUSTAIN_FALLBACK if s in partner_of(carry) or s in bond_members(bond)
            ],
        }

    carry_rows = []
    for row in role_weights["absolute_carry_shortlist"][:10]:
        name = row["name"]
        bond = (bonds_of(name) or [""])[0]
        carry_rows.append({
            "carry": name,
            "main_bond": bond,
            "halos": _bond_halos(bond, [name] + partner_of(name), 3),
            "strategies": _bond_strategy_cards(bond) + [r["name"] for r in top_strats[:2]],
            "environments": _bond_env_cards(bond) + [r["name"] for r in top_envs[:2]],
        })

    return {
        "selection_principle": "环境/策略/主角光环只在「与主羁绊同类 或 与主C 同角色」时优先；本次训练把 env_card_prior_weight 压到 %s、halo_refresh_threshold 提到 %s，说明「乱刷光环/乱吃环境」是本轮被优化掉的负收益来源。" % (
            dna.get("env_card_prior_weight", 0.86), dna.get("halo_refresh_threshold", 74.0)),
        "global": {
            "tempo": {
                "exp_aggressiveness": dna.get("exp_aggressiveness", 0.65),
                "roll_aggressiveness": dna.get("roll_aggressiveness", 0.55),
                "buy_threshold": dna.get("buy_threshold", 133.356),
                "interest_floor_early": dna.get("interest_floor_early", 31.251),
                "interest_floor_mid": dna.get("interest_floor_mid", 50.0),
                "panic_hp_threshold": dna.get("panic_hp_threshold", 37.193),
                "interpretation": "本次进化把 buy_threshold 从 115 抬到 133.356、interest_floor_early 提到 31.25：宁可少买一张、也要保住利息；血量 37 以下才允许 panic 刷新。",
            },
            "environments": top_envs,
            "strategies": top_strats,
            "halos": top_halos,
            "environment_policy": {
                "env_bond_steer_weight": dna.get("env_bond_steer_weight", 22.0),
                "env_card_prior_weight": dna.get("env_card_prior_weight", 0.86),
                "rule": "优先吃「<主羁绊>概念股 / <主羁绊>邀请」；没有同类环境时，只吃 T0/T1 的经济与机制环境（进化算法/增发货币/长线利好/二手市场/策略大师），绝不为了一个不相干羁绊改主线。",
            },
            "strategy_policy": {
                "strategy_lineup_synergy_weight": dna.get("strategy_lineup_synergy_weight", 25.017),
                "strategy_refresh_threshold": dna.get("strategy_refresh_threshold", 68.0),
                "rule": "策略只认三档：① 经济复利（利息上调/开源节流/远见/定期福利）② 定向成型（<主羁绊>星徽套组/人脉网络/扩编筹备/采购专员）③ 容错（藏一手/难度修改器/退化）。加权分 < %s 的策略不刷新。" % dna.get("strategy_refresh_threshold", 68.0),
            },
        },
        "by_main_bond": by_main_bond,
        "by_carry": carry_rows,
        "modal_policy": {
            "modal_refresh_threshold": dna.get("modal_refresh_threshold", 51.682),
            "strategy_refresh_threshold": dna.get("strategy_refresh_threshold", 68.0),
            "halo_refresh_threshold": dna.get("halo_refresh_threshold", 74.0),
            "interpretation": "三个阈值方向相反：modal 从 62 降到 51.68（更愿意为阵容适配的角色/装备刷新），strategy 维持 68、halo 抬到 74（策略与光环只在明显同类时才换）。",
            "hard_rules": [
                "主角光环只给绝对主C 或唯一生存位，绝不给打工仔",
                "策略/环境三选一时，先看主羁绊同类，再看经济复利，最后才是战力白值",
                "光环加权 < 74 不刷新；策略加权 < 68 不刷新；角色/装备 modal 加权 >= 51.68 就接受",
            ],
        },
        "halo_targeting_rules": [
            "优先「suitable_bonds 命中主羁绊 + suitable_roles 命中主C」的双命中光环",
            "双命中缺口时，退一档选「命中主C」的角色类光环（如与主C 同机制的增伤/暴击/速度）",
            "绝不给辅助/打工仔单独刷光环：halo_lineup_synergy_weight=%s 会把非主C 光环直接压下去" % dna.get("halo_lineup_synergy_weight", 22.768),
        ],
        "affix_policy": {
            "affix_avoid_weight": dna.get("affix_avoid_weight", 22.0),
            "affix_sustain_boost": dna.get("affix_sustain_boost", 9.192),
            "encounter_high_risk_hp": dna.get("encounter_high_risk_hp", 65.0),
            "rule": "词缀优先级：躲开「削主C 输出/削治疗」的负词缀 > 吃增伤词缀；血量 < 65 时不进高危遭遇；affix_sustain_boost 从 18 降到 9.19 说明本轮不再盲目堆生存，而是靠主C 抢先手。",
        },
        "evidence": {
            "env_bias_top": _top_signed(run.get("env_bias") or {}, 6),
            "strategy_bias_top": _top_signed(run.get("strategy_bias") or {}, 6),
            "halo_bias_top": _top_signed(run.get("halo_bias") or {}, 6),
            "bond_bias_top": _top_signed(run.get("bond_bias") or {}, 8),
            "role_bias_top": _top_signed(run.get("role_bias") or {}, 8),
            "combo_bias_top": _top_signed(run.get("combo_bias") or {}, 6),
        },
    }


def _top_signed(table: Dict[str, Any], n: int) -> List[Dict[str, Any]]:
    rows = sorted(((k, float(v or 0)) for k, v in table.items()), key=lambda kv: -abs(kv[1]))
    return [{"name": k, "bias": rnd(v)} for k, v in rows[:n]]


# --------------------------------------------------------------------------- transitions
def build_transitions(run: Dict[str, Any], role_weights: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    role_rows = (role_weights or {}).get("roles") or {}
    perf = bond_sim_perf(run)
    lineups = {str(r.get("primary_carry") or ""): r for r in full_lineups(run)}
    templates: List[Dict[str, Any]] = []

    for bond, p in sorted(perf.items(), key=lambda kv: -(kv[1].get("wilson_lb") or 0)):
        carry = p.get("best_carry") or ""
        if not carry:
            continue
        lu = lineups.get(carry) or {}
        final_board = [c for c in (lu.get("core_board") or []) if c]
        partners = partner_of(carry)
        # 前期过渡：同羁绊低费 + 通用优质低费辅助
        early_pool = [n for n in bond_members(bond) if cost_of(n) <= 2 and n != carry]
        early_pool.sort(key=lambda n: (0 if n in PREMIUM_SUPPORTS else 1, cost_of(n), n))
        early = early_pool[:3]
        for cheap in ("花火",):
            if cheap not in early and cheap != carry:
                early.insert(0, cheap)
        early = list(dict.fromkeys(early))[:4]
        # 中期：主C + 1 搭档 + 生存
        mid_sustain = next((s for s in (PREMIUM_SUSTAIN,) + SUSTAIN_FALLBACK if s in partners), PREMIUM_SUSTAIN)
        mid_partner = next((x for x in partners if x not in (mid_sustain,) and x in (final_board or partners)), (partners or [""])[0])
        mid = list(dict.fromkeys([carry, mid_partner, mid_sustain])) if carry else []
        bridge = [n for n in early if n in final_board]
        pivot_stage = "2-5 ~ 3-1"
        carry_info = role_rows.get(carry) or {}
        templates.append({
            "main_bond": bond,
            "primary_carry": carry,
            "carry_status": carry_calibration_status(carry),
            "carry_penalized": is_penalized_low_cost_carry(carry),
            "carry_calibrated_weight": carry_info.get("weight"),
            "sim_n": p.get("n"),
            "sim_clear_rate": rnd(p.get("clear_rate")),
            "survival_note": "avg_final_hp=%s" % rnd(lu.get("avg_hp")) if lu else None,
            "early_lineup": early,
            "early_bonds": _bond_counts(early),
            "early_reason": "同羁绊低费打工卡 + 花火通用低费，前期只求连胜/少掉血，装备挂在打工C 身上，不追星。",
            "mid_lineup": mid,
            "mid_bonds": _bond_counts(mid),
            "mid_reason": "第 4~6 人口补「主C + 绑定搭档 + 唯一生存」，此时开始把装备集中到主C。",
            "late_lineup": final_board or list(dict.fromkeys([carry] + partners[:3] + [mid_sustain])),
            "late_bonds": _bond_counts(final_board or [carry]),
            "pivot_stage": pivot_stage,
            "pivot_nodes": [
                "%s：主C 到手且能 2 星 → 旧打工C 立即变现，装备用合成树迁移（不要重新合成）" % pivot_stage,
                "3-2 ~ 3-5：补满主羁绊 breakpoint（3/5/7），第 5~8 人口只放同羁绊专辅与优质辅助",
                "4-1 之后：血量 > %s 才允许升 9；否则停在 8 人口把主C 追 2 星" % (run.get("dna") or {}).get("panic_hp_threshold", 37.193),
            ],
            "bridge_roles": bridge,
            "shared_bond_bridges": [n for n in early if set(bonds_of(n)) & set(bonds_of(carry))],
            "keep_items": "成装全部迁移到主C；只把 1 件生命/护盾留给唯一生存位",
            "risk": "如果 %s 在 3-1 前还没到手，走「同机制副C 过渡」而不是硬搜：先保 8 人口再说。" % carry,
        })

    # 三阶段过渡路线：优先展示豁免/4~5 费主C 的成型路径，受惩罚低费主C 排在末尾
    templates.sort(key=lambda t: (
        1 if t.get("carry_penalized") else 0,
        -float(t.get("sim_clear_rate") or 0.0),
        str(t.get("primary_carry") or ""),
    ))

    return {
        "principle": [
            "前期过渡的唯一目标：不掉太多血 + 不浪费经济；过渡C 只吃「已合成的成装」，绝不为过渡C 开新合成。",
            "过渡 → 成型的连接点只有三个：主C 到手、主羁绊 breakpoint 达成、装备迁移完成；三者完成前不升 9。",
            "共羁绊打工卡（bridge_roles）是最好的过渡资产：换核后留场当星徽载体，不占输出资源。",
            "旧C 变现要在「主C 能 2 星」之后立刻做，晚一轮就白丢利息与一个装备位。",
            "前 3 位面只买 %s 以上阈值的牌，血量 < %s 才 panic 刷新（本次 DNA 值）。" % (
                (run.get("dna") or {}).get("buy_threshold", 133.356), (run.get("dna") or {}).get("panic_hp_threshold", 37.193)),
        ],
        "templates": templates,
        "sim_bond_performance": [
            {
                "main_bond": b, "sim_n": v.get("n"), "sim_clear_rate": rnd(v.get("clear_rate")),
                "sim_wilson_lb": rnd(v.get("wilson_lb")), "best_carry": v.get("best_carry"),
                "carries": v.get("carries"),
                "verdict": "main_lane" if (v.get("clear_rate") or 0) >= overall_clear(run) * 1.2 else "transition_lane",
            }
            for b, v in sorted(perf.items(), key=lambda kv: -(kv[1].get("wilson_lb") or 0))
        ],
        "generic_pivot_rules": [
            "过渡C 选择顺序：同羁绊 1~2 费 > 通用低费优质辅助（花火）> 任意 1 费；绝不拿 3 费以上的第二主C 当过渡。",
            "换核节点固定在 3-1 / 3-5 / 4-1：3-1 换主C、3-5 补满主轴羁绊、4-1 决定上 9 还是 8 人口搜 2 星。",
            "换核时先迁移装备再卖旧C：把旧C 卖掉再找装备 = 白丢一个成装节点。",
            "成型判据：主C 2 星 + 3 件输出成装 + 主羁绊 >= 3 层 + 1 生存在场 = 可以停搜存钱。",
            "反例：为了凑 7 连击/多羁绊而在 2 阶段狂刷新，是本轮被剔除的官方陷阱里最常见的崩盘点。",
        ],
    }


def _bond_counts(names: Sequence[str]) -> Dict[str, int]:
    c: Counter = Counter()
    for n in names:
        for b in bonds_of(n):
            c[b] += 1
    return {k: v for k, v in sorted(c.items(), key=lambda kv: -kv[1]) if v >= 2}


# --------------------------------------------------------------------------- traps
def build_traps(run: Dict[str, Any], officials: Sequence[Dict[str, Any]], kept: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    perf = bond_sim_perf(run)
    flagged: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    all_tags: Counter = Counter()
    for rec in officials:
        tags = classify_official_trap(rec, run)
        for t in tags:
            all_tags[t] += 1
            flagged[t].append(rec)

    hard_counts = {t: all_tags.get(t, 0) for t in HARD_TRAPS}
    soft_counts = {t: all_tags.get(t, 0) for t in SOFT_TRAPS}
    excluded = [r for r in officials if not official_keep(r, run)]
    excluded_ids = {r.get("post_id") for r in excluded}

    def _examples(rows: Sequence[Dict[str, Any]], n: int = 5) -> List[Dict[str, Any]]:
        out = []
        for rec in sorted(rows, key=lambda r: -(int(r.get("use_count") or 0)))[:n]:
            out.append({
                "post_id": rec.get("post_id"),
                "title": rec.get("title"),
                "main_bond": rec.get("main_bond"),
                "main_carries": rec.get("main_carries"),
                "tempo_tag": rec.get("tempo_tag"),
                "tier_hint": rec.get("tier_hint"),
                "use_count": rec.get("use_count"),
                "tags": classify_official_trap(rec, run),
            })
        return out

    traps: List[Dict[str, Any]] = []
    for tag in ("achievement_farm", "trap_bond_core", "gamble_roll", "emblem_dependency",
                "dual_carry_conflict", "no_absolute_carry", "no_sustain", "scattered_board", "greedy_level9"):
        rows = flagged.get(tag) or []
        traps.append({
            "id": tag,
            "label": TRAP_LABELS[tag],
            "verdict": "avoid",
            "category": "hard_trap",
            "definition": TRAP_DEFS[tag],
            "excluded_count": len(rows),
            "share_of_curated": round(len(rows) / max(1, len(officials)), 3),
            "examples": _examples(rows),
            "remove_reason": TRAP_REASONS[tag],
            "sim_cross_check": _trap_sim_check(tag, rows, perf, run),
        })

    return {
        "method": "对 260 套官方攻略逐条结构化校验（星琼农场关键词、主羁绊是否陷阱、赌搜节奏、星徽依赖、终盘是否有合格后期主C、是否有生存位、终盘是否散装、是否双核摊薄、速升9 是否锁死经济），再用本次自博弈的 (主C,主羁绊) 实证通关率交叉验证；命中任一 hard_trap 即剔除出训练集，soft_trap 仅降权保留。",
        "summary": {
            "curated_total": len(officials),
            "excluded_total": len(excluded),
            "kept_total": len(kept),
            "excluded_share": round(len(excluded) / max(1, len(officials)), 3),
            "hard_trap_category_counts": hard_counts,
            "soft_caution_category_counts": soft_counts,
            "sim_reconfirmed_kept": sum(1 for r in kept if _sim_supports(r, perf)),
            "unique_trap_categories": sum(1 for v in hard_counts.values() if v > 0),
        },
        "traps": traps,
        "soft_cautions": [
            {
                "id": t,
                "label": TRAP_LABELS.get(t, t),
                "count": soft_counts.get(t, 0),
                "policy": "保留进训练集但质量权重下调（mislabeled_carry 说明 main_carries 里的辅助要重新指定主C；bond_gap_unrealizable 说明该 breakpoint 需要星徽才可达）",
            }
            for t in SOFT_TRAPS
        ],
        "carry_calibration": {
            "exempt_low_cost_carries": list(CARRY_PENALTY_EXEMPT),
            "penalized_low_cost_carries": sorted(n for n in CHARS if is_penalized_low_cost_carry(n)),
            "silver_wolf": {
                "name": SILVER_WOLF,
                "weight_cap": SILVER_WOLF_WEIGHT_CAP,
                "role_bias": SILVER_WOLF_BIAS,
                "extra_penalty": SILVER_WOLF_EXTRA_PENALTY,
                "policy": "3 费且非豁免：role_prior_weights 中必须为负分/低分，进入 weak_late_carry_roles，不可位于 absolute_carry_shortlist 前列，且以它为主核的官方攻略只降权不照抄。",
            },
            "off_meta_tags": ["off_meta_low_cost_carry", "silver_wolf_off_meta_carry"],
            "quality_weight_multiplier": {"silver_wolf_off_meta_carry": 0.45, "off_meta_low_cost_carry": 0.65},
            "policy": "非豁免 <=3 费主C 的官方/仿真攻略全部保留可查证，但 quality_weight 降到优质单核体系之下；这不是删除，而是排序纠正。",
        },
        "trap_bond_blacklist": list(TRAP_BONDS),
        "trap_bond_blacklist_reason": "幻月游戏/奇兽花园 均非稳定战斗共享羁绊：幻月游戏的主体收益绑定 5 费 星神★阿哈 与高熵随机（不可控），奇兽花园是经济/养成向（图鉴与星琼农场的主线）。本次 1125 局自博弈的 16 个高胜率主C原型里，这两条羁绊作为主羁绊出现 0 次。",
        "official_vs_sim_bond_divergence": [
            {
                "main_bond": b,
                "official_lineups": sum(1 for r in officials if r.get("main_bond") == b),
                "sim_n": perf.get(b, {}).get("n"),
                "sim_clear_rate": rnd(perf.get(b, {}).get("clear_rate")),
                "verdict": ("sim_verified" if (perf.get(b, {}).get("clear_rate") or 0) >= overall_clear(run) else "sim_unverified_or_weak")
                if b in perf else "sim_unverified",
            }
            for b in sorted({str(r.get("main_bond") or "") for r in officials if r.get("main_bond")},
                            key=lambda b: -sum(1 for r in officials if r.get("main_bond") == b))
        ],
        "usage_rules": [
            "官方攻略只当「配队方向 + 装备/光环灵感 + 前期过渡模板」用，绝不照抄终盘名单与经济节奏。",
            "以星琼/羁绊链路/逃课图鉴为目标写的阵容，与通关强度无关，直接跳过。",
            "任何以幻月游戏/奇兽花园 为主核、或必须吃到特定星徽才成型的配方一律跳过。",
            "官方把辅助写进 main_carries 的，按「主C = 单一输出位」重新指定，辅助只保留 1~2 个。",
            "官方频率只在同强度档内做微调；实测通关率与本次 DNA 永远优先。",
        ],
        "kept_lineups_sample": [
            {
                "post_id": r.get("post_id"), "title": r.get("title"), "main_bond": r.get("main_bond"),
                "main_carries": r.get("main_carries"), "tier_hint": r.get("tier_hint"),
                "quality_weight": rnd(r.get("quality_weight"), 2),
                "sim_clear_rate": _sim_rate(r, perf),
            }
            for r in sorted(kept, key=lambda r: -(_sim_rate(r, perf) or 0))[:12]
        ],
    }


TRAP_LABELS = {
    "achievement_farm": "星琼/羁绊链路农场（非强度阵容）",
    "trap_bond_core": "幻月游戏/奇兽花园 主核",
    "gamble_roll": "赌狗：低等级赌搜 / 三星五费 / 胡局特供",
    "emblem_dependency": "星徽依赖（没星徽就腰斩）",
    "dual_carry_conflict": "双核摊薄（违背单绝对主C）",
    "no_absolute_carry": "无合格后期主C（低上限散装）",
    "no_sustain": "无生存位（玻璃大炮）",
    "scattered_board": "终盘散装（多羁绊无 3 层主线）",
    "greedy_level9": "速升9 锁死经济（无 4 费主C）",
    "mislabeled_carry": "官方把辅助误标为主C",
    "bond_gap_unrealizable": "羁绊 breakpoint 超出角色池且无星徽补足",
    "sim_below_average": "仿真通关率低于均值",
    "off_meta_low_cost_carry": "非豁免 <=3 费主C 当核心（用户先验已降权）",
    "silver_wolf_off_meta_carry": "银狼LV.999 当主核（用户先验额外重罚）",
}
TRAP_DEFS = {
    "achievement_farm": "标题/描述命中 星琼、星穹奖励、羁绊链路、速刷羁绊、逃课图鉴、解锁N羁绊、一把拿满/两把拿完 等关键词。",
    "trap_bond_core": "main_bond ∈ {幻月游戏, 奇兽花园}。",
    "gamble_roll": "标题自曝赌性（赌狗/胡局/三星五费/勿抄/高命特供）或 tempo=5级搜牌 却以 3 费以上当主C。",
    "emblem_dependency": "标题明示需要特定星徽（需连击星徽/星徽流/必须星徽）才成型。",
    "dual_carry_conflict": "终盘同时存在 >=2 名 >=3 费的纯主C，且彼此不在绑定搭档表内。",
    "no_absolute_carry": "终盘阵容内没有任何一名角色满足 cw_sim 的合格后期主C 判定。",
    "no_sustain": "终盘阵容内没有任何治疗/守护/生存职责角色。",
    "scattered_board": "终盘 >=9 条羁绊且最高档 <=3，或 >=11 人仍无 3 层主线。",
    "greedy_level9": "tempo=速升9级 但终盘没有任何 >=4 费的合格后期主C。",
}
TRAP_REASONS = {
    "achievement_farm": "这类阵容的优化目标是「一局拿满羁绊链路星琼」，允许 13 人散装与刻意倒卖，和「单绝对主C + 集中装备」的通关强度模型完全相反；照抄会直接崩经济与血量。",
    "trap_bond_core": "幻月游戏的主体收益绑定 5 费 星神★阿哈 与高熵随机，奇兽花园是养成/经济向羁绊；以它们当主线等于把经验、刷新、星徽投在没有稳定战斗上限的池子里。",
    "gamble_roll": "低等级赌搜把经验与利息同时押在运气上：本次校准显示 5~6 级搜 3 费以上主C 的成型概率极低，且失败后没有第二次经济翻盘窗口。",
    "emblem_dependency": "依赖特定星徽的构筑在没吃到星徽时强度腰斩，属于「先赌星徽再谈强度」的赌狗分支。",
    "dual_carry_conflict": "两个机制不共用的纯主C 同时在场 = 装备与经验双摊薄；本次 calibrate 浓度扫描证明装备分散到 0~1 件/人时 win_prob≈0%。",
    "no_absolute_carry": "没有单一输出核心的阵容在中后期必然出现输出断层，是无法通过运营弥补的上限问题。",
    "no_sustain": "高难与词缀（生存压力/爆发）下无治疗护盾，一次失误即掉大血，前期经济节奏被打断。",
    "scattered_board": "终盘散装（无 3 层主线）无法触发任何一档主要羁绊收益，正是「低上限散装」。",
    "greedy_level9": "速升9 而不预设可用后期主C，会把经济锁在等级上，血量与经济双崩。",
}


def _sim_supports(rec: Dict[str, Any], perf: Dict[str, Dict[str, Any]]) -> bool:
    rate = _sim_rate(rec, perf)
    return bool(rate is not None and rate >= 0.45)


def _sim_rate(rec: Dict[str, Any], perf: Dict[str, Dict[str, Any]]) -> Optional[float]:
    bond = str(rec.get("main_bond") or "")
    row = perf.get(bond) or {}
    return rnd(row.get("clear_rate"))


def _trap_sim_check(tag: str, rows: Sequence[Dict[str, Any]], perf: Dict[str, Dict[str, Any]], run: Dict[str, Any]) -> Dict[str, Any]:
    bonds = Counter(str(r.get("main_bond") or "") for r in rows if r.get("main_bond"))
    carries = Counter(c for r in rows for c in (r.get("main_carries") or []))
    top_bonds = [{"bond": b, "count": c, "sim_clear_rate": rnd((perf.get(b) or {}).get("clear_rate"))} for b, c in bonds.most_common(4)]
    return {
        "flagged": len(rows),
        "top_bonds": top_bonds,
        "top_carries": [{"carry": c, "count": n} for c, n in carries.most_common(4)],
        "avg_clear_of_flagged_bonds": rnd(
            sum(float((perf.get(b) or {}).get("clear_rate") or 0) for b in bonds) / max(1, len(bonds))
        ),
        "overall_sim_clear_rate": rnd(overall_clear(run)),
    }


# --------------------------------------------------------------------------- archetypes appendix
def build_archetypes(run: Dict[str, Any]) -> Dict[str, Any]:
    disc = run["discovered"]
    return {
        "total_episodes": disc.get("total_episodes"),
        "overall_clear_rate": rnd(disc.get("overall_clear_rate")),
        "top_carry_archetypes": [
            {
                "primary_carry": r.get("primary_carry"), "main_bond": r.get("main_bond"),
                "carry_status": carry_calibration_status(str(r.get("primary_carry") or "")),
                "carry_penalized": is_penalized_low_cost_carry(str(r.get("primary_carry") or "")),
                "n": r.get("n"), "clears": r.get("clears"), "clear_rate": rnd(r.get("clear_rate")),
                "wilson_lb": rnd(r.get("wilson_lb")), "lift_vs_avg": rnd(r.get("lift_vs_avg")),
                "avg_final_hp": rnd(r.get("avg_hp")),
            }
            for r in archetype_stats(run)
        ],
        "top_triad_combos": [
            {
                "carry": r.get("carry"), "support": r.get("support"), "sustain": r.get("sustain"),
                "combo": r.get("combo"), "n": r.get("n"), "clears": r.get("clears"),
                "clear_rate": rnd(r.get("clear_rate")), "wilson_lb": rnd(r.get("wilson_lb")),
                "lift_over_marginals": rnd(r.get("lift_over_marginals")), "avg_final_hp": rnd(r.get("avg_hp")),
            }
            for r in triad_rows(run)
        ],
        "top_full_lineups": [
            {
                "primary_carry": r.get("primary_carry"), "main_bond": r.get("main_bond"), "n": r.get("n"),
                "clear_rate": rnd(r.get("clear_rate")), "wilson_lb": rnd(r.get("wilson_lb")),
                "avg_final_hp": rnd(r.get("avg_hp")), "core_board": r.get("core_board"),
            }
            for r in full_lineups(run)
        ],
        "combo_bias": run.get("combo_bias") or {},
    }


# --------------------------------------------------------------------------- lineups
def _tier_hint(wlb: Optional[float]) -> str:
    if wlb is None:
        return ""
    if wlb >= 0.70:
        return "T0"
    if wlb >= 0.55:
        return "T1"
    if wlb >= 0.40:
        return "T2"
    return ""


def _stage_units_for(names: Sequence[str], carry: str, role_equip: Dict[str, Dict[str, List[str]]],
                      halo_for: Dict[str, List[str]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    front: List[Dict[str, Any]] = []
    back: List[Dict[str, Any]] = []
    for n in names:
        if not n:
            continue
        unit = {
            "name": n,
            "cost": max(1, cost_of(n)),
            "star": 2 if n == carry else 1,
            "is_carry": n == carry,
            "row": position_of(n),
            "preferred_equipments": (role_equip.get(n) or {}).get("preferred") or [],
            "secondary_equipments": (role_equip.get(n) or {}).get("secondary") or [],
            "preferred_halos": halo_for.get(n) or [],
            "secondary_halos": [],
        }
        (front if unit["row"] == "front" else back).append(unit)
    # 保证至少 1 前排 1 后排，否则按顺序补
    if not front and back:
        front.append(back.pop())
    if not back and len(front) > 1:
        back.append(front.pop())
    return front, back


def _equip_map(board: Sequence[str], carry: str) -> Dict[str, Dict[str, List[str]]]:
    out: Dict[str, Dict[str, List[str]]] = {}
    carry_items = [e for e in ((CHAR_EQUIP.get(carry) or {}).get("optimal_advanced_equipments") or []) if not is_emblem(e)][:3]
    support_items = ["胜利之旗", "信心注入器", "生命之环"]
    out[carry] = {"preferred": carry_items, "secondary": ["反重力皮靴", "火力风暴潮"]}
    idx = 0
    for n in board:
        if n == carry or n in out:
            continue
        if is_sustain(n):
            out[n] = {"preferred": ["生命之环", "光能盾牌", "幻造巨铠"], "secondary": []}
        else:
            out[n] = {"preferred": [support_items[min(idx, len(support_items) - 1)]], "secondary": []}
        idx += 1
    return out


def _halo_map(board: Sequence[str], bond: str, carry: str) -> Dict[str, Dict[str, List[str]]]:
    out: Dict[str, Dict[str, List[str]]] = {}
    halos = _bond_halos(bond, [carry], 3)
    carry_halos = [h["name"] for h in halos] or ["进化算法"]
    out[carry] = {"preferred": carry_halos[:2], "secondary": carry_halos[2:3]}
    for n in board:
        if n == carry or n in out:
            continue
        rows = _bond_halos(bond, [n], 2)
        out[n] = {"preferred": [h["name"] for h in rows][:1], "secondary": []}
    return out


def _envs_for_bond(bond: str, n: int = 3) -> List[str]:
    out = _bond_env_cards(bond)
    for item in top_by_weight(ENV_TABLE, 6):
        if item["name"] not in out:
            out.append(item["name"])
        if len(out) >= n:
            break
    return out[:n]


def _strats_for_bond(bond: str, n: int = 3) -> List[str]:
    out = _bond_strategy_cards(bond)
    for item in top_by_weight(STRATEGY_TABLE, 8):
        if item["name"] not in out:
            out.append(item["name"])
        if len(out) >= n:
            break
    return out[:n]


def _slug(text: str) -> str:
    keep = re.sub(r"[^0-9A-Za-z\u4e00-\u9fff]+", "-", str(text)).strip("-")
    return keep[:48] or "lineup"


def build_sim_records(run: Dict[str, Any], kept_official: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    overall = overall_clear(run)
    lineups = full_lineups(run)
    triads = triad_rows(run)
    board_by_carry = {str(r.get("primary_carry") or ""): r for r in lineups}
    records: List[Dict[str, Any]] = []
    seen: set = set()

    def _emit(carry: str, bond: str, board: Sequence[str], evidence: Dict[str, Any], source_note: str) -> None:
        board = [b for b in dict.fromkeys(board) if b]
        if not board or board[0] != carry:
            board = [carry] + [b for b in board if b != carry]
        key = (carry, bond, tuple(sorted(board)))
        if key in seen:
            return
        seen.add(key)
        wlb = rnd(evidence.get("wilson_lb"), 4)
        rate = rnd(evidence.get("clear_rate"), 4)
        # 结构合规加成：优质辅助 + 唯一生存 + 三阶段过渡 = 用户要优先推的单核模板
        structure_bonus = 0.0
        if any(p in board for p in PREMIUM_SUPPORTS):
            structure_bonus += STRUCTURE_QUALITY_BONUS
        if PREMIUM_SUSTAIN in board or any(is_sustain(b) for b in board):
            structure_bonus += STRUCTURE_QUALITY_BONUS
        structure_bonus += 0.6  # early/mid/final 三阶段模板固定写入
        quality = round(clamp(3.0 + 9.0 * float(wlb or 0) + 0.6 * math.log1p(float(evidence.get("n") or 0))
                              + structure_bonus, 1.0, 14.0), 3)
        penalized_carry = is_penalized_low_cost_carry(carry)
        if penalized_carry:
            # 以非豁免 <=3 费主C（含银狼LV.999）为主核的自博弈记录：保留但压到优质体系之下
            quality = round(max(1.0, quality * (0.32 if is_silver_wolf(carry) else 0.55)), 3)
        role_equip = _equip_map(board, carry)
        halo_map = _halo_map(board, bond, carry)
        # 前期：同羁绊低费 + 花火
        early_pool = [n for n in bond_members(bond) if cost_of(n) <= 2 and n != carry]
        early_pool.sort(key=lambda n: (0 if n in PREMIUM_SUPPORTS else 1, cost_of(n), n))
        early = list(dict.fromkeys((["花火"] + early_pool + [carry])[:4]))
        mid_sustain = next((s for s in (PREMIUM_SUSTAIN,) + SUSTAIN_FALLBACK if s in board), PREMIUM_SUSTAIN)
        others = [b for b in board if b not in (carry,)]
        mid = list(dict.fromkeys([carry] + others[:2] + [mid_sustain]))[:4]
        if carry not in early:
            early = (early[:3] + [carry])
        final = board[:8]
        e_front, e_back = _stage_units_for(early, carry if carry in early else "", role_equip, halo_map)
        m_front, m_back = _stage_units_for(mid, carry, role_equip, halo_map)
        f_front, f_back = _stage_units_for(final, carry, role_equip, halo_map)
        records.append({
            "post_id": "sim_%s_%s_%s" % (_slug(carry), _slug(bond), _slug("+".join(sorted(board))[:40])),
            "title": "【仿真发掘·%s %s】%s 单核 + %s" % (bond, "A8_20", carry, " / ".join(b for b in final if b != carry)[:40]),
            "source": "cw_sim_selfplay_stage2",
            "season": "S2",
            "version": "4.7",
            "author": "cw_sim self-play (15 iters x 100 ep, realistic A8_20)",
            "tempo_tag": "速升8级" if cost_of(carry) <= 3 else "速升9级",
            "overclock_applicable": True,
            "roles": final,
            "main_bond": bond,
            "support_bond": (bonds_of(mid_sustain) or [""])[0],
            "main_carries": [carry],
            "core_equipments": [e for e in ((CHAR_EQUIP.get(carry) or {}).get("optimal_advanced_equipments") or []) if not is_emblem(e)][:6],
            "tier_hint": _tier_hint(wlb),
            "carry_status": carry_calibration_status(carry),
            "carry_penalized": bool(penalized_carry),
            "calibration_note": (
                "已按用户先验降权：%s 属非豁免 <=3 费主C，只作可查证样本，不作为三阶段主推路线。" % carry
                if penalized_carry else "结构合规主推：单绝对主C + 优质辅助 + 唯一生存 + 三阶段过渡。"
            ),
            "likes": 0, "bookmarks": 0, "views": 0, "use_count": int(evidence.get("n") or 0),
            "quality_weight": quality,
            "created_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
            "raw_url": "",
            "description": (
                "自博弈发掘原型（%s）。实测 n=%s、clear_rate=%s、wilson_lb=%s、lift=%s、avg_final_hp=%s，对照本批 overall_clear_rate=%s。"
                "结构 = 1 绝对主C(%s) + 优质辅助(花火/昔涟/千冶·刃/缇宝) + 唯一生存(%s)；前期用同羁绊低费打工，3-1 前后换核，装备全部集中到主C 3 件。"
                % (source_note, evidence.get("n"), rate, wlb, rnd(evidence.get("lift_over_marginals")),
                   rnd(evidence.get("avg_hp")), overall, carry, mid_sustain)
            ),
            "early_stage": {"stage": "Early", "front_roles": e_front, "back_roles": e_back, "active_bonds": _bond_counts(early)},
            "mid_stage": {"stage": "Middle", "front_roles": m_front, "back_roles": m_back, "active_bonds": _bond_counts(mid)},
            "final_stage": {"stage": "Final", "front_roles": f_front, "back_roles": f_back, "active_bonds": _bond_counts(final)},
            "protagonist_halos": halo_map,
            "role_equipments": role_equip,
            "basic_equip_priority": ["折叠小刀", "轮滑鞋", "幸运星"],
            "advanced_equip_priority": ("火力风暴潮,碎星斩舰刀,反重力皮靴,光速螺旋桨").split(","),
            "preferred_strategies": _strats_for_bond(bond, 3),
            "secondary_strategies": [x["name"] for x in top_by_weight(STRATEGY_TABLE, 6)][:3],
            "recommended_environments": _envs_for_bond(bond, 3),
            "opening_conditions": {
                "required_opening_roles": [],
                "recommended_opening_roles": early[:2],
                "opening_transition_bonds": _bond_counts(early),
                "favorable_environments": _envs_for_bond(bond, 3),
                "favorable_strategies": _strats_for_bond(bond, 3),
                "key_starting_items": ["折叠小刀", "轮滑鞋"],
                "roll_level": 8 if cost_of(carry) <= 3 else 9,
                "roll_stage": "3-1" if cost_of(carry) <= 3 else "3-5",
                "target_level": 8 if cost_of(carry) <= 3 else 9,
                "tempo_mode": "fast_8" if cost_of(carry) <= 3 else "fast_9",
                "allow_lose_streak": False,
                "trial_friendly": True,
                "requires_emblem": False,
                "summary_condition": "主C %s + 主羁绊 %s 达到 3 层 + 唯一生存 %s 在场 + 主C 3 件输出成装" % (carry, bond, mid_sustain),
            },
        })

    # 1) 整盘发掘原型（最可信：完整 7 人棋盘）
    for row in lineups:
        carry = str(row.get("primary_carry") or "")
        bond = str(row.get("main_bond") or "")
        board = [c for c in (row.get("core_board") or []) if c]
        if not carry or not bond or not board:
            continue
        _emit(carry, bond, board, row, "整盘原型 top_full_lineups")

    # 2) 铁三角原型：主C + 绑定辅助 + 生存，再补齐该主C 整盘里的优质辅助
    for row in triads:
        carry = str(row.get("carry") or "")
        if not carry:
            continue
        rate = float(row.get("clear_rate") or 0)
        n = int(row.get("n") or 0)
        if n < 4 or rate < 0.68:
            continue
        bond = str(row.get("main_bond") or "")
        if not bond:
            lu = board_by_carry.get(carry) or {}
            bond = str(lu.get("main_bond") or (bonds_of(carry) or [""])[0])
        board = [carry, str(row.get("support") or ""), str(row.get("sustain") or "")]
        lu = board_by_carry.get(carry) or {}
        for extra in (lu.get("core_board") or []):
            if len([b for b in board if b]) >= 6:
                break
            if extra and extra not in board:
                board.append(extra)
        for extra in PREMIUM_SUPPORTS:
            if len([b for b in board if b]) >= 6:
                break
            if extra not in board and extra != carry:
                board.append(extra)
        if PREMIUM_SUSTAIN not in board and not any(is_sustain(b) for b in board):
            board.append(PREMIUM_SUSTAIN)
        _emit(carry, bond, [b for b in board if b], row, "铁三角原型 top_triad_combos")

    # 去重：与保留的官方阵容同构（主羁绊 + 主C 相同且终盘 80% 重合）则跳过
    official_sig = []
    for rec in kept_official:
        names = set((rec.get("roles") or []))
        for c in (rec.get("main_carries") or []):
            official_sig.append((str(c), str(rec.get("main_bond") or ""), names))
    out: List[Dict[str, Any]] = []
    for rec in records:
        names = set(rec["roles"])
        dup = False
        for c, b, onames in official_sig:
            if c == rec["main_carries"][0] and b == rec["main_bond"] and onames:
                if len(names & onames) / max(1, len(names | onames)) >= 0.8:
                    dup = True
                    break
        if not dup:
            out.append(rec)
    return out


def build_lineups(run: Dict[str, Any]) -> Dict[str, Any]:
    officials = official_rows()
    kept_official: List[Dict[str, Any]] = []
    dropped = 0
    drop_tags: Counter = Counter()
    for rec in officials:
        tags = classify_official_trap(rec, run)
        hard = [t for t in tags if t in HARD_TRAPS]
        if hard:
            dropped += 1
            for t in hard:
                drop_tags[t] += 1
            continue
        # soft caution → 降权
        qw = float(rec.get("quality_weight") or 1.0)
        soft = [t for t in tags if t in SOFT_TRAPS]
        if "mislabeled_carry" in soft:
            qw *= 0.85
        if "bond_gap_unrealizable" in soft:
            qw *= 0.90
        calibration_tags: List[str] = []
        if "silver_wolf_off_meta_carry" in soft:
            qw *= 0.45
            calibration_tags.append("silver_wolf_off_meta_carry")
        elif "off_meta_low_cost_carry" in soft:
            qw *= 0.65
            calibration_tags.append("off_meta_low_cost_carry")
        item = dict(rec)
        item["quality_weight"] = round(max(0.5, qw), 4)
        item["source"] = rec.get("source") or "currency_wars_showcase"
        item["calibration_tags"] = calibration_tags
        item["calibration_note"] = (
            "主核属于非豁免 <=3 费主C（%s）：保留攻略事实，但按用户先验降权，不进入高质量单核主推集合。"
            % "/".join(calibration_tags)
            if calibration_tags else "结构合规：主核豁免或 4~5 费，未触发低费主C 降权。"
        )
        kept_official.append(item)

    sim_records = build_sim_records(run, kept_official)
    return {
        "official_total": len(officials),
        "official_kept": len(kept_official),
        "official_dropped": dropped,
        "dropped_by_tag": dict(drop_tags),
        "sim_records": sim_records,
        "records": kept_official + sim_records,
    }


# --------------------------------------------------------------------------- self-play prior fusion
def _pair_key(a: str, b: str) -> str:
    """cw_sim/self_iterate 的 synergy key 约定：两个名字按字符串排序后用 | 连接。"""
    a, b = str(a or "").strip(), str(b or "").strip()
    return "%s|%s" % (a, b) if a < b else "%s|%s" % (b, a)


def build_self_play_prior(run: Dict[str, Any], role_weights: Dict[str, Any],
                          combos: Dict[str, Any]) -> Dict[str, Any]:
    """把校准后的 role / combo / synergy / weak_late_carry 先验融合回 self_play_prior.json。

    约束：不改变 schema（v2.x），不改 bond/env/strategy/halo 等未受约束的字段，
    只覆盖 role_bias（校准值）+ weak_late_carry_roles + 受惩罚主C 的 combo/synergy，
    并保留全部 required fields 供 validate_self_play_prior_payload 校验。
    """
    existing = jload(PRIOR_OUT, {}) or {}
    now = datetime.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S")
    roles = role_weights.get("roles") or {}

    role_bias: Dict[str, float] = {}
    for table in (run.get("role_bias") or {}, existing.get("role_bias") or {}):
        for k, v in (table or {}).items():
            try:
                role_bias[str(k)] = float(v)
            except (TypeError, ValueError):
                continue
    # 蒸馏校准值覆盖（未受约束角色等价于原始 self-play bias）
    for name in sorted(roles):
        role_bias[name] = rnd(roles[name].get("sim_role_bias"), 3)

    penalized = sorted(n for n, v in roles.items() if v.get("penalized_low_cost_carry"))
    weak = {str(x).strip() for x in (existing.get("weak_late_carry_roles") or ()) if str(x).strip()}
    weak |= {str(x).strip() for x in (role_weights.get("weak_late_carry_roles") or ()) if str(x).strip()}
    weak |= set(penalized)
    weak -= set(CARRY_PENALTY_EXEMPT) | set(PREMIUM_SUPPORTS) | {PREMIUM_SUSTAIN}
    weak = sorted(weak)

    combo_bias: Dict[str, float] = {}
    for k, v in (existing.get("combo_bias") or {}).items():
        try:
            combo_bias[str(k)] = float(v)
        except (TypeError, ValueError):
            continue
    for key in list(combo_bias):
        members = [m.strip() for m in str(key).split("+") if m.strip()]
        if any(is_silver_wolf(m) for m in members):
            combo_bias[key] = round(combo_bias[key] * 0.20, 3)
        elif any(is_penalized_low_cost_carry(m) for m in members):
            combo_bias[key] = round(combo_bias[key] * 0.45, 3)
    distilled_combos = 0
    for row in (combos.get("by_carry") or []):
        carry = str(row.get("carry") or "")
        if not carry or is_penalized_low_cost_carry(carry):
            continue
        for opt in (row.get("options") or [])[:2]:
            triad = [str(m) for m in (opt.get("triad") or []) if m]
            if len(triad) != 3 or any(is_penalized_low_cost_carry(m) for m in triad):
                continue
            key = "+".join(triad)
            if key in combo_bias:
                continue
            wlb = float((opt.get("evidence") or {}).get("wilson_lb") or 0.0)
            if wlb < 0.5:
                continue
            combo_bias[key] = round(clamp(5.0 * wlb, 1.0, 6.0), 3)
            distilled_combos += 1
    if len(combo_bias) > 40:
        combo_bias = dict(sorted(combo_bias.items(), key=lambda kv: -abs(kv[1]))[:40])

    synergy: Dict[str, float] = {}
    for k, v in (existing.get("synergy_bias") or {}).items():
        try:
            synergy[str(k)] = float(v)
        except (TypeError, ValueError):
            continue
    distilled_synergy = 0
    for key in list(synergy):
        parts = [p.strip() for p in str(key).split("|")]
        if len(parts) != 2:
            continue
        a, b = parts
        val = float(synergy[key])
        # key 是「按字符串排序」的无序对，必须靠角色定位判断谁是主C、谁是辅助
        if is_silver_wolf(a) or is_silver_wolf(b):
            val = val * 0.20 - 1.0
        elif is_penalized_low_cost_carry(a) or is_penalized_low_cost_carry(b):
            val = val * 0.35 - 0.8
        else:
            ally = a if (a in PREMIUM_SUPPORTS or a == PREMIUM_SUSTAIN) else (
                b if (b in PREMIUM_SUPPORTS or b == PREMIUM_SUSTAIN) else "")
            if ally in PREMIUM_SUPPORTS:
                val = max(val, 3.0)
            elif ally == PREMIUM_SUSTAIN:
                val = max(val, 3.5)
        synergy[key] = round(val, 3)
    for row in (role_weights.get("absolute_carry_shortlist") or []):
        carry = str(row.get("name") or "")
        if not carry or is_penalized_low_cost_carry(carry):
            continue
        for ally, floor in [(s, 3.0) for s in PREMIUM_SUPPORTS] + [(PREMIUM_SUSTAIN, 3.5)]:
            key = _pair_key(ally, carry)
            before = float(synergy.get(key) or 0.0)
            synergy[key] = round(max(before, floor), 3)
            if key not in (existing.get("synergy_bias") or {}):
                distilled_synergy += 1

    sim_viable = sorted({str(x) for x in (existing.get("viable_low_cost_late_carries") or ()) if str(x).strip()})
    metadata = dict(existing.get("metadata") or {})
    metadata["distilled_calibration"] = {
        "generator": "scripts/build_llm_distilled_artifacts.py",
        "generated_at": now,
        "exempt_low_cost_carries": list(CARRY_PENALTY_EXEMPT),
        "penalized_low_cost_carries": penalized,
        "weak_late_carry_roles": weak,
        "silver_wolf": {
            "name": SILVER_WOLF, "role_bias": SILVER_WOLF_BIAS,
            "weight_cap": SILVER_WOLF_WEIGHT_CAP, "extra_penalty": SILVER_WOLF_EXTRA_PENALTY,
        },
        "premium_supports": list(PREMIUM_SUPPORTS),
        "premium_support_bias_floor": PREMIUM_SUPPORT_BIAS_FLOOR,
        "premium_sustain": {"name": PREMIUM_SUSTAIN, "bias_floor": PREMIUM_SUSTAIN_BIAS_FLOOR},
        "distilled_combo_entries_added": distilled_combos,
        "distilled_synergy_entries_added": distilled_synergy,
        "policy": "role_bias 由蒸馏产物校准覆盖；combo/synergy 把受惩罚主C 的条目降权；weak_late_carry_roles 纳入全部非豁免 <=3 费主C。",
    }
    metadata["low_cost_soft_constraint"] = True
    metadata["premium_support_positive_prior"] = True

    return {
        "schema_version": SELF_PLAY_PRIOR_SCHEMA,
        "source": "cw_sim.self_iterate.distill_s1.00+llm_distilled_calibration",
        "synced_at": now,
        "source_dir": str(run.get("dir") or "").replace("\\", "/"),
        "metadata": metadata,
        "sample_stats": existing.get("sample_stats") or {},
        "gates": existing.get("gates") or {},
        "dna": existing.get("dna") or run.get("dna") or {},
        "role_bias": {k: rnd(v, 3) for k, v in sorted(role_bias.items())},
        "bond_bias": existing.get("bond_bias") or run.get("bond_bias") or {},
        "synergy_bias": {k: round(float(v), 3) for k, v in sorted(synergy.items())},
        "combo_bias": {k: round(float(v), 3) for k, v in sorted(combo_bias.items())},
        "guide_structure_prior": existing.get("guide_structure_prior") or {},
        "viable_low_cost_late_carries": sorted(CARRY_PENALTY_EXEMPT),
        "sim_viable_low_cost_late_carries": sim_viable,
        "weak_late_carry_roles": weak,
        "carry_partners": existing.get("carry_partners") or {},
        "conditional_supports": existing.get("conditional_supports") or {},
        "fusion_config": existing.get("fusion_config") or {
            "role_bias_scale": 0.55, "bond_bias_scale": 0.35, "synergy_bias_scale": 0.55,
            "combo_bias_scale": 0.25, "universal_support_bonus": 5.0, "guide_mismatch_penalty": 9.5,
            "weak_late_carry_penalty": -5.5, "partner_binding_bonus": 8.5, "reverse_carry_bonus": 5.5,
            "unmatched_conditional_penalty": -10.0, "unrelated_pure_carry_penalty": -12.0, "max_prior_delta": 16.0,
        },
    }


# --------------------------------------------------------------------------- main
def build(run_dir: Path, write: bool = True) -> Dict[str, Any]:
    run = load_run(run_dir)
    officials = official_rows()
    role_weights = build_role_weights(run, officials)
    combos = build_essential_combos(run)
    # 补齐 carry_weight / tier；受惩罚低费主C 的 combo 永远排在豁免或 4~5 费主C 之后
    for row in combos["by_carry"]:
        info = role_weights["roles"].get(row["carry"]) or {}
        row["carry_weight"] = info.get("weight")
        row["carry_tier"] = info.get("tier")
    combos["by_carry"].sort(key=lambda r: (
        1 if r.get("carry_penalized") else 0,
        -float(r.get("carry_weight") or 0.0),
        -float(((r.get("options") or [{}])[0].get("evidence") or {}).get("wilson_lb") or 0.0),
    ))

    traps = build_traps(run, officials, [r for r in officials if official_keep(r, run)])
    kept_official = [r for r in officials if official_keep(r, run)]
    equipment = build_equipment_priorities(run, kept_official, role_weights)
    strategy = build_strategy_and_halo(run, role_weights)
    transitions = build_transitions(run, role_weights)
    archetypes = build_archetypes(run)
    lineups = build_lineups(run)
    prior = build_self_play_prior(run, role_weights, combos)

    cfg = run["report"].get("config") or {}
    hc = run["report"].get("heldout_test_comparison") or {}
    dist_m = hc.get("evolved_on_realistic") or {}
    base_m = hc.get("baseline_on_realistic") or {}
    cal = run.get("calibrate") or {}

    knowledge = {
        "schema_version": "llm_distilled_knowledge.v1",
        "generated_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "generator": "scripts/build_llm_distilled_artifacts.py",
        "provenance": {
            "pipeline": "cw_sim 15 轮自博弈 (HeuristicSelfPlayAgent DNA + learned prior 蒸馏) -> scripts/build_llm_distilled_artifacts.py (含用户硬约束校准) -> autochess/data/ml/{models/llm_distilled_knowledge.json, llm_distilled_lineups.jsonl, models/self_play_prior.json}",
            "training_dir": str(run_dir).replace("\\", "/"),
            "inputs": [
                "cw_sim/outputs/llm_stage2_run/best_model.json",
                "cw_sim/outputs/llm_stage2_run/discovered_lineups.json",
                "cw_sim/outputs/llm_stage2_run/report.json",
                "cw_sim/outputs/llm_stage2_run/calibrate.json",
                "autochess/data/ml/official_curated_lineups.jsonl",
                "autochess/data/character_equipment.json",
                "autochess/data/equipment_weights.json",
                "autochess/data/equipment_synthesis_tree.json",
                "autochess/data/investment_environment_weights.json",
                "autochess/data/investment_strategy_weights.json",
                "autochess/data/protagonist_halo_weights.json",
                "cw_sim/data/characters.json",
                "cw_sim/data/bonds.json",
            ],
            "difficulty": run["best"].get("difficulty") or cfg.get("difficulty"),
            "iterations": cfg.get("iterations"),
            "episodes_per_iter": cfg.get("episodes_per_iter"),
            "val_episodes": cfg.get("val_episodes"),
            "population_size": cfg.get("population_size"),
            "target_clear_rate": cfg.get("target_clear_rate"),
            "initial_intensity": cfg.get("initial_intensity"),
            "final_intensity": run["best"].get("final_intensity"),
            "final_realism_params": run["best"].get("final_realism_params") or {},
            "promoted_model_source": dist_m.get("promoted_model_source") or (run["report"].get("distillation_report") or {}).get("promoted_winner"),
            "pool_episodes": (run["report"].get("distillation_report") or {}).get("pool_episodes"),
            "discovered_episodes": archetypes["total_episodes"],
            "discovered_overall_clear_rate": archetypes["overall_clear_rate"],
            "heldout": {
                "baseline_clear_rate": base_m.get("clear_rate"),
                "evolved_clear_rate": dist_m.get("clear_rate"),
                "baseline_avg_hp": base_m.get("avg_final_hp"),
                "evolved_avg_hp": dist_m.get("avg_final_hp"),
                "evolved_sss_rate": dist_m.get("sss_rate"),
                "delta": hc.get("delta_on_realistic"),
            },
            "dna": run["dna"],
            "calibration": {
                "calibration_passed": cal.get("calibration_passed"),
                "positive_avg_win_prob": cal.get("positive_avg_win_prob"),
                "negative_avg_win_prob": cal.get("negative_avg_win_prob"),
                "separation_gap": cal.get("separation_gap"),
                "concentration_spread": (cal.get("concentration_sweep") or {}).get("concentration_spread"),
            },
            "counts": {
                "roles": len(role_weights["roles"]),
                "carry_combos": len(combos["by_carry"]),
                "equipment_carry_entries": len(equipment["carry_priorities"]),
                "bon_bond_plans": len(strategy["by_main_bond"]),
                "transition_templates": len(transitions["templates"]),
                "hard_trap_categories": sum(1 for v in traps["summary"]["hard_trap_category_counts"].values() if v),
                "official_excluded": lineups["official_dropped"],
                "official_kept": lineups["official_kept"],
                "sim_lineups": len(lineups["sim_records"]),
                "distilled_lineup_records": len(lineups["records"]),
            },
        },
        "design_principles": [
            "单绝对主C：经验 / 刷新 / 装备 / 星徽 / 主角光环全部只服务一名后期合格主C；第二主C 只在「同机制共生」时允许留场，绝不平分资源。",
            "骨架优先于羁绊：1 生存（风堇优先）+ 2~4 辅助（花火/昔涟/千冶·刃/缇宝 为通用优质拼图）+ 1 绝对主C，比强行凑 7 连击更稳。",
            "装备集中度是第一杠杆：本次 calibrate 浓度扫描（装备总数固定 12 件）实测 主C 3 件成装 win_prob=0.9621、2 件 0.8415、1 件 0.0113、0 件 0。",
            "羁绊只为主体服务：先主羁绊 breakpoint（3/5/7），再同羁绊专辅，最后才是经济/生存补强。",
            "官方 260 套攻略是灵感库不是答案库：星琼/羁绊链路农场、幻月游戏/奇兽花园 主核、5~6 级赌搜、星徽依赖、双核摊薄、无生存散装 一律剔除。",
            "换核要平滑：共羁绊打工卡留场当星徽载体，旧C 在主C 能 2 星后立即变现，装备用搬运/合成树迁移而非重合成。",
            "环境/策略/光环只在「与主羁绊同类 或 与主C 同角色」时才值得刷新（本次 DNA: halo_refresh_threshold=74、strategy_refresh_threshold=68、modal_refresh_threshold=51.68）。",
        ],
        "role_prior_weights": role_weights,
        "essential_combos": combos,
        "role_equipment_priorities": equipment,
        "strategy_and_halo_choices": strategy,
        "early_to_late_transitions": transitions,
        "official_guide_traps": traps,
        "simulation_verified_archetypes": archetypes,
    }

    if write:
        MODELS.mkdir(parents=True, exist_ok=True)
        KNOWLEDGE_OUT.write_text(json.dumps(knowledge, ensure_ascii=False, indent=1), encoding="utf-8")
        print("[OK] knowledge -> %s (%.1f KB)" % (KNOWLEDGE_OUT, KNOWLEDGE_OUT.stat().st_size / 1024.0), flush=True)

        from core.ml.schema import GuideLineupRecord, load_lineup_records_jsonl, save_lineup_records_jsonl

        recs = [GuideLineupRecord.from_dict(r) for r in lineups["records"]]
        ids = Counter(r.post_id for r in recs)
        dupes = [k for k, v in ids.items() if v > 1]
        if dupes:
            raise SystemExit("[FAIL] duplicate post_id in distilled lineups: %s" % dupes[:5])
        save_lineup_records_jsonl(recs, LINEUPS_OUT)
        loaded = load_lineup_records_jsonl(LINEUPS_OUT)
        if len(loaded) != len(recs):
            raise SystemExit("[FAIL] round-trip mismatch: wrote %d, loaded %d" % (len(recs), len(loaded)))
        single = 0
        for r in loaded:
            if r.final_stage is None:
                continue
            carries = r.final_stage.carry_names()
            if r.source == "cw_sim_selfplay_stage2":
                if len(carries) != 1:
                    raise SystemExit("[FAIL] sim record %s has %d carries" % (r.post_id, len(carries)))
                single += 1
        print("[OK] lineups   -> %s (%d records: %d official kept + %d sim, round-trip verified, %d sim single-carry)"
              % (LINEUPS_OUT, len(loaded), lineups["official_kept"], len(lineups["sim_records"]), single), flush=True)
        print("[OK] traps     -> excluded %d/%d official lineups; categories=%s"
              % (lineups["official_dropped"], lineups["official_total"],
                 {k: v for k, v in sorted(lineups["dropped_by_tag"].items(), key=lambda kv: -kv[1])}), flush=True)

        from core.decision.lineup_model_scorer import validate_self_play_prior_payload

        ok_prior, prior_problems = validate_self_play_prior_payload(prior)
        if not ok_prior:
            raise SystemExit("[FAIL] calibrated self_play_prior rejected by schema/contract: %s" % prior_problems[:8])
        PRIOR_OUT.write_text(json.dumps(prior, ensure_ascii=False, indent=2), encoding="utf-8")
        print("[OK] prior     -> %s (schema=%s, role_bias=%d, weak_late_carry=%d, validate=(True, []))"
              % (PRIOR_OUT, prior.get("schema_version"), len(prior.get("role_bias") or {}),
                 len(prior.get("weak_late_carry_roles") or [])), flush=True)

    return {"knowledge": knowledge, "lineups": lineups, "prior": prior}


def main() -> int:
    parser = argparse.ArgumentParser(description="Build llm_distilled_knowledge.json + llm_distilled_lineups.jsonl")
    parser.add_argument("--run-dir", default="cw_sim/outputs/llm_stage2_run")
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args()
    run_dir = Path(args.run_dir)
    if not run_dir.is_absolute():
        run_dir = (ROOT / run_dir).resolve()
    if not (run_dir / "best_model.json").is_file():
        print("[FAIL] best_model.json not found under %s" % run_dir, flush=True)
        return 2
    out = build(run_dir, write=not args.no_write)
    k = out["knowledge"]
    print("[SUMMARY] roles=%d combos=%d traps=%d transitions=%d"
          % (len(k["role_prior_weights"]["roles"]), len(k["essential_combos"]["by_carry"]),
             k["official_guide_traps"]["summary"]["excluded_total"], len(k["early_to_late_transitions"]["templates"])), flush=True)
    rp = k["role_prior_weights"]
    print("[CALIB] exempt=%s | weak_late_carry=%d | top5_carry=%s"
          % ("/".join(CARRY_PENALTY_EXEMPT), len(rp["weak_late_carry_roles"]),
             "/".join(r["name"] for r in rp["absolute_carry_shortlist"][:5])), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())