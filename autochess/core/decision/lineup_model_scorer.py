# -*- coding: utf-8 -*-
"""core/decision/lineup_model_scorer.py - ONNX Runtime + 官方三阶段攻略库统一阵容推理中枢。"""
from __future__ import annotations

import json, logging, os, re, threading; from pathlib import Path; from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from core.decision._duck import _get, _int; from core.decision.mechanics.lineup_commitment import GuideCandidate, LineupCommitmentManager; from core.infra.config import get_data_dir
from core.ml.feature_extractor import (
    ECONOMY_ACTIONS,
    ECONOMY_FEATURE_NAMES,
    FEATURE_NAMES,
    LineupFeatureExtractor,
    extract_economy_macro_features,
); from core.ml.schema import GuideLineupRecord, load_lineup_records_jsonl

logger = logging.getLogger("LineupModelScorer")

_NORM_TITLE_RE = re.compile(r"[\s·•・\-—_：:，,。!！?？「」【】\[\]()（）《》]+"); _RE_STAGE_CODE_NORM = re.compile(r"([1-3])\s*[-－—]\s*(\d+)")

MIN_ROSTER_SIZE_FOR_LOCK: int = 3; SELF_PLAY_PRIOR_ENV: str = "CW_ENABLE_SELF_PLAY_PRIOR"; SELF_PLAY_PRIOR_DISABLED_TAG: str = "disabled(wave0_detached)"; SELF_PLAY_PRIOR_MIN_MAJOR: int = 1
SELF_PLAY_PRIOR_CURRENT_MAJOR: int = 2; SELF_PLAY_PRIOR_REQUIRED_FIELDS: Tuple[str, ...] = ("schema_version", "source", "synced_at", "metadata", "role_bias", "bond_bias")
SELF_PLAY_PRIOR_MAPPING_FIELDS: Tuple[str, ...] = ("role_bias", "bond_bias", "synergy_bias", "combo_bias", "env_bias", "strategy_bias", "halo_bias",
                                                    "env_bond_bias", "bond_strategy_bias", "bond_halo_bias", "affix_bond_bias", "affix_role_bias")

_ROLE_DENY = ("empty", "none", "null", "空", "unknown"); _ITEM_DENY = ("empty", "none", "null", "空"); _ITEM_DENY_EXT = ("empty", "none", "null", "空", "未知")
_EVAL_STAGE_PLANE = {"late": 3, "final": 3, "3": 3, "mid": 2, "middle": 2, "2": 2, "early": 1, "1": 1}; _AFFIX_PREFIXES: Tuple[str, ...] = ("侵蚀•", "侵蚀·", "狂化•", "狂化·")
_AFFIX_AVOID_BONDS: Dict[str, Tuple[str, ...]] = {
    "追忆时耗": ("召唤",), "笑面可惩": ("欢愉",), "破而后立": ("击破",), "能量逃逸": ("能量",),
    "净化身心": ("持续伤害",), "忍无可忍": ("追击", "仙舟舰队", "连击"), "过热保护": ("连击", "追击"), "同步行动": ("连击", "群攻"),
}
_AFFIX_AVOID_CARRY_ROW: Dict[str, str] = {"前台熄火": "前排", "后台熄火": "后排"}; _AFFIX_SURVIVAL_SET: FrozenSet[str] = frozenset({"正当防卫", "重症难题", "永久创伤", "灼热轰炸", "冷冻冬眠", "坠入陷阱", "开局不利"})
_AFFIX_ECONOMY_SET: FrozenSet[str] = frozenset({"融资危机", "供不应求", "成长的烦恼", "变宝为废"})

def _match_state() -> Any:
    try:
        from core.state_machine.match_state import GLOBAL_MATCH_STATE

        return GLOBAL_MATCH_STATE
    except Exception: return None

def _norm_token(text: Any) -> str:
    return _NORM_TITLE_RE.sub("", str(text or "").strip()).lower()

def _norm_dot(text: Any) -> str:
    return str(text or "").strip().replace("•", "·").replace("・", "·")

def _text_matches_candidate(cand_title: str, raw_text: str, target: str) -> bool:
    nt = _norm_token(target)
    if not nt or len(nt) < 2: return False
    nc = _norm_token(cand_title)
    if nc and (nt == nc or (len(nt) >= 3 and (nt in nc or nc in nt))): return True
    nr = _norm_token(raw_text); return bool(nr and len(nt) >= 3 and nt in nr)

def _tag(bucket: List[str], limit: int, text: str) -> None:
    if len(bucket) < limit: bucket.append(text)

def _first_not_none(values: Sequence[Any]) -> Any:
    for value in values:
        if value is not None: return value
    return None

def _env_flag_enabled(name: str) -> bool:
    return str(os.environ.get(name, "") or "").strip().lower() in ("1", "true", "yes", "on", "enable", "enabled")

def _item_name(bp: Any) -> str:
    if isinstance(bp, str): return bp.strip()
    if isinstance(bp, Mapping): return str(bp.get("item_name") or bp.get("name") or "").strip()
    return str(getattr(bp, "item_name", getattr(bp, "name", "")) or "").strip()

def _bag_item_name(bp: Any) -> str:
    if isinstance(bp, str): return bp.strip()
    return str((bp.get("item_name") if isinstance(bp, dict) else getattr(bp, "item_name", "")) or "").strip()

def _clean_names(raw_items: Optional[Sequence[Any]], name_fn: Any, deny: Sequence[str]) -> Tuple[str, ...]:
    out: List[str] = []
    for bp in raw_items or ():
        name = name_fn(bp)
        if name and name.lower() not in deny: out.append(name)
    return tuple(out)

def _count_occupied_roles(units: Optional[Sequence[Any]]) -> int:
    cnt = 0
    for u in units or ():
        if isinstance(u, str): rn = u.strip()
        elif isinstance(u, Mapping):
            if u.get("is_empty", False) or u.get("is_placeholder", False): continue
            if "occupied" in u and not u.get("occupied"): continue
            if "is_occupied" in u and not u.get("is_occupied"): continue
            rn = str(u.get("role_name") or u.get("name") or "").strip()
        else:
            if getattr(u, "is_empty", False) or getattr(u, "is_placeholder", False): continue
            if hasattr(u, "is_occupied") and not getattr(u, "is_occupied"): continue
            rn = str(getattr(u, "role_name", getattr(u, "name", "")) or "").strip()
        if rn and rn.lower() not in _ROLE_DENY: cnt += 1
    return cnt

def _parse_plane_from_stage(raw_stage: Any) -> int:
    m = re.search(r"([1-3])\s*[-－—]\s*\d+", str(raw_stage or "").strip()); return max(1, min(3, _int(m.group(1)))) if m else 0

def _parse_stage_code_and_plane(raw_stage: Any) -> Tuple[str, int]:
    m = _RE_STAGE_CODE_NORM.search(str(raw_stage or "").strip())
    if not m: return "", 0
    try: plane = max(1, min(3, int(m.group(1)))); return f"{plane}-{int(m.group(2))}", plane
    except ValueError: return "", 0

def _plane_from_pop(value: Any, hi: int, lo: int) -> int:
    n = _int(value); return 3 if n >= hi else (2 if n >= lo else (1 if n > 0 else 0))

def _canonical_active_affixes(explicit: Optional[Sequence[str]] = None) -> Tuple[str, ...]:
    raw: Sequence[str] = explicit if explicit is not None else (_get(_match_state(), "enemy_affixes") or ())
    if not raw: return ()
    canon: List[str] = []
    for item in raw:
        s = str(item or "").strip()
        if not s: continue
        for pref in _AFFIX_PREFIXES:
            if s.startswith(pref): s = s[len(pref):].strip(); break
        if s: canon.append(s)
    if "吸星魔王" in canon: canon = canon[canon.index("吸星魔王") + 1:]
    return tuple(canon)

def validate_self_play_prior_payload(payload: Any) -> Tuple[bool, List[str]]:
    if not isinstance(payload, dict): return False, ["payload_not_mapping"]
    problems: List[str] = []
    for key in SELF_PLAY_PRIOR_REQUIRED_FIELDS:
        if key not in payload: problems.append("missing_field:%s" % key)
        elif payload.get(key) is None: problems.append("null_field:%s" % key)
    raw_ver = payload.get("schema_version"); major: Optional[int] = None
    try: major = int(str(raw_ver).strip().split(".", 1)[0])
    except (TypeError, ValueError): problems.append("unparsable_schema_version:%r" % (raw_ver,))
    if major is not None and major < SELF_PLAY_PRIOR_MIN_MAJOR: problems.append("schema_version_too_old:%s<v%d.x" % (raw_ver, SELF_PLAY_PRIOR_MIN_MAJOR))
    if major is not None and major > SELF_PLAY_PRIOR_CURRENT_MAJOR: problems.append("schema_version_unsupported:%s>v%d.x" % (raw_ver, SELF_PLAY_PRIOR_CURRENT_MAJOR))
    for key in SELF_PLAY_PRIOR_MAPPING_FIELDS:
        if key in payload and payload.get(key) is not None and not isinstance(payload[key], dict): problems.append("field_not_mapping:%s" % key)
    return (False, problems) if problems else (True, [])

def _iter_guide_halos(rec: GuideLineupRecord) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]]]:
    pref: List[Tuple[str, str]] = []; sec: List[Tuple[str, str]] = []; pairs = (("preferred", pref), ("secondary", sec)); raw_map = getattr(rec, "protagonist_halos", None)
    if isinstance(raw_map, dict):
        for role_n, cfg in raw_map.items():
            rn = str(role_n or "").strip()
            if isinstance(cfg, dict):
                for key, bucket in pairs:
                    for h in cfg.get(key) or ():
                        hs = str(h or "").strip()
                        if hs: bucket.append((rn, hs))
            elif isinstance(cfg, (list, tuple)):
                for i, h in enumerate(cfg):
                    hs = str(h or "").strip()
                    if hs: (pref if i == 0 else sec).append((rn, hs))
    elif isinstance(raw_map, (list, tuple)):
        for i, h in enumerate(raw_map):
            hs = str(h or "").strip()
            if hs: (pref if i == 0 else sec).append(("", hs))
    unit_pairs = (("preferred_halos", pref), ("secondary_halos", sec))
    for snap in (rec.final_stage, rec.mid_stage, rec.early_stage):
        if snap is None: continue
        for u in list(snap.front_roles or ()) + list(snap.back_roles or ()):
            rn = str(getattr(u, "name", "") or "").strip()
            for key, bucket in unit_pairs:
                for h in getattr(u, key, None) or ():
                    hs = str(h or "").strip()
                    if hs and (rn, hs) not in bucket: bucket.append((rn, hs))
    return pref, sec

def derive_bond_taxonomy(data_dir: Optional[Path] = None) -> Tuple[FrozenSet[str], FrozenSet[str]]:
    base_dir = Path(get_data_dir()) if data_dir is None else Path(data_dir); classifications: Dict[str, Tuple[str, ...]] = {}; interactions: Dict[str, Any] = {}
    try:
        raw_cls = json.loads((base_dir / "bond_classifications.json").read_text(encoding="utf-8")); bonds_map = raw_cls.get("bonds") if isinstance(raw_cls, dict) else None
        if isinstance(bonds_map, dict):
            for bond_name, types in bonds_map.items():
                name = str(bond_name or "").strip()
                if name and isinstance(types, (list, tuple)): classifications[name] = tuple(str(t).strip() for t in types if str(t).strip())
    except Exception as exc: logger.debug("derive_bond_taxonomy: classification load failed: %s", exc)
    try:
        import yaml

        raw_season = yaml.safe_load((base_dir / "season_rules.yaml").read_text(encoding="utf-8"))
        if isinstance(raw_season, dict) and isinstance(raw_season.get("bond_special_interactions"), dict): interactions = dict(raw_season["bond_special_interactions"])
    except Exception as exc: logger.debug("derive_bond_taxonomy: season rule load failed: %s", exc)
    non_combat = {name for name, types in classifications.items() if types and "主攻" not in types}; mechanic: Set[str] = {name for name, types in classifications.items() if "主攻" in types}
    for bond_name, cfg in interactions.items():
        name = str(bond_name or "").strip(); mode = str((cfg or {}).get("interaction_mode") or "").strip().upper() if isinstance(cfg, dict) else ""
        if name and mode and mode != "NONE": mechanic.add(name)
    mechanic -= non_combat; return frozenset(non_combat), frozenset(mechanic)

def collect_live_match_context(policy_engine: Optional[Any] = None, *, stage_plane: Optional[int] = None,
                                   stage_str: Optional[str] = None, round_num: Optional[int] = None,
                                   environment: Optional[str] = None, strategies: Optional[Sequence[str]] = None,
                                   items: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    env_val = str(environment or "").strip(); strat_vals: List[str] = [str(s).strip() for s in (strategies or ()) if str(s).strip()]
    item_vals: List[str] = [str(i).strip() for i in (items or ()) if str(i).strip()]; plane_val = int(stage_plane) if stage_plane is not None else 0
    if plane_val <= 0 and stage_str: plane_val = _parse_plane_from_stage(stage_str)
    ms = _match_state()
    if ms is not None:
        try:
            if not env_val: env_val = str(getattr(ms, "investment_environment", "") or "").strip()
            if not strat_vals: strat_vals = [str(s).strip() for s in (getattr(ms, "investment_strategies", None) or ()) if str(s).strip()]
            if not item_vals: item_vals.extend(_clean_names(getattr(ms, "bag_items", None), _bag_item_name, _ITEM_DENY))
            if plane_val <= 0: plane_val = _parse_plane_from_stage(getattr(ms, "stage", ""))
            if plane_val <= 0:
                ms_plane = getattr(ms, "plane", None) or getattr(ms, "stage_plane", None)
                if ms_plane: plane_val = max(1, min(3, int(ms_plane)))
        except Exception: pass
    if plane_val <= 0 and round_num is not None: rnd = _int(round_num, 1); plane_val = 1 if rnd <= 6 else (2 if rnd <= 12 else 3)
    if plane_val <= 0: plane_val = 1
    main_bond = str(getattr(policy_engine, "main_bond", "") or "").strip() if policy_engine is not None else ""; sup_bonds: Tuple[str, ...] = ()
    if policy_engine is not None:
        if hasattr(policy_engine, "get_active_support_bonds"):
            try: sup_bonds = tuple(policy_engine.get_active_support_bonds() or ())
            except Exception: sup_bonds = ()
        if not sup_bonds:
            raw_sb_list = getattr(policy_engine, "support_bonds", None) or (); sb_single = str(getattr(policy_engine, "support_bond", "") or "").strip(); merged: List[str] = []
            for b in list(raw_sb_list) + ([sb_single] if sb_single else []):
                bs = str(b or "").strip()
                if bs and bs != main_bond and bs not in merged: merged.append(bs)
            sup_bonds = tuple(merged)
    return {
        "stage_plane": max(1, min(3, int(plane_val or 1))),
        "environment": env_val,
        "strategies": tuple(strat_vals),
        "items": tuple(item_vals),
        "main_bond": main_bond,
        "support_bond": sup_bonds[0] if sup_bonds else "",
        "support_bonds": sup_bonds,
    }

def infer_stage_phase(*, stage_plane: Optional[int] = None, stage_code: Optional[str] = None,
                      stage_str: Optional[str] = None, eval_stage: Optional[str] = None,
                      round_num: Optional[int] = None, max_pop: Optional[int] = None,
                      current_pop: Optional[int] = None, ctx: Optional[Any] = None,
                      ledger: Optional[Any] = None, match_state: Optional[Any] = None) -> Dict[str, Any]:
    ms = match_state if match_state is not None else _match_state(); ctx_extra = getattr(ctx, "extra_info", None) if ctx is not None else None
    if not isinstance(ctx_extra, Mapping): ctx_extra = {}
    stage_candidates: List[Any] = [
        stage_code, stage_str,
        ctx_extra.get("stage_code"), ctx_extra.get("stage"), ctx_extra.get("_cached_stage_code"),
        getattr(ms, "stage", None) if ms is not None else None,
    ]
    resolved_code = ""; code_plane = 0
    for cand in stage_candidates:
        c_code, c_plane = _parse_stage_code_and_plane(cand)
        if c_plane > 0: resolved_code, code_plane = c_code, c_plane; break
    if not resolved_code:
        for cand in stage_candidates:
            s = str(cand or "").strip()
            if s: resolved_code = s; break
    plane = 0
    if stage_plane is not None:
        try:
            sp = int(stage_plane)
            if sp > 0: plane = max(1, min(3, sp))
        except (TypeError, ValueError): plane = 0
    if plane <= 0 and code_plane > 0: plane = code_plane
    if plane <= 0 and ms is not None:
        ms_plane = getattr(ms, "plane", None) or getattr(ms, "stage_plane", None)
        if ms_plane:
            try: plane = max(1, min(3, int(ms_plane)))
            except (TypeError, ValueError): plane = 0
    eff_round: Optional[int] = round_num
    if eff_round is None and ledger is not None: eff_round = getattr(ledger, "round_num", None)
    if plane <= 0 and eff_round is not None:
        rnd = _int(eff_round)
        if rnd > 1: plane = 1 if rnd <= 6 else (2 if rnd <= 12 else 3)
    if plane <= 0 and max_pop is not None: plane = _plane_from_pop(max_pop, 8, 6)
    if plane <= 0 and eval_stage: plane = _EVAL_STAGE_PLANE.get(str(eval_stage).strip().lower(), 0)
    if plane <= 0 and current_pop is not None: plane = _plane_from_pop(current_pop, 8, 5)
    if plane <= 0: plane = 1
    return { "stage_plane": plane, "eval_stage": "early" if plane <= 1 else ("mid" if plane == 2 else "late"), "stage_code": resolved_code, }

def _looks_like_ctx(obj: Any) -> bool:
    if obj is None: return False
    return (hasattr(obj, "detections") or hasattr(obj, "extra_info")) and not hasattr(obj, "get_character_bonds")

def build_live_score_kwargs(
    policy_engine: Optional[Any] = None,
    ctx_or_engine: Optional[Any] = None,
    *,
    ctx: Optional[Any] = None, ledger: Optional[Any] = None, hud: Optional[Mapping[str, Any]] = None,
    board_roles: Optional[Sequence[Any]] = None, bench_roles: Optional[Sequence[Any]] = None,
    stage_plane: Optional[int] = None, stage_code: Optional[str] = None, stage_str: Optional[str] = None,
    eval_stage: Optional[str] = None, round_num: Optional[int] = None, gold: Optional[int] = None,
    current_pop: Optional[int] = None, max_pop: Optional[int] = None, main_bond: Optional[str] = None,
    support_bond: Optional[str] = None, support_bonds: Optional[Sequence[str]] = None,
    environment: Optional[str] = None, strategies: Optional[Sequence[str]] = None,
    items: Optional[Sequence[str]] = None, locked_guide: Optional[str] = None,
    lock_context: Optional[Mapping[str, Any]] = None, match_state: Optional[Any] = None,
    hp: Optional[int] = None, affixes: Optional[Sequence[str]] = None, bosses: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    if ctx is None and ctx_or_engine is not None:
        if _looks_like_ctx(policy_engine) and not _looks_like_ctx(ctx_or_engine): ctx, policy_engine = policy_engine, ctx_or_engine
        else: ctx = ctx_or_engine
    elif ctx is None and _looks_like_ctx(policy_engine): ctx, policy_engine = policy_engine, None
    ctx_extra = getattr(ctx, "extra_info", None) if ctx is not None else None
    if not isinstance(ctx_extra, Mapping): ctx_extra = {}
    eff_hud = hud if isinstance(hud, Mapping) else {}; eff_ledger = ledger
    if eff_ledger is None: eff_ledger = ctx_extra.get("_ledger")
    if eff_ledger is None and policy_engine is not None: eff_ledger = getattr(policy_engine, "board_ledger", None)
    ms = match_state if match_state is not None else _match_state()

    raw_gold = _first_not_none([
        gold,
        eff_hud.get("gold"),
        getattr(ctx, "gold", None) if ctx is not None else None,
        ctx_extra.get("gold"),
        getattr(eff_ledger, "current_gold", None) if eff_ledger is not None else None,
        getattr(ms, "gold", None) if ms is not None else None,
    ])
    if raw_gold is None: resolved_gold = 20
    else:
        try: resolved_gold = max(0, int(raw_gold))
        except (TypeError, ValueError): resolved_gold = 20

    raw_cur_pop = _first_not_none([
        current_pop,
        eff_hud.get("current_pop"),
        getattr(ctx, "current_pop", None) if ctx is not None else None,
        ctx_extra.get("current_pop"),
        getattr(eff_ledger, "current_pop", None) if eff_ledger is not None else None,
    ])
    if raw_cur_pop is not None:
        try: resolved_cur_pop = max(0, int(raw_cur_pop))
        except (TypeError, ValueError): resolved_cur_pop = 4
    elif board_roles is not None: resolved_cur_pop = _count_occupied_roles(board_roles)
    elif eff_ledger is not None and getattr(eff_ledger, "field_slots", None): resolved_cur_pop = _count_occupied_roles(eff_ledger.field_slots)
    else: resolved_cur_pop = 4

    raw_max_pop = _first_not_none([ max_pop, eff_hud.get("max_pop"), getattr(ctx, "max_pop", None) if ctx is not None else None, ctx_extra.get("max_pop"), ])
    if raw_max_pop is None and eff_ledger is not None:
        lc_cap = getattr(eff_ledger, "max_capacity", None)
        if lc_cap is not None and int(lc_cap or 0) > 0: raw_max_pop = lc_cap
    if raw_max_pop is not None:
        try: resolved_max_pop = max(1, int(raw_max_pop))
        except (TypeError, ValueError): resolved_max_pop = max(6, resolved_cur_pop)
    else: resolved_max_pop = max(6, resolved_cur_pop)

    phase = infer_stage_phase(
        stage_plane=stage_plane, stage_code=stage_code or stage_str or eff_hud.get("stage"),
        eval_stage=eval_stage, round_num=round_num, max_pop=resolved_max_pop,
        current_pop=resolved_cur_pop, ctx=ctx, ledger=eff_ledger, match_state=ms,
    )
    env_arg: Optional[str] = environment if environment is not None else ( ctx_extra.get("environment") or ctx_extra.get("investment_environment") or None )
    strat_arg: Optional[Sequence[str]] = strategies if strategies is not None else ( ctx_extra.get("strategies") or ctx_extra.get("investment_strategies") or None )
    if items is not None: items_arg: Optional[Sequence[str]] = _clean_names(items, _item_name, _ITEM_DENY_EXT)
    elif "_ledger_bag_items" in ctx_extra: items_arg = _clean_names(ctx_extra.get("_ledger_bag_items"), _item_name, _ITEM_DENY_EXT)
    elif ctx_extra.get("items") is not None or ctx_extra.get("bag_items") is not None: items_arg = _clean_names(ctx_extra.get("items") or ctx_extra.get("bag_items"), _item_name, _ITEM_DENY_EXT)
    elif eff_ledger is not None and getattr(eff_ledger, "item_slots", None): items_arg = _clean_names(eff_ledger.item_slots, _item_name, _ITEM_DENY_EXT)
    else: items_arg = None
    mctx = collect_live_match_context(
        policy_engine, stage_plane=phase["stage_plane"], stage_str=phase["stage_code"] or None,
        round_num=round_num, environment=env_arg, strategies=strat_arg, items=items_arg,
    )
    eff_main_bond = str( main_bond or mctx.get("main_bond") or (getattr(policy_engine, "main_bond", "") if policy_engine is not None else "") or "" ).strip() or None
    raw_sup_sources: List[Any] = list(support_bonds) if support_bonds is not None else []; raw_sup_sources.extend(mctx.get("support_bonds") or ())
    if support_bond: raw_sup_sources.append(support_bond)
    elif mctx.get("support_bond"): raw_sup_sources.append(mctx.get("support_bond"))
    merged_sups: List[str] = []
    for sb in raw_sup_sources:
        sbs = str(sb or "").strip()
        if sbs and sbs != eff_main_bond and sbs not in merged_sups: merged_sups.append(sbs)
    eff_sup_bonds = tuple(merged_sups); eff_sup_bond = eff_sup_bonds[0] if eff_sup_bonds else None; resolved_locked_guide = str(locked_guide or "").strip()
    resolved_lock_ctx: Optional[Dict[str, Any]] = dict(lock_context) if isinstance(lock_context, Mapping) else None
    cm = getattr(policy_engine, "lineup_commitment", None) if policy_engine is not None else None
    if cm is None and policy_engine is not None: scorer_obj = getattr(policy_engine, "lineup_model_scorer", None); cm = getattr(scorer_obj, "commitment", None) if scorer_obj is not None else None
    cm_state = getattr(cm, "state", None) if cm is not None else None
    if cm_state is not None:
        if not resolved_locked_guide: resolved_locked_guide = str(getattr(cm_state, "locked_guide_id", "") or "").strip()
        if resolved_lock_ctx is None:
            pc = str(getattr(cm_state, "locked_primary_carry", "") or "").strip(); fr = tuple(getattr(cm_state, "target_core_roles", ()) or ()); sr = tuple(getattr(cm_state, "stage_roles", ()) or ())
            if pc or fr or sr:
                resolved_lock_ctx = {"guide_id": resolved_locked_guide, "primary_carry": pc, "final_roles": fr,
                                     "stage_roles": sr, "main_bond": str(getattr(cm_state, "locked_main_bond", "") or "").strip()}
    raw_hp = _first_not_none([
        hp, eff_hud.get("hp"), getattr(ctx, "hp", None) if ctx is not None else None,
        ctx_extra.get("hp"), getattr(eff_ledger, "current_hp", None) if eff_ledger is not None else None,
        getattr(ms, "hp", None) if ms is not None else None,
    ])
    try: resolved_hp = max(0, min(100, int(raw_hp))) if raw_hp is not None else 100
    except (TypeError, ValueError): resolved_hp = 100
    eff_affixes_arg = tuple(str(a).strip() for a in (affixes if affixes is not None else _canonical_active_affixes()) if str(a).strip())
    raw_bosses = bosses
    if raw_bosses is None and ms is not None:
        bp_obj = getattr(ms, "boss_preview", None)
        if isinstance(bp_obj, Mapping): raw_bosses = list(bp_obj.get("bosses") or ())
        elif bp_obj is not None and hasattr(bp_obj, "bosses"): raw_bosses = list(getattr(bp_obj, "bosses") or ())
    eff_bosses_arg = tuple(str(b).strip() for b in (raw_bosses or ()) if str(b).strip())
    return {
        "stage_plane": int(phase["stage_plane"]), "stage_code": str(phase["stage_code"] or ""),
        "gold": int(resolved_gold), "hp": int(resolved_hp), "current_pop": int(resolved_cur_pop), "max_pop": int(resolved_max_pop),
        "affixes": eff_affixes_arg, "bosses": eff_bosses_arg,
        "main_bond": eff_main_bond, "support_bond": eff_sup_bond, "support_bonds": eff_sup_bonds,
        "environment": str(mctx.get("environment") or env_arg or "").strip(),
        "strategies": tuple(mctx.get("strategies") or ()), "items": tuple(mctx.get("items") or ()),
        "locked_guide": resolved_locked_guide, "lock_context": resolved_lock_ctx,
    }

def _std_role(pe: Any, name: Any) -> str:
    return _norm_dot(pe.resolve_role_name(name) if (pe is not None and hasattr(pe, "resolve_role_name")) else name)

def _char_bonds_of(char_bonds_map: Any, std_n: str, name: str) -> Tuple[str, ...]:
    if not isinstance(char_bonds_map, dict): return ()
    return char_bonds_map.get(std_n) or char_bonds_map.get(name) or ()

def _role_types(pe: Any, name: str) -> Tuple[str, ...]:
    if pe is None or not hasattr(pe, "get_character_role_types"): return ()
    try: return tuple(pe.get_character_role_types(name) or ())
    except Exception: return ()

def _guide_weights(top: Sequence[Tuple[GuideLineupRecord, float]], decay: float, floor: float) -> List[float]:
    return [max(floor, float(sc)) / (1.0 + decay * idx) for idx, (_r, sc) in enumerate(top)]

def _affix_candidate_delta(pe: Any, std_n: str, name: str, c_bonds: Sequence[str], c_rtypes: Sequence[str], affixes: Sequence[str], ab_map: Mapping[str, Any], ar_map: Mapping[str, Any]) -> float:
    is_c = ("主c" in c_rtypes) or ("输出" in c_rtypes); is_sus = ("生存" in c_rtypes) or ("治疗" in c_bonds) or ("守护" in c_bonds); pos = ""
    if is_c and pe is not None and hasattr(pe, "get_role_position_type"):
        try: pos = str(pe.get_role_position_type(std_n or name) or "")
        except Exception: pos = ""
    delta = 0.0; has_surv = False
    for af in affixes:
        if any(b in _AFFIX_AVOID_BONDS.get(af, ()) for b in c_bonds): delta -= 5.5 if is_c else 3.0
        avoid_row = _AFFIX_AVOID_CARRY_ROW.get(af)
        if avoid_row and is_c and pos:
            if pos == avoid_row: delta -= 4.5
            elif pos in ("前排", "后排"): delta += 1.5
        if af in _AFFIX_SURVIVAL_SET: has_surv = True
        if ar_map: delta += float(ar_map.get(f"{af}|{std_n}", 0.0) or 0.0) * 0.45
        if ab_map:
            for b in c_bonds: delta += float(ab_map.get(f"{af}|{b}", 0.0) or 0.0) * 0.30
    if has_surv and is_sus: delta += 3.5
    return delta

class LineupModelScorer:
    def __init__(self, policy_engine: Optional[Any] = None, *, model_path: Optional[Path] = None,
                 meta_path: Optional[Path] = None, guides_path: Optional[Path] = None,
                 prior_path: Optional[Path] = None, modal_prior_path: Optional[Path] = None,
                 max_pos_bonus: float = 65.0, max_neg_penalty: float = 45.0, enabled: bool = True,
                 enable_self_play_prior: bool = False, enable_modal_synergy_prior: bool = True) -> None:
        data_dir = Path(get_data_dir()); self.model_path = Path(model_path) if model_path is not None else (data_dir / "ml" / "models" / "lineup_ranker.onnx")
        self.meta_path = Path(meta_path) if meta_path is not None else (data_dir / "ml" / "models" / "lineup_ranker.meta.json")
        default_distilled = data_dir / "ml" / "llm_distilled_lineups.jsonl"
        self.guides_path = Path(guides_path) if guides_path is not None else (default_distilled if default_distilled.is_file() else (data_dir / "ml" / "official_curated_lineups.jsonl"))
        self.prior_path = Path(prior_path) if prior_path is not None else (data_dir / "ml" / "models" / "self_play_prior.json")
        self.modal_prior_path = Path(modal_prior_path) if modal_prior_path is not None else (data_dir / "ml" / "models" / "modal_synergy_prior.json"); self.max_pos_bonus = float(max_pos_bonus)
        self.max_neg_penalty = float(max_neg_penalty); self.enabled = bool(enabled); self.enable_self_play_prior = bool(enable_self_play_prior) or _env_flag_enabled(SELF_PLAY_PRIOR_ENV)
        self.enable_modal_synergy_prior = bool(enable_modal_synergy_prior); self._policy_engine = policy_engine; self._session: Optional[Any] = None; self._meta: Dict[str, Any] = {}
        self._self_play_prior: Dict[str, Any] = {}; self._modal_synergy_prior: Dict[str, Any] = {}; self._parsed_combo_bias: List[Tuple[Tuple[str, ...], float]] = []
        self._weak_late_carries: Set[str] = set(); self._guides: List[GuideLineupRecord] = []; self._extractor: Optional[LineupFeatureExtractor] = None; self._loaded = False; self._available = False
        self._has_economy_head: bool = False; self._macro_input_name: str = ""; self._economy_output_name: str = ""
        self._macro_dim: int = 0; self._economy_actions: Tuple[str, ...] = ECONOMY_ACTIONS
        # 懒加载 / 重载 / 推理共用一把可重入锁：避免多线程同时重建 ORT 会话或并发进入推理
        self._lock = threading.RLock(); self._infer_error_warned = False
        self._last_recommended_guide_id = ""; self._last_recommended_guide_title = ""; self._commitment: Optional[LineupCommitmentManager] = None; self._env_tier_cache: Dict[str, str] = {}
        self._bond_taxonomy: Optional[Tuple[FrozenSet[str], FrozenSet[str]]] = None

    @property
    def bond_taxonomy(self) -> Tuple[FrozenSet[str], FrozenSet[str]]:
        if self._bond_taxonomy is None: self._bond_taxonomy = derive_bond_taxonomy(self.guides_path.parent.parent)
        return self._bond_taxonomy

    @property
    def self_play_prior_status(self) -> str:
        if not self.enable_self_play_prior: return SELF_PLAY_PRIOR_DISABLED_TAG
        return "loaded" if self._self_play_prior else "none"

    def _ensure_loaded(self) -> bool:
        """线程安全懒加载：整段加载完成之后才置 _loaded=True，避免半初始化状态被并发复用。"""
        with self._lock:
            if self._loaded: return self._available
            try:
                self._available = bool(self._load_from_disk_locked())
            except Exception as exc:
                logger.warning("LineupModelScorer 懒加载异常，已自动回退规则模式: %s", exc)
                self._session = None; self._available = False
            finally:
                self._loaded = True
            return self._available

    def _load_from_disk_locked(self) -> bool:
        if not self.enabled: return False
        if not self.enable_self_play_prior: logger.info("LineupModelScorer self_play_prior=%s", SELF_PLAY_PRIOR_DISABLED_TAG)
        self._modal_synergy_prior = {}
        if self.enable_modal_synergy_prior and self.modal_prior_path.is_file():
            try:
                raw_mp = json.loads(self.modal_prior_path.read_text(encoding="utf-8"))
                if isinstance(raw_mp, dict): self._modal_synergy_prior = raw_mp
            except Exception as mexc: logger.warning("加载环境/策略/光环协同参数失败 (%s): %s", self.modal_prior_path, mexc)
        if self.guides_path.is_file():
            try:
                loaded_guides = load_lineup_records_jsonl(self.guides_path); from core.ml.dataset_builder import is_achievement_farm_guide

                non_farm = [g for g in loaded_guides if not is_achievement_farm_guide(g)]; self._guides = non_farm if len(non_farm) >= 3 else loaded_guides
            except Exception as exc: logger.warning("加载官方攻略库失败 (%s): %s", self.guides_path, exc); self._guides = []
        if not self.model_path.is_file() or not self.meta_path.is_file(): return False
        try:
            meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
            if not isinstance(meta, dict): return False
            expected_names = list(FEATURE_NAMES)
            if list(meta.get("feature_names") or []) != expected_names:
                logger.warning("ONNX 阵容模型特征签名不匹配（model=%d, runtime=%d），自动回退规则模式", len(meta.get("feature_names") or []), len(expected_names)); return False
            import onnxruntime as ort

            sess_opts = ort.SessionOptions(); sess_opts.intra_op_num_threads = 1; sess_opts.inter_op_num_threads = 1
            self._session = ort.InferenceSession(str(self.model_path), sess_options=sess_opts, providers=["CPUExecutionProvider"]); self._meta = meta; self._self_play_prior = {}
            self._parsed_combo_bias = []; self._weak_late_carries = set()
            self._has_economy_head = False; self._macro_input_name = ""; self._economy_output_name = ""; self._macro_dim = 0
            self._economy_actions = ECONOMY_ACTIONS
            try:
                s_inputs = self._session.get_inputs(); s_outputs = self._session.get_outputs()
                if (len(s_inputs) >= 2 and len(s_outputs) >= 2
                        and list(meta.get("macro_feature_names") or []) == list(ECONOMY_FEATURE_NAMES)):
                    self._has_economy_head = True
                    self._macro_input_name = str(s_inputs[1].name)
                    self._economy_output_name = str(s_outputs[1].name)
                    self._macro_dim = len(ECONOMY_FEATURE_NAMES)
                    meta_acts = tuple(str(a) for a in (meta.get("economy_actions") or ()) if str(a))
                    if len(meta_acts) == len(ECONOMY_ACTIONS):
                        self._economy_actions = meta_acts
            except Exception as e_exc:
                logger.debug("LineupModelScorer economy head probe skipped: %s", e_exc)
                self._has_economy_head = False
            if self.enable_self_play_prior and self.prior_path.is_file(): self._load_self_play_prior()
            self._extractor = LineupFeatureExtractor(policy_engine=self._policy_engine, guide_records=self._guides); self._available = True
            logger.info("LineupModelScorer 已就绪 [ONNX=%s, guides=%d, val_ndcg3=%s, economy_head=%s, self_play_prior=%s]",
                        self.model_path.name, len(self._guides),
                        (meta.get("val_metrics") or {}).get("ndcg3"), self._has_economy_head, self.self_play_prior_status)
        except Exception as exc: logger.warning("加载 ONNX 阵容推理模型失败，自动回退规则模式: %s", exc); self._session = None; self._available = False
        return self._available

    def _load_self_play_prior(self) -> None:
        raw_prior: Optional[Dict[str, Any]] = None
        try:
            loaded_prior = json.loads(self.prior_path.read_text(encoding="utf-8"))
            if isinstance(loaded_prior, dict): raw_prior = loaded_prior
            else: logger.warning("self_play_prior rejected: payload is %s, expected mapping (%s)", type(loaded_prior).__name__, self.prior_path)
        except Exception as pexc: logger.warning("self_play_prior unreadable/rejected (%s): %s", self.prior_path, pexc)
        if raw_prior is None: return
        ok_prior, prior_problems = validate_self_play_prior_payload(raw_prior)
        if not ok_prior:
            self._self_play_prior = {}; self._parsed_combo_bias = []; self._weak_late_carries = set()
            logger.warning("self_play_prior rejected by schema/contract validation (%s): %s", self.prior_path, prior_problems[:6]); return
        prior_major = _int(str(raw_prior.get("schema_version")).split(".", 1)[0], SELF_PLAY_PRIOR_MIN_MAJOR)
        if prior_major < SELF_PLAY_PRIOR_CURRENT_MAJOR:
            logger.warning("self_play_prior loaded in legacy mode (schema=%s < v%d): combo envelope ignored", raw_prior.get("schema_version"), SELF_PLAY_PRIOR_CURRENT_MAJOR)
        self._self_play_prior = raw_prior; self._weak_late_carries = {_norm_dot(r) for r in (raw_prior.get("weak_late_carry_roles") or ()) if _norm_dot(r)}
        parsed_cb: List[Tuple[Tuple[str, ...], float]] = []
        for ck, cv in (raw_prior.get("combo_bias") or {}).items():
            members = tuple(_norm_dot(m) for m in str(ck).split("+") if _norm_dot(m))
            if len(members) >= 2:
                try: parsed_cb.append((members, float(cv)))
                except (TypeError, ValueError): pass
        self._parsed_combo_bias = parsed_cb

    @property
    def is_available(self) -> bool:
        return self._ensure_loaded()

    @property
    def has_guides(self) -> bool:
        self._ensure_loaded(); return bool(self._guides)

    @property
    def has_economy_head(self) -> bool:
        return bool(self._ensure_loaded() and self._has_economy_head)

    def reload(self) -> bool:
        """重建 ONNX 会话与先验表（持锁串行化，避免与推理线程竞争半初始化状态）。"""
        with self._lock:
            self._loaded = False; self._available = False; self._session = None; self._extractor = None
            self._has_economy_head = False; self._macro_input_name = ""; self._economy_output_name = ""; self._macro_dim = 0
            self._self_play_prior = {}; self._parsed_combo_bias = []; self._weak_late_carries = set()
            self._infer_error_warned = False
            return self._ensure_loaded()

    def get_self_play_prior_summary(self) -> Dict[str, Any]:
        self._ensure_loaded(); sp = self._self_play_prior
        if not sp: return {"loaded": False, "enabled": bool(self.enable_self_play_prior), "status": self.self_play_prior_status}
        return {
            "loaded": True, "enabled": True, "status": self.self_play_prior_status,
            "source": sp.get("source"), "synced_at": sp.get("synced_at"),
            "role_count": len(sp.get("role_bias") or {}), "bond_count": len(sp.get("bond_bias") or {}),
            "synergy_count": len(sp.get("synergy_bias") or {}), "combo_count": len(sp.get("combo_bias") or {}),
            "weak_carry_count": len(self._weak_late_carries), "metadata": dict(sp.get("metadata") or {}),
        }

    @staticmethod
    def _eval_guide_context_compat(gprior: Mapping[str, Any], ally_name: str, *, primary_carry: str = "",
                                   main_bond: str = "", shares_combat_bond: bool = False,
                                   is_sustain: bool = False) -> Dict[str, Any]:
        if not gprior or not ally_name: return {"is_universal": False, "bias_gate": 1.0, "compat_score": 0.0, "status": "neutral"}
        u_map = gprior.get("universality") or {}; u_thresh = float(gprior.get("universal_threshold", 0.76)); u_val = float(u_map.get(ally_name, 0.55 if is_sustain else 0.50))
        is_univ = u_val >= u_thresh; c_pmi_all = gprior.get("carry_ally_pmi") or {}; c_prob_all = gprior.get("carry_ally_prob") or {}; b_pmi_all = gprior.get("bond_ally_pmi") or {}
        b_prob_all = gprior.get("bond_ally_prob") or {}; has_c = bool(primary_carry and primary_carry in c_pmi_all); has_b = bool(main_bond and main_bond in b_pmi_all)
        pmi_c = float((c_pmi_all.get(primary_carry) or {}).get(ally_name, -0.35 if has_c else 0.0)); prob_c = float((c_prob_all.get(primary_carry) or {}).get(ally_name, 0.0))
        pmi_b = float((b_pmi_all.get(main_bond) or {}).get(ally_name, -0.35 if has_b else 0.0)); prob_b = float((b_prob_all.get(main_bond) or {}).get(ally_name, 0.0))
        if has_c and has_b: joint_pmi = 0.55 * pmi_c + 0.45 * pmi_b; joint_prob = 0.55 * prob_c + 0.45 * prob_b
        elif has_c: joint_pmi, joint_prob = pmi_c, prob_c
        elif has_b: joint_pmi, joint_prob = pmi_b, prob_b
        else: joint_pmi, joint_prob = 0.0, 0.0
        if is_univ:
            pos_lift = max(0.0, joint_pmi) * 0.45 + min(0.35, max(prob_c, prob_b) * 0.45)
            return {"is_universal": True, "bias_gate": round(max(0.85, u_val), 4), "compat_score": round(min(1.0, 0.25 + 0.35 * u_val + pos_lift), 4), "status": "universal"}
        if (shares_combat_bond or joint_pmi >= 0.14 or (prob_c >= 0.25 and pmi_c >= 0.08) or (prob_b >= 0.28 and pmi_b >= 0.08)):
            compat = min(1.0, (0.32 if shares_combat_bond else 0.12) + max(0.0, joint_pmi, pmi_c * 0.85, pmi_b * 0.85) * 0.58 + min(0.32, max(prob_c, prob_b) * 0.48))
            return {"is_universal": False, "bias_gate": 1.0, "compat_score": round(compat, 4), "status": "matched"}
        if (has_c or has_b) and joint_pmi <= -0.14 and joint_prob < 0.16:
            if is_sustain: return {"is_universal": False, "bias_gate": round(max(0.35, u_val * 0.65), 4), "compat_score": round(max(-0.35, joint_pmi * 0.50), 4), "status": "mismatch"}
            spec_s = max(0.45, 1.0 - max(0.0, u_val - 0.25) * 0.55)
            return {"is_universal": False, "bias_gate": round(max(0.05, 0.22 * max(0.0, 1.0 + joint_pmi) * u_val), 4),
                    "compat_score": round(max(-1.0, joint_pmi * 1.25 * spec_s), 4), "status": "mismatch"}
        return {"is_universal": False, "bias_gate": round(max(0.40, u_val), 4), "compat_score": round(max(-0.15, min(0.15, joint_pmi * 0.25)), 4), "status": "neutral"}

    def _compute_self_play_prior_delta(self, cand_name: str, owned_names: Set[str], cand_bonds: Sequence[str], *,
                                       primary_carry: str = "", primary_carry_bonds: Sequence[str] = (),
                                       main_bond: str = "", cand_role_types: Sequence[str] = (),
                                       stage_plane: int = 2) -> float:
        sp = self._self_play_prior
        if not sp: return 0.0
        cn = _norm_dot(cand_name)
        if not cn: return 0.0
        pc = _norm_dot(primary_carry); mb = str(main_bond or "").strip(); fcfg = sp.get("fusion_config") or {}; role_scale = float(fcfg.get("role_bias_scale", 0.55))
        bond_scale = float(fcfg.get("bond_bias_scale", 0.35)); syn_scale = float(fcfg.get("synergy_bias_scale", 0.55)); combo_scale = float(fcfg.get("combo_bias_scale", 0.25))
        univ_bonus = float(fcfg.get("universal_support_bonus", 5.0)); guide_mismatch_pen = float(fcfg.get("guide_mismatch_penalty", 9.5))
        weak_carry_pen = float(fcfg.get("weak_late_carry_penalty", -5.5)); partner_bonus = float(fcfg.get("partner_binding_bonus", 8.5)); rev_carry_bonus = float(fcfg.get("reverse_carry_bonus", 5.5))
        unmatched_pen = float(fcfg.get("unmatched_conditional_penalty", -10.0)); unrel_pure_pen = float(fcfg.get("unrelated_pure_carry_penalty", -12.0))
        max_delta = abs(float(fcfg.get("max_prior_delta", 16.0))); rts = set(cand_role_types or ()); bset = set(cand_bonds or ()); non_combat_b, mech_bonds = self.bond_taxonomy
        is_cand_carry = ("主c" in rts) or ("输出" in rts); is_cand_support = "辅助" in rts; is_cand_sustain = ("生存" in rts) or bool({"治疗", "守护"} & bset)
        is_cand_pure_carry = bool(is_cand_carry and not is_cand_support and not is_cand_sustain); plane_int = int(stage_plane or 2); is_weak_carry = cn in self._weak_late_carries
        pc_is_weak = bool(pc and pc in self._weak_late_carries); gprior = sp.get("guide_structure_prior") or {}; pc_combat_b = set(primary_carry_bonds or ()) - non_combat_b
        cand_combat_b = bset - non_combat_b; shares_combat_b = bool((pc_combat_b & cand_combat_b) or (mb and mb in cand_combat_b)); ctx_compat: Optional[Dict[str, Any]] = None
        if gprior and (is_cand_support or is_cand_sustain) and not is_cand_pure_carry and cn != pc and (pc or mb):
            ctx_compat = self._eval_guide_context_compat(gprior, cn, primary_carry=pc, main_bond=mb, shares_combat_bond=shares_combat_b, is_sustain=is_cand_sustain)
        delta = 0.0; role_bias = sp.get("role_bias") or {}
        if cn in role_bias:
            rb_val = float(role_bias[cn]) * role_scale
            if rb_val > 0.0 and ctx_compat is not None: rb_val *= float(ctx_compat.get("bias_gate", 1.0))
            delta += rb_val
        if ctx_compat is not None:
            st_c = ctx_compat.get("status"); c_sc = float(ctx_compat.get("compat_score", 0.0))
            if st_c == "universal" and plane_int >= 2: delta += c_sc * univ_bonus
            elif st_c == "mismatch": delta += c_sc * guide_mismatch_pen * (1.0 if plane_int >= 2 else 0.55)
        bond_bias = sp.get("bond_bias") or {}
        if bond_bias and cand_bonds: delta += max((float(bond_bias.get(b, 0.0)) for b in cand_bonds), default=0.0) * bond_scale
        synergy_bias = sp.get("synergy_bias") or {}
        if synergy_bias and owned_names:
            if pc and pc != cn:
                if (is_cand_support or is_cand_sustain or not rts) and not is_cand_pure_carry:
                    pair_key = f"{cn}|{pc}" if cn < pc else f"{pc}|{cn}"; delta += float(synergy_bias.get(pair_key, 0.0)) * syn_scale
            elif not is_cand_pure_carry or not pc:
                best_syn = 0.0
                for owned in owned_names:
                    if owned == cn: continue
                    pair_key = f"{cn}|{owned}" if cn < owned else f"{owned}|{cn}"; w = float(synergy_bias.get(pair_key, 0.0))
                    if abs(w) > abs(best_syn): best_syn = w
                delta += best_syn * syn_scale
        carry_partners = sp.get("carry_partners") or {}; cond_supports = sp.get("conditional_supports") or {}; partner_matched = False
        if pc:
            if any(_norm_dot(p) == cn for p in (carry_partners.get(pc) or ())): delta += partner_bonus; partner_matched = True
        else:
            for carry_name, partners in carry_partners.items():
                if _norm_dot(carry_name) in owned_names and any(_norm_dot(p) == cn for p in (partners or ())): delta += partner_bonus; partner_matched = True; break
        if cn in cond_supports:
            targets = {_norm_dot(t) for t in (cond_supports.get(cn) or ())}
            if pc:
                if pc not in targets: delta += unmatched_pen
            elif not (owned_names & targets): delta += unmatched_pen
        elif not partner_matched and (not pc or cn == pc):
            for sup_name, targets in cond_supports.items():
                if _norm_dot(sup_name) in owned_names and any(_norm_dot(t) == cn for t in (targets or ())): delta += rev_carry_bonus; break
        if self._parsed_combo_bias and owned_names and combo_scale > 0.0:
            best_combo_gain = 0.0
            for members, c_val in self._parsed_combo_bias:
                if cn not in members: continue
                others = [m for m in members if m != cn]; matched = sum(1 for m in others if m in owned_names)
                if matched == len(others): gain = c_val
                elif matched >= 1: gain = c_val * (0.45 * matched / max(1, len(others)))
                else: continue
                if abs(gain) > abs(best_combo_gain): best_combo_gain = gain
            delta += best_combo_gain * combo_scale
        if is_weak_carry and plane_int >= 2:
            pc_combat_b = set(primary_carry_bonds or ()) - non_combat_b; cand_combat_b = bset - non_combat_b
            shares_viable_pc = bool(pc and not pc_is_weak and (partner_matched or (pc_combat_b & cand_combat_b)))
            if shares_viable_pc: delta += -1.5 if plane_int == 2 else -2.5
            else: delta += weak_carry_pen * (0.85 if plane_int == 2 else 1.35)
        if pc and cn != pc and is_cand_pure_carry and not partner_matched:
            if not (pc_is_weak and not is_weak_carry):
                pc_mech = set(primary_carry_bonds or ()) & mech_bonds; cand_mech = bset & mech_bonds
                if not (pc_mech & cand_mech): plane_scale = 0.60 if plane_int <= 1 else (1.0 if plane_int == 2 else 1.25); delta += unrel_pure_pen * plane_scale
        return max(-max_delta, min(max_delta, delta))

    def _resolve_role_names(self, units: Sequence[Any]) -> Set[str]:
        out: Set[str] = set(); pe = self._policy_engine
        for u in units or ():
            if isinstance(u, str): raw = u.strip()
            elif pe is not None and hasattr(pe, "_extract_unit_raw_name"): raw = str(pe._extract_unit_raw_name(u) or "").strip()
            elif isinstance(u, dict): raw = str(u.get("role_name") or u.get("name") or "").strip()
            else: raw = str(getattr(u, "role_name", getattr(u, "name", "")) or "").strip()
            raw = _norm_dot(raw)
            if not raw or raw.lower() in _ROLE_DENY: continue
            std = raw
            if pe is not None and hasattr(pe, "resolve_role_name"):
                try: std = pe.resolve_role_name(raw) or raw
                except Exception: std = raw
            if std: out.add(_norm_dot(std))
        return out

    def _is_trap_bond(self, bond_name: str) -> bool:
        if not bond_name or self._policy_engine is None: return False
        if hasattr(self._policy_engine, "is_trap_bond"):
            try: return bool(self._policy_engine.is_trap_bond(bond_name))
            except Exception: return False
        return False

    @property
    def commitment(self) -> LineupCommitmentManager:
        if self._commitment is None:
            shared = getattr(self._policy_engine, "lineup_commitment", None); self._commitment = ( shared if isinstance(shared, LineupCommitmentManager) else LineupCommitmentManager() )
        return self._commitment

    def _is_carry_role_fn(self):
        pe = self._policy_engine
        if pe is None or not hasattr(pe, "get_character_role_types"): return None

        def _fn(name: str) -> bool:
            try: return "主c" in (pe.get_character_role_types(name) or ())
            except Exception: return False

        return _fn

    def _role_position_fn(self):
        pe = self._policy_engine
        if pe is None or not hasattr(pe, "get_role_position_type"): return None

        def _fn(name: str) -> str:
            try: return str(pe.get_role_position_type(name) or "")
            except Exception: return ""

        return _fn

    def _environment_signal_tokens(self, environment: str) -> Tuple[str, ...]:
        env = str(environment or "").strip()
        if not env: return ()
        tier = self._env_tier_cache.get(env)
        if tier is None:
            tier = ""
            try:
                from core.season.manager import get_season_manager

                item, _score = get_season_manager().environment_matcher.match(env)
                if isinstance(item, dict): tier = str(item.get("tier") or "").strip().upper()
            except Exception: tier = ""
            if len(self._env_tier_cache) >= 256: self._env_tier_cache.clear()
            self._env_tier_cache[env] = tier
        return {"T0": ("critical",), "T1": ("high",)}.get(tier, ())

    def _guide_candidate(self, rec: GuideLineupRecord, raw_score: float, stage_plane: int) -> GuideCandidate:
        return GuideCandidate(
            guide_id=str(rec.post_id or "").strip(), title=str(rec.title or "").strip(),
            main_bond=str(rec.main_bond or "").strip(), score=float(raw_score),
            carry_roles=tuple(_norm_dot(r) for r in (rec.main_carries or ()) if str(r or "").strip()),
            final_roles=tuple(_norm_dot(r) for r in rec.get_stage_roles(3) if str(r or "").strip()),
            stage_roles=tuple(_norm_dot(r) for r in rec.get_stage_roles(stage_plane) if str(r or "").strip()))

    def _commitment_observe_key(self) -> Tuple[str, int]:
        pe = self._policy_engine; stage_code = ""; round_num = 0; ledger = getattr(pe, "board_ledger", None) if pe is not None else None
        if ledger is not None: round_num = _int(getattr(ledger, "round_num", 0), 0)
        ms = _match_state()
        if ms is not None:
            if round_num <= 0: round_num = _int(getattr(ms, "round_num", 0), 0)
            stage_code = str(getattr(ms, "stage", "") or "").strip()
        return stage_code, round_num

    def observe_commitment(self, scored: Sequence[Tuple[GuideLineupRecord, float]], *,
                           stage_plane: int = 1, has_roster_evidence: bool = True, environment: str = "",
                           stage_key: str = "", round_num: int = 0) -> None:
        if not scored: return
        plane = max(1, min(3, int(stage_plane or 1))); candidates = [self._guide_candidate(rec, raw, plane) for rec, raw in scored]; eff_stage_key = str(stage_key or "").strip()
        eff_round_num = int(round_num or 0)
        if not eff_stage_key and eff_round_num <= 0: eff_stage_key, eff_round_num = self._commitment_observe_key()
        try:
            self.commitment.observe(candidates, stage_plane=plane, is_carry_role=self._is_carry_role_fn(),
                                    role_position=self._role_position_fn(), is_trap_bond=self._is_trap_bond,
                                    has_roster_evidence=bool(has_roster_evidence),
                                    opening_signals=self._environment_signal_tokens(environment),
                                    stage_key=eff_stage_key, round_num=eff_round_num)
        except Exception as exc: logger.warning("阵容锁定状态更新异常，已跳过本次观测: %s", exc)

    def apply_commitment_inertia(self, scored: Sequence[Tuple[GuideLineupRecord, float]], stage_plane: int = 1) -> List[Tuple[GuideLineupRecord, float]]:
        plane = max(1, min(3, int(stage_plane or 1))); cm = self.commitment; adjusted: List[Tuple[GuideLineupRecord, float]] = []
        for rec, raw in scored:
            try: bonus = float(cm.inertia_bonus(rec.post_id, plane))
            except Exception: bonus = 0.0
            adjusted.append((rec, round(float(raw) + bonus, 4)))
        return adjusted

    def get_lineup_commitment_snapshot(self) -> Dict[str, Any]:
        try: return dict(self.commitment.snapshot())
        except Exception: return {}

    def _known_candidates(self, candidate_roles: Sequence[Any]) -> List[str]:
        pe = self._policy_engine; out: List[str] = []
        for cand in candidate_roles:
            name = str(cand or "").strip()
            if not name: continue
            if pe is not None:
                if hasattr(pe, "is_known_character") and not pe.is_known_character(name): continue
                std_n = pe.resolve_role_name(name) if hasattr(pe, "resolve_role_name") else name; char_bonds = getattr(pe, "_char_bonds", None)
                if isinstance(char_bonds, dict) and char_bonds and not char_bonds.get(std_n or name): continue
            out.append(name)
        return out

    def _effective_lock_context(self, lock_context: Optional[Mapping[str, Any]], locked_guide: Optional[str], stage_plane: int) -> Optional[Mapping[str, Any]]:
        if lock_context is not None or not locked_guide: return lock_context
        lg_id = str(locked_guide).strip(); cm_state = getattr(self.commitment, "state", None)
        if cm_state is not None and str(getattr(cm_state, "locked_guide_id", "") or "").strip() == lg_id:
            return {"guide_id": lg_id, "primary_carry": str(getattr(cm_state, "locked_primary_carry", "") or ""),
                    "final_roles": tuple(getattr(cm_state, "target_core_roles", ()) or ()),
                    "stage_roles": tuple(getattr(cm_state, "stage_roles", ()) or ()),
                    "main_bond": str(getattr(cm_state, "locked_main_bond", "") or "")}
        matched_rec = next((r for r in self._guides if str(r.post_id or "").strip() == lg_id), None)
        if matched_rec is None: return lock_context
        return {"guide_id": lg_id, "primary_carry": str((matched_rec.main_carries or [""])[0] or ""),
                "final_roles": tuple(matched_rec.get_stage_roles(3)),
                "stage_roles": tuple(matched_rec.get_stage_roles(stage_plane)),
                "main_bond": str(matched_rec.main_bond or "")}

    def _resolve_locked_carry(self, pe: Any, eff_lock_ctx: Optional[Mapping[str, Any]], board_roles: Sequence[Any], owned_std: Set[str]) -> str:
        locked_pc = ""
        if pe is not None and hasattr(pe, "get_locked_primary_carry"):
            try: locked_pc = _norm_dot(pe.get_locked_primary_carry() or "")
            except Exception: locked_pc = ""
        if not locked_pc and isinstance(eff_lock_ctx, dict): locked_pc = _norm_dot(eff_lock_ctx.get("primary_carry") or "")
        if not locked_pc and owned_std and pe is not None and hasattr(pe, "get_character_role_types"):
            for r_o in sorted(self._resolve_role_names(list(board_roles or ()))):
                o_rts = set(_role_types(pe, r_o))
                if (("主c" in o_rts or "输出" in o_rts) and "辅助" not in o_rts and r_o not in self._weak_late_carries): locked_pc = r_o; break
        return locked_pc

    def score_candidates(self, board_roles: Sequence[Any], bench_roles: Sequence[Any],
                         candidate_roles: Sequence[Any], *, stage_plane: Optional[int] = None,
                         stage_code: Optional[str] = None, gold: int = 20, current_pop: int = 4,
                         max_pop: int = 6, main_bond: Optional[str] = None,
                         support_bond: Optional[str] = None, support_bonds: Optional[Sequence[str]] = None,
                         environment: str = "", strategies: Sequence[str] = (), items: Sequence[str] = (),
                         locked_guide: Optional[str] = None,
                         lock_context: Optional[Mapping[str, Any]] = None,
                         hp: int = 100, affixes: Optional[Sequence[str]] = None,
                         bosses: Optional[Sequence[str]] = None) -> Dict[str, float]:
        if not candidate_roles: return {}
        with self._lock:
            if not self._ensure_loaded() or self._session is None or self._extractor is None: return {}
            try:
                pe = self._policy_engine; known_cands = self._known_candidates(candidate_roles)
                if not known_cands: return {}
                eff_stage_plane = int(stage_plane) if stage_plane is not None else infer_stage_phase( stage_code=stage_code, max_pop=max_pop, current_pop=current_pop)["stage_plane"]
                eff_lock_ctx = self._effective_lock_context(lock_context, locked_guide, eff_stage_plane)
                eff_affixes = tuple(affixes) if affixes is not None else _canonical_active_affixes()
                eff_bosses = tuple(bosses or ())
                feats = self._extractor.extract_batch(
                    board_roles=board_roles, bench_roles=bench_roles, candidate_roles=known_cands,
                    stage_plane=eff_stage_plane, stage_code=str(stage_code or ""), gold=gold, hp=hp,
                    current_pop=current_pop, max_pop=max_pop, main_bond=main_bond, support_bond=support_bond,
                    support_bonds=support_bonds, environment=environment, strategies=strategies, items=items,
                    affixes=eff_affixes, bosses=eff_bosses, lock_context=eff_lock_ctx)
                feeds: Dict[str, Any] = {"features": feats}
                if self._has_economy_head and self._macro_input_name and self._macro_dim > 0:
                    feeds[self._macro_input_name] = np.zeros((1, self._macro_dim), dtype=np.float32)
                logits = self._session.run(["scores"], feeds)[0]
                owned_std = (self._resolve_role_names(list(board_roles or ()) + list(bench_roles or ())) if self._self_play_prior else set())
                char_bonds_map = getattr(pe, "_char_bonds", None) if pe is not None else None; locked_pc = self._resolve_locked_carry(pe, eff_lock_ctx, board_roles, owned_std)
                eff_main_bond = str(main_bond or (eff_lock_ctx.get("main_bond") if isinstance(eff_lock_ctx, dict) else "") or "").strip()
                locked_pc_bonds = ((char_bonds_map.get(locked_pc) or ()) if (locked_pc and isinstance(char_bonds_map, dict)) else ())
                schema_major = _int(str((self._meta or {}).get("schema_version") or "1").split(".", 1)[0], 1)
                is_v2_model = schema_major >= 2  # v2.0 已内置词缀/环境/装备统一特征，剥离外部硬加减防双倍叠加
                ab_map = (self._modal_synergy_prior.get("affix_bond_bias") or {}) if (self._modal_synergy_prior and not is_v2_model) else {}
                ar_map = (self._modal_synergy_prior.get("affix_role_bias") or {}) if (self._modal_synergy_prior and not is_v2_model) else {}
                need_rtypes = bool((eff_affixes and not is_v2_model) or self._self_play_prior); out: Dict[str, float] = {}
                for name, raw_logit in zip(known_cands, logits.tolist()):
                    scaled = float(np.tanh(float(raw_logit) / 2.5)); bonus = scaled * (self.max_pos_bonus if scaled >= 0.0 else self.max_neg_penalty); std_n = _std_role(pe, name)
                    c_bonds = _char_bonds_of(char_bonds_map, std_n, name); c_rtypes = _role_types(pe, std_n or name) if need_rtypes else ()
                    if (not is_v2_model) and self._modal_synergy_prior and environment:
                        eb_map = self._modal_synergy_prior.get("env_bond_bias") or {}
                        if eb_map and c_bonds:
                            eb_vals = [float(eb_map.get(f"{environment}|{b}", 0.0) or 0.0) for b in c_bonds]
                            if eb_vals:
                                env_scale = 0.40 if eff_stage_plane <= 2 else 0.25; bonus += max(-6.0, min(8.0, max(eb_vals, key=abs) * env_scale))
                                bonus = max(-self.max_neg_penalty, min(self.max_pos_bonus, bonus))
                    if (not is_v2_model) and eff_affixes:
                        af_delta = _affix_candidate_delta(pe, std_n, name, c_bonds, c_rtypes, eff_affixes, ab_map, ar_map)
                        if abs(af_delta) >= 0.25: bonus += max(-9.0, min(6.5, af_delta)); bonus = max(-self.max_neg_penalty, min(self.max_pos_bonus, bonus))
                    if self._self_play_prior:
                        bonus += self._compute_self_play_prior_delta(
                            std_n, owned_std, c_bonds, primary_carry=locked_pc,
                            primary_carry_bonds=locked_pc_bonds, main_bond=eff_main_bond,
                            cand_role_types=c_rtypes, stage_plane=eff_stage_plane)
                        bonus = max(-self.max_neg_penalty, min(self.max_pos_bonus, bonus))
                    out[name] = round(bonus, 3)
                return out
            except Exception as exc:
                self._log_inference_failure(exc); return {}

    def predict_economy_action(
        self,
        *,
        gold: int,
        hp: int = 100,
        stage_plane: Optional[int] = None,
        stage_code: Optional[str] = None,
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
        allowed_actions: Optional[Sequence[str]] = None,
        can_buy_exp_override: Optional[bool] = None,
        can_refresh_override: Optional[bool] = None,
    ) -> Optional[Dict[str, Any]]:
        """Run the v2.1 economy head inside lineup_ranker.onnx with hard legality masking."""
        with self._lock:
            if not self._ensure_loaded() or not self._has_economy_head or self._session is None:
                return None
            try:
                eff_plane = int(stage_plane) if stage_plane is not None else infer_stage_phase(
                    stage_code=stage_code, max_pop=max_pop, current_pop=current_pop
                )["stage_plane"]
                s_code = str(stage_code or "").strip()
                is_final_code = s_code.replace("－", "-").replace("—", "-") in ("3-7", "3-8")
                macro_vec = extract_economy_macro_features(
                    gold=gold, hp=hp, stage_plane=eff_plane, stage_code=s_code,
                    current_pop=current_pop, max_pop=max_pop, max_level=max_level,
                    exp_cost=exp_cost, reroll_cost=reroll_cost,
                    bench_count=bench_count, deployable_bench_count=deployable_bench_count,
                    avg_board_star=avg_board_star, primary_carry_star=primary_carry_star,
                    pair_count=pair_count, is_boss_or_final=(is_boss_or_final or is_final_code),
                    is_encounter=is_encounter, shop_open=shop_open, round_shop_opened=round_shop_opened,
                    shop_best_card_margin=shop_best_card_margin,
                    shop_buyable_good_count=shop_buyable_good_count,
                )
                feeds = {
                    "features": np.zeros((1, len(FEATURE_NAMES)), dtype=np.float32),
                    self._macro_input_name: macro_vec.reshape(1, -1),
                }
                raw_logits = np.asarray(self._session.run([self._economy_output_name], feeds)[0][0], dtype=np.float64)
                actions = self._economy_actions
                allowed_set = {str(a) for a in allowed_actions} if allowed_actions is not None else set(actions)

                can_exp = (
                    bool(can_buy_exp_override)
                    if can_buy_exp_override is not None
                    else (bool(shop_open) and (not is_final_code) and int(max_pop) < int(max_level) and int(gold) >= int(exp_cost))
                )
                can_ref = (
                    bool(can_refresh_override)
                    if can_refresh_override is not None
                    else (bool(shop_open) and int(gold) >= int(reroll_cost))
                )
                can_open = not bool(shop_open)
                can_buy = bool(shop_open) and int(shop_buyable_good_count) > 0

                legal_flags = {
                    "hold_close": True,
                    "buy_exp": can_exp,
                    "refresh_shop": can_ref,
                    "open_shop": can_open,
                    "buy_card": can_buy,
                }
                legal_mask = np.array(
                    [bool(legal_flags.get(a, False) and (a in allowed_set)) for a in actions],
                    dtype=np.bool_,
                )
                if not np.any(legal_mask):
                    legal_mask[0] = True

                masked_logits = np.where(legal_mask, raw_logits, -1e9)
                shifted = masked_logits - float(np.max(masked_logits))
                exps = np.where(legal_mask, np.exp(shifted), 0.0)
                denom = float(np.sum(exps))
                probs = (exps / denom) if denom > 0.0 else np.where(legal_mask, 1.0 / float(np.sum(legal_mask)), 0.0)
                best_idx = int(np.argmax(probs))
                return {
                    "action": actions[best_idx],
                    "confidence": round(float(probs[best_idx]), 4),
                    "probs": {actions[i]: round(float(probs[i]), 4) for i in range(len(actions))},
                    "logits": {actions[i]: round(float(raw_logits[i]), 4) for i in range(len(actions))},
                    "legal_actions": [actions[i] for i in range(len(actions)) if legal_mask[i]],
                }
            except Exception as exc:
                self._log_inference_failure(exc)
                return None

    def _log_inference_failure(self, exc: BaseException) -> None:
        """非预期推理异常提升为 warning（首次定位用），后续同类异常降为 debug 防止刷屏。"""
        if not self._infer_error_warned:
            self._infer_error_warned = True
            logger.warning("LineupModelScorer 推理异常，已回退规则模式（后续同类异常降为 debug）: %s", exc)
        else:
            logger.debug("LineupModelScorer 推理异常，已静默回退: %s", exc)

    def _guide_modal_delta(self, rec: GuideLineupRecord, environment: str, strategies: Sequence[str]) -> float:
        if not (self._modal_synergy_prior and rec.main_bond): return 0.0
        delta = 0.0
        if environment: eb_v = float((self._modal_synergy_prior.get("env_bond_bias") or {}).get( f"{environment}|{rec.main_bond}", 0.0) or 0.0); delta += eb_v * 0.0055
        bs_map = self._modal_synergy_prior.get("bond_strategy_bias") or {}
        for st_t in (strategies or ()):
            st_c = str(st_t or "").strip()
            if st_c: delta += float(bs_map.get(f"{rec.main_bond}|{st_c}", 0.0) or 0.0) * 0.004
        return max(-0.08, min(0.12, delta))

    def _guide_affix_delta(self, rec: GuideLineupRecord, affixes: Sequence[str], ab_map: Mapping[str, Any]) -> float:
        if not (affixes and rec.main_bond): return 0.0
        delta = 0.0
        for af in affixes:
            if rec.main_bond in _AFFIX_AVOID_BONDS.get(af, ()): delta -= 0.065
            if ab_map: delta += float(ab_map.get(f"{af}|{rec.main_bond}", 0.0) or 0.0) * 0.0045
        return max(-0.11, min(0.08, delta))

    def _guide_total(self, rec: GuideLineupRecord, owned_set: Set[str], mb: str, stage_plane: int,
                     environment: str, strategies: Sequence[str], items: Sequence[str],
                     boss_plan: Any, eff_affixes: Sequence[str], ab_map: Mapping[str, Any]) -> float:
        compat = rec.compute_opening_compatibility(owned_roles=list(owned_set), environment=environment, strategies=strategies, items=items)
        stage_set = {_norm_dot(r) for r in rec.get_stage_roles(stage_plane)}; final_set = {_norm_dot(r) for r in rec.get_stage_roles(3)}
        if owned_set:
            ov_stage = len(owned_set & stage_set) / float(max(1, len(owned_set))); ov_final = len(owned_set & final_set) / float(max(1, len(owned_set))); overlap = ov_stage * 0.65 + ov_final * 0.35
        else: overlap = 0.0
        bond_align = 0.14 if (mb and rec.main_bond == mb) else 0.0; quality_boost = min(0.10, max(0.0, (float(rec.quality_weight) - 1.0) * 0.08))
        boss_delta = (boss_plan.score_guide_delta(rec) if (boss_plan is not None and boss_plan.has_active_bosses) else 0.0)
        return (compat * 0.55 + overlap * 0.35 + bond_align + quality_boost + boss_delta + self._guide_modal_delta(rec, environment, strategies) + self._guide_affix_delta(rec, eff_affixes, ab_map))

    def recommend_top_guides(self, owned_roles: Sequence[Any], *, stage_plane: int = 1,
                             environment: str = "", strategies: Sequence[str] = (),
                             items: Sequence[str] = (), main_bond: str = "", top_k: int = 5,
                             update_commitment: bool = False) -> List[Tuple[GuideLineupRecord, float]]:
        self._ensure_loaded()
        if not self._guides: return []
        owned_set = self._resolve_role_names(owned_roles); mb = str(main_bond or "").strip(); boss_plan = None
        try:
            from core.decision.boss_counter import evaluate_match_boss_plan

            boss_plan = evaluate_match_boss_plan(current_plane=stage_plane)
        except Exception: boss_plan = None
        eff_affixes = _canonical_active_affixes(); ab_map = (self._modal_synergy_prior.get("affix_bond_bias") or {}) if self._modal_synergy_prior else {}
        scored: List[Tuple[GuideLineupRecord, float]] = []
        for rec in self._guides:
            if getattr(rec, "is_expired", False): continue
            total = self._guide_total(rec, owned_set, mb, stage_plane, environment, strategies, items, boss_plan, eff_affixes, ab_map)
            if rec.main_bond and self._is_trap_bond(rec.main_bond): continue
            scored.append((rec, round(float(total), 4)))
        scored.sort(key=lambda pair: (pair[1], pair[0].quality_weight, pair[0].bookmarks), reverse=True); plane_norm = max(1, min(3, int(stage_plane or 1)))
        had_commitment = bool(str(self.commitment.get_locked_guide_id() or "").strip())
        if update_commitment: self.observe_commitment(scored, stage_plane=plane_norm, has_roster_evidence=len(owned_set) >= MIN_ROSTER_SIZE_FOR_LOCK, environment=environment)
        adjusted = self.apply_commitment_inertia(scored, plane_norm) if had_commitment else list(scored)
        adjusted.sort(key=lambda pair: (pair[1], pair[0].quality_weight, pair[0].bookmarks), reverse=True); top = adjusted[: max(1, int(top_k))]
        if top: self._last_recommended_guide_id = top[0][0].post_id; self._last_recommended_guide_title = top[0][0].title
        return top

    def recommend_best_guide(self, owned_roles: Sequence[Any], *, stage_plane: int = 1,
                             environment: str = "", strategies: Sequence[str] = (),
                             items: Sequence[str] = (), main_bond: str = "") -> Optional[Tuple[GuideLineupRecord, float]]:
        top = self.recommend_top_guides(owned_roles, stage_plane=stage_plane, environment=environment, strategies=strategies, items=items, main_bond=main_bond, top_k=1, update_commitment=True)
        return top[0] if top else None

    def suggest_dual_bonds(self, board_roles: Sequence[Any], bench_roles: Sequence[Any] = (), *,
                           stage_plane: int = 1, environment: str = "", strategies: Sequence[str] = (),
                           items: Sequence[str] = (), offensive_bonds: Optional[Sequence[str]] = None,
                           overlapping_support_fn: Optional[Any] = None) -> Optional[Dict[str, Any]]:
        owned = list(self._resolve_role_names(board_roles) | self._resolve_role_names(bench_roles))
        if not owned and not environment and not strategies and not items: return None
        prev_locked_guide_id = str(self.commitment.get_locked_guide_id() or "").strip()
        top = self.recommend_top_guides(owned, stage_plane=stage_plane, environment=environment, strategies=strategies, items=items, top_k=5, update_commitment=True)
        if not top: return None
        off_set = {str(b).strip() for b in (offensive_bonds or ()) if str(b).strip()}; bond_votes: Dict[str, float] = {}; best_guide_for_bond: Dict[str, Tuple[GuideLineupRecord, float]] = {}
        for rank, (rec, score) in enumerate(top):
            decay = 1.0 / (1.0 + 0.45 * rank); w = max(0.0, float(score)) * decay; cand_bonds: List[Tuple[str, float]] = []
            if rec.main_bond: cand_bonds.append((rec.main_bond, 1.0))
            if rec.support_bond and rec.support_bond != rec.main_bond: cand_bonds.append((rec.support_bond, 0.40))
            if rec.final_stage is not None:
                for t_name, t_cnt in (rec.final_stage.active_bonds or {}).items():
                    if t_name and t_name != rec.main_bond and t_cnt >= 2: cand_bonds.append((t_name, 0.25))
            for b_name, mult in cand_bonds:
                if self._is_trap_bond(b_name): continue
                if off_set and b_name not in off_set: continue
                bond_votes[b_name] = bond_votes.get(b_name, 0.0) + w * mult
                if b_name not in best_guide_for_bond or score > best_guide_for_bond[b_name][1]: best_guide_for_bond[b_name] = (rec, score)
        if not bond_votes: return None
        cm = self.commitment; locked_main_bond = str(cm.get_locked_main_bond() or "").strip(); locked_primary = str(cm.get_locked_primary_carry() or "").strip()
        lock_established = bool(prev_locked_guide_id) and prev_locked_guide_id == str(cm.get_locked_guide_id() or "").strip(); carry_allowed_bonds: List[str] = []; pe = self._policy_engine
        owned_norm_set = {_norm_dot(r) for r in owned if r}
        carry_binding = bool(locked_primary and (lock_established or (_norm_dot(locked_primary) in owned_norm_set) or int(cm.state.lock_plane or 0) >= 2))
        if carry_binding and pe is not None:
            try:
                std_pc = pe.resolve_role_name(locked_primary) or locked_primary; eff_fn = getattr(pe, "_get_effective_role_bonds", None)
                raw_pc_bonds = eff_fn(std_pc, raw_input=locked_primary) if callable(eff_fn) else ( getattr(pe, "_char_bonds", {}).get(std_pc, ()))
                for b in raw_pc_bonds or ():
                    bs = str(b or "").strip()
                    if not bs or self._is_trap_bond(bs): continue
                    if off_set and bs not in off_set: continue
                    if bs not in carry_allowed_bonds: carry_allowed_bonds.append(bs)
            except Exception: carry_allowed_bonds = []
        effective_votes = bond_votes
        if carry_allowed_bonds:
            filtered_votes = {b: v for b, v in bond_votes.items() if b in carry_allowed_bonds}
            if filtered_votes: effective_votes = filtered_votes
            else: fallback_mb = (locked_main_bond if locked_main_bond in carry_allowed_bonds else carry_allowed_bonds[0]); effective_votes = {fallback_mb: 0.0}
        vote_ceiling = max(effective_votes.values()) if effective_votes else 0.0
        keep_locked_bond = bool(
            lock_established and locked_main_bond and locked_main_bond in effective_votes
            and not self._is_trap_bond(locked_main_bond)
            and (vote_ceiling <= 0.0 or effective_votes[locked_main_bond] >= 0.5 * float(vote_ceiling)))
        if keep_locked_bond: chosen_main = locked_main_bond; main_vote = effective_votes[locked_main_bond]
        else: chosen_main, main_vote = max(effective_votes.items(), key=lambda kv: kv[1])
        if carry_allowed_bonds and cm.state.locked_main_bond not in carry_allowed_bonds: cm.state.locked_main_bond = chosen_main
        active_rec, active_score = best_guide_for_bond.get(chosen_main, top[0]); locked_guide_id = str(cm.get_locked_guide_id() or "").strip()
        locked_pair = next(((rec, sc) for rec, sc in top if rec.post_id == locked_guide_id), None)
        if locked_pair is None and locked_guide_id and self._guides:
            locked_rec = next((r for r in self._guides if r.post_id == locked_guide_id), None)
            if locked_rec is not None: locked_pair = (locked_rec, float(cm.state.lock_score))
        if locked_pair is not None and str(locked_pair[0].main_bond or "") == chosen_main: active_rec, active_score = locked_pair
        chosen_support_bonds: List[str] = []
        if callable(overlapping_support_fn):
            try: eligible_supports = list(overlapping_support_fn(chosen_main) or [])
            except Exception: eligible_supports = []
            if eligible_supports:
                sup_votes = self.suggest_support_bonds_for_main(
                    chosen_main, owned, stage_plane=stage_plane, environment=environment,
                    strategies=strategies, items=items, eligible_supports=eligible_supports)
                chosen_support_bonds = [b for b, v in sorted(sup_votes.items(), key=lambda kv: kv[1], reverse=True) if v > 0.0]
        chosen_support = chosen_support_bonds[0] if chosen_support_bonds else ""; pref_halos, _sec_halos = _iter_guide_halos(active_rec)
        core_carry_roles = [_norm_dot(r) for r in (active_rec.main_carries or ())]; locked_primary = cm.get_locked_primary_carry()
        if locked_primary: core_carry_roles = [locked_primary] + [c for c in core_carry_roles if c != locked_primary]
        return {
            "main_bond": chosen_main, "support_bond": chosen_support,
            "support_bonds": chosen_support_bonds,
            "confidence": round(float(active_score), 4), "main_vote": round(float(main_vote), 4),
            "bond_votes": {k: round(v, 4) for k, v in bond_votes.items()},
            "guide_id": active_rec.post_id, "guide_title": active_rec.title,
            "stage_plane": int(stage_plane),
            "stage_roles": [_norm_dot(r) for r in active_rec.get_stage_roles(stage_plane)],
            "final_roles": [_norm_dot(r) for r in active_rec.get_stage_roles(3)],
            "carry_roles": core_carry_roles,
            "protagonist_halos": [h for _r, h in pref_halos],
            "preferred_strategies": list(active_rec.preferred_strategies),
            "locked_guide_id": str(cm.state.locked_guide_id or ""),
            "locked_guide_title": str(cm.state.locked_guide_title or ""),
            "locked_primary_carry": str(locked_primary or ""),
            "locked_main_bond": str(cm.get_locked_main_bond() or ""),
            "sibling_guide_ids": list(cm.state.sibling_guide_ids),
            "core_lineup_roles": sorted(cm.get_core_lineup_roles()),
            "lock_plane": int(cm.state.lock_plane),
            "lock_score": round(float(cm.state.lock_score), 4),
        }

    def suggest_support_bonds_for_main(self, main_bond: str, owned_roles: Sequence[Any] = (), *,
                                       stage_plane: int = 1, environment: str = "",
                                       strategies: Sequence[str] = (), items: Sequence[str] = (),
                                       eligible_supports: Optional[Sequence[str]] = None,
                                       top_k: int = 5) -> Dict[str, float]:
        mb = str(main_bond or "").strip()
        if not mb or not self.has_guides: return {}
        elig_list = [str(b).strip() for b in (eligible_supports or ()) if str(b).strip() and not self._is_trap_bond(b)]
        if not elig_list: return {}
        top = self.recommend_top_guides(owned_roles, stage_plane=stage_plane, environment=environment, strategies=strategies, items=items, main_bond=mb, top_k=top_k, update_commitment=False)
        if not top: return {}
        sup_votes: Dict[str, float] = {b: 0.0 for b in elig_list}
        for rank, (rec, sc) in enumerate(top):
            final_bonds = (rec.final_stage.active_bonds or {}) if rec.final_stage is not None else {}
            if rec.main_bond == mb: align_mult = 1.4
            elif mb in final_bonds and final_bonds.get(mb, 0) >= 2: align_mult = 1.0
            else: align_mult = 0.35
            decay = 1.0 / (1.0 + 0.45 * rank); base_w = max(0.08, float(sc)) * decay * align_mult
            if rec.support_bond and rec.support_bond in sup_votes: sup_votes[rec.support_bond] += base_w * 1.2
            for snap, snap_w in ((rec.final_stage, 1.0), (rec.mid_stage, 0.55), (rec.early_stage, 0.30)):
                if snap is None: continue
                for t_name, t_cnt in (snap.active_bonds or {}).items():
                    if t_name in sup_votes and t_cnt >= 2: sup_votes[t_name] += base_w * snap_w * min(2.0, 0.32 * float(t_cnt))
        return {k: round(v, 4) for k, v in sup_votes.items()}

    def score_investment_strategy(self, strategy_title: str, raw_text: str = "", *,
                                  owned_roles: Sequence[Any] = (), stage_plane: int = 1,
                                  environment: str = "", strategies: Sequence[str] = (),
                                  items: Sequence[str] = (), main_bond: str = "",
                                  top_k: int = 6) -> Tuple[float, List[str]]:
        if not (strategy_title or raw_text) or not self.has_guides: return 0.0, []
        top = self.recommend_top_guides(owned_roles, stage_plane=stage_plane, environment=environment, strategies=strategies, items=items, main_bond=main_bond, top_k=top_k, update_commitment=False)
        if not top: return 0.0, []
        pos_sum = 0.0; neg_sum = 0.0; matched_tags: List[str] = []; weights = _guide_weights(top, 0.35, 0.05); total_w = sum(weights)
        for idx, (rec, _sc) in enumerate(top):
            w = weights[idx] / max(1e-6, total_w); bond_mult = 1.25 if (main_bond and rec.main_bond == main_bond) else 1.0
            pref_hit = any(_text_matches_candidate(strategy_title, raw_text, p) for p in (rec.preferred_strategies or ()))
            sec_hit = any(_text_matches_candidate(strategy_title, raw_text, p) for p in (rec.secondary_strategies or ()))
            oc_hit = any(_text_matches_candidate(strategy_title, raw_text, p) for p in (rec.opening_conditions.favorable_strategies or ()))
            avoid_hit = any(_text_matches_candidate(strategy_title, raw_text, p) for p in (getattr(rec.opening_conditions, "avoid_conditions", None) or ()))
            if pref_hit: pos_sum += 42.0 * w * bond_mult; _tag(matched_tags, 2, f"模型首选策略({rec.main_bond or rec.title[:6]})")
            elif sec_hit or oc_hit: pos_sum += 24.0 * w * bond_mult; _tag(matched_tags, 2, f"模型推荐策略({rec.main_bond or rec.title[:6]})")
            if avoid_hit: neg_sum += 20.0 * w; _tag(matched_tags, 2, f"模型规避策略({rec.main_bond or rec.title[:6]})")
        top_rec = top[0][0]
        if any(_text_matches_candidate(strategy_title, raw_text, p) for p in (top_rec.preferred_strategies or ())): pos_sum = max(pos_sum, 22.0)
        elif any(_text_matches_candidate(strategy_title, raw_text, p) for p in (top_rec.secondary_strategies or ())): pos_sum = max(pos_sum, 12.0)
        delta = max(-20.0, min(42.0, pos_sum - neg_sum))
        if self._modal_synergy_prior and strategy_title:
            st_key = str(strategy_title).strip(); eff_mb = str(main_bond or (top[0][0].main_bond if top else "") or "").strip()
            sp_st = float((self._modal_synergy_prior.get("strategy_bias") or {}).get(st_key, 0.0) or 0.0)
            sp_bs = float((self._modal_synergy_prior.get("bond_strategy_bias") or {}).get( f"{eff_mb}|{st_key}", 0.0) or 0.0) if eff_mb else 0.0
            sp_delta = max(-10.0, min(14.0, sp_st * 0.45 + sp_bs * 0.70))
            if abs(sp_delta) >= 1.5: _tag(matched_tags, 3, f"自博弈策略协同({sp_delta:+.1f})")
            delta = max(-20.0, min(42.0, delta + sp_delta))
        eff_affixes = _canonical_active_affixes()
        if eff_affixes:
            txt_st = f"{strategy_title} {raw_text}"; af_st_delta = 0.0
            if any(af in _AFFIX_ECONOMY_SET for af in eff_affixes) and any( k in txt_st for k in ("金币", "刷新", "免费", "利息", "经验")): af_st_delta += 5.0
            if any(af in _AFFIX_SURVIVAL_SET for af in eff_affixes) and any( k in txt_st for k in ("回复", "生命", "护盾", "治疗", "免战")): af_st_delta += 5.5
            for af in eff_affixes:
                if any(f"【{b}" in txt_st or f"{b}星徽" in txt_st for b in _AFFIX_AVOID_BONDS.get(af, ())): af_st_delta -= 6.5
            if abs(af_st_delta) >= 1.0: _tag(matched_tags, 3, f"词缀策略修正({af_st_delta:+.1f})"); delta = max(-20.0, min(42.0, delta + af_st_delta))
        return round(delta, 2), matched_tags

    def score_investment_environment(self, env_title: str, raw_text: str = "", *,
                                     owned_roles: Sequence[Any] = (), stage_plane: int = 1,
                                     strategies: Sequence[str] = (), items: Sequence[str] = (),
                                     main_bond: str = "", top_k: int = 8) -> Tuple[float, List[str]]:
        if not (env_title or raw_text) or not self.has_guides: return 0.0, []
        top = self.recommend_top_guides(owned_roles, stage_plane=stage_plane, strategies=strategies, items=items, main_bond=main_bond, top_k=top_k, update_commitment=False)
        if not top: return 0.0, []
        pos_sum = 0.0; neg_sum = 0.0; matched_tags: List[str] = []; weights = _guide_weights(top, 0.3, 0.05); total_w = sum(weights)
        for idx, (rec, _sc) in enumerate(top):
            w = weights[idx] / max(1e-6, total_w); bond_mult = 1.25 if (main_bond and rec.main_bond == main_bond) else 1.0
            rec_envs = list(rec.recommended_environments or ()) + list( rec.opening_conditions.favorable_environments or ())
            if any(_text_matches_candidate(env_title, raw_text, e) for e in rec_envs): pos_sum += 35.0 * w * bond_mult; _tag(matched_tags, 2, f"模型适配环境({rec.main_bond or rec.title[:6]})")
            if any(_text_matches_candidate(env_title, raw_text, e) for e in ( getattr(rec.opening_conditions, "avoid_conditions", None) or ())):
                neg_sum += 18.0 * w; _tag(matched_tags, 2, f"模型规避环境({rec.main_bond or rec.title[:6]})")
        if any(_text_matches_candidate(env_title, raw_text, e) for e in (top[0][0].recommended_environments or ())): pos_sum = max(pos_sum, 16.0)
        delta = max(-15.0, min(35.0, pos_sum - neg_sum))
        if self._modal_synergy_prior and env_title:
            et_key = str(env_title).strip(); eff_mb = str(main_bond or (top[0][0].main_bond if top else "") or "").strip()
            sp_env = float((self._modal_synergy_prior.get("env_bias") or {}).get(et_key, 0.0) or 0.0)
            sp_eb = float((self._modal_synergy_prior.get("env_bond_bias") or {}).get( f"{et_key}|{eff_mb}", 0.0) or 0.0) if eff_mb else 0.0
            sp_delta = max(-10.0, min(14.0, sp_env * 0.45 + sp_eb * 0.65))
            if abs(sp_delta) >= 1.5: _tag(matched_tags, 3, f"自博弈环境协同({sp_delta:+.1f})")
            delta = max(-15.0, min(35.0, delta + sp_delta))
        eff_affixes = _canonical_active_affixes()
        if eff_affixes:
            txt_env = f"{env_title} {raw_text}"; af_env_delta = 0.0
            for af in eff_affixes:
                if any(f"【{b}" in txt_env or f"{b}概念股" in txt_env or f"{b}邀请" in txt_env for b in _AFFIX_AVOID_BONDS.get(af, ())): af_env_delta -= 7.5
            if any(af in _AFFIX_SURVIVAL_SET for af in eff_affixes) and any( k in txt_env for k in ("生命", "回复", "护盾", "治疗")): af_env_delta += 4.5
            if abs(af_env_delta) >= 1.0: _tag(matched_tags, 3, f"词缀环境修正({af_env_delta:+.1f})"); delta = max(-15.0, min(35.0, delta + af_env_delta))
        return round(delta, 2), matched_tags

    def score_protagonist_halo(self, halo_title: str, raw_text: str = "", *,
                               owned_roles: Sequence[Any] = (), stage_plane: int = 2,
                               environment: str = "", strategies: Sequence[str] = (),
                               items: Sequence[str] = (), main_bond: str = "",
                               top_k: int = 6) -> Tuple[float, List[str]]:
        if not (halo_title or raw_text) or not self.has_guides: return 0.0, []
        owned_set = self._resolve_role_names(owned_roles)
        top = self.recommend_top_guides(list(owned_set), stage_plane=stage_plane,
                                        environment=environment, strategies=strategies, items=items,
                                        main_bond=main_bond, top_k=top_k, update_commitment=False)
        if not top: return 0.0, []
        pos_sum = 0.0; matched_tags: List[str] = []; weights = _guide_weights(top, 0.35, 0.05); total_w = sum(weights)
        for idx, (rec, _sc) in enumerate(top):
            pref_halos, sec_halos = _iter_guide_halos(rec)
            if not pref_halos and not sec_halos: continue
            w = weights[idx] / max(1e-6, total_w); bond_mult = 1.25 if (main_bond and rec.main_bond == main_bond) else 1.0
            pref_match_role = next( (rn for rn, h_name in pref_halos if _text_matches_candidate(halo_title, raw_text, h_name)), None)
            sec_match_role = next( (rn for rn, h_name in sec_halos if _text_matches_candidate(halo_title, raw_text, h_name)), None)
            if pref_match_role is not None:
                on_board_mult = 1.18 if (pref_match_role and pref_match_role in owned_set) else 1.0; pos_sum += 42.0 * w * bond_mult * on_board_mult
                _tag(matched_tags, 2, f"模型首选光环({pref_match_role or rec.main_bond or rec.title[:6]})")
            elif sec_match_role is not None:
                on_board_mult = 1.12 if (sec_match_role and sec_match_role in owned_set) else 1.0; pos_sum += 26.0 * w * bond_mult * on_board_mult
                _tag(matched_tags, 2, f"模型备选光环({sec_match_role or rec.main_bond or rec.title[:6]})")
        top_pref, top_sec = _iter_guide_halos(top[0][0])
        if any(_text_matches_candidate(halo_title, raw_text, h) for _r, h in top_pref): pos_sum = max(pos_sum, 25.0)
        elif any(_text_matches_candidate(halo_title, raw_text, h) for _r, h in top_sec): pos_sum = max(pos_sum, 14.0)
        delta = min(42.0, pos_sum)
        if self._modal_synergy_prior and halo_title:
            ht_key = str(halo_title).strip(); eff_mb = str(main_bond or (top[0][0].main_bond if top else "") or "").strip()
            sp_halo = float((self._modal_synergy_prior.get("halo_bias") or {}).get(ht_key, 0.0) or 0.0)
            sp_bh = float((self._modal_synergy_prior.get("bond_halo_bias") or {}).get( f"{eff_mb}|{ht_key}", 0.0) or 0.0) if eff_mb else 0.0
            sp_delta = max(-12.0, min(14.0, sp_halo * 0.45 + sp_bh * 0.70))
            if abs(sp_delta) >= 1.5: _tag(matched_tags, 3, f"自博弈光环协同({sp_delta:+.1f})")
            delta = max(-15.0, min(42.0, delta + sp_delta))
        eff_affixes = _canonical_active_affixes()
        if eff_affixes:
            txt_h = f"{halo_title} {raw_text}"; af_h_delta = 0.0; is_surv_h = any(k in txt_h for k in ("替罪羊", "死神", "守阵", "仰卧", "回复", "护盾", "治疗"))
            if any(af in _AFFIX_SURVIVAL_SET for af in eff_affixes) and is_surv_h: af_h_delta += 6.0
            if "霸占舞台" in eff_affixes and not is_surv_h and any( k in txt_h for k in ("伤害", "暴击", "攻击", "终结技")): af_h_delta += 5.0
            if abs(af_h_delta) >= 1.0: _tag(matched_tags, 3, f"词缀光环修正({af_h_delta:+.1f})"); delta = max(-15.0, min(42.0, delta + af_h_delta))
        return round(delta, 2), matched_tags

    def get_guide_equipment_priorities(self, owned_roles: Sequence[Any] = (), *, stage_plane: int = 1,
                                       environment: str = "", strategies: Sequence[str] = (),
                                       items: Sequence[str] = (), main_bond: str = "",
                                       top_k: int = 3) -> Dict[str, Any]:
        empty = {"basic_priority": [], "advanced_priority": [], "role_equips": {}, "carry_roles": []}
        if not self.has_guides: return empty
        top = self.recommend_top_guides(owned_roles, stage_plane=stage_plane, environment=environment, strategies=strategies, items=items, main_bond=main_bond, top_k=top_k, update_commitment=False)
        if not top: return empty
        basic_scores: Dict[str, float] = {}; adv_scores: Dict[str, float] = {}; role_equip_scores: Dict[str, Dict[str, float]] = {}; carry_votes: Dict[str, float] = {}
        weights = _guide_weights(top, 0.5, 0.1)
        for g_idx, (rec, _sc) in enumerate(top):
            gw = weights[g_idx]
            for i, eq in enumerate(rec.basic_equip_priority or ()): basic_scores[eq] = basic_scores.get(eq, 0.0) + gw * max(0.2, 1.0 - 0.12 * i)
            for i, eq in enumerate(rec.advanced_equip_priority or ()): adv_scores[eq] = adv_scores.get(eq, 0.0) + gw * max(0.2, 1.0 - 0.12 * i)
            for cr in (rec.main_carries or ()): carry_votes[cr] = carry_votes.get(cr, 0.0) + gw
            for rn, eq_cfg in (rec.role_equipments or {}).items():
                rn = _norm_dot(rn)
                if not rn or not isinstance(eq_cfg, dict): continue
                bucket = role_equip_scores.setdefault(rn, {})
                for i, eq in enumerate(eq_cfg.get("preferred") or ()): bucket[eq] = bucket.get(eq, 0.0) + gw * max(0.4, 1.2 - 0.15 * i)
                for i, eq in enumerate(eq_cfg.get("secondary") or ()): bucket[eq] = bucket.get(eq, 0.0) + gw * max(0.2, 0.65 - 0.10 * i)
            for stage_snap in (rec.final_stage, rec.mid_stage, rec.early_stage):
                if stage_snap is None: continue
                for unit in list(stage_snap.front_roles or ()) + list(stage_snap.back_roles or ()):
                    rn = _norm_dot(getattr(unit, "name", ""))
                    if not rn: continue
                    bucket = role_equip_scores.setdefault(rn, {})
                    for i, eq in enumerate(getattr(unit, "preferred_equipments", None) or ()): bucket[eq] = bucket.get(eq, 0.0) + gw * max(0.35, 1.0 - 0.15 * i)
                    for i, eq in enumerate(getattr(unit, "secondary_equipments", None) or ()): bucket[eq] = bucket.get(eq, 0.0) + gw * max(0.15, 0.5 - 0.10 * i)
        return {
            "basic_priority": [k for k, _ in sorted(basic_scores.items(), key=lambda kv: kv[1], reverse=True)],
            "advanced_priority": [k for k, _ in sorted(adv_scores.items(), key=lambda kv: kv[1], reverse=True)],
            "role_equips": {rn: [eq for eq, _ in sorted(eqs.items(), key=lambda kv: kv[1], reverse=True)]
                            for rn, eqs in role_equip_scores.items() if eqs},
            "carry_roles": [k for k, _ in sorted(carry_votes.items(), key=lambda kv: kv[1], reverse=True)],
        }

    def get_guide_row_preference(self, role_name: str, *, owned_roles: Sequence[Any] = (),
                                 stage_plane: int = 1, environment: str = "",
                                 strategies: Sequence[str] = (), items: Sequence[str] = (),
                                 main_bond: str = "") -> str:
        if not role_name or not self.has_guides: return ""
        pe = self._policy_engine; std_r = str(role_name).strip()
        if pe is not None and hasattr(pe, "resolve_role_name"):
            try: std_r = pe.resolve_role_name(std_r) or std_r
            except Exception: pass
        top = self.recommend_top_guides(owned_roles, stage_plane=stage_plane, environment=environment, strategies=strategies, items=items, main_bond=main_bond, top_k=3, update_commitment=False)
        if not top: return ""
        front_w = 0.0; back_w = 0.0; weights = _guide_weights(top, 0.5, 0.1)
        for g_idx, (rec, _sc) in enumerate(top):
            gw = weights[g_idx]
            snaps = ((rec.early_stage, rec.mid_stage, rec.final_stage)
                     if int(stage_plane) <= 1 else (
                         (rec.mid_stage, rec.final_stage, rec.early_stage) if int(stage_plane) == 2
                         else (rec.final_stage, rec.mid_stage)))
            found_row = ""
            for snap in snaps:
                if snap is None: continue
                if any(_norm_dot(u.name) == _norm_dot(std_r) for u in (snap.front_roles or ())): found_row = "front"; break
                if any(_norm_dot(u.name) == _norm_dot(std_r) for u in (snap.back_roles or ())): found_row = "back"; break
            if found_row == "front": front_w += gw
            elif found_row == "back": back_w += gw
        if front_w <= 0.0 and back_w <= 0.0: return ""
        if front_w > back_w * 1.15: return "前排"
        if back_w > front_w * 1.15: return "后排"
        return ""

__all__ = ["LineupModelScorer", "collect_live_match_context", "infer_stage_phase", "build_live_score_kwargs"]
