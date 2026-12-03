# -*- coding: utf-8 -*-
"""
core/decision/lineup_model_scorer.py - 基于 ONNX Runtime + 官方三阶段攻略库的统一阵容推理中枢（< 1 ms CPU）

职责：
1. 运行时仅依赖 `onnxruntime` + `numpy`（绝不导入 PyTorch，零显存占用、极速冷启动）。
2. 加载 `data/ml/models/lineup_ranker.onnx`、`lineup_ranker.meta.json` 与官方攻略库 `official_curated_lineups.jsonl`，
   校验特征维度与特征名顺序完全一致后启用神经网络推理；缺失或校验失败时 100% 静默回退到规则与分类表。
3. 统一接管 5 大决策面（保留规则硬护栏：三职责防拆、陷阱羁绊一票否决、心愿单与经济线）：
   - `score_candidates(...)`：商店买卡、备战席淘汰（卖谁）、场上/备战席互换打分 `model_bonus ∈ [-25, +45]`；
   - `suggest_dual_bonds(...)`：基于当前棋盘/开局条件/位面阶段，动态推导目标【主攻羁绊 + 交叉辅助羁绊】与三阶段过渡攻略；
   - `score_investment_strategy(...)` / `score_investment_environment(...)` / `score_protagonist_halo(...)`：
     结合 Top-K 契合官方攻略共识，介入投资策略、投资环境与主角光环选卡打分（支持按角色精准匹配主角光环）；
   - `get_guide_equipment_priorities(...)`：输出目标攻略的散件/成装优先级与主 C 专属推荐装备，联动补给包与背包穿装；
   - `get_guide_row_preference(...)`：输出目标攻略当前阶段的「前排/后排」站位先验，联动布阵。
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from core.decision.mechanics.lineup_commitment import GuideCandidate, LineupCommitmentManager
from core.infra.config import get_data_dir
from core.ml.feature_extractor import FEATURE_NAMES, LineupFeatureExtractor
from core.ml.schema import GuideLineupRecord, load_lineup_records_jsonl

logger = logging.getLogger("LineupModelScorer")

_NORM_TITLE_RE = re.compile(r"[\s·•・\-—_：:，,。!！?？「」【】\[\]()（）《》]+")

# 开局定向锁定所需的最小已拥有角色数（2 张以内信息不足，避免过早误锁主 C）
MIN_ROSTER_SIZE_FOR_LOCK: int = 3


def _norm_token(text: Any) -> str:
    return _NORM_TITLE_RE.sub("", str(text or "").strip()).lower()


def _text_matches_candidate(cand_title: str, raw_text: str, target: str) -> bool:
    """判断候选卡标题/OCR 文本是否命中攻略中指定的策略/环境/光环名（支持全名与去标点包含）。"""
    nt = _norm_token(target)
    if not nt or len(nt) < 2:
        return False
    nc = _norm_token(cand_title)
    if nc and (nt == nc or (len(nt) >= 3 and (nt in nc or nc in nt))):
        return True
    nr = _norm_token(raw_text)
    if nr and len(nt) >= 3 and nt in nr:
        return True
    return False


def _iter_guide_halos(rec: GuideLineupRecord) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]]]:
    """从 GuideLineupRecord.protagonist_halos（以及阶段单位）提取 (role_name, halo_name) 首选/备选列表。"""
    pref: List[Tuple[str, str]] = []
    sec: List[Tuple[str, str]] = []
    raw_map = getattr(rec, "protagonist_halos", None)
    if isinstance(raw_map, dict):
        for role_n, cfg in raw_map.items():
            rn = str(role_n or "").strip()
            if isinstance(cfg, dict):
                for h in cfg.get("preferred") or ():
                    hs = str(h or "").strip()
                    if hs:
                        pref.append((rn, hs))
                for h in cfg.get("secondary") or ():
                    hs = str(h or "").strip()
                    if hs:
                        sec.append((rn, hs))
            elif isinstance(cfg, (list, tuple)):
                for i, h in enumerate(cfg):
                    hs = str(h or "").strip()
                    if hs:
                        (pref if i == 0 else sec).append((rn, hs))
    elif isinstance(raw_map, (list, tuple)):
        for i, h in enumerate(raw_map):
            hs = str(h or "").strip()
            if hs:
                (pref if i == 0 else sec).append(("", hs))

    # 补充三阶段棋盘单位上直接标注的光环
    for snap in (rec.final_stage, rec.mid_stage, rec.early_stage):
        if snap is None:
            continue
        for u in list(snap.front_roles or ()) + list(snap.back_roles or ()):
            rn = str(getattr(u, "name", "") or "").strip()
            for h in getattr(u, "preferred_halos", None) or ():
                hs = str(h or "").strip()
                if hs and (rn, hs) not in pref:
                    pref.append((rn, hs))
            for h in getattr(u, "secondary_halos", None) or ():
                hs = str(h or "").strip()
                if hs and (rn, hs) not in sec:
                    sec.append((rn, hs))
    return pref, sec


def _norm_dot(text: Any) -> str:
    return str(text or "").strip().replace("•", "·").replace("・", "·")


def collect_live_match_context(
    policy_engine: Optional[Any] = None,
    *,
    stage_plane: Optional[int] = None,
    stage_str: Optional[str] = None,
    round_num: Optional[int] = None,
    environment: Optional[str] = None,
    strategies: Optional[Sequence[str]] = None,
    items: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """安全采集当前对局上下文（位面、投资环境、已选策略、背包散件、主/辅助羁绊），缺失时优雅回退。"""
    env_val = str(environment or "").strip()
    strat_vals: List[str] = [str(s).strip() for s in (strategies or ()) if str(s).strip()]
    item_vals: List[str] = [str(i).strip() for i in (items or ()) if str(i).strip()]
    plane_val = int(stage_plane) if stage_plane is not None else 0

    def _parse_plane_from_stage(raw_stage: Any) -> int:
        s = str(raw_stage or "").strip()
        m = re.search(r"([1-3])\s*[-－—]\s*\d+", s)
        if m:
            try:
                return max(1, min(3, int(m.group(1))))
            except ValueError:
                return 0
        return 0

    if plane_val <= 0 and stage_str:
        plane_val = _parse_plane_from_stage(stage_str)

    try:
        from core.state_machine.match_state import GLOBAL_MATCH_STATE

        if not env_val:
            env_val = str(getattr(GLOBAL_MATCH_STATE, "investment_environment", "") or "").strip()
        if not strat_vals:
            raw_strats = getattr(GLOBAL_MATCH_STATE, "investment_strategies", None) or ()
            strat_vals = [str(s).strip() for s in raw_strats if str(s).strip()]
        if not item_vals:
            raw_items = getattr(GLOBAL_MATCH_STATE, "bag_items", None) or ()
            for bp in raw_items:
                name = (
                    bp.strip()
                    if isinstance(bp, str)
                    else str((bp.get("item_name") if isinstance(bp, dict) else getattr(bp, "item_name", "")) or "").strip()
                )
                if name and name.lower() not in ("empty", "none", "null", "空"):
                    item_vals.append(name)
        if plane_val <= 0:
            # MatchRuntimeState 权威字段为 .stage（如 "3-1"），同时兼容 plane / stage_plane / round_num
            plane_val = _parse_plane_from_stage(getattr(GLOBAL_MATCH_STATE, "stage", ""))
        if plane_val <= 0:
            ms_plane = getattr(GLOBAL_MATCH_STATE, "plane", None) or getattr(GLOBAL_MATCH_STATE, "stage_plane", None)
            if ms_plane:
                plane_val = max(1, min(3, int(ms_plane)))
    except Exception:
        pass

    if plane_val <= 0 and round_num is not None:
        rnd = int(round_num or 1)
        plane_val = 1 if rnd <= 6 else (2 if rnd <= 12 else 3)
    if plane_val <= 0:
        plane_val = 1

    main_bond = str(getattr(policy_engine, "main_bond", "") or "").strip() if policy_engine is not None else ""
    sup_bonds: Tuple[str, ...] = ()
    if policy_engine is not None:
        if hasattr(policy_engine, "get_active_support_bonds"):
            try:
                sup_bonds = tuple(policy_engine.get_active_support_bonds() or ())
            except Exception:
                sup_bonds = ()
        if not sup_bonds:
            raw_sb_list = getattr(policy_engine, "support_bonds", None) or ()
            sb_single = str(getattr(policy_engine, "support_bond", "") or "").strip()
            merged: List[str] = []
            for b in list(raw_sb_list) + ([sb_single] if sb_single else []):
                bs = str(b or "").strip()
                if bs and bs != main_bond and bs not in merged:
                    merged.append(bs)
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


_RE_STAGE_CODE_NORM = re.compile(r"([1-3])\s*[-－—]\s*(\d+)")


def _parse_stage_code_and_plane(raw_stage: Any) -> Tuple[str, int]:
    s = str(raw_stage or "").strip()
    if not s:
        return "", 0
    m = _RE_STAGE_CODE_NORM.search(s)
    if not m:
        return "", 0
    try:
        plane = max(1, min(3, int(m.group(1))))
        node = int(m.group(2))
        return f"{plane}-{node}", plane
    except ValueError:
        return "", 0


def _count_occupied_roles(units: Optional[Sequence[Any]]) -> int:
    cnt = 0
    for u in units or ():
        if isinstance(u, str):
            s = u.strip()
            if s and s.lower() not in ("empty", "none", "null", "空", "unknown"):
                cnt += 1
        elif isinstance(u, Mapping):
            if u.get("is_empty", False) or u.get("is_placeholder", False):
                continue
            if "occupied" in u and not u.get("occupied"):
                continue
            if "is_occupied" in u and not u.get("is_occupied"):
                continue
            rn = str(u.get("role_name") or u.get("name") or "").strip()
            if rn and rn.lower() not in ("empty", "none", "null", "空", "unknown"):
                cnt += 1
        else:
            if getattr(u, "is_empty", False) or getattr(u, "is_placeholder", False):
                continue
            if hasattr(u, "is_occupied") and not getattr(u, "is_occupied"):
                continue
            rn = str(getattr(u, "role_name", getattr(u, "name", "")) or "").strip()
            if rn and rn.lower() not in ("empty", "none", "null", "空", "unknown"):
                cnt += 1
    return cnt


def _extract_clean_item_names(raw_items: Optional[Sequence[Any]]) -> Tuple[str, ...]:
    out: List[str] = []
    for bp in raw_items or ():
        if isinstance(bp, str):
            name = bp.strip()
        elif isinstance(bp, Mapping):
            name = str(bp.get("item_name") or bp.get("name") or "").strip()
        else:
            name = str(getattr(bp, "item_name", getattr(bp, "name", "")) or "").strip()
        if name and name.lower() not in ("empty", "none", "null", "空", "未知"):
            out.append(name)
    return tuple(out)


def infer_stage_phase(
    *,
    stage_plane: Optional[int] = None,
    stage_code: Optional[str] = None,
    stage_str: Optional[str] = None,
    eval_stage: Optional[str] = None,
    round_num: Optional[int] = None,
    max_pop: Optional[int] = None,
    current_pop: Optional[int] = None,
    ctx: Optional[Any] = None,
    ledger: Optional[Any] = None,
    match_state: Optional[Any] = None,
) -> Dict[str, Any]:
    """统一期别推断口径：返回 ``{"stage_plane": 1|2|3, "eval_stage": "early"|"mid"|"late", "stage_code": str}``。"""
    ms = match_state
    if ms is None:
        try:
            from core.state_machine.match_state import GLOBAL_MATCH_STATE

            ms = GLOBAL_MATCH_STATE
        except Exception:
            ms = None

    ctx_extra = getattr(ctx, "extra_info", None) if ctx is not None else None
    if not isinstance(ctx_extra, Mapping):
        ctx_extra = {}

    stage_candidates: List[Any] = [
        stage_code,
        stage_str,
        ctx_extra.get("stage_code"),
        ctx_extra.get("stage"),
        ctx_extra.get("_cached_stage_code"),
        getattr(ms, "stage", None) if ms is not None else None,
    ]
    resolved_code = ""
    code_plane = 0
    for cand in stage_candidates:
        c_code, c_plane = _parse_stage_code_and_plane(cand)
        if c_plane > 0:
            resolved_code = c_code
            code_plane = c_plane
            break
    if not resolved_code:
        for cand in stage_candidates:
            s = str(cand or "").strip()
            if s:
                resolved_code = s
                break

    plane = 0
    if stage_plane is not None:
        try:
            sp = int(stage_plane)
            if sp > 0:
                plane = max(1, min(3, sp))
        except (TypeError, ValueError):
            plane = 0

    if plane <= 0 and code_plane > 0:
        plane = code_plane

    if plane <= 0 and ms is not None:
        ms_plane = getattr(ms, "plane", None) or getattr(ms, "stage_plane", None)
        if ms_plane:
            try:
                plane = max(1, min(3, int(ms_plane)))
            except (TypeError, ValueError):
                plane = 0

    eff_round: Optional[int] = round_num
    if eff_round is None and ledger is not None:
        eff_round = getattr(ledger, "round_num", None)
    if plane <= 0 and eff_round is not None:
        try:
            rnd = int(eff_round)
            if rnd > 1:
                plane = 1 if rnd <= 6 else (2 if rnd <= 12 else 3)
        except (TypeError, ValueError):
            pass

    if plane <= 0 and max_pop is not None:
        try:
            mp = int(max_pop)
            if mp >= 8:
                plane = 3
            elif mp >= 6:
                plane = 2
            elif mp > 0:
                plane = 1
        except (TypeError, ValueError):
            pass

    if plane <= 0 and eval_stage:
        es = str(eval_stage).strip().lower()
        if es in ("late", "final", "3"):
            plane = 3
        elif es in ("mid", "middle", "2"):
            plane = 2
        elif es in ("early", "1"):
            plane = 1

    if plane <= 0 and current_pop is not None:
        try:
            cp = int(current_pop)
            if cp >= 8:
                plane = 3
            elif cp >= 5:
                plane = 2
            elif cp > 0:
                plane = 1
        except (TypeError, ValueError):
            pass

    if plane <= 0:
        plane = 1

    eff_eval_stage = "early" if plane <= 1 else ("mid" if plane == 2 else "late")
    return {
        "stage_plane": plane,
        "eval_stage": eff_eval_stage,
        "stage_code": resolved_code,
    }


def build_live_score_kwargs(
    policy_engine: Optional[Any] = None,
    ctx_or_engine: Optional[Any] = None,
    *,
    ctx: Optional[Any] = None,
    ledger: Optional[Any] = None,
    hud: Optional[Mapping[str, Any]] = None,
    board_roles: Optional[Sequence[Any]] = None,
    bench_roles: Optional[Sequence[Any]] = None,
    stage_plane: Optional[int] = None,
    stage_code: Optional[str] = None,
    stage_str: Optional[str] = None,
    eval_stage: Optional[str] = None,
    round_num: Optional[int] = None,
    gold: Optional[int] = None,
    current_pop: Optional[int] = None,
    max_pop: Optional[int] = None,
    main_bond: Optional[str] = None,
    support_bond: Optional[str] = None,
    support_bonds: Optional[Sequence[str]] = None,
    environment: Optional[str] = None,
    strategies: Optional[Sequence[str]] = None,
    items: Optional[Sequence[str]] = None,
    locked_guide: Optional[str] = None,
    lock_context: Optional[Mapping[str, Any]] = None,
    match_state: Optional[Any] = None,
) -> Dict[str, Any]:
    """统一构造 ``LineupModelScorer.score_candidates(...)`` 所需的全部上下文参数，消除 Train-Serve 参数 Skew。"""
    def _looks_like_ctx(obj: Any) -> bool:
        if obj is None:
            return False
        return (hasattr(obj, "detections") or hasattr(obj, "extra_info")) and not hasattr(obj, "get_character_bonds")

    if ctx is None and ctx_or_engine is not None:
        if _looks_like_ctx(policy_engine) and not _looks_like_ctx(ctx_or_engine):
            ctx = policy_engine
            policy_engine = ctx_or_engine
        else:
            ctx = ctx_or_engine
    elif ctx is None and _looks_like_ctx(policy_engine):
        ctx = policy_engine
        policy_engine = None

    ctx_extra = getattr(ctx, "extra_info", None) if ctx is not None else None
    if not isinstance(ctx_extra, Mapping):
        ctx_extra = {}
    eff_hud = hud if isinstance(hud, Mapping) else {}

    eff_ledger = ledger
    if eff_ledger is None:
        eff_ledger = ctx_extra.get("_ledger")
    if eff_ledger is None and policy_engine is not None:
        eff_ledger = getattr(policy_engine, "board_ledger", None)

    ms = match_state
    if ms is None:
        try:
            from core.state_machine.match_state import GLOBAL_MATCH_STATE

            ms = GLOBAL_MATCH_STATE
        except Exception:
            ms = None

    # 1. gold / current_pop / max_pop（严格区分 None 与 0）
    raw_gold: Any = None
    for cand in (
        gold,
        eff_hud.get("gold"),
        getattr(ctx, "gold", None) if ctx is not None else None,
        ctx_extra.get("gold"),
        getattr(eff_ledger, "current_gold", None) if eff_ledger is not None else None,
        getattr(ms, "gold", None) if ms is not None else None,
    ):
        if cand is not None:
            raw_gold = cand
            break
    try:
        resolved_gold = max(0, int(raw_gold)) if raw_gold is not None else 20
    except (TypeError, ValueError):
        resolved_gold = 20

    raw_cur_pop: Any = None
    for cand in (
        current_pop,
        eff_hud.get("current_pop"),
        getattr(ctx, "current_pop", None) if ctx is not None else None,
        ctx_extra.get("current_pop"),
        getattr(eff_ledger, "current_pop", None) if eff_ledger is not None else None,
    ):
        if cand is not None:
            raw_cur_pop = cand
            break
    if raw_cur_pop is not None:
        try:
            resolved_cur_pop = max(0, int(raw_cur_pop))
        except (TypeError, ValueError):
            resolved_cur_pop = 4
    elif board_roles is not None:
        resolved_cur_pop = _count_occupied_roles(board_roles)
    elif eff_ledger is not None and getattr(eff_ledger, "field_slots", None):
        resolved_cur_pop = _count_occupied_roles(eff_ledger.field_slots)
    else:
        resolved_cur_pop = 4

    raw_max_pop: Any = None
    for cand in (
        max_pop,
        eff_hud.get("max_pop"),
        getattr(ctx, "max_pop", None) if ctx is not None else None,
        ctx_extra.get("max_pop"),
    ):
        if cand is not None:
            raw_max_pop = cand
            break
    if raw_max_pop is None and eff_ledger is not None:
        lc_cap = getattr(eff_ledger, "max_capacity", None)
        if lc_cap is not None and int(lc_cap or 0) > 0:
            raw_max_pop = lc_cap
    if raw_max_pop is not None:
        try:
            resolved_max_pop = max(1, int(raw_max_pop))
        except (TypeError, ValueError):
            resolved_max_pop = max(6, resolved_cur_pop)
    else:
        resolved_max_pop = max(6, resolved_cur_pop)

    # 2. 统一期别推断
    phase = infer_stage_phase(
        stage_plane=stage_plane,
        stage_code=stage_code or stage_str or eff_hud.get("stage"),
        eval_stage=eval_stage,
        round_num=round_num,
        max_pop=resolved_max_pop,
        current_pop=resolved_cur_pop,
        ctx=ctx,
        ledger=eff_ledger,
        match_state=ms,
    )

    # 3. 环境 / 策略 / 背包散件 / 主副羁绊（透传 ctx.extra_info 并回退 GLOBAL_MATCH_STATE）
    env_arg: Optional[str] = environment if environment is not None else (ctx_extra.get("environment") or ctx_extra.get("investment_environment") or None)
    strat_arg: Optional[Sequence[str]] = strategies if strategies is not None else (ctx_extra.get("strategies") or ctx_extra.get("investment_strategies") or None)
    items_arg: Optional[Sequence[str]]
    if items is not None:
        items_arg = _extract_clean_item_names(items)
    elif "_ledger_bag_items" in ctx_extra:
        items_arg = _extract_clean_item_names(ctx_extra.get("_ledger_bag_items"))
    elif ctx_extra.get("items") is not None or ctx_extra.get("bag_items") is not None:
        items_arg = _extract_clean_item_names(ctx_extra.get("items") or ctx_extra.get("bag_items"))
    elif eff_ledger is not None and getattr(eff_ledger, "item_slots", None):
        items_arg = _extract_clean_item_names(eff_ledger.item_slots)
    else:
        items_arg = None

    mctx = collect_live_match_context(
        policy_engine,
        stage_plane=phase["stage_plane"],
        stage_str=phase["stage_code"] or None,
        round_num=round_num,
        environment=env_arg,
        strategies=strat_arg,
        items=items_arg,
    )

    eff_main_bond = str(
        main_bond
        or mctx.get("main_bond")
        or (getattr(policy_engine, "main_bond", "") if policy_engine is not None else "")
        or ""
    ).strip() or None

    merged_sups: List[str] = []
    raw_sup_sources: List[Any] = []
    if support_bonds is not None:
        raw_sup_sources.extend(support_bonds)
    for sb in mctx.get("support_bonds") or ():
        raw_sup_sources.append(sb)
    if support_bond:
        raw_sup_sources.append(support_bond)
    elif mctx.get("support_bond"):
        raw_sup_sources.append(mctx.get("support_bond"))
    for sb in raw_sup_sources:
        sbs = str(sb or "").strip()
        if sbs and sbs != eff_main_bond and sbs not in merged_sups:
            merged_sups.append(sbs)
    eff_sup_bonds = tuple(merged_sups)
    eff_sup_bond = eff_sup_bonds[0] if eff_sup_bonds else None

    # 4. 锁定攻略口径（locked_guide + lock_context）
    resolved_locked_guide = str(locked_guide or "").strip()
    resolved_lock_ctx: Optional[Dict[str, Any]] = dict(lock_context) if isinstance(lock_context, Mapping) else None
    cm = getattr(policy_engine, "lineup_commitment", None) if policy_engine is not None else None
    if cm is None and policy_engine is not None:
        scorer_obj = getattr(policy_engine, "lineup_model_scorer", None)
        cm = getattr(scorer_obj, "commitment", None) if scorer_obj is not None else None
    cm_state = getattr(cm, "state", None) if cm is not None else None
    if cm_state is not None:
        if not resolved_locked_guide:
            resolved_locked_guide = str(getattr(cm_state, "locked_guide_id", "") or "").strip()
        if resolved_lock_ctx is None:
            pc = str(getattr(cm_state, "locked_primary_carry", "") or "").strip()
            fr = tuple(getattr(cm_state, "target_core_roles", ()) or ())
            sr = tuple(getattr(cm_state, "stage_roles", ()) or ())
            mb = str(getattr(cm_state, "locked_main_bond", "") or "").strip()
            if pc or fr or sr:
                resolved_lock_ctx = {
                    "guide_id": resolved_locked_guide,
                    "primary_carry": pc,
                    "final_roles": fr,
                    "stage_roles": sr,
                    "main_bond": mb,
                }

    return {
        "stage_plane": int(phase["stage_plane"]),
        "stage_code": str(phase["stage_code"] or ""),
        "gold": int(resolved_gold),
        "current_pop": int(resolved_cur_pop),
        "max_pop": int(resolved_max_pop),
        "main_bond": eff_main_bond,
        "support_bond": eff_sup_bond,
        "support_bonds": eff_sup_bonds,
        "environment": str(mctx.get("environment") or env_arg or "").strip(),
        "strategies": tuple(mctx.get("strategies") or ()),
        "items": tuple(mctx.get("items") or ()),
        "locked_guide": resolved_locked_guide,
        "lock_context": resolved_lock_ctx,
    }


class LineupModelScorer:
    """可插拔 ONNX + 官方三阶段攻略统一推理中枢（支持安全降级与克制融合）。"""

    def __init__(
        self,
        policy_engine: Optional[Any] = None,
        *,
        model_path: Optional[Path] = None,
        meta_path: Optional[Path] = None,
        guides_path: Optional[Path] = None,
        prior_path: Optional[Path] = None,
        max_pos_bonus: float = 45.0,
        max_neg_penalty: float = 25.0,
        enabled: bool = True,
    ) -> None:
        data_dir = Path(get_data_dir())
        self.model_path = Path(model_path) if model_path is not None else (data_dir / "ml" / "models" / "lineup_ranker.onnx")
        self.meta_path = Path(meta_path) if meta_path is not None else (data_dir / "ml" / "models" / "lineup_ranker.meta.json")
        self.guides_path = Path(guides_path) if guides_path is not None else (data_dir / "ml" / "official_curated_lineups.jsonl")
        self.prior_path = Path(prior_path) if prior_path is not None else (data_dir / "ml" / "models" / "self_play_prior.json")
        self.max_pos_bonus = float(max_pos_bonus)
        self.max_neg_penalty = float(max_neg_penalty)
        self.enabled = bool(enabled)

        self._policy_engine = policy_engine
        self._session: Optional[Any] = None
        self._meta: Dict[str, Any] = {}
        self._self_play_prior: Dict[str, Any] = {}
        self._parsed_combo_bias: List[Tuple[Tuple[str, ...], float]] = []
        self._weak_late_carries: Set[str] = set()
        self._guides: List[GuideLineupRecord] = []
        self._extractor: Optional[LineupFeatureExtractor] = None
        self._loaded: bool = False
        self._available: bool = False
        self._last_recommended_guide_id: str = ""
        self._last_recommended_guide_title: str = ""
        # 全局策略引擎上的锁定管理器优先共享；未挂载时退化为私有实例
        self._commitment: Optional[LineupCommitmentManager] = None
        self._env_tier_cache: Dict[str, str] = {}

    def _ensure_loaded(self) -> bool:
        if self._loaded:
            return self._available
        self._loaded = True
        if not self.enabled:
            return False

        # 加载官方攻略先验（即使 ONNX 未训练也可用于攻略/策略/光环/装备推理）
        if self.guides_path.is_file():
            try:
                loaded_guides = load_lineup_records_jsonl(self.guides_path)
                from core.ml.dataset_builder import is_achievement_farm_guide

                non_farm = [g for g in loaded_guides if not is_achievement_farm_guide(g)]
                self._guides = non_farm if len(non_farm) >= 3 else loaded_guides
            except Exception as exc:
                logger.warning("加载官方攻略库失败 (%s): %s", self.guides_path, exc)
                self._guides = []

        if not self.model_path.is_file() or not self.meta_path.is_file():
            return False

        try:
            meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
            if not isinstance(meta, dict):
                return False
            expected_names = list(FEATURE_NAMES)
            if list(meta.get("feature_names") or []) != expected_names:
                logger.warning(
                    "ONNX 阵容模型特征签名不匹配（model=%d, runtime=%d），自动回退规则模式",
                    len(meta.get("feature_names") or []),
                    len(expected_names),
                )
                return False

            import onnxruntime as ort

            sess_opts = ort.SessionOptions()
            sess_opts.intra_op_num_threads = 1
            sess_opts.inter_op_num_threads = 1
            self._session = ort.InferenceSession(
                str(self.model_path),
                sess_options=sess_opts,
                providers=["CPUExecutionProvider"],
            )
            self._meta = meta
            self._self_play_prior = {}
            self._parsed_combo_bias = []
            self._weak_late_carries = set()
            if self.prior_path.is_file():
                try:
                    raw_prior = json.loads(self.prior_path.read_text(encoding="utf-8"))
                    if isinstance(raw_prior, dict):
                        self._self_play_prior = raw_prior
                        self._weak_late_carries = {
                            _norm_dot(r) for r in (raw_prior.get("weak_late_carry_roles") or ()) if _norm_dot(r)
                        }
                        parsed_cb: List[Tuple[Tuple[str, ...], float]] = []
                        for ck, cv in (raw_prior.get("combo_bias") or {}).items():
                            members = tuple(_norm_dot(m) for m in str(ck).split("+") if _norm_dot(m))
                            if len(members) >= 2:
                                try:
                                    parsed_cb.append((members, float(cv)))
                                except (TypeError, ValueError):
                                    pass
                        self._parsed_combo_bias = parsed_cb
                except Exception as pexc:
                    logger.warning("加载自博弈先验文件失败 (%s)，继续使用纯 ONNX 模式: %s", self.prior_path, pexc)
            self._extractor = LineupFeatureExtractor(
                policy_engine=self._policy_engine,
                guide_records=self._guides,
            )
            self._available = True
            logger.info(
                "LineupModelScorer 已就绪 [ONNX=%s, guides=%d, val_ndcg3=%s, self_play_prior=%s]",
                self.model_path.name,
                len(self._guides),
                (meta.get("val_metrics") or {}).get("ndcg3"),
                "loaded" if self._self_play_prior else "none",
            )
        except Exception as exc:
            logger.warning("加载 ONNX 阵容推理模型失败，自动回退规则模式: %s", exc)
            self._session = None
            self._available = False
        return self._available

    @property
    def is_available(self) -> bool:
        return self._ensure_loaded()

    @property
    def has_guides(self) -> bool:
        self._ensure_loaded()
        return bool(self._guides)

    def reload(self) -> bool:
        self._loaded = False
        self._available = False
        self._session = None
        self._self_play_prior = {}
        self._parsed_combo_bias = []
        self._weak_late_carries = set()
        return self._ensure_loaded()

    def get_self_play_prior_summary(self) -> Dict[str, Any]:
        """返回已同步的自博弈迭代先验摘要（只读，供状态面板与单测校验）。"""
        self._ensure_loaded()
        sp = self._self_play_prior
        if not sp:
            return {"loaded": False}
        return {
            "loaded": True,
            "source": sp.get("source"),
            "synced_at": sp.get("synced_at"),
            "role_count": len(sp.get("role_bias") or {}),
            "bond_count": len(sp.get("bond_bias") or {}),
            "synergy_count": len(sp.get("synergy_bias") or {}),
            "combo_count": len(sp.get("combo_bias") or {}),
            "weak_carry_count": len(self._weak_late_carries),
            "metadata": dict(sp.get("metadata") or {}),
        }

    @staticmethod
    def _eval_guide_context_compat(
        gprior: Mapping[str, Any],
        ally_name: str,
        *,
        primary_carry: str = "",
        main_bond: str = "",
        shares_combat_bond: bool = False,
        is_sustain: bool = False,
    ) -> Dict[str, Any]:
        """零硬编码官方攻略熵+PMI 上下文适配评估（与 cw_sim.guide_prior 同构，运行时零外部依赖）。"""
        if not gprior or not ally_name:
            return {"is_universal": False, "bias_gate": 1.0, "compat_score": 0.0, "status": "neutral"}
        u_map = gprior.get("universality") or {}
        u_thresh = float(gprior.get("universal_threshold", 0.76))
        u_val = float(u_map.get(ally_name, 0.55 if is_sustain else 0.50))
        is_univ = u_val >= u_thresh

        c_pmi_all = gprior.get("carry_ally_pmi") or {}
        c_prob_all = gprior.get("carry_ally_prob") or {}
        b_pmi_all = gprior.get("bond_ally_pmi") or {}
        b_prob_all = gprior.get("bond_ally_prob") or {}
        has_c = bool(primary_carry and primary_carry in c_pmi_all)
        has_b = bool(main_bond and main_bond in b_pmi_all)
        pmi_c = float((c_pmi_all.get(primary_carry) or {}).get(ally_name, -0.35 if has_c else 0.0))
        prob_c = float((c_prob_all.get(primary_carry) or {}).get(ally_name, 0.0))
        pmi_b = float((b_pmi_all.get(main_bond) or {}).get(ally_name, -0.35 if has_b else 0.0))
        prob_b = float((b_prob_all.get(main_bond) or {}).get(ally_name, 0.0))

        if has_c and has_b:
            joint_pmi = 0.55 * pmi_c + 0.45 * pmi_b
            joint_prob = 0.55 * prob_c + 0.45 * prob_b
        elif has_c:
            joint_pmi, joint_prob = pmi_c, prob_c
        elif has_b:
            joint_pmi, joint_prob = pmi_b, prob_b
        else:
            joint_pmi, joint_prob = 0.0, 0.0

        if is_univ:
            pos_lift = max(0.0, joint_pmi) * 0.45 + min(0.35, max(prob_c, prob_b) * 0.45)
            return {
                "is_universal": True,
                "bias_gate": round(max(0.85, u_val), 4),
                "compat_score": round(min(1.0, 0.25 + 0.35 * u_val + pos_lift), 4),
                "status": "universal",
            }
        if shares_combat_bond or joint_pmi >= 0.14 or (prob_c >= 0.25 and pmi_c >= 0.08) or (prob_b >= 0.28 and pmi_b >= 0.08):
            compat = min(
                1.0,
                (0.32 if shares_combat_bond else 0.12)
                + max(0.0, joint_pmi, pmi_c * 0.85, pmi_b * 0.85) * 0.58
                + min(0.32, max(prob_c, prob_b) * 0.48),
            )
            return {"is_universal": False, "bias_gate": 1.0, "compat_score": round(compat, 4), "status": "matched"}
        if (has_c or has_b) and joint_pmi <= -0.14 and joint_prob < 0.16:
            if is_sustain:
                return {
                    "is_universal": False,
                    "bias_gate": round(max(0.35, u_val * 0.65), 4),
                    "compat_score": round(max(-0.35, joint_pmi * 0.50), 4),
                    "status": "mismatch",
                }
            spec_s = max(0.45, 1.0 - max(0.0, u_val - 0.25) * 0.55)
            return {
                "is_universal": False,
                "bias_gate": round(max(0.05, 0.22 * max(0.0, 1.0 + joint_pmi) * u_val), 4),
                "compat_score": round(max(-1.0, joint_pmi * 1.25 * spec_s), 4),
                "status": "mismatch",
            }
        return {
            "is_universal": False,
            "bias_gate": round(max(0.40, u_val), 4),
            "compat_score": round(max(-0.15, min(0.15, joint_pmi * 0.25)), 4),
            "status": "neutral",
        }

    def _compute_self_play_prior_delta(
        self,
        cand_name: str,
        owned_names: Set[str],
        cand_bonds: Sequence[str],
        *,
        primary_carry: str = "",
        primary_carry_bonds: Sequence[str] = (),
        main_bond: str = "",
        cand_role_types: Sequence[str] = (),
        stage_plane: int = 2,
    ) -> float:
        """计算自博弈迭代学到的克制融合偏置（结合官方攻略香农熵通辅与 PMI 上下文门控，防过拟合泄漏）。"""
        sp = self._self_play_prior
        if not sp:
            return 0.0
        cn = _norm_dot(cand_name)
        if not cn:
            return 0.0
        pc = _norm_dot(primary_carry)
        mb = str(main_bond or "").strip()

        fcfg = sp.get("fusion_config") or {}
        role_scale = float(fcfg.get("role_bias_scale", 0.55))
        bond_scale = float(fcfg.get("bond_bias_scale", 0.35))
        syn_scale = float(fcfg.get("synergy_bias_scale", 0.55))
        combo_scale = float(fcfg.get("combo_bias_scale", 0.25))
        univ_bonus = float(fcfg.get("universal_support_bonus", 5.0))
        guide_mismatch_pen = float(fcfg.get("guide_mismatch_penalty", 9.5))
        weak_carry_pen = float(fcfg.get("weak_late_carry_penalty", -5.5))
        partner_bonus = float(fcfg.get("partner_binding_bonus", 8.5))
        rev_carry_bonus = float(fcfg.get("reverse_carry_bonus", 5.5))
        unmatched_pen = float(fcfg.get("unmatched_conditional_penalty", -10.0))
        unrel_pure_pen = float(fcfg.get("unrelated_pure_carry_penalty", -12.0))
        max_delta = abs(float(fcfg.get("max_prior_delta", 16.0)))

        rts = set(cand_role_types or ())
        bset = set(cand_bonds or ())
        non_combat_b = {"奇兽花园", "治疗", "守护", "护盾", "存护"}
        is_cand_carry = ("主c" in rts) or ("输出" in rts)
        is_cand_support = "辅助" in rts
        is_cand_sustain = ("生存" in rts) or bool({"治疗", "守护"} & bset)
        is_cand_pure_carry = bool(is_cand_carry and not is_cand_support and not is_cand_sustain)
        plane_int = int(stage_plane or 2)
        is_weak_carry = cn in self._weak_late_carries
        pc_is_weak = bool(pc and pc in self._weak_late_carries)

        # 零硬编码攻略结构先验评估：自动识别通辅（缇宝/昔涟/千冶·刃/风堇等）与跨体系专辅错配（如欢愉队中的刻律德菈）
        gprior = sp.get("guide_structure_prior") or {}
        pc_combat_b = set(primary_carry_bonds or ()) - non_combat_b
        cand_combat_b = bset - non_combat_b
        shares_combat_b = bool((pc_combat_b & cand_combat_b) or (mb and mb in cand_combat_b))
        ctx_compat: Optional[Dict[str, Any]] = None
        if gprior and (is_cand_support or is_cand_sustain) and not is_cand_pure_carry and cn != pc and (pc or mb):
            ctx_compat = self._eval_guide_context_compat(
                gprior,
                cn,
                primary_carry=pc,
                main_bond=mb,
                shares_combat_bond=shares_combat_b,
                is_sustain=is_cand_sustain,
            )

        delta = 0.0
        role_bias = sp.get("role_bias") or {}
        if cn in role_bias:
            rb_val = float(role_bias[cn]) * role_scale
            # 上下文门控：对非通辅的正向全局 role_bias 乘以 bias_gate，防止跨体系过拟合泄漏
            if rb_val > 0.0 and ctx_compat is not None:
                rb_val *= float(ctx_compat.get("bias_gate", 1.0))
            delta += rb_val

        if ctx_compat is not None:
            st_c = ctx_compat.get("status")
            c_sc = float(ctx_compat.get("compat_score", 0.0))
            if st_c == "universal" and plane_int >= 2:
                delta += c_sc * univ_bonus
            elif st_c == "mismatch":
                delta += c_sc * guide_mismatch_pen * (1.0 if plane_int >= 2 else 0.55)

        bond_bias = sp.get("bond_bias") or {}
        if bond_bias and cand_bonds:
            best_b = max((float(bond_bias.get(b, 0.0)) for b in cand_bonds), default=0.0)
            delta += best_b * bond_scale

        # 仅按「核心主 C ↔ 辅助/生存」应用残差适配权重，杜绝无关角色间的偶然共现污染
        synergy_bias = sp.get("synergy_bias") or {}
        if synergy_bias and owned_names:
            if pc and pc != cn:
                if (is_cand_support or is_cand_sustain or not rts) and not is_cand_pure_carry:
                    pair_key = f"{cn}|{pc}" if cn < pc else f"{pc}|{cn}"
                    delta += float(synergy_bias.get(pair_key, 0.0)) * syn_scale
            elif not is_cand_pure_carry or not pc:
                best_syn = 0.0
                for owned in owned_names:
                    if owned == cn:
                        continue
                    pair_key = f"{cn}|{owned}" if cn < owned else f"{owned}|{cn}"
                    w = float(synergy_bias.get(pair_key, 0.0))
                    if abs(w) > abs(best_syn):
                        best_syn = w
                delta += best_syn * syn_scale

        carry_partners = sp.get("carry_partners") or {}
        cond_supports = sp.get("conditional_supports") or {}
        partner_matched = False
        if pc:
            pc_partners = carry_partners.get(pc) or ()
            if any(_norm_dot(p) == cn for p in pc_partners):
                delta += partner_bonus
                partner_matched = True
        else:
            for carry_name, partners in carry_partners.items():
                if _norm_dot(carry_name) in owned_names and any(_norm_dot(p) == cn for p in (partners or ())):
                    delta += partner_bonus
                    partner_matched = True
                    break

        if cn in cond_supports:
            targets = {_norm_dot(t) for t in (cond_supports.get(cn) or ())}
            if pc:
                if pc not in targets:
                    delta += unmatched_pen
            elif not (owned_names & targets):
                delta += unmatched_pen
        elif not partner_matched and (not pc or cn == pc):
            for sup_name, targets in cond_supports.items():
                if _norm_dot(sup_name) in owned_names and any(_norm_dot(t) == cn for t in (targets or ())):
                    delta += rev_carry_bonus
                    break

        # 3人高胜率铁三角组合激励（凑齐 2/3 或 3/3 核心拼图时给予蒸馏正向拉升）
        if self._parsed_combo_bias and owned_names and combo_scale > 0.0:
            best_combo_gain = 0.0
            for members, c_val in self._parsed_combo_bias:
                if cn not in members:
                    continue
                others = [m for m in members if m != cn]
                matched = sum(1 for m in others if m in owned_names)
                if matched == len(others):
                    gain = c_val
                elif matched >= 1:
                    gain = c_val * (0.45 * matched / max(1, len(others)))
                else:
                    continue
                if abs(gain) > abs(best_combo_gain):
                    best_combo_gain = gain
            delta += best_combo_gain * combo_scale

        # 1/2 费非白名单输出与弱势功能副手（托帕/椒丘/云璃/桂乃芬等）中后期软约束惩罚：
        #   位面 1 保留正常过渡，位面 2/3 抑制其作为核心主 C 追星；若作为合格主 C 的同羁绊/搭档挂件则仅极轻约束。
        if is_weak_carry and plane_int >= 2:
            pc_combat_b = set(primary_carry_bonds or ()) - non_combat_b
            cand_combat_b = bset - non_combat_b
            shares_viable_pc = bool(pc and not pc_is_weak and (partner_matched or (pc_combat_b & cand_combat_b)))
            if shares_viable_pc:
                delta += -1.5 if plane_int == 2 else -2.5
            else:
                delta += weak_carry_pen * (0.85 if plane_int == 2 else 1.35)

        # 单核纯主 C 排他门控：已锁定合格核心主 C 后，与主 C 无共同战斗机制羁绊且非搭档的纯主 C 严厉扣分；
        # 若当前场上锁定的仅为弱势过渡主 C，则放行合格后期纯主 C 平滑换核！
        mech_bonds = {"群攻", "击破", "连击", "追击", "召唤", "持续伤害", "能量", "欢愉", "反击", "双龙吟", "盗火行者", "巡海游侠", "机心巧匠"}
        if pc and cn != pc and is_cand_pure_carry and not partner_matched:
            if pc_is_weak and not is_weak_carry:
                pass
            else:
                pc_mech = set(primary_carry_bonds or ()) & mech_bonds
                cand_mech = bset & mech_bonds
                if not (pc_mech & cand_mech):
                    plane_scale = 0.60 if plane_int <= 1 else (1.0 if plane_int == 2 else 1.25)
                    delta += unrel_pure_pen * plane_scale

        return max(-max_delta, min(max_delta, delta))

    def _resolve_role_names(self, units: Sequence[Any]) -> Set[str]:
        out: Set[str] = set()
        pe = self._policy_engine
        for u in units or ():
            raw = ""
            if isinstance(u, str):
                raw = u.strip()
            elif pe is not None and hasattr(pe, "_extract_unit_raw_name"):
                raw = str(pe._extract_unit_raw_name(u) or "").strip()
            elif isinstance(u, dict):
                raw = str(u.get("role_name") or u.get("name") or "").strip()
            else:
                raw = str(getattr(u, "role_name", getattr(u, "name", "")) or "").strip()
            raw = _norm_dot(raw)
            if not raw or raw.lower() in ("empty", "none", "null", "空", "unknown"):
                continue
            std = raw
            if pe is not None and hasattr(pe, "resolve_role_name"):
                try:
                    std = pe.resolve_role_name(raw) or raw
                except Exception:
                    std = raw
            if std:
                out.add(_norm_dot(std))
        return out

    def _is_trap_bond(self, bond_name: str) -> bool:
        if not bond_name or self._policy_engine is None:
            return False
        if hasattr(self._policy_engine, "is_trap_bond"):
            try:
                return bool(self._policy_engine.is_trap_bond(bond_name))
            except Exception:
                return False
        return False

    # ------------------------------------------------------------------
    # 0. 单主 C + 攻略阵容强锁定：共享状态、惯性加分与观测入口
    # ------------------------------------------------------------------
    @property
    def commitment(self) -> LineupCommitmentManager:
        """优先复用策略引擎上的锁定管理器（跨节点共享同一份锁定状态）。"""
        if self._commitment is None:
            shared = getattr(self._policy_engine, "lineup_commitment", None)
            self._commitment = (
                shared if isinstance(shared, LineupCommitmentManager) else LineupCommitmentManager()
            )
        return self._commitment

    def _is_carry_role_fn(self):
        """构造「是否主 C 定位」回调（全部取自角色配置分类，零硬编码角色名）。"""
        pe = self._policy_engine
        if pe is None or not hasattr(pe, "get_character_role_types"):
            return None

        def _fn(name: str) -> bool:
            try:
                return "主c" in (pe.get_character_role_types(name) or ())
            except Exception:
                return False

        return _fn

    def _role_position_fn(self):
        """构造「角色站位」回调（前排/后排/前后排由配置提供）。"""
        pe = self._policy_engine
        if pe is None or not hasattr(pe, "get_role_position_type"):
            return None

        def _fn(name: str) -> str:
            try:
                return str(pe.get_role_position_type(name) or "")
            except Exception:
                return ""

        return _fn

    def _environment_signal_tokens(self, environment: str) -> Tuple[str, ...]:
        """把投资环境档位映射为锁定机制可识别的高信号 token（T0 -> critical / T1 -> high）。"""
        env = str(environment or "").strip()
        if not env:
            return ()
        tier = self._env_tier_cache.get(env)
        if tier is None:
            tier = ""
            try:
                from core.season.manager import get_season_manager

                matcher = get_season_manager().environment_matcher
                item, _score = matcher.match(env)
                if isinstance(item, dict):
                    tier = str(item.get("tier") or "").strip().upper()
            except Exception:
                tier = ""
            if len(self._env_tier_cache) >= 256:
                self._env_tier_cache.clear()
            self._env_tier_cache[env] = tier
        return {"T0": ("critical",), "T1": ("high",)}.get(tier, ())

    def _guide_candidate(
        self,
        rec: GuideLineupRecord,
        raw_score: float,
        stage_plane: int,
    ) -> GuideCandidate:
        """把攻略记录投影为锁定机制可比较的纯数据视图（含三阶段阵容与主 C）。"""
        return GuideCandidate(
            guide_id=str(rec.post_id or "").strip(),
            title=str(rec.title or "").strip(),
            main_bond=str(rec.main_bond or "").strip(),
            score=float(raw_score),
            carry_roles=tuple(_norm_dot(r) for r in (rec.main_carries or ()) if str(r or "").strip()),
            final_roles=tuple(_norm_dot(r) for r in rec.get_stage_roles(3) if str(r or "").strip()),
            stage_roles=tuple(_norm_dot(r) for r in rec.get_stage_roles(stage_plane) if str(r or "").strip()),
        )

    def observe_commitment(
        self,
        scored: Sequence[Tuple[GuideLineupRecord, float]],
        *,
        stage_plane: int = 1,
        has_roster_evidence: bool = True,
        environment: str = "",
    ) -> None:
        """把最新一次攻略契合度排序（原始分）喂给锁定管理器，更新锁阵/换阵状态。"""
        if not scored:
            return
        plane = max(1, min(3, int(stage_plane or 1)))
        candidates = [self._guide_candidate(rec, raw, plane) for rec, raw in scored]
        try:
            self.commitment.observe(
                candidates,
                stage_plane=plane,
                is_carry_role=self._is_carry_role_fn(),
                role_position=self._role_position_fn(),
                is_trap_bond=self._is_trap_bond,
                has_roster_evidence=bool(has_roster_evidence),
                opening_signals=self._environment_signal_tokens(environment),
            )
        except Exception as exc:
            logger.debug("阵容锁定状态更新异常，已静默跳过: %s", exc)

    def apply_commitment_inertia(
        self,
        scored: Sequence[Tuple[GuideLineupRecord, float]],
        stage_plane: int = 1,
    ) -> List[Tuple[GuideLineupRecord, float]]:
        """为锁定攻略与兄弟攻略叠加位面递增的惯性加分（返回对齐后的 (攻略, 分数) 列表）。"""
        plane = max(1, min(3, int(stage_plane or 1)))
        cm = self.commitment
        adjusted: List[Tuple[GuideLineupRecord, float]] = []
        for rec, raw in scored:
            bonus = 0.0
            try:
                bonus = float(cm.inertia_bonus(rec.post_id, plane))
            except Exception:
                bonus = 0.0
            adjusted.append((rec, round(float(raw) + bonus, 4)))
        return adjusted

    def get_lineup_commitment_snapshot(self) -> Dict[str, Any]:
        """返回锁定状态只读快照（供策略引擎 / Web 面板复用）。"""
        try:
            return dict(self.commitment.snapshot())
        except Exception:
            return {}

    # ------------------------------------------------------------------
    # 1. 候选角色批量排序打分（商店买卡 / 备战席淘汰 / 场上替换统一调用）
    # ------------------------------------------------------------------
    def score_candidates(
        self,
        board_roles: Sequence[Any],
        bench_roles: Sequence[Any],
        candidate_roles: Sequence[Any],
        *,
        stage_plane: Optional[int] = None,
        stage_code: Optional[str] = None,
        gold: int = 20,
        current_pop: int = 4,
        max_pop: int = 6,
        main_bond: Optional[str] = None,
        support_bond: Optional[str] = None,
        support_bonds: Optional[Sequence[str]] = None,
        environment: str = "",
        strategies: Sequence[str] = (),
        items: Sequence[str] = (),
        locked_guide: Optional[str] = None,
        lock_context: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, float]:
        """批量对候选角色输出克制融合加分 `model_bonus ∈ [-max_neg_penalty, +max_pos_bonus]`。"""
        if not candidate_roles or not self._ensure_loaded() or self._session is None or self._extractor is None:
            return {}
        try:
            # 过滤非真实图鉴角色（无羁绊定义的虚拟/占位/未映射角色不进神经网络，避免零特征误判负分）
            pe = self._policy_engine
            known_cands: List[str] = []
            for cand in candidate_roles:
                name = str(cand or "").strip()
                if not name:
                    continue
                if pe is not None:
                    if hasattr(pe, "is_known_character") and not pe.is_known_character(name):
                        continue
                    std_n = pe.resolve_role_name(name) if hasattr(pe, "resolve_role_name") else name
                    char_bonds = getattr(pe, "_char_bonds", None)
                    if isinstance(char_bonds, dict) and char_bonds and not char_bonds.get(std_n or name):
                        continue
                known_cands.append(name)
            if not known_cands:
                return {}

            eff_stage_plane = (
                int(stage_plane)
                if stage_plane is not None
                else infer_stage_phase(stage_code=stage_code, max_pop=max_pop, current_pop=current_pop)["stage_plane"]
            )
            eff_lock_ctx: Optional[Mapping[str, Any]] = lock_context
            if eff_lock_ctx is None and locked_guide:
                lg_id = str(locked_guide).strip()
                cm_state = getattr(self.commitment, "state", None)
                if cm_state is not None and str(getattr(cm_state, "locked_guide_id", "") or "").strip() == lg_id:
                    eff_lock_ctx = {
                        "guide_id": lg_id,
                        "primary_carry": str(getattr(cm_state, "locked_primary_carry", "") or ""),
                        "final_roles": tuple(getattr(cm_state, "target_core_roles", ()) or ()),
                        "stage_roles": tuple(getattr(cm_state, "stage_roles", ()) or ()),
                        "main_bond": str(getattr(cm_state, "locked_main_bond", "") or ""),
                    }
                else:
                    matched_rec = next((r for r in self._guides if str(r.post_id or "").strip() == lg_id), None)
                    if matched_rec is not None:
                        eff_lock_ctx = {
                            "guide_id": lg_id,
                            "primary_carry": str((matched_rec.main_carries or [""])[0] or ""),
                            "final_roles": tuple(matched_rec.get_stage_roles(3)),
                            "stage_roles": tuple(matched_rec.get_stage_roles(eff_stage_plane)),
                            "main_bond": str(matched_rec.main_bond or ""),
                        }

            feats = self._extractor.extract_batch(
                board_roles=board_roles,
                bench_roles=bench_roles,
                candidate_roles=known_cands,
                stage_plane=eff_stage_plane,
                gold=gold,
                current_pop=current_pop,
                max_pop=max_pop,
                main_bond=main_bond,
                support_bond=support_bond,
                support_bonds=support_bonds,
                environment=environment,
                strategies=strategies,
                items=items,
                lock_context=eff_lock_ctx,
            )
            logits = self._session.run(["scores"], {"features": feats})[0]
            owned_std = self._resolve_role_names(list(board_roles or ()) + list(bench_roles or ())) if self._self_play_prior else set()
            char_bonds_map = getattr(pe, "_char_bonds", None) if pe is not None else None
            locked_pc = ""
            if pe is not None and hasattr(pe, "get_locked_primary_carry"):
                try:
                    locked_pc = _norm_dot(pe.get_locked_primary_carry() or "")
                except Exception:
                    locked_pc = ""
            if not locked_pc and isinstance(eff_lock_ctx, dict):
                locked_pc = _norm_dot(eff_lock_ctx.get("primary_carry") or "")
            if not locked_pc and owned_std and pe is not None and hasattr(pe, "get_character_role_types"):
                # 尚未显式锁核时，从场上已持有合格纯主 C 推断上下文主 C，避免前期专辅乱入不适配体系
                board_std = self._resolve_role_names(list(board_roles or ()))
                for r_o in sorted(board_std):
                    try:
                        o_rts = set(pe.get_character_role_types(r_o) or ())
                    except Exception:
                        o_rts = set()
                    if ("主c" in o_rts or "输出" in o_rts) and "辅助" not in o_rts and r_o not in self._weak_late_carries:
                        locked_pc = r_o
                        break
            eff_main_bond = str(main_bond or (eff_lock_ctx.get("main_bond") if isinstance(eff_lock_ctx, dict) else "") or "").strip()
            locked_pc_bonds = (
                (char_bonds_map.get(locked_pc) or ()) if (locked_pc and isinstance(char_bonds_map, dict)) else ()
            )
            out: Dict[str, float] = {}
            for name, raw_logit in zip(known_cands, logits.tolist()):
                scaled = float(np.tanh(float(raw_logit) / 2.0))
                bonus = scaled * (self.max_pos_bonus if scaled >= 0.0 else self.max_neg_penalty)
                if self._self_play_prior:
                    std_n = _norm_dot(pe.resolve_role_name(name) if (pe is not None and hasattr(pe, "resolve_role_name")) else name)
                    c_bonds = (char_bonds_map.get(std_n) or char_bonds_map.get(name) or ()) if isinstance(char_bonds_map, dict) else ()
                    c_rtypes = ()
                    if pe is not None and hasattr(pe, "get_character_role_types"):
                        try:
                            c_rtypes = tuple(pe.get_character_role_types(std_n or name) or ())
                        except Exception:
                            c_rtypes = ()
                    bonus += self._compute_self_play_prior_delta(
                        std_n,
                        owned_std,
                        c_bonds,
                        primary_carry=locked_pc,
                        primary_carry_bonds=locked_pc_bonds,
                        main_bond=eff_main_bond,
                        cand_role_types=c_rtypes,
                        stage_plane=eff_stage_plane,
                    )
                    bonus = max(-self.max_neg_penalty, min(self.max_pos_bonus, bonus))
                out[name] = round(bonus, 3)
            return out
        except Exception as exc:
            logger.debug("LineupModelScorer 推理异常，已静默回退: %s", exc)
            return {}

    # ------------------------------------------------------------------
    # 2. 官方三阶段攻略 Top-K 匹配与动态双羁绊推演
    # ------------------------------------------------------------------
    def recommend_top_guides(
        self,
        owned_roles: Sequence[Any],
        *,
        stage_plane: int = 1,
        environment: str = "",
        strategies: Sequence[str] = (),
        items: Sequence[str] = (),
        main_bond: str = "",
        top_k: int = 5,
    ) -> List[Tuple[GuideLineupRecord, float]]:
        """结合开局环境/策略/散件与当前棋盘，返回 Top-K 最契合的官方三阶段攻略（自动规避用户标注的陷阱羁绊）。"""
        self._ensure_loaded()
        if not self._guides:
            return []
        owned_set = self._resolve_role_names(owned_roles)
        mb = str(main_bond or "").strip()
        scored: List[Tuple[GuideLineupRecord, float]] = []

        boss_plan = None
        try:
            from core.decision.boss_counter import evaluate_match_boss_plan

            boss_plan = evaluate_match_boss_plan(current_plane=stage_plane)
        except Exception:
            boss_plan = None

        for rec in self._guides:
            if getattr(rec, "is_expired", False):
                continue
            compat = rec.compute_opening_compatibility(
                owned_roles=list(owned_set),
                environment=environment,
                strategies=strategies,
                items=items,
            )
            stage_set = {_norm_dot(r) for r in rec.get_stage_roles(stage_plane)}
            final_set = {_norm_dot(r) for r in rec.get_stage_roles(3)}
            if owned_set:
                ov_stage = len(owned_set & stage_set) / float(max(1, len(owned_set)))
                ov_final = len(owned_set & final_set) / float(max(1, len(owned_set)))
                overlap = ov_stage * 0.65 + ov_final * 0.35
            else:
                overlap = 0.0

            bond_align = 0.14 if (mb and rec.main_bond == mb) else 0.0
            quality_boost = min(0.10, max(0.0, (float(rec.quality_weight) - 1.0) * 0.08))
            boss_delta = boss_plan.score_guide_delta(rec) if (boss_plan is not None and boss_plan.has_active_bosses) else 0.0
            total = compat * 0.55 + overlap * 0.35 + bond_align + quality_boost + boss_delta

            # 尊重用户实时标注的【陷阱】羁绊：若某攻略主羁绊被标为陷阱，硬跳过不进入 Top-K
            if rec.main_bond and self._is_trap_bond(rec.main_bond):
                continue

            scored.append((rec, round(float(total), 4)))

        scored.sort(key=lambda pair: (pair[1], pair[0].quality_weight, pair[0].bookmarks), reverse=True)

        # 单主 C 强锁定：先用原始分更新锁阵/换阵状态，再叠加位面惯性加分参与排序。
        # 惯性只在「已存在的锁定」上生效：首次锁定当次严格保持原始排序，避免自举式自我强化。
        plane_norm = max(1, min(3, int(stage_plane or 1)))
        had_commitment = bool(str(self.commitment.get_locked_guide_id() or "").strip())
        self.observe_commitment(
            scored,
            stage_plane=plane_norm,
            # 棋盘证据门槛：至少 3 名在册角色才做开局定向，避免 1~2 张杂牌把唯一主 C 锁歪
            has_roster_evidence=len(owned_set) >= MIN_ROSTER_SIZE_FOR_LOCK,
            environment=environment,
        )
        adjusted = (
            self.apply_commitment_inertia(scored, plane_norm) if had_commitment else list(scored)
        )
        adjusted.sort(
            key=lambda pair: (pair[1], pair[0].quality_weight, pair[0].bookmarks),
            reverse=True,
        )
        top = adjusted[: max(1, int(top_k))]
        if top:
            self._last_recommended_guide_id = top[0][0].post_id
            self._last_recommended_guide_title = top[0][0].title
        return top

    def recommend_best_guide(
        self,
        owned_roles: Sequence[Any],
        *,
        stage_plane: int = 1,
        environment: str = "",
        strategies: Sequence[str] = (),
        items: Sequence[str] = (),
        main_bond: str = "",
    ) -> Optional[Tuple[GuideLineupRecord, float]]:
        """返回最契合的单套官方三阶段推荐攻略。"""
        top = self.recommend_top_guides(
            owned_roles,
            stage_plane=stage_plane,
            environment=environment,
            strategies=strategies,
            items=items,
            main_bond=main_bond,
            top_k=1,
        )
        return top[0] if top else None

    def suggest_dual_bonds(
        self,
        board_roles: Sequence[Any],
        bench_roles: Sequence[Any] = (),
        *,
        stage_plane: int = 1,
        environment: str = "",
        strategies: Sequence[str] = (),
        items: Sequence[str] = (),
        offensive_bonds: Optional[Sequence[str]] = None,
        overlapping_support_fn: Optional[Any] = None,
    ) -> Optional[Dict[str, Any]]:
        """基于 Top-K 契合官方攻略与开局条件，推演本局目标【主攻羁绊 + 交叉辅助羁绊】与激活攻略摘要。"""
        owned = list(self._resolve_role_names(board_roles) | self._resolve_role_names(bench_roles))
        if not owned and not environment and not strategies and not items:
            return None

        # 记录本次评估前的锁定状态：只有「已经沉淀过的锁定」才反哺主羁绊选型，
        # 首次锁定当次不改写主攻羁绊（避免与 derive_main_bond 的棋盘滞后逻辑打架）
        prev_locked_guide_id = str(self.commitment.get_locked_guide_id() or "").strip()

        top = self.recommend_top_guides(
            owned,
            stage_plane=stage_plane,
            environment=environment,
            strategies=strategies,
            items=items,
            top_k=5,
        )
        if not top:
            return None

        off_set = {str(b).strip() for b in (offensive_bonds or ()) if str(b).strip()}
        bond_votes: Dict[str, float] = {}
        best_guide_for_bond: Dict[str, Tuple[GuideLineupRecord, float]] = {}

        for rank, (rec, score) in enumerate(top):
            decay = 1.0 / (1.0 + 0.45 * rank)
            w = max(0.0, float(score)) * decay
            cand_bonds: List[Tuple[str, float]] = []
            if rec.main_bond:
                cand_bonds.append((rec.main_bond, 1.0))
            if rec.support_bond and rec.support_bond != rec.main_bond:
                cand_bonds.append((rec.support_bond, 0.40))
            if rec.final_stage is not None:
                for t_name, t_cnt in (rec.final_stage.active_bonds or {}).items():
                    if t_name and t_name != rec.main_bond and t_cnt >= 2:
                        cand_bonds.append((t_name, 0.25))

            for b_name, mult in cand_bonds:
                if self._is_trap_bond(b_name):
                    continue
                if off_set and b_name not in off_set:
                    continue
                bond_votes[b_name] = bond_votes.get(b_name, 0.0) + w * mult
                if b_name not in best_guide_for_bond or score > best_guide_for_bond[b_name][1]:
                    best_guide_for_bond[b_name] = (rec, score)

        if not bond_votes:
            return None

        # 已锁定攻略的主羁绊优先直接沿用（强滞后：只要仍属可选主攻羁绊且非陷阱就不摇摆）；
        # 若已锁定唯一主 C 且该主 C 具备有效主攻羁绊，则主羁绊严格限定在主 C 身上的羁绊内择优，杜绝“主 C 与主羁绊脱节”。
        cm = self.commitment
        locked_main_bond = str(cm.get_locked_main_bond() or "").strip()
        locked_primary = str(cm.get_locked_primary_carry() or "").strip()
        lock_established = bool(prev_locked_guide_id) and prev_locked_guide_id == str(
            cm.get_locked_guide_id() or ""
        ).strip()

        carry_allowed_bonds: List[str] = []
        pe = self._policy_engine
        owned_norm_set = {_norm_dot(r) for r in owned if r}
        carry_binding = bool(
            locked_primary
            and (lock_established or (_norm_dot(locked_primary) in owned_norm_set) or int(cm.state.lock_plane or 0) >= 2)
        )
        if carry_binding and pe is not None:
            try:
                std_pc = pe.resolve_role_name(locked_primary) or locked_primary
                eff_fn = getattr(pe, "_get_effective_role_bonds", None)
                raw_pc_bonds = eff_fn(std_pc, raw_input=locked_primary) if callable(eff_fn) else (
                    getattr(pe, "_char_bonds", {}).get(std_pc, ())
                )
                for b in raw_pc_bonds or ():
                    bs = str(b or "").strip()
                    if not bs or self._is_trap_bond(bs):
                        continue
                    if off_set and bs not in off_set:
                        continue
                    if bs not in carry_allowed_bonds:
                        carry_allowed_bonds.append(bs)
            except Exception:
                carry_allowed_bonds = []

        effective_votes = bond_votes
        if carry_allowed_bonds:
            filtered_votes = {b: v for b, v in bond_votes.items() if b in carry_allowed_bonds}
            if filtered_votes:
                effective_votes = filtered_votes
            else:
                fallback_mb = locked_main_bond if locked_main_bond in carry_allowed_bonds else carry_allowed_bonds[0]
                effective_votes = {fallback_mb: 0.0}

        vote_ceiling = max(effective_votes.values()) if effective_votes else 0.0
        keep_locked_bond = bool(
            lock_established
            and locked_main_bond
            and locked_main_bond in effective_votes
            and not self._is_trap_bond(locked_main_bond)
            and (vote_ceiling <= 0.0 or effective_votes[locked_main_bond] >= 0.5 * float(vote_ceiling))
        )
        if keep_locked_bond:
            chosen_main = locked_main_bond
            main_vote = effective_votes[locked_main_bond]
        else:
            chosen_main, main_vote = max(effective_votes.items(), key=lambda kv: kv[1])
        if carry_allowed_bonds and cm.state.locked_main_bond not in carry_allowed_bonds:
            cm.state.locked_main_bond = chosen_main
        active_rec, active_score = best_guide_for_bond.get(chosen_main, top[0])
        locked_guide_id = str(cm.get_locked_guide_id() or "").strip()
        locked_pair = next(((rec, sc) for rec, sc in top if rec.post_id == locked_guide_id), None)
        if locked_pair is None and locked_guide_id and self._guides:
            locked_rec = next((r for r in self._guides if r.post_id == locked_guide_id), None)
            if locked_rec is not None:
                locked_pair = (locked_rec, float(cm.state.lock_score))
        if locked_pair is not None and str(locked_pair[0].main_bond or "") == chosen_main:
            active_rec, active_score = locked_pair

        chosen_support_bonds: List[str] = []
        if callable(overlapping_support_fn):
            try:
                eligible_supports = list(overlapping_support_fn(chosen_main) or [])
            except Exception:
                eligible_supports = []
            if eligible_supports:
                sup_votes = self.suggest_support_bonds_for_main(
                    chosen_main,
                    owned,
                    stage_plane=stage_plane,
                    environment=environment,
                    strategies=strategies,
                    items=items,
                    eligible_supports=eligible_supports,
                )
                chosen_support_bonds = [
                    b for b, v in sorted(sup_votes.items(), key=lambda kv: kv[1], reverse=True) if v > 0.0
                ]

        chosen_support = chosen_support_bonds[0] if chosen_support_bonds else ""
        pref_halos, _sec_halos = _iter_guide_halos(active_rec)
        core_carry_roles = [_norm_dot(r) for r in (active_rec.main_carries or ())]
        locked_primary = cm.get_locked_primary_carry()
        if locked_primary:
            core_carry_roles = [locked_primary] + [c for c in core_carry_roles if c != locked_primary]
        return {
            "main_bond": chosen_main,
            "support_bond": chosen_support,
            "support_bonds": chosen_support_bonds,
            "confidence": round(float(active_score), 4),
            "main_vote": round(float(main_vote), 4),
            "bond_votes": {k: round(v, 4) for k, v in bond_votes.items()},
            "guide_id": active_rec.post_id,
            "guide_title": active_rec.title,
            "stage_plane": int(stage_plane),
            "stage_roles": [_norm_dot(r) for r in active_rec.get_stage_roles(stage_plane)],
            "final_roles": [_norm_dot(r) for r in active_rec.get_stage_roles(3)],
            "carry_roles": core_carry_roles,
            "protagonist_halos": [h for _r, h in pref_halos],
            "preferred_strategies": list(active_rec.preferred_strategies),
            # 单主 C + 强锁定的只读口径（供 Web 面板与各节点复用）
            "locked_guide_id": str(cm.state.locked_guide_id or ""),
            "locked_guide_title": str(cm.state.locked_guide_title or ""),
            "locked_primary_carry": str(locked_primary or ""),
            "locked_main_bond": str(cm.get_locked_main_bond() or ""),
            "sibling_guide_ids": list(cm.state.sibling_guide_ids),
            "core_lineup_roles": sorted(cm.get_core_lineup_roles()),
            "lock_plane": int(cm.state.lock_plane),
            "lock_score": round(float(cm.state.lock_score), 4),
        }

    def suggest_support_bonds_for_main(
        self,
        main_bond: str,
        owned_roles: Sequence[Any] = (),
        *,
        stage_plane: int = 1,
        environment: str = "",
        strategies: Sequence[str] = (),
        items: Sequence[str] = (),
        eligible_supports: Optional[Sequence[str]] = None,
        top_k: int = 5,
    ) -> Dict[str, float]:
        """针对已选定的 `main_bond`，基于 Top-K 官方攻略推演所有适配的交叉【辅助】羁绊共识分（不限个数）。"""
        mb = str(main_bond or "").strip()
        if not mb or not self.has_guides:
            return {}
        elig_list = [str(b).strip() for b in (eligible_supports or ()) if str(b).strip() and not self._is_trap_bond(b)]
        if not elig_list:
            return {}
        top = self.recommend_top_guides(
            owned_roles,
            stage_plane=stage_plane,
            environment=environment,
            strategies=strategies,
            items=items,
            main_bond=mb,
            top_k=top_k,
        )
        if not top:
            return {}

        sup_votes: Dict[str, float] = {b: 0.0 for b in elig_list}
        for rank, (rec, sc) in enumerate(top):
            # 重点采纳与当前主攻羁绊一致（或在终局羁绊中包含当前主攻羁绊）的攻略
            final_bonds = (rec.final_stage.active_bonds or {}) if rec.final_stage is not None else {}
            if rec.main_bond == mb:
                align_mult = 1.4
            elif mb in final_bonds and final_bonds.get(mb, 0) >= 2:
                align_mult = 1.0
            else:
                align_mult = 0.35
            decay = 1.0 / (1.0 + 0.45 * rank)
            base_w = max(0.08, float(sc)) * decay * align_mult

            if rec.support_bond and rec.support_bond in sup_votes:
                sup_votes[rec.support_bond] += base_w * 1.2
            for snap, snap_w in ((rec.final_stage, 1.0), (rec.mid_stage, 0.55), (rec.early_stage, 0.30)):
                if snap is None:
                    continue
                for t_name, t_cnt in (snap.active_bonds or {}).items():
                    if t_name in sup_votes and t_cnt >= 2:
                        sup_votes[t_name] += base_w * snap_w * min(2.0, 0.32 * float(t_cnt))
        return {k: round(v, 4) for k, v in sup_votes.items()}

    # ------------------------------------------------------------------
    # 3. 投资策略 / 投资环境 / 主角光环 推理介入打分
    # ------------------------------------------------------------------
    def score_investment_strategy(
        self,
        strategy_title: str,
        raw_text: str = "",
        *,
        owned_roles: Sequence[Any] = (),
        stage_plane: int = 1,
        environment: str = "",
        strategies: Sequence[str] = (),
        items: Sequence[str] = (),
        main_bond: str = "",
        top_k: int = 6,
    ) -> Tuple[float, List[str]]:
        """结合当前棋盘/开局与 Top-K 契合官方攻略，为候选【投资策略】输出推理加分 ∈ [-20, +42]。"""
        if not (strategy_title or raw_text) or not self.has_guides:
            return 0.0, []
        top = self.recommend_top_guides(
            owned_roles,
            stage_plane=stage_plane,
            environment=environment,
            strategies=strategies,
            items=items,
            main_bond=main_bond,
            top_k=top_k,
        )
        if not top:
            return 0.0, []

        pos_sum = 0.0
        neg_sum = 0.0
        matched_tags: List[str] = []
        total_w = sum(max(0.05, sc) / (1.0 + 0.35 * idx) for idx, (_r, sc) in enumerate(top))

        for idx, (rec, sc) in enumerate(top):
            w = (max(0.05, sc) / (1.0 + 0.35 * idx)) / max(1e-6, total_w)
            bond_mult = 1.25 if (main_bond and rec.main_bond == main_bond) else 1.0
            pref_hit = any(_text_matches_candidate(strategy_title, raw_text, p) for p in (rec.preferred_strategies or ()))
            sec_hit = any(_text_matches_candidate(strategy_title, raw_text, p) for p in (rec.secondary_strategies or ()))
            oc_hit = any(
                _text_matches_candidate(strategy_title, raw_text, p)
                for p in (rec.opening_conditions.favorable_strategies or ())
            )
            avoid_hit = any(
                _text_matches_candidate(strategy_title, raw_text, p)
                for p in (getattr(rec.opening_conditions, "avoid_conditions", None) or ())
            )

            if pref_hit:
                pos_sum += 42.0 * w * bond_mult
                if len(matched_tags) < 2:
                    matched_tags.append(f"模型首选策略({rec.main_bond or rec.title[:6]})")
            elif sec_hit or oc_hit:
                pos_sum += 24.0 * w * bond_mult
                if len(matched_tags) < 2:
                    matched_tags.append(f"模型推荐策略({rec.main_bond or rec.title[:6]})")
            if avoid_hit:
                neg_sum += 20.0 * w
                if len(matched_tags) < 2:
                    matched_tags.append(f"模型规避策略({rec.main_bond or rec.title[:6]})")

        top_rec = top[0][0]
        if any(_text_matches_candidate(strategy_title, raw_text, p) for p in (top_rec.preferred_strategies or ())):
            pos_sum = max(pos_sum, 22.0)
        elif any(_text_matches_candidate(strategy_title, raw_text, p) for p in (top_rec.secondary_strategies or ())):
            pos_sum = max(pos_sum, 12.0)

        delta = max(-20.0, min(42.0, pos_sum - neg_sum))
        return round(delta, 2), matched_tags

    def score_investment_environment(
        self,
        env_title: str,
        raw_text: str = "",
        *,
        owned_roles: Sequence[Any] = (),
        stage_plane: int = 1,
        strategies: Sequence[str] = (),
        items: Sequence[str] = (),
        main_bond: str = "",
        top_k: int = 8,
    ) -> Tuple[float, List[str]]:
        """结合当前棋盘/主攻方向与官方攻略库，为候选【投资环境】输出推理加分 ∈ [-15, +35]。"""
        if not (env_title or raw_text) or not self.has_guides:
            return 0.0, []
        top = self.recommend_top_guides(
            owned_roles,
            stage_plane=stage_plane,
            strategies=strategies,
            items=items,
            main_bond=main_bond,
            top_k=top_k,
        )
        if not top:
            return 0.0, []

        pos_sum = 0.0
        neg_sum = 0.0
        matched_tags: List[str] = []
        total_w = sum(max(0.05, sc) / (1.0 + 0.3 * idx) for idx, (_r, sc) in enumerate(top))

        for idx, (rec, sc) in enumerate(top):
            w = (max(0.05, sc) / (1.0 + 0.3 * idx)) / max(1e-6, total_w)
            bond_mult = 1.25 if (main_bond and rec.main_bond == main_bond) else 1.0
            rec_envs = list(rec.recommended_environments or ()) + list(rec.opening_conditions.favorable_environments or ())
            if any(_text_matches_candidate(env_title, raw_text, e) for e in rec_envs):
                pos_sum += 35.0 * w * bond_mult
                if len(matched_tags) < 2:
                    matched_tags.append(f"模型适配环境({rec.main_bond or rec.title[:6]})")
            if any(
                _text_matches_candidate(env_title, raw_text, e)
                for e in (getattr(rec.opening_conditions, "avoid_conditions", None) or ())
            ):
                neg_sum += 18.0 * w
                if len(matched_tags) < 2:
                    matched_tags.append(f"模型规避环境({rec.main_bond or rec.title[:6]})")

        if any(_text_matches_candidate(env_title, raw_text, e) for e in (top[0][0].recommended_environments or ())):
            pos_sum = max(pos_sum, 16.0)

        delta = max(-15.0, min(35.0, pos_sum - neg_sum))
        return round(delta, 2), matched_tags

    def score_protagonist_halo(
        self,
        halo_title: str,
        raw_text: str = "",
        *,
        owned_roles: Sequence[Any] = (),
        stage_plane: int = 2,
        environment: str = "",
        strategies: Sequence[str] = (),
        items: Sequence[str] = (),
        main_bond: str = "",
        top_k: int = 6,
    ) -> Tuple[float, List[str]]:
        """结合当前棋盘/开局与 Top-K 契合官方攻略，为候选【主角光环】输出推理加分 ∈ [0, +42]（命中在场主 C 光环再增权）。"""
        if not (halo_title or raw_text) or not self.has_guides:
            return 0.0, []
        owned_set = self._resolve_role_names(owned_roles)
        top = self.recommend_top_guides(
            list(owned_set),
            stage_plane=stage_plane,
            environment=environment,
            strategies=strategies,
            items=items,
            main_bond=main_bond,
            top_k=top_k,
        )
        if not top:
            return 0.0, []

        pos_sum = 0.0
        matched_tags: List[str] = []
        total_w = sum(max(0.05, sc) / (1.0 + 0.35 * idx) for idx, (_r, sc) in enumerate(top))

        for idx, (rec, sc) in enumerate(top):
            pref_halos, sec_halos = _iter_guide_halos(rec)
            if not pref_halos and not sec_halos:
                continue
            w = (max(0.05, sc) / (1.0 + 0.35 * idx)) / max(1e-6, total_w)
            bond_mult = 1.25 if (main_bond and rec.main_bond == main_bond) else 1.0

            pref_match_role = next(
                (rn for rn, h_name in pref_halos if _text_matches_candidate(halo_title, raw_text, h_name)),
                None,
            )
            sec_match_role = next(
                (rn for rn, h_name in sec_halos if _text_matches_candidate(halo_title, raw_text, h_name)),
                None,
            )
            if pref_match_role is not None:
                on_board_mult = 1.18 if (pref_match_role and pref_match_role in owned_set) else 1.0
                pos_sum += 42.0 * w * bond_mult * on_board_mult
                if len(matched_tags) < 2:
                    tag_who = pref_match_role or rec.main_bond or rec.title[:6]
                    matched_tags.append(f"模型首选光环({tag_who})")
            elif sec_match_role is not None:
                on_board_mult = 1.12 if (sec_match_role and sec_match_role in owned_set) else 1.0
                pos_sum += 26.0 * w * bond_mult * on_board_mult
                if len(matched_tags) < 2:
                    tag_who = sec_match_role or rec.main_bond or rec.title[:6]
                    matched_tags.append(f"模型备选光环({tag_who})")

        top_pref, top_sec = _iter_guide_halos(top[0][0])
        if any(_text_matches_candidate(halo_title, raw_text, h) for _r, h in top_pref):
            pos_sum = max(pos_sum, 25.0)
        elif any(_text_matches_candidate(halo_title, raw_text, h) for _r, h in top_sec):
            pos_sum = max(pos_sum, 14.0)

        return round(min(42.0, pos_sum), 2), matched_tags

    # ------------------------------------------------------------------
    # 4. 补给包/背包穿装 攻略优先级 & 5. 前后排站位先验
    # ------------------------------------------------------------------
    def get_guide_equipment_priorities(
        self,
        owned_roles: Sequence[Any] = (),
        *,
        stage_plane: int = 1,
        environment: str = "",
        strategies: Sequence[str] = (),
        items: Sequence[str] = (),
        main_bond: str = "",
        top_k: int = 3,
    ) -> Dict[str, Any]:
        """聚合 Top-K 契合官方攻略的基础/进阶装备优先级与角色专属推荐装备。"""
        empty = {"basic_priority": [], "advanced_priority": [], "role_equips": {}, "carry_roles": []}
        if not self.has_guides:
            return empty
        top = self.recommend_top_guides(
            owned_roles,
            stage_plane=stage_plane,
            environment=environment,
            strategies=strategies,
            items=items,
            main_bond=main_bond,
            top_k=top_k,
        )
        if not top:
            return empty

        basic_scores: Dict[str, float] = {}
        adv_scores: Dict[str, float] = {}
        role_equip_scores: Dict[str, Dict[str, float]] = {}
        carry_votes: Dict[str, float] = {}

        for g_idx, (rec, sc) in enumerate(top):
            gw = max(0.1, float(sc)) / (1.0 + 0.5 * g_idx)
            for i, eq in enumerate(rec.basic_equip_priority or ()):
                basic_scores[eq] = basic_scores.get(eq, 0.0) + gw * max(0.2, 1.0 - 0.12 * i)
            for i, eq in enumerate(rec.advanced_equip_priority or ()):
                adv_scores[eq] = adv_scores.get(eq, 0.0) + gw * max(0.2, 1.0 - 0.12 * i)
            for cr in (rec.main_carries or ()):
                carry_votes[cr] = carry_votes.get(cr, 0.0) + gw

            # 1) 汇总 role_equipments 映射
            for rn, eq_cfg in (rec.role_equipments or {}).items():
                rn = _norm_dot(rn)
                if not rn or not isinstance(eq_cfg, dict):
                    continue
                bucket = role_equip_scores.setdefault(rn, {})
                for i, eq in enumerate(eq_cfg.get("preferred") or ()):
                    bucket[eq] = bucket.get(eq, 0.0) + gw * max(0.4, 1.2 - 0.15 * i)
                for i, eq in enumerate(eq_cfg.get("secondary") or ()):
                    bucket[eq] = bucket.get(eq, 0.0) + gw * max(0.2, 0.65 - 0.10 * i)

            # 2) 汇总三阶段角色节点上携带的专属装备
            for stage_snap in (rec.final_stage, rec.mid_stage, rec.early_stage):
                if stage_snap is None:
                    continue
                for unit in list(stage_snap.front_roles or ()) + list(stage_snap.back_roles or ()):
                    rn = _norm_dot(getattr(unit, "name", ""))
                    if not rn:
                        continue
                    bucket = role_equip_scores.setdefault(rn, {})
                    for i, eq in enumerate(getattr(unit, "preferred_equipments", None) or ()):
                        bucket[eq] = bucket.get(eq, 0.0) + gw * max(0.35, 1.0 - 0.15 * i)
                    for i, eq in enumerate(getattr(unit, "secondary_equipments", None) or ()):
                        bucket[eq] = bucket.get(eq, 0.0) + gw * max(0.15, 0.5 - 0.10 * i)

        return {
            "basic_priority": [k for k, _ in sorted(basic_scores.items(), key=lambda kv: kv[1], reverse=True)],
            "advanced_priority": [k for k, _ in sorted(adv_scores.items(), key=lambda kv: kv[1], reverse=True)],
            "role_equips": {
                rn: [eq for eq, _ in sorted(eqs.items(), key=lambda kv: kv[1], reverse=True)]
                for rn, eqs in role_equip_scores.items()
                if eqs
            },
            "carry_roles": [k for k, _ in sorted(carry_votes.items(), key=lambda kv: kv[1], reverse=True)],
        }

    def get_guide_row_preference(
        self,
        role_name: str,
        *,
        owned_roles: Sequence[Any] = (),
        stage_plane: int = 1,
        environment: str = "",
        strategies: Sequence[str] = (),
        items: Sequence[str] = (),
        main_bond: str = "",
    ) -> str:
        """从 Top-3 契合官方攻略当前阶段快照中推断角色建议站位（返回 '前排' / '后排' / ''）。"""
        if not role_name or not self.has_guides:
            return ""
        pe = self._policy_engine
        std_r = str(role_name).strip()
        if pe is not None and hasattr(pe, "resolve_role_name"):
            try:
                std_r = pe.resolve_role_name(std_r) or std_r
            except Exception:
                pass

        top = self.recommend_top_guides(
            owned_roles,
            stage_plane=stage_plane,
            environment=environment,
            strategies=strategies,
            items=items,
            main_bond=main_bond,
            top_k=3,
        )
        if not top:
            return ""

        front_w = 0.0
        back_w = 0.0
        for g_idx, (rec, sc) in enumerate(top):
            gw = max(0.1, float(sc)) / (1.0 + 0.5 * g_idx)
            snaps = (
                (rec.early_stage, rec.mid_stage, rec.final_stage)
                if int(stage_plane) <= 1
                else ((rec.mid_stage, rec.final_stage, rec.early_stage) if int(stage_plane) == 2 else (rec.final_stage, rec.mid_stage))
            )
            found_row = ""
            for snap in snaps:
                if snap is None:
                    continue
                if any(_norm_dot(u.name) == _norm_dot(std_r) for u in (snap.front_roles or ())):
                    found_row = "front"
                    break
                if any(_norm_dot(u.name) == _norm_dot(std_r) for u in (snap.back_roles or ())):
                    found_row = "back"
                    break
            if found_row == "front":
                front_w += gw
            elif found_row == "back":
                back_w += gw

        if front_w <= 0.0 and back_w <= 0.0:
            return ""
        if front_w > back_w * 1.15:
            return "前排"
        if back_w > front_w * 1.15:
            return "后排"
        return ""


__all__ = ["LineupModelScorer", "collect_live_match_context", "infer_stage_phase", "build_live_score_kwargs"]
