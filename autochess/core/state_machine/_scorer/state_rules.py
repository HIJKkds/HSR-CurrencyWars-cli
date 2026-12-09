from __future__ import annotations
from dataclasses import dataclass
import re
from typing import Any, Callable, Dict, Optional, Tuple
from core.season.fuzzy_matcher import extract_stage_code
from core.season.repository import get_data_repository
from core.state_machine._scorer.types import (FeatureWeightConfig, ScorerResult, _compute_weighted_score, _extract_card_text, _get_cached_all_texts, is_boss_preview_card, is_large_left_partner,)
from core.state_machine.base import StateID
from core.state_machine.context import PerceptionContext
_LOBBY_PUNCT_RE = re.compile(r"[\s「」『』“”\"'《》【】\[\]()（）:：·•・,，。!！\?？]+")
def _norm_btn_kw_text(text: Any) -> str: return _LOBBY_PUNCT_RE.sub("", str(text or ""))
_DEFAULT_KEYWORDS: Dict[Tuple[str, str], Tuple[str, ...]] = {
    ("lobby", "start_game_keywords"): ("开始货币战争", "开始博弈", "进入货币战争", "标准博弈", "超频博弈", "开始游戏", "开启对局", "进入对局"),
    ("combat", "battle_start_keywords"): ("出战", "战斗"),
    ("combat", "battle_in_action_keywords"): ("敌方行动中", "我方行动中", "行动中"),
    ("encounter", "feature_keywords"): ("遭遇", "难度", "普通", "轻松", "简单", "巡逻", "巡查", "困难", "高难", "极难", "强敌", "死斗", "精英", "首领", "挑战"),
    ("encounter", "high_risk_keywords"): ("极难", "困难", "高难", "强敌", "死斗", "精英", "噩梦", "危险", "地狱"),
    ("encounter", "low_risk_keywords"): ("普通", "简单", "轻松", "巡逻", "巡查", "常规", "低难"),
    ("settlement", "advance_keywords"): ("下一页", "下一步", "下页", "继续", "离开", "结算", "完成", "返回"),
    ("settlement", "confirm_keywords"): ("确认", "确定"),
    ("three_card_and_modal", "modal_confirm_keywords"): ("确认选择", "选择禁用", "确认", "确定", "认选择"),
    ("special_multi_select", "affix_ban_modal_keywords"): ("苍龙灌世", "冲洗掉一个敌人词缀", "选择禁用", "汪汪丹"),
}
def _ui_kw(section: str, key: str) -> Tuple[str, ...]:
    try:
        sec = get_data_repository().get_ui_keywords(section); vals = sec.get(key) if isinstance(sec, dict) else None
        if isinstance(vals, (list, tuple)) and vals: return tuple(str(v) for v in vals if str(v).strip())
    except Exception: pass
    return _DEFAULT_KEYWORDS.get((section, key), ())
@dataclass(frozen = True)
class StateEvalSpec:
    forbidden_classes: Tuple[str, ...] = (); soft_forbidden_classes: Tuple[str, ...] = ()
    min_shop_cards: int = 0; max_shop_cards: int = 99
    base_score: float = 0.95
STATE_SIGNAL_SPECS: Dict[StateID, StateEvalSpec] = {
    StateID.LOBBY: StateEvalSpec(forbidden_classes=("slot_bench", "slot_front", "slot_shop", "slot_item", "num_gold", "num_pop", "btn_refresh", "btn_buy_exp",), base_score=0.96,),
    StateID.BOSS_PREVIEW: StateEvalSpec(forbidden_classes=("slot_bench", "slot_front", "num_gold", "btn_buy_exp", "btn_refresh",), base_score=0.98,),
    StateID.TEA_BREAK: StateEvalSpec(forbidden_classes=("slot_front", "slot_bench", "btn_refresh", "btn_buy_exp", "num_pop", "drop_mineral",), base_score=0.98,),
    StateID.ENV_SELECT: StateEvalSpec(soft_forbidden_classes=("slot_bench", "slot_front", "num_gold", "btn_buy_exp"), min_shop_cards=2, max_shop_cards=4, base_score=0.95,),
    StateID.STRATEGY_SELECT: StateEvalSpec(soft_forbidden_classes=("slot_bench", "slot_front", "num_gold", "btn_buy_exp"), min_shop_cards=2, max_shop_cards=4, base_score=0.95,),
    StateID.SHOP_DECISION: StateEvalSpec(min_shop_cards=0, max_shop_cards=5, base_score=0.95,),
    StateID.ENCOUNTER: StateEvalSpec(forbidden_classes=("slot_bench", "slot_front", "num_gold", "num_pop", "btn_buy_exp", "slot_item"), min_shop_cards=2, max_shop_cards=2, base_score=0.96,),
    StateID.PROTAGONIST_SELECT: StateEvalSpec(forbidden_classes=("slot_bench", "btn_buy_exp", "num_pop"), min_shop_cards=2, max_shop_cards=2, base_score=0.98,),
}
@dataclass
class StateEvalContext:
    ctx: PerceptionContext; extra: Dict[str, Any]
    counts: Dict[str, int]; shop_count: int
    raw_shop_count: int; has_valid_shop: bool
    weights: Optional[FeatureWeightConfig]; w_cfg: FeatureWeightConfig
    zero_res: ScorerResult; is_valid_shop_card_fn: Callable[[Dict[str, Any], PerceptionContext, Optional[bool]], bool]
    stage_schedule_loader: Callable[[], Dict[str, Any]]
    def count(self, key: str) -> int: return self.counts.get(key, 0)
    def any_count(self, keys: Tuple[str, ...]) -> bool: return any(self.counts.get(k, 0) > 0 for k in keys)
    def score(self, base_conf: float, *, ocr_factor: Optional[float] = None, keyword: str = "", soft_exclusions: int = 0,) -> ScorerResult:
        return _compute_weighted_score(self.ctx, self.extra, self.weights, self.w_cfg, base_conf, self.has_valid_shop, ocr_factor = ocr_factor, keyword = keyword, soft_exclusions = soft_exclusions,)
def _extract_cached_stage_code(ec: StateEvalContext) -> str:
    stage_code = ec.extra.get("_cached_stage_code")
    if stage_code is not None: return str(stage_code)
    resolved = ""
    for d in ec.ctx.detections:
        if d.get("class_name") == "num_stage":
            raw_st = _extract_card_text(d, ec.ctx); parsed = extract_stage_code(raw_st)
            if parsed: resolved = parsed; break
    if not resolved and ec.extra.get("stage_code"): resolved = extract_stage_code(str(ec.extra.get("stage_code"))) or str(ec.extra.get("stage_code")).strip()
    ec.extra["_cached_stage_code"] = resolved
    return resolved
def _match_stage_schedule(ec: StateEvalContext, schedule_key: str) -> bool:
    stage_code = _extract_cached_stage_code(ec)
    if not stage_code: return False
    try: schedule = ec.stage_schedule_loader() or {}
    except Exception: schedule = {}
    return stage_code in set(schedule.get(schedule_key) or ())
def _get_ctx_screen_wh(ctx: PerceptionContext) -> Tuple[float, float]:
    res = getattr(ctx, "resolution", (1920, 1080)) if ctx is not None else (1920, 1080)
    if isinstance(res, (tuple, list)) and len(res) >= 2 and res[0] > 0 and res[1] > 0: return float(res[0]), float(res[1])
    return 1920.0, 1080.0
def _det_cx(det: Dict[str, Any]) -> float:
    b = det.get("box")
    if isinstance(b, (list, tuple)) and len(b) >= 4: return (float(b[0]) + float(b[2])) * 0.5
    c = det.get("center") or (0, 0)
    return float(c[0]) if isinstance(c, (list, tuple)) and len(c) >= 1 else 0.0
def _get_boss_preview_cards(ec: StateEvalContext) -> Tuple[Dict[str, Any], ...]:
    cached = ec.extra.get("_cached_boss_preview_cards")
    if cached is not None: return cached
    sw, sh = _get_ctx_screen_wh(ec.ctx); raw = [d for d in ec.ctx.detections if is_boss_preview_card(d, sw, sh)]; unique: list = []
    for d in sorted(raw, key = _det_cx):
        cx = _det_cx(d)
        if not any(abs(cx - _det_cx(u)) < 40.0 for u in unique): unique.append(d)
    res = tuple(unique); ec.extra["_cached_boss_preview_cards"] = res
    return res
def _get_non_boss_shop_cards(ec: StateEvalContext) -> Tuple[Dict[str, Any], ...]:
    cached = ec.extra.get("_cached_non_boss_shop_cards")
    if cached is not None: return cached
    sw, sh = _get_ctx_screen_wh(ec.ctx); cards = (ec.ctx.get_unique_cards("slot_shop") if hasattr(ec.ctx, "get_unique_cards") else [d for d in ec.ctx.detections if d.get("class_name") == "slot_shop"])
    filtered = tuple(d for d in cards if not is_boss_preview_card(d, sw, sh)); ec.extra["_cached_non_boss_shop_cards"] = filtered
    return filtered
def _get_non_boss_shop_count(ec: StateEvalContext) -> int:
    if "_cached_shop_count" in ec.extra and ec.extra.get("_cached_shop_count_filtered"): return int(ec.extra["_cached_shop_count"])
    return len(_get_non_boss_shop_cards(ec))
def _has_tea_break_partner(ec: StateEvalContext) -> bool:
    cached = ec.extra.get("_cached_has_tea_break_partner")
    if cached is not None: return bool(cached)
    spec = STATE_SIGNAL_SPECS[StateID.TEA_BREAK]
    if ec.any_count(spec.forbidden_classes): ec.extra["_cached_has_tea_break_partner"] = False; return False
    sw, sh = _get_ctx_screen_wh(ec.ctx); found = any(is_large_left_partner(d, sw, sh) for d in ec.ctx.detections)
    ec.extra["_cached_has_tea_break_partner"] = found
    return found
_TEA_BREAK_MAX_BTN_BATTLE: int = 6
def _has_tea_break_ocr_signal(ec: StateEvalContext) -> bool:
    spec = STATE_SIGNAL_SPECS[StateID.TEA_BREAK]
    if ec.any_count(spec.forbidden_classes): return False
    if not (0 <= ec.count("btn_battle") <= _TEA_BREAK_MAX_BTN_BATTLE): return False
    all_texts = _get_cached_all_texts(ec.ctx, ec.extra)
    merged = "".join(str(all_texts or "").split())
    if not merged: return False
    # Exclude protagonist-halo and 3-card investment screens (which can also show "返回备战界面")
    excl_kws = _ui_kw("three_card_and_modal", "env_title_keywords") + _ui_kw("three_card_and_modal", "strategy_title_keywords")
    if excl_kws and any(k in merged for k in excl_kws if k): return False
    if ec.count("slot_shop") >= 2: return False
    title_kws = _ui_kw("tea_break", "title_keywords")
    if title_kws and any(k in merged for k in title_kws if k): return True
    prep_ret_kws = _ui_kw("tea_break", "prep_return_keywords")
    if not (prep_ret_kws and any(k in merged for k in prep_ret_kws if k)): return False
    partner_kws = list(_ui_kw("tea_break", "partner_fallback_keywords"))
    try:
        pv = get_data_repository().get_json("partner_variants.json", default={})
        by_vid = pv.get("by_variant_id") if isinstance(pv, dict) else None
        if isinstance(by_vid, dict):
            for entry in by_vid.values():
                if isinstance(entry, dict):
                    pn = str(entry.get("partner_name") or "").strip()
                    if pn: partner_kws.append(pn)
    except Exception:
        pass
    return any(k in merged for k in partner_kws if k)
def _has_tea_break_right_column_options(ec: StateEvalContext) -> bool:
    """Recognize live TEA_BREAK screens where YOLO detects 2..5 vertically stacked right-column option buttons (including a return button) but misses the left partner box."""
    cached = ec.extra.get("_cached_has_tea_break_right_opts")
    if cached is not None: return bool(cached)
    spec = STATE_SIGNAL_SPECS[StateID.TEA_BREAK]
    if ec.any_count(spec.forbidden_classes) or ec.count("slot_shop") > 0 or ec.count("num_gold") > 0:
        ec.extra["_cached_has_tea_break_right_opts"] = False; return False
    btn_dets = [d for d in ec.ctx.detections if isinstance(d, dict) and d.get("class_name") in ("btn_battle", "btn_confirm")]
    if not (2 <= len(btn_dets) <= 5):
        ec.extra["_cached_has_tea_break_right_opts"] = False; return False
    sw, sh = _get_ctx_screen_wh(ec.ctx)
    cxs: List[float] = []; cys: List[float] = []; btn_texts: List[str] = []
    for d in btn_dets:
        b = d.get("box")
        if isinstance(b, (list, tuple)) and len(b) >= 4:
            cx, cy = (float(b[0]) + float(b[2])) * 0.5, (float(b[1]) + float(b[3])) * 0.5
        else:
            c = d.get("center") or (0.0, 0.0)
            cx = float(c[0]) if isinstance(c, (list, tuple)) and len(c) >= 1 else 0.0
            cy = float(c[1]) if isinstance(c, (list, tuple)) and len(c) >= 2 else 0.0
        if cx < sw * 0.45:
            ec.extra["_cached_has_tea_break_right_opts"] = False; return False
        cxs.append(cx); cys.append(cy)
        btn_texts.append("".join(str(_extract_card_text(d, ec.ctx) or "").split()))
    if (max(cxs) - min(cxs)) > sw * 0.16 or (max(cys) - min(cys)) < sh * 0.08:
        ec.extra["_cached_has_tea_break_right_opts"] = False; return False
    merged_btns = "".join(btn_texts)
    excl_kws = (
        _ui_kw("lobby", "start_game_keywords")
        + _ui_kw("combat", "battle_start_keywords")
        + _ui_kw("combat", "battle_in_action_keywords")
        + _ui_kw("three_card_and_modal", "env_title_keywords")
        + _ui_kw("three_card_and_modal", "strategy_title_keywords")
    )
    if merged_btns and any(k and k in merged_btns for k in excl_kws):
        ec.extra["_cached_has_tea_break_right_opts"] = False; return False
    ret_kws = _ui_kw("tea_break", "return_keywords")
    prep_ret_kws = _ui_kw("tea_break", "prep_return_keywords")
    title_kws = _ui_kw("tea_break", "title_keywords")
    has_ret_btn = any(t and any(k and k in t for k in ret_kws) for t in btn_texts)
    all_merged = "".join(str(_get_cached_all_texts(ec.ctx, ec.extra) or "").split())
    has_ctx_cue = bool(all_merged and any(k and k in all_merged for k in (prep_ret_kws + title_kws)))
    found = bool(has_ret_btn or has_ctx_cue)
    ec.extra["_cached_has_tea_break_right_opts"] = found
    return found
def _eval_tea_break(ec: StateEvalContext) -> ScorerResult:
    if _has_tea_break_partner(ec):
        if not (0 <= ec.count("btn_battle") <= _TEA_BREAK_MAX_BTN_BATTLE): return ec.zero_res
        return ec.score(STATE_SIGNAL_SPECS[StateID.TEA_BREAK].base_score, ocr_factor = 1.0, keyword = "tea_break")
    if _has_tea_break_ocr_signal(ec):
        return ec.score(0.96, ocr_factor = 1.0, keyword = "tea_break_ocr")
    if _has_tea_break_right_column_options(ec):
        return ec.score(0.96, ocr_factor = 1.0, keyword = "tea_break_options")
    return ec.zero_res
def _is_boss_preview_screen(ec: StateEvalContext) -> bool:
    if _has_tea_break_partner(ec) or _has_tea_break_right_column_options(ec): return False
    spec = STATE_SIGNAL_SPECS[StateID.BOSS_PREVIEW]
    if ec.any_count(spec.forbidden_classes): return False
    return 1 <= len(_get_boss_preview_cards(ec)) <= 3
def _eval_boss_preview(ec: StateEvalContext) -> ScorerResult:
    if not _is_boss_preview_screen(ec): return ec.zero_res
    return ec.score(STATE_SIGNAL_SPECS[StateID.BOSS_PREVIEW].base_score, ocr_factor = 1.0, keyword = "boss_preview")
def _scan_settlement_evidence(ec: StateEvalContext) -> Tuple[bool, Optional[Dict[str, Any]]]:
    has_high_conf_other = (ec.count("slot_bench") >= 3 or ec.count("slot_front") >= 3 or ec.count("num_gold") >= 1 or ec.count("num_pop") >= 1 or ec.count("btn_buy_exp") >= 1 or ec.count("drop_mineral") >= 1)
    btn_det: Optional[Dict[str, Any]] = ec.extra.get("_cached_btn_battle"); need_btn_det = btn_det is None
    for d in ec.ctx.detections:
        cname = d.get("class_name", "")
        if cname == "btn_battle":
            if need_btn_det:
                btn_det = d; ec.extra["_cached_btn_battle"] = d; need_btn_det = False
                if has_high_conf_other: break
            continue
        if has_high_conf_other: continue
        if cname == "slot_shop":
            if ec.is_valid_shop_card_fn(d, ec.ctx, True):
                has_high_conf_other = True
                if not need_btn_det: break
        elif cname in ("slot_bench", "slot_front", "slot_item"):
            conf = float(d.get("conf", d.get("confidence", 1.0 if ("similarity" in d or "match" in d) else 0.0))); sim = d.get("similarity")
            if sim is None:
                m = d.get("match")
                if isinstance(m, dict): sim = m.get("similarity")
            sim_val = float(sim or 0.0)
            if sim_val > 1.0: sim_val /= 100.0
            if not bool(d.get("is_empty", False)) and sim_val >= 0.40 and conf >= 0.35:
                has_high_conf_other = True
                if not need_btn_det: break
        elif cname in ("num_hp", "num_stage", "slot_partner", "btn_auto_battle"): continue
        elif float(d.get("conf", d.get("confidence", 0.0))) >= 0.35:
            has_high_conf_other = True
            if not need_btn_det: break
    return has_high_conf_other, btn_det
def _eval_settlement(ec: StateEvalContext) -> ScorerResult:
    if _has_tea_break_partner(ec) or _has_tea_break_ocr_signal(ec) or _has_tea_break_right_column_options(ec): return ec.zero_res
    if not (1 <= ec.count("btn_battle") <= 2): return ec.zero_res
    boss_spec = STATE_SIGNAL_SPECS[StateID.BOSS_PREVIEW]
    if not ec.any_count(boss_spec.forbidden_classes) and 1 <= len(_get_boss_preview_cards(ec)) <= 3: return ec.zero_res
    if ec.count("slot_bench") == 0 and ec.count("slot_front") == 0 and (_get_non_boss_shop_count(ec) >= 2 or ec.raw_shop_count >= 2) and ec.has_valid_shop: return ec.zero_res
    has_high_conf_other, btn_det = _scan_settlement_evidence(ec)
    ocr_info = (btn_det.get("ocr") or {}) if btn_det else {}; dec = ocr_info.get("decision") or {}
    raw_txt = str((btn_det.get("ocr_text") or btn_det.get("text") or ocr_info.get("raw_text") or ocr_info.get("text") or "") if btn_det else ""); clean_no_space = "".join(raw_txt.split())
    clean_norm = _norm_btn_kw_text(raw_txt); combat_kws = _ui_kw("combat", "battle_start_keywords") + _ui_kw("combat", "battle_in_action_keywords")
    lobby_kws = _ui_kw("lobby", "start_game_keywords"); non_settle_kws = ("确认选择", "选择") + combat_kws + lobby_kws
    all_btn_battle_texts = [_norm_btn_kw_text(_extract_card_text(d, ec.ctx)) for d in ec.ctx.detections if d.get("class_name") == "btn_battle"]
    if (ec.extra.get("is_lobby_screen") or ec.extra.get("is_match_start_screen") or any(k in clean_no_space or k in clean_norm for k in non_settle_kws if k) or any(k in bt for bt in all_btn_battle_texts for k in lobby_kws if k)): return ec.zero_res
    if not has_high_conf_other: return ec.score(0.95, ocr_factor = 1.0 if clean_no_space else 0.5, keyword = clean_no_space)
    advance_kws = _ui_kw("settlement", "advance_keywords"); confirm_kws = _ui_kw("settlement", "confirm_keywords")
    matched_kw = next((k for k in advance_kws if k and k in clean_no_space), "")
    if matched_kw: return ec.score(0.95, ocr_factor = 1.0, keyword = matched_kw)
    if any(k in clean_no_space for k in confirm_kws if k) or dec.get("semantic_meaning") == "结算/推进确认":
        if not ec.has_valid_shop and ec.count("btn_refresh") == 0 and ec.count("slot_bench") < 3 and ec.count("slot_front") < 3:
            return ec.score(0.95, ocr_factor = 0.95, keyword = clean_no_space or "确认")
    return ec.zero_res
def _eval_lobby(ec: StateEvalContext) -> ScorerResult:
    if _has_tea_break_partner(ec) or _has_tea_break_right_column_options(ec): return ec.zero_res
    spec = STATE_SIGNAL_SPECS[StateID.LOBBY]
    if ec.any_count(spec.forbidden_classes): return ec.zero_res
    if _get_boss_preview_cards(ec): return ec.zero_res
    if ec.extra.get("is_lobby_screen") or ec.extra.get("is_match_start_screen"): return ec.score(spec.base_score, ocr_factor = 1.0, keyword = "开始游戏")
    if ec.count("btn_battle") >= 1:
        exclude_kws = (_ui_kw("settlement", "advance_keywords") + _ui_kw("combat", "battle_start_keywords") + _ui_kw("combat", "battle_in_action_keywords") + ("确认选择",)); lobby_kws = _ui_kw("lobby", "start_game_keywords")
        for btn_det in ec.ctx.detections:
            if btn_det.get("class_name") != "btn_battle": continue
            clean_no_space = _norm_btn_kw_text(_extract_card_text(btn_det, ec.ctx))
            if not clean_no_space or any(ex in clean_no_space for ex in exclude_kws if ex): continue
            matched_lobby = next((k for k in lobby_kws if k and k in clean_no_space), "")
            if matched_lobby: return ec.score(spec.base_score, ocr_factor = 1.0, keyword = matched_lobby)
    return ec.zero_res
def _detect_env_vs_strategy_title(ec: StateEvalContext) -> str:
    all_texts = _get_cached_all_texts(ec.ctx, ec.extra)
    merged = "".join(str(all_texts or "").split())
    env_kws = _ui_kw("three_card_and_modal", "env_title_keywords")
    strat_kws = _ui_kw("three_card_and_modal", "strategy_title_keywords")
    has_env = bool(merged) and any(k in merged for k in env_kws if k)
    has_strat = bool(merged) and any(k in merged for k in strat_kws if k)
    if has_strat and not has_env: return "strategy"
    if has_env and not has_strat: return "env"
    if _extract_cached_stage_code(ec) == "1-1": return "env"
    return ""
def _eval_env_select(ec: StateEvalContext) -> ScorerResult:
    spec = STATE_SIGNAL_SPECS[StateID.ENV_SELECT]; forb_hits = sum(1 for k in spec.soft_forbidden_classes if ec.count(k) != 0)
    if ec.count("btn_refresh") > 1 or not (spec.min_shop_cards <= _get_non_boss_shop_count(ec) <= spec.max_shop_cards): return ec.zero_res
    if not ec.has_valid_shop: return ec.zero_res
    title_hint = _detect_env_vs_strategy_title(ec)
    if title_hint == "strategy": return ec.zero_res
    base_s = 0.97 if title_hint == "env" else spec.base_score
    if forb_hits > 0:
        if float(getattr(ec.w_cfg, "w_exclusion", 1.0)) >= 1.0: return ec.zero_res
        return ec.score(base_s, ocr_factor = 1.0, soft_exclusions = forb_hits)
    return ec.score(base_s, ocr_factor = 1.0)
def _eval_strategy_select(ec: StateEvalContext) -> ScorerResult:
    spec = STATE_SIGNAL_SPECS[StateID.STRATEGY_SELECT]; forb_hits = sum(1 for k in spec.soft_forbidden_classes if ec.count(k) != 0)
    ref_c = ec.count("btn_refresh"); shop_cnt = _get_non_boss_shop_count(ec)
    if not (spec.min_shop_cards <= shop_cnt <= spec.max_shop_cards) or ref_c > 4: return ec.zero_res
    if not ec.has_valid_shop: return ec.zero_res
    title_hint = _detect_env_vs_strategy_title(ec)
    if title_hint == "env": return ec.zero_res
    node_flag = ec.extra.get("_node_in_strat_flow")
    if node_flag is not None: in_strat_flow = bool(node_flag)
    else:
        in_strat_flow = bool(ec.extra.get("in_strat_flow"))
    base_s = 0.97 if title_hint == "strategy" else (0.96 if in_strat_flow else (spec.base_score if ref_c >= 2 else 0.90))
    if forb_hits > 0:
        if float(getattr(ec.w_cfg, "w_exclusion", 1.0)) >= 1.0: return ec.zero_res
        return ec.score(base_s, ocr_factor = 1.0, soft_exclusions = forb_hits)
    return ec.score(base_s, ocr_factor = 1.0)
_TRAIN_STRONG_KEYWORDS: Tuple[str, ...] = ("开拓商店", "列车商店", "星穹列车", "星穹列车，跃迁", "星穹列车跃迁", "列车", "帕姆")
def _has_train_shop_strong_signal(ec: StateEvalContext) -> bool:
    shop_cnt = _get_non_boss_shop_count(ec)
    if not (1 <= ec.raw_shop_count <= 5 or 1 <= ec.shop_count <= 5 or 1 <= shop_cnt <= 5): return False
    bl = ec.extra.get("board_ledger") or ec.extra.get("_board_ledger"); pe = ec.extra.get("policy_engine") or ec.extra.get("_policy_engine")
    special_shop_c = ec.count("slot_special_shop"); power: Optional[int] = None
    try:
        from core.state_machine.ui_helpers import (SHOP_SURFACE_REGULAR, SHOP_SURFACE_TRAIN, classify_shop_surface, read_trailblaze_power,)
        surface = ec.extra.get("_cached_shop_surface")
        if surface is None:
            surface = classify_shop_surface(ec.ctx, extra = ec.extra, shop_cards = list(_get_non_boss_shop_cards(ec)), board_ledger = bl, policy_engine = pe,); ec.extra["_cached_shop_surface"] = surface
        if surface == SHOP_SURFACE_REGULAR: return False
        is_train_surface = surface == SHOP_SURFACE_TRAIN; texts = [str(ec.extra.get("_special_header_ocr") or ""), str(ec.extra.get("modal_title_text") or ""), str(getattr(ec.ctx, "all_ocr_text", "") or ""),]
        for d in getattr(ec.ctx, "detections", ()) or ():
            if d.get("class_name") in ("slot_special_shop", "slot_shop"): texts.append(_extract_card_text(d, ec.ctx))
        combined = "".join("".join(t.split()) for t in texts if t)
        if combined and any(kw in combined for kw in _TRAIN_STRONG_KEYWORDS):
            if is_train_surface or special_shop_c >= 1 or ec.count("btn_refresh") == 0: return True
        if special_shop_c < 1: return False
        power = read_trailblaze_power(ec.ctx)
    except Exception:
        if special_shop_c < 1: return False
        power = None
    if power is not None and power >= 0:
        bench_c = ec.count("slot_bench"); front_c = ec.count("slot_front"); battle_c = ec.count("btn_battle")
        if bench_c >= 4 or (bench_c >= 2 and front_c >= 2) or battle_c >= 1 or (2 <= shop_cnt <= 5) or (2 <= ec.raw_shop_count <= 5): return True
    return False
def _detect_modal_confirm_signals(ec: StateEvalContext) -> Tuple[bool, bool]:
    battle_c = ec.count("btn_battle"); confirm_c = ec.count("btn_confirm")
    has_modal_confirm_kw = False; modal_kws = _ui_kw("three_card_and_modal", "modal_confirm_keywords")
    for d in getattr(ec.ctx, "detections", ()) or ():
        if d.get("class_name") in ("btn_battle", "btn_confirm"):
            btxt = "".join(str(_extract_card_text(d, ec.ctx) or "").split())
            if btxt and any(kw in btxt for kw in modal_kws if kw): has_modal_confirm_kw = True; break
    return (battle_c >= 2) or (confirm_c >= 1) or has_modal_confirm_kw, has_modal_confirm_kw
def _det_box_xyxy(det: Dict[str, Any]) -> Optional[Tuple[float, float, float, float]]:
    box = det.get("box")
    if isinstance(box, (list, tuple)) and len(box) >= 4:
        try:
            x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
            if x2 > x1 and y2 > y1: return (x1, y1, x2, y2)
        except (TypeError, ValueError): return None
    return None
def _box_iou_f(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    if iw <= 0.0 or ih <= 0.0: return 0.0
    inter = iw * ih; union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return (inter / union) if union > 0.0 else 0.0
def _get_effective_refresh_count(ec: StateEvalContext) -> int:
    cached = ec.extra.get("_cached_eff_refresh_count")
    if isinstance(cached, int): return cached
    raw_ref_c = int(ec.counts.get("btn_refresh", 0) or 0)
    if raw_ref_c <= 0:
        ec.extra["_cached_eff_refresh_count"] = 0
        return 0
    bench_c = int(ec.counts.get("slot_bench", 0) or 0); buy_exp_c = int(ec.counts.get("btn_buy_exp", 0) or 0); battle_c = int(ec.counts.get("btn_battle", 0) or 0)
    if bench_c < 4 or (buy_exp_c < 1 and battle_c < 1):
        ec.extra["_cached_eff_refresh_count"] = raw_ref_c
        return raw_ref_c
    sw, sh = _get_ctx_screen_wh(ec.ctx)
    gold_boxes: list[Tuple[float, float, float, float]] = []; exp_cys: list[float] = []; battle_y2s: list[float] = []; bench_y1s: list[float] = []; ref_boxes: list[Optional[Tuple[float, float, float, float]]] = []
    for d in (getattr(ec.ctx, "detections", None) or ()):
        if not isinstance(d, dict): continue
        cn = d.get("class_name"); b = _det_box_xyxy(d)
        if cn == "btn_refresh": ref_boxes.append(b)
        elif b is not None:
            if cn == "num_gold": gold_boxes.append(b)
            elif cn == "btn_buy_exp": exp_cys.append((b[1] + b[3]) * 0.5)
            elif cn == "btn_battle": battle_y2s.append(b[3])
            elif cn == "slot_bench": bench_y1s.append(b[1])
    if not ref_boxes:
        ec.extra["_cached_eff_refresh_count"] = raw_ref_c
        return raw_ref_c
    has_upper_refresh = any(b is not None and ((b[1] + b[3]) * 0.5) < 0.72 * sh for b in ref_boxes); min_bench_y1 = min(bench_y1s) if bench_y1s else sh
    eff_cnt = 0
    for b in ref_boxes:
        if b is None:
            eff_cnt += 1
            continue
        cx = (b[0] + b[2]) * 0.5; cy = (b[1] + b[3]) * 0.5
        if any(_box_iou_f(b, gb) >= 0.35 or (gb[0] <= cx <= gb[2] and gb[1] <= cy <= gb[3]) for gb in gold_boxes): continue
        if has_upper_refresh and cx >= 0.74 * sw and cy >= 0.75 * sh and b[1] >= 0.70 * sh:
            aligned_dock = (any(abs(cy - ecy) <= 0.10 * sh for ecy in exp_cys) or cy >= (min_bench_y1 - 0.03 * sh)); below_battle = (not battle_y2s) or any(cy > by2 for by2 in battle_y2s)
            if aligned_dock and below_battle: continue
        eff_cnt += 1
    ec.extra["_cached_eff_refresh_count"] = eff_cnt
    return eff_cnt
def _has_affix_ban_modal_signal(ec: StateEvalContext) -> bool:
    if ec.count("btn_refresh") >= 1 and ec.count("slot_bench") == 0 and ec.count("slot_front") == 0 and ec.count("num_gold") == 0 and ec.count("btn_buy_exp") == 0:
        return False
    if _is_boss_preview_screen(ec):
        return False
    kws = _ui_kw("special_multi_select", "affix_ban_modal_keywords")
    if not kws: return False
    all_texts = _get_cached_all_texts(ec.ctx, ec.extra)
    if not all_texts: return False
    merged = "".join("".join(str(t).split()) for t in all_texts if t)
    if not merged: return False
    title_kws = _ui_kw("three_card_and_modal", "env_title_keywords") + _ui_kw("three_card_and_modal", "strategy_title_keywords")
    if title_kws and any(tk in merged for tk in title_kws if tk):
        return False
    return any(kw in merged for kw in kws if kw)
def _has_special_modal_ocr_fallback_signal(ec: StateEvalContext) -> bool:
    """OCR fallback when slot_shop cards are unmatched in feature library yet OCR indicates a special/equipment modal."""
    shop_cards = _get_non_boss_shop_cards(ec)
    if not (2 <= len(shop_cards) <= 5):
        return False
    for c in shop_cards:
        sim = c.get("similarity")
        if sim is None and isinstance(c.get("match"), dict):
            sim = c["match"].get("similarity")
        try:
            sim_val = float(sim or 0.0)
        except (TypeError, ValueError):
            sim_val = 0.0
        if sim_val > 1.0:
            sim_val /= 100.0
        if sim_val >= 0.40:
            return False
    card_texts = [str(_extract_card_text(c, ec.ctx) or "").strip() for c in shop_cards]
    if sum(1 for t in card_texts if len(t) >= 2) < 2:
        return False
    all_texts = _get_cached_all_texts(ec.ctx, ec.extra)
    merged = "".join("".join(str(t).split()) for t in (all_texts or ()) if t)
    fallback_kws = _ui_kw("special_multi_select", "ocr_modal_fallback_keywords")
    if fallback_kws and any(kw in merged for kw in fallback_kws if kw):
        return True
    try:
        from core.decision.mechanics.equipment_catalog import EquipmentCatalog as EquipmentManager
        eq_mgr = EquipmentManager()
        matched_eq = sum(1 for t in card_texts if t and eq_mgr.match_known_equipment(t))
        if matched_eq >= 2:
            return True
    except Exception:
        pass
    return False

def _has_instant_modal_override(ec: StateEvalContext) -> bool:
    if _has_train_shop_strong_signal(ec) or _has_affix_ban_modal_signal(ec): return True
    shop_cnt = _get_non_boss_shop_count(ec)
    if not (2 <= shop_cnt <= 5 or 2 <= ec.raw_shop_count <= 5): return False
    ref_c = _get_effective_refresh_count(ec); buy_exp_c = ec.count("btn_buy_exp"); battle_c = ec.count("btn_battle"); confirm_c = ec.count("btn_confirm")
    _, has_modal_confirm_kw = _detect_modal_confirm_signals(ec)
    if confirm_c >= 1: return True
    if ref_c == 0:
        return has_modal_confirm_kw or battle_c >= 2 or _has_special_modal_ocr_fallback_signal(ec)
    return ref_c <= 1 and buy_exp_c >= 1 and (has_modal_confirm_kw or battle_c >= 2)

def _eval_shop_decision(ec: StateEvalContext) -> ScorerResult:
    if _has_instant_modal_override(ec): return ec.zero_res
    bench_c = ec.count("slot_bench")
    raw_ref_c = ec.count("btn_refresh"); ref_c = _get_effective_refresh_count(ec)
    buy_exp_c = ec.count("btn_buy_exp"); shop_cnt = _get_non_boss_shop_count(ec)
    has_gold_anchor = (ec.count("num_gold") >= 1 or buy_exp_c >= 1 or raw_ref_c > ref_c)
    bench_ok = bench_c >= 5 or (bench_c >= 3 and buy_exp_c >= 1 and shop_cnt >= 3)
    if not (bench_ok and has_gold_anchor and ec.count("btn_battle") >= 1): return ec.zero_res
    if ref_c == 1 and (1 <= shop_cnt <= 5 or buy_exp_c >= 1):
        return ec.score(STATE_SIGNAL_SPECS[StateID.SHOP_DECISION].base_score)
    if ref_c == 0 and 2 <= shop_cnt <= 5:
        return ec.score(0.94)
    return ec.zero_res
def _has_ocr_equipment_modal_signal(ec: StateEvalContext) -> bool:
    """Full-screen OCR fallback for equipment / hacker-mod choice modals even when YOLO misses slot_shop boxes."""
    ref_c = _get_effective_refresh_count(ec)
    if ref_c >= 1:
        return False
    all_texts = _get_cached_all_texts(ec.ctx, ec.extra)
    merged = "".join(str(all_texts or "").split())
    if not merged:
        return False
    title_kws = _ui_kw("three_card_and_modal", "env_title_keywords") + _ui_kw("three_card_and_modal", "strategy_title_keywords")
    if title_kws and any(tk in merged for tk in title_kws if tk):
        return False
    modal_kws = _ui_kw("special_multi_select", "ocr_modal_fallback_keywords")
    has_modal_kw = bool(modal_kws and any(kw in merged for kw in modal_kws if kw))
    # Avoid hijacking normal live prep/combat board when no explicit modal keyword is present
    if ec.count("slot_bench") >= 4 and ec.count("slot_front") >= 4 and ec.count("btn_battle") >= 1 and not has_modal_kw:
        return False
    # Avoid colliding with normal SUPPLY stage when multiple slot_item boxes are shown without explicit modal keyword
    if ec.count("slot_item") >= 2 and ec.count("slot_bench") == 0 and ec.count("slot_front") == 0 and not has_modal_kw:
        return False
    tokens = list(getattr(ec.ctx, "ocr_tokens", None) or ())
    if not tokens:
        return False
    sw, sh = _get_ctx_screen_wh(ec.ctx)
    try:
        from core.decision.mechanics.equipment_catalog import EquipmentCatalog as EquipmentManager
        eq_mgr = EquipmentManager()
    except Exception:
        return False
    matched_cols: list[Tuple[float, str]] = []
    seen_names: set[str] = set()
    for tok in tokens:
        if not isinstance(tok, dict):
            continue
        raw_txt = str(tok.get("text") or tok.get("raw_text") or "").strip()
        if len(raw_txt) < 2:
            continue
        box = _det_box_xyxy(tok)
        if box is not None:
            cx, cy = (box[0] + box[2]) * 0.5, (box[1] + box[3]) * 0.5
        else:
            c = tok.get("center") or (0.0, 0.0)
            cx = float(c[0]) if isinstance(c, (list, tuple)) and len(c) >= 1 else 0.0
            cy = float(c[1]) if isinstance(c, (list, tuple)) and len(c) >= 2 else 0.0
        if cy > 0.0 and not (0.12 * sh <= cy <= 0.88 * sh):
            continue
        eq_name = eq_mgr.match_known_equipment(raw_txt)
        if not eq_name or eq_name in seen_names:
            continue
        if any(abs(cx - prev_cx) < 0.06 * sw for prev_cx, _ in matched_cols) and cx > 0.0:
            continue
        seen_names.add(eq_name)
        matched_cols.append((cx, eq_name))
        if len(matched_cols) >= 2:
            return True
    return False

def _eval_special_multi_select(ec: StateEvalContext) -> ScorerResult:
    if _has_tea_break_partner(ec) or _is_boss_preview_screen(ec): return ec.zero_res
    bench_c = ec.count("slot_bench"); front_c = ec.count("slot_front"); ref_c = _get_effective_refresh_count(ec); battle_c = ec.count("btn_battle")
    if _has_train_shop_strong_signal(ec) or _has_affix_ban_modal_signal(ec): return ec.score(0.985)
    has_prep_bg = ((bench_c >= 4 or (bench_c >= 2 and front_c >= 2)) and (ec.count("num_gold") >= 1 or ec.count("btn_buy_exp") >= 1) and battle_c >= 1)
    has_prep_context = ((bench_c >= 4 or (bench_c >= 2 and front_c >= 2) or ec.count("btn_buy_exp") >= 1) and (ec.count("num_gold") >= 1 or ec.count("btn_buy_exp") >= 1 or bench_c >= 4))
    has_modal_confirm, has_modal_confirm_kw = _detect_modal_confirm_signals(ec)
    if not (2 <= ec.shop_count <= 5 or 2 <= ec.raw_shop_count <= 5):
        return ec.score(0.955) if _has_ocr_equipment_modal_signal(ec) else ec.zero_res
    confirm_c = ec.count("btn_confirm"); buy_exp_c = ec.count("btn_buy_exp")
    if ref_c != 0:
        if ref_c <= 1 and (confirm_c >= 1 or (buy_exp_c >= 1 and ((has_prep_bg and has_modal_confirm) or (has_modal_confirm and battle_c >= 2 and ec.has_valid_shop)))):
            return ec.score(0.97 if (has_modal_confirm_kw or confirm_c >= 1) else 0.96)
        return ec.zero_res
    has_explicit_modal = has_modal_confirm or confirm_c >= 1 or ec.count("slot_special_shop") >= 1
    if has_explicit_modal and (has_prep_bg or has_prep_context or (battle_c >= 2 and ec.has_valid_shop)):
        return ec.score(0.97 if (has_modal_confirm_kw or confirm_c >= 1) else 0.96)
    if _has_special_modal_ocr_fallback_signal(ec) and (has_prep_context or has_prep_bg or battle_c == 0):
        return ec.score(0.95)
    if _has_ocr_equipment_modal_signal(ec):
        return ec.score(0.955)
    return ec.zero_res
def _eval_supply(ec: StateEvalContext) -> ScorerResult:
    if ec.count("btn_auto_battle") > 0: return ec.zero_res
    if ec.count("slot_bench") >= 4 or ec.count("slot_front") >= 4 or ec.count("num_pop") > 0: return ec.zero_res
    item_c = ec.count("slot_item"); is_stage_supply = _match_stage_schedule(ec, "supply_stages")
    if (ec.count("btn_refresh") >= 1 or ec.count("btn_buy_exp") >= 1) and not (is_stage_supply and item_c >= 2): return ec.zero_res
    if 0 <= ec.raw_shop_count <= 5 and 1 <= item_c <= 10:
        if ec.raw_shop_count == 0 and item_c < 2 and not (ec.count("btn_battle") >= 1 or ec.count("btn_refresh") >= 1 or ec.count("btn_confirm") >= 1 or is_stage_supply): return ec.zero_res
        return ec.score(0.98 if is_stage_supply else 0.96)
    if ec.raw_shop_count >= 5 and ec.count("num_gold") == 0 and (item_c >= 1 or is_stage_supply): return ec.score(0.97 if is_stage_supply else 0.94)
    return ec.zero_res
def _eval_combat(ec: StateEvalContext) -> ScorerResult:
    if _has_instant_modal_override(ec): return ec.zero_res
    if _get_non_boss_shop_count(ec) >= 2 or (ec.count("btn_refresh") >= 1 and ec.count("btn_buy_exp") >= 1): return ec.zero_res
    if not (ec.count("slot_bench") >= 4 and (ec.count("slot_front") >= 4 or (ec.count("slot_front") >= 2 and (ec.count("num_gold") >= 1 or ec.count("num_pop") >= 1 or ec.count("btn_buy_exp") >= 1))) and ec.count("btn_battle") >= 1): return ec.zero_res
    return ec.score(0.95)
def _eval_encounter(ec: StateEvalContext) -> ScorerResult:
    spec = STATE_SIGNAL_SPECS[StateID.ENCOUNTER]
    if ec.any_count(spec.forbidden_classes): return ec.zero_res
    non_boss_cards = _get_non_boss_shop_cards(ec)
    if len(non_boss_cards) != 2 or not ec.has_valid_shop: return ec.zero_res
    if _match_stage_schedule(ec, "encounter_stages"): base_s = 0.97
    else:
        enc_kws = (_ui_kw("encounter", "feature_keywords") + _ui_kw("encounter", "high_risk_keywords") + _ui_kw("encounter", "low_risk_keywords")); card_texts = [_extract_card_text(c, ec.ctx) for c in non_boss_cards]
        if not any(kw and kw in " ".join(card_texts) for kw in enc_kws):
            try:
                from core.season.manager import get_season_manager
                from core.settings import GLOBAL_SETTINGS
                mgr = get_season_manager(); env_m = getattr(mgr, "environment_matcher", None); strat_m = getattr(mgr, "strategy_matcher", None)
                min_conf = float(getattr(GLOBAL_SETTINGS.strategy, "dual_pool_min_conf", 0.70) or 0.70); high_env_or_strat = False
                for c, txt in zip(non_boss_cards, card_texts):
                    if not txt: continue
                    tokens = ec.ctx.get_tokens_in_box(c.get("box", [])) if hasattr(ec.ctx, "get_tokens_in_box") else None
                    if env_m is not None:
                        _ei, ec_conf = env_m.match(txt, tokens = tokens)
                        if float(ec_conf) >= min_conf: high_env_or_strat = True; break
                    if strat_m is not None:
                        _si, sc_conf = strat_m.match(txt, tokens = tokens)
                        if float(sc_conf) >= min_conf: high_env_or_strat = True; break
                if high_env_or_strat: return ec.zero_res
            except Exception: pass
        base_s = spec.base_score
    return ec.score(base_s, ocr_factor = 1.0)
def _eval_protagonist_select(ec: StateEvalContext) -> ScorerResult:
    if _has_train_shop_strong_signal(ec) or _has_affix_ban_modal_signal(ec): return ec.zero_res
    spec = STATE_SIGNAL_SPECS[StateID.PROTAGONIST_SELECT]
    if ec.any_count(("slot_bench", "btn_buy_exp")): return ec.zero_res
    all_txt = "".join(str(_get_cached_all_texts(ec.ctx, ec.extra) or "").split())
    has_protag_kw = ("主角光环" in all_txt or "返回备战界面" in all_txt)
    if ec.count("num_pop") > 0 and not has_protag_kw: return ec.zero_res
    btn_texts = ["".join(str(_extract_card_text(d, ec.ctx) or "").split()) for d in (getattr(ec.ctx, "detections", ()) or ()) if isinstance(d, dict) and d.get("class_name") in ("btn_battle", "btn_confirm")]
    if any(("选择主角" in bt or "主角选择" in bt) for bt in btn_texts if bt): return ec.zero_res
    shop_cnt = _get_non_boss_shop_count(ec); ref_c = ec.count("btn_refresh")
    if ref_c == 0 and any(("确认选择" in bt or "选择禁用" in bt) for bt in btn_texts if bt):
        if not has_protag_kw: return ec.zero_res
    has_confirm_or_dimmed_protag = (
        ec.count("btn_battle") >= 1
        or ec.count("btn_confirm") >= 1
        or (has_protag_kw and ref_c == 2 and ec.count("slot_front") >= 2)
    )
    has_real_protag_layout = (shop_cnt == 2 and 0 <= ref_c <= 2 and ec.count("slot_front") >= 1 and ec.count("num_gold") >= 1 and has_confirm_or_dimmed_protag)
    if not has_real_protag_layout: return ec.zero_res
    return ec.score(0.99 if _match_stage_schedule(ec, "boss_stages") else spec.base_score, ocr_factor = 1.0, keyword = "主角光环")
StateRuleFn = Callable[[StateEvalContext], ScorerResult]; STATE_RULE_DISPATCH: Dict[StateID, StateRuleFn] = {StateID.SETTLEMENT: _eval_settlement, StateID.TEA_BREAK: _eval_tea_break, StateID.LOBBY: _eval_lobby, StateID.BOSS_PREVIEW: _eval_boss_preview, StateID.ENV_SELECT: _eval_env_select, StateID.STRATEGY_SELECT: _eval_strategy_select, StateID.SHOP_DECISION: _eval_shop_decision, StateID.SPECIAL_MULTI_SELECT: _eval_special_multi_select, StateID.SUPPLY: _eval_supply, StateID.COMBAT: _eval_combat, StateID.ENCOUNTER: _eval_encounter, StateID.PROTAGONIST_SELECT: _eval_protagonist_select,}
def evaluate_state_from_table(state_id: StateID, ec: StateEvalContext) -> ScorerResult:
    rule_fn = STATE_RULE_DISPATCH.get(state_id)
    if rule_fn is None: return ec.zero_res
    return rule_fn(ec)
__all__ = ["StateEvalContext", "StateEvalSpec", "STATE_SIGNAL_SPECS", "STATE_RULE_DISPATCH", "evaluate_state_from_table",]
