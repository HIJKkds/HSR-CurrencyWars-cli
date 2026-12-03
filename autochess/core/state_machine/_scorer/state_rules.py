# -*- coding: utf-8 -*-
"""
core/state_machine/_scorer/state_rules.py - 表驱动状态机评分规则集

将原 evaluate_state 中的超级 if/elif 拆分为可配置信号表 + 独立纯评估函数，
并通过 DataRepository 读取 data/ui_keywords.yaml 文案词典。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Tuple

from core.season.fuzzy_matcher import extract_stage_code
from core.season.repository import get_data_repository
from core.state_machine._scorer.types import (
    FeatureWeightConfig,
    ScorerResult,
    _compute_weighted_score,
    _extract_card_text,
    _get_cached_all_texts,
    is_boss_preview_card,
    is_large_left_partner,
)
from core.state_machine.base import StateID
from core.state_machine.context import PerceptionContext

_DEFAULT_KEYWORDS: Dict[Tuple[str, str], Tuple[str, ...]] = {
    ("lobby", "start_game_keywords"): (
        "开始博弈",
        "进入货币战争",
        "标准博弈",
        "超频博弈",
        "开始游戏",
        "开启对局",
        "进入对局",
    ),
    ("combat", "battle_start_keywords"): ("出战", "战斗"),
    ("combat", "battle_in_action_keywords"): ("敌方行动中", "我方行动中", "行动中"),
    ("encounter", "feature_keywords"): (
        "遭遇", "难度", "普通", "轻松", "简单", "巡逻", "巡查",
        "困难", "高难", "极难", "强敌", "死斗", "精英", "首领", "挑战",
    ),
    ("encounter", "high_risk_keywords"): ("极难", "困难", "高难", "强敌", "死斗", "精英", "噩梦", "危险", "地狱"),
    ("encounter", "low_risk_keywords"): ("普通", "简单", "轻松", "巡逻", "巡查", "常规", "低难"),
    ("settlement", "advance_keywords"): ("下一页", "下页", "继续", "离开", "结算", "完成", "返回"),
    ("settlement", "confirm_keywords"): ("确认", "确定"),
    ("three_card_and_modal", "modal_confirm_keywords"): ("确认选择", "选择禁用", "确认", "确定", "认选择"),
    ("special_multi_select", "affix_ban_modal_keywords"): ("苍龙灌世", "冲洗掉一个敌人词缀", "敌人词缀", "选择禁用", "汪汪丹"),
}


def _ui_kw(section: str, key: str) -> Tuple[str, ...]:
    """从 DataRepository 只读获取 UI 词典分组词表（带安全兜底）。"""
    try:
        sec = get_data_repository().get_ui_keywords(section)
        vals = sec.get(key) if isinstance(sec, dict) else None
        if isinstance(vals, (list, tuple)) and vals:
            return tuple(str(v) for v in vals if str(v).strip())
    except Exception:
        pass
    return _DEFAULT_KEYWORDS.get((section, key), ())


@dataclass(frozen=True)
class StateEvalSpec:
    """声明式状态评分信号规格（供规则函数查表读取基础门槛与加权参数）。"""

    forbidden_classes: Tuple[str, ...] = ()
    soft_forbidden_classes: Tuple[str, ...] = ()
    min_shop_cards: int = 0
    max_shop_cards: int = 99
    base_score: float = 0.95


STATE_SIGNAL_SPECS: Dict[StateID, StateEvalSpec] = {
    StateID.LOBBY: StateEvalSpec(
        forbidden_classes=(
            "slot_bench",
            "slot_front",
            "slot_shop",
            "slot_item",
            "num_gold",
            "num_pop",
            "btn_refresh",
            "btn_buy_exp",
        ),
        base_score=0.96,
    ),
    StateID.BOSS_PREVIEW: StateEvalSpec(
        forbidden_classes=(
            "slot_bench",
            "slot_front",
            "num_gold",
            "num_pop",
            "btn_buy_exp",
            "btn_refresh",
        ),
        base_score=0.98,
    ),
    StateID.TEA_BREAK: StateEvalSpec(
        forbidden_classes=(
            "slot_front",
            "slot_bench",
            "btn_refresh",
            "btn_buy_exp",
            "num_pop",
            "drop_mineral",
        ),
        base_score=0.98,
    ),
    StateID.ENV_SELECT: StateEvalSpec(
        soft_forbidden_classes=("slot_bench", "slot_front", "num_gold", "btn_buy_exp"),
        min_shop_cards=2,
        max_shop_cards=4,
        base_score=0.95,
    ),
    StateID.STRATEGY_SELECT: StateEvalSpec(
        soft_forbidden_classes=("slot_bench", "slot_front", "num_gold", "btn_buy_exp"),
        min_shop_cards=2,
        max_shop_cards=4,
        base_score=0.95,
    ),
    StateID.SHOP_DECISION: StateEvalSpec(
        min_shop_cards=0,
        max_shop_cards=5,
        base_score=0.95,
    ),
    StateID.ENCOUNTER: StateEvalSpec(
        forbidden_classes=("slot_bench", "slot_front", "num_gold", "num_pop", "btn_buy_exp", "slot_item"),
        min_shop_cards=2,
        max_shop_cards=2,
        base_score=0.96,
    ),
    StateID.PROTAGONIST_SELECT: StateEvalSpec(
        forbidden_classes=("slot_bench", "btn_buy_exp", "num_pop"),
        min_shop_cards=2,
        max_shop_cards=2,
        base_score=0.98,
    ),
}


@dataclass
class StateEvalContext:
    """单次状态评估共享上下文。"""

    ctx: PerceptionContext
    extra: Dict[str, Any]
    counts: Dict[str, int]
    shop_count: int
    raw_shop_count: int
    has_valid_shop: bool
    weights: Optional[FeatureWeightConfig]
    w_cfg: FeatureWeightConfig
    zero_res: ScorerResult
    is_valid_shop_card_fn: Callable[[Dict[str, Any], PerceptionContext, Optional[bool]], bool]
    stage_schedule_loader: Callable[[], Dict[str, Any]]


def _extract_cached_stage_code(ec: StateEvalContext) -> str:
    stage_code = ec.extra.get("_cached_stage_code")
    if stage_code is not None:
        return str(stage_code)
    resolved = ""
    for d in ec.ctx.detections:
        if d.get("class_name") == "num_stage":
            raw_st = _extract_card_text(d, ec.ctx)
            parsed = extract_stage_code(raw_st)
            if parsed:
                resolved = parsed
                break
    if not resolved and ec.extra.get("stage_code"):
        resolved = extract_stage_code(str(ec.extra.get("stage_code"))) or str(ec.extra.get("stage_code")).strip()
    ec.extra["_cached_stage_code"] = resolved
    return resolved


def _match_stage_schedule(ec: StateEvalContext, schedule_key: str) -> bool:
    """公共阶段调度表匹配器：支持 supply_stages / boss_stages / encounter_stages。"""
    stage_code = _extract_cached_stage_code(ec)
    if not stage_code:
        return False
    try:
        schedule = ec.stage_schedule_loader() or {}
    except Exception:
        schedule = {}
    stages = set(schedule.get(schedule_key) or ())
    return stage_code in stages


def _get_ctx_screen_wh(ctx: PerceptionContext) -> Tuple[float, float]:
    res = getattr(ctx, "resolution", (1920, 1080)) if ctx is not None else (1920, 1080)
    if isinstance(res, (tuple, list)) and len(res) >= 2 and res[0] > 0 and res[1] > 0:
        return float(res[0]), float(res[1])
    return 1920.0, 1080.0


def _get_boss_preview_cards(ec: StateEvalContext) -> Tuple[Dict[str, Any], ...]:
    cached = ec.extra.get("_cached_boss_preview_cards")
    if cached is not None:
        return cached
    sw, sh = _get_ctx_screen_wh(ec.ctx)
    raw = [d for d in ec.ctx.detections if is_boss_preview_card(d, sw, sh)]
    # 按水平中心 40px 去重
    unique = []
    def _cx(det: Dict[str, Any]) -> float:
        b = det.get("box")
        if isinstance(b, (list, tuple)) and len(b) >= 4:
            return (float(b[0]) + float(b[2])) * 0.5
        c = det.get("center") or (0, 0)
        return float(c[0]) if isinstance(c, (list, tuple)) and len(c) >= 1 else 0.0
    for d in sorted(raw, key=_cx):
        cx = _cx(d)
        if any(abs(cx - _cx(u)) < 40.0 for u in unique):
            continue
        unique.append(d)
    res = tuple(unique)
    ec.extra["_cached_boss_preview_cards"] = res
    return res


def _get_non_boss_shop_cards(ec: StateEvalContext) -> Tuple[Dict[str, Any], ...]:
    cached = ec.extra.get("_cached_non_boss_shop_cards")
    if cached is not None:
        return cached
    sw, sh = _get_ctx_screen_wh(ec.ctx)
    cards = (
        ec.ctx.get_unique_cards("slot_shop")
        if hasattr(ec.ctx, "get_unique_cards")
        else [d for d in ec.ctx.detections if d.get("class_name") == "slot_shop"]
    )
    filtered = tuple(d for d in cards if not is_boss_preview_card(d, sw, sh))
    ec.extra["_cached_non_boss_shop_cards"] = filtered
    return filtered


def _get_non_boss_shop_count(ec: StateEvalContext) -> int:
    if "_cached_shop_count" in ec.extra and ec.extra.get("_cached_shop_count_filtered"):
        return int(ec.extra["_cached_shop_count"])
    return len(_get_non_boss_shop_cards(ec))


def _has_tea_break_partner(ec: StateEvalContext) -> bool:
    cached = ec.extra.get("_cached_has_tea_break_partner")
    if cached is not None:
        return bool(cached)
    spec = STATE_SIGNAL_SPECS[StateID.TEA_BREAK]
    if any(ec.counts.get(k, 0) > 0 for k in spec.forbidden_classes):
        ec.extra["_cached_has_tea_break_partner"] = False
        return False
    sw, sh = _get_ctx_screen_wh(ec.ctx)
    found = any(is_large_left_partner(d, sw, sh) for d in ec.ctx.detections)
    ec.extra["_cached_has_tea_break_partner"] = found
    return found


# 幕间茶歇按钮数上限：2~3 个增益选项 + 「返回」= 最多 4；
# 点选选项后展开的「确定/确认」按钮（常被 YOLO 归为 btn_battle）会再多 1~2 个，
# 上限过严会让确认帧直接丢失 TEA_BREAK 判定，导致节点挂在原地（Bug 1）。
_TEA_BREAK_MAX_BTN_BATTLE: int = 6


def _eval_tea_break(ec: StateEvalContext) -> ScorerResult:
    spec = STATE_SIGNAL_SPECS[StateID.TEA_BREAK]
    if not _has_tea_break_partner(ec):
        return ec.zero_res
    battle_c = ec.counts.get("btn_battle", 0)
    if not (0 <= battle_c <= _TEA_BREAK_MAX_BTN_BATTLE):
        return ec.zero_res
    return _compute_weighted_score(
        ec.ctx,
        ec.extra,
        ec.weights,
        ec.w_cfg,
        spec.base_score,
        ec.has_valid_shop,
        ocr_factor=1.0,
        keyword="tea_break",
    )


def _eval_boss_preview(ec: StateEvalContext) -> ScorerResult:
    if _has_tea_break_partner(ec):
        return ec.zero_res
    spec = STATE_SIGNAL_SPECS[StateID.BOSS_PREVIEW]
    if any(ec.counts.get(k, 0) > 0 for k in spec.forbidden_classes):
        return ec.zero_res
    boss_cards = _get_boss_preview_cards(ec)
    if not (1 <= len(boss_cards) <= 3):
        return ec.zero_res
    return _compute_weighted_score(
        ec.ctx,
        ec.extra,
        ec.weights,
        ec.w_cfg,
        spec.base_score,
        ec.has_valid_shop,
        ocr_factor=1.0,
        keyword="boss_preview",
    )


def _eval_settlement(ec: StateEvalContext) -> ScorerResult:
    if _has_tea_break_partner(ec):
        return ec.zero_res
    counts = ec.counts
    battle_c = counts.get("btn_battle", 0)
    if not (1 <= battle_c <= 2):
        return ec.zero_res

    boss_spec = STATE_SIGNAL_SPECS[StateID.BOSS_PREVIEW]
    if (
        not any(counts.get(k, 0) > 0 for k in boss_spec.forbidden_classes)
        and 1 <= len(_get_boss_preview_cards(ec)) <= 3
    ):
        return ec.zero_res

    non_boss_shop = _get_non_boss_shop_count(ec)
    if (
        counts.get("slot_bench", 0) == 0
        and counts.get("slot_front", 0) == 0
        and (non_boss_shop >= 2 or ec.raw_shop_count >= 2)
        and ec.has_valid_shop
    ):
        return ec.zero_res

    has_high_conf_other = (
        counts.get("slot_bench", 0) >= 3
        or counts.get("slot_front", 0) >= 3
        or counts.get("num_gold", 0) >= 1
        or counts.get("num_pop", 0) >= 1
        or counts.get("btn_buy_exp", 0) >= 1
        or counts.get("drop_mineral", 0) >= 1
    )
    btn_det = ec.extra.get("_cached_btn_battle")
    need_btn_det = btn_det is None

    for d in ec.ctx.detections:
        cname = d.get("class_name", "")
        if cname == "btn_battle":
            if need_btn_det:
                btn_det = d
                ec.extra["_cached_btn_battle"] = d
                need_btn_det = False
                if has_high_conf_other:
                    break
            continue
        if has_high_conf_other:
            continue
        if cname == "slot_shop":
            if ec.is_valid_shop_card_fn(d, ec.ctx, True):
                has_high_conf_other = True
                if not need_btn_det:
                    break
        elif cname in ("slot_bench", "slot_front", "slot_item"):
            conf = float(d.get("conf", d.get("confidence", 1.0 if ("similarity" in d or "match" in d) else 0.0)))
            sim = d.get("similarity")
            if sim is None:
                m = d.get("match")
                if isinstance(m, dict):
                    sim = m.get("similarity")
            sim_val = float(sim or 0.0)
            if sim_val > 1.0:
                sim_val /= 100.0
            is_empty = bool(d.get("is_empty", False))
            if not is_empty and sim_val >= 0.40 and conf >= 0.35:
                has_high_conf_other = True
                if not need_btn_det:
                    break
        elif cname in ("num_hp", "num_stage", "slot_partner", "btn_auto_battle"):
            continue
        else:
            conf = float(d.get("conf", d.get("confidence", 0.0)))
            if conf >= 0.35:
                has_high_conf_other = True
                if not need_btn_det:
                    break

    ocr_info = (btn_det.get("ocr") or {}) if btn_det else {}
    dec = ocr_info.get("decision") or {}
    raw_txt = str(
        (btn_det.get("ocr_text") or btn_det.get("text") or ocr_info.get("raw_text") or ocr_info.get("text") or "")
        if btn_det
        else ""
    )
    clean_no_space = "".join(raw_txt.split())

    combat_kws = _ui_kw("combat", "battle_start_keywords") + _ui_kw("combat", "battle_in_action_keywords")
    lobby_kws = _ui_kw("lobby", "start_game_keywords")
    non_settle_kws = ("确认选择", "选择") + combat_kws + lobby_kws
    all_btn_battle_texts = [
        "".join(str(_extract_card_text(d, ec.ctx) or "").split())
        for d in ec.ctx.detections
        if d.get("class_name") == "btn_battle"
    ]

    if (
        ec.extra.get("is_lobby_screen")
        or ec.extra.get("is_match_start_screen")
        or any(k in clean_no_space for k in non_settle_kws if k)
        or any(k in bt for bt in all_btn_battle_texts for k in lobby_kws if k)
    ):
        return ec.zero_res

    if has_high_conf_other:
        advance_kws = _ui_kw("settlement", "advance_keywords")
        confirm_kws = _ui_kw("settlement", "confirm_keywords")
        matched_kw = next((k for k in advance_kws if k and k in clean_no_space), "")
        if matched_kw:
            return _compute_weighted_score(
                ec.ctx,
                ec.extra,
                ec.weights,
                ec.w_cfg,
                0.95,
                ec.has_valid_shop,
                ocr_factor=1.0,
                keyword=matched_kw,
            )
        if any(k in clean_no_space for k in confirm_kws if k) or dec.get("semantic_meaning") == "结算/推进确认":
            if (
                not ec.has_valid_shop
                and counts.get("btn_refresh", 0) == 0
                and counts.get("slot_bench", 0) < 3
                and counts.get("slot_front", 0) < 3
            ):
                return _compute_weighted_score(
                    ec.ctx,
                    ec.extra,
                    ec.weights,
                    ec.w_cfg,
                    0.95,
                    ec.has_valid_shop,
                    ocr_factor=0.95,
                    keyword=clean_no_space or "确认",
                )
        return ec.zero_res

    return _compute_weighted_score(
        ec.ctx,
        ec.extra,
        ec.weights,
        ec.w_cfg,
        0.95,
        ec.has_valid_shop,
        ocr_factor=1.0 if clean_no_space else 0.5,
        keyword=clean_no_space,
    )


def _eval_lobby(ec: StateEvalContext) -> ScorerResult:
    if _has_tea_break_partner(ec):
        return ec.zero_res
    spec = STATE_SIGNAL_SPECS[StateID.LOBBY]
    if any(ec.counts.get(k, 0) > 0 for k in spec.forbidden_classes):
        return ec.zero_res
    if _get_boss_preview_cards(ec):
        return ec.zero_res
    if ec.extra.get("is_lobby_screen") or ec.extra.get("is_match_start_screen"):
        return _compute_weighted_score(
            ec.ctx,
            ec.extra,
            ec.weights,
            ec.w_cfg,
            spec.base_score,
            ec.has_valid_shop,
            ocr_factor=1.0,
            keyword="开始游戏",
        )
    if ec.counts.get("btn_battle", 0) >= 1:
        exclude_kws = (
            _ui_kw("settlement", "advance_keywords")
            + _ui_kw("combat", "battle_start_keywords")
            + _ui_kw("combat", "battle_in_action_keywords")
            + ("确认选择",)
        )
        lobby_kws = _ui_kw("lobby", "start_game_keywords")
        for btn_det in ec.ctx.detections:
            if btn_det.get("class_name") != "btn_battle":
                continue
            raw_txt = _extract_card_text(btn_det, ec.ctx)
            clean_no_space = "".join(str(raw_txt or "").split())
            if not clean_no_space or any(ex in clean_no_space for ex in exclude_kws if ex):
                continue
            matched_lobby = next((k for k in lobby_kws if k and k in clean_no_space), "")
            if matched_lobby:
                return _compute_weighted_score(
                    ec.ctx,
                    ec.extra,
                    ec.weights,
                    ec.w_cfg,
                    spec.base_score,
                    ec.has_valid_shop,
                    ocr_factor=1.0,
                    keyword=matched_lobby,
                )
    return ec.zero_res


def _eval_env_select(ec: StateEvalContext) -> ScorerResult:
    spec = STATE_SIGNAL_SPECS[StateID.ENV_SELECT]
    forb_hits = sum(1 for k in spec.soft_forbidden_classes if ec.counts.get(k, 0) != 0)
    shop_cnt = _get_non_boss_shop_count(ec)
    if ec.counts.get("btn_refresh", 0) > 1 or not (spec.min_shop_cards <= shop_cnt <= spec.max_shop_cards):
        return ec.zero_res
    if not ec.has_valid_shop:
        return ec.zero_res
    if forb_hits > 0:
        if float(getattr(ec.w_cfg, "w_exclusion", 1.0)) >= 1.0:
            return ec.zero_res
        return _compute_weighted_score(
            ec.ctx,
            ec.extra,
            ec.weights,
            ec.w_cfg,
            spec.base_score,
            ec.has_valid_shop,
            ocr_factor=1.0,
            soft_exclusions=forb_hits,
        )
    return _compute_weighted_score(
        ec.ctx,
        ec.extra,
        ec.weights,
        ec.w_cfg,
        spec.base_score,
        ec.has_valid_shop,
        ocr_factor=1.0,
    )


def _eval_strategy_select(ec: StateEvalContext) -> ScorerResult:
    spec = STATE_SIGNAL_SPECS[StateID.STRATEGY_SELECT]
    forb_hits = sum(1 for k in spec.soft_forbidden_classes if ec.counts.get(k, 0) != 0)
    ref_c = ec.counts.get("btn_refresh", 0)
    shop_cnt = _get_non_boss_shop_count(ec)
    if not (spec.min_shop_cards <= shop_cnt <= spec.max_shop_cards) or ref_c > 4:
        return ec.zero_res
    if not ec.has_valid_shop:
        return ec.zero_res

    node_flag = ec.extra.get("_node_in_strat_flow")
    if node_flag is not None:
        in_strat_flow = bool(node_flag)
    else:
        in_strat_flow = bool(ec.extra.get("in_strat_flow"))
        if not in_strat_flow:
            try:
                from core.state_machine.nodes.three_card_selector import _get_refresh_state
                in_strat_flow = bool(_get_refresh_state().get("in_strat_flow"))
            except Exception:
                in_strat_flow = False

    if in_strat_flow:
        base_s = 0.96
    else:
        base_s = spec.base_score if ref_c >= 2 else 0.90

    if forb_hits > 0:
        if float(getattr(ec.w_cfg, "w_exclusion", 1.0)) >= 1.0:
            return ec.zero_res
        return _compute_weighted_score(
            ec.ctx,
            ec.extra,
            ec.weights,
            ec.w_cfg,
            base_s,
            ec.has_valid_shop,
            ocr_factor=1.0,
            soft_exclusions=forb_hits,
        )
    return _compute_weighted_score(
        ec.ctx,
        ec.extra,
        ec.weights,
        ec.w_cfg,
        base_s,
        ec.has_valid_shop,
        ocr_factor=1.0,
    )


_TRAIN_STRONG_KEYWORDS: Tuple[str, ...] = ("开拓商店", "列车商店", "星穹列车", "星穹列车，跃迁", "星穹列车跃迁", "列车", "帕姆")


def _has_train_shop_strong_signal(ec: StateEvalContext) -> bool:
    """判定当前帧是否命中列车/开拓商店强信号（弹窗标题 OCR / 羁绊激活 / 明确开拓力数值）。"""
    shop_cnt = _get_non_boss_shop_count(ec)
    if not (1 <= ec.raw_shop_count <= 5 or 1 <= ec.shop_count <= 5 or 1 <= shop_cnt <= 5):
        return False

    bl = ec.extra.get("board_ledger") or ec.extra.get("_board_ledger")
    pe = ec.extra.get("policy_engine") or ec.extra.get("_policy_engine")
    special_shop_c = ec.counts.get("slot_special_shop", 0)
    power: Optional[int] = None
    try:
        from core.state_machine.nodes.modals.train_shop import (
            SHOP_SURFACE_REGULAR,
            SHOP_SURFACE_TRAIN,
            classify_shop_surface,
            is_train_shop_bond_active,
            read_trailblaze_power,
        )

        # 主特征优先级（Bug 2）：先做「列车商店 vs 常规金币商店」界面分类，
        # 常规商店直接不进入列车商店强信号分支，彻底消除两类商店互相串台抢跑。
        # （开拓银轨激活后左上角 slot_special_shop 常驻可见的常规商店已在分类器内被排除）
        surface = ec.extra.get("_cached_shop_surface")
        if surface is None:
            surface = classify_shop_surface(
                ec.ctx,
                extra=ec.extra,
                shop_cards=list(_get_non_boss_shop_cards(ec)),
                board_ledger=bl,
                policy_engine=pe,
            )
            ec.extra["_cached_shop_surface"] = surface
        if surface == SHOP_SURFACE_REGULAR:
            return False
        is_train_surface = surface == SHOP_SURFACE_TRAIN

        # 优先检查顶部弹窗标题 / 全局 OCR 是否明确命中「开拓商店 / 列车商店 / 星穹列车」：
        # 即使弹窗本身遮挡了左上角 slot_special_shop 图标且仅 1 张居中「星穹列车，跃迁！」卡，也立即抢占进入 SPECIAL_MULTI_SELECT！
        texts = [
            str(ec.extra.get("_special_header_ocr") or ""),
            str(ec.extra.get("modal_title_text") or ""),
            str(getattr(ec.ctx, "all_ocr_text", "") or ""),
        ]
        for d in getattr(ec.ctx, "detections", ()) or ():
            if d.get("class_name") in ("slot_special_shop", "slot_shop"):
                texts.append(_extract_card_text(d, ec.ctx))
        combined = "".join("".join(t.split()) for t in texts if t)
        if combined and any(kw in combined for kw in _TRAIN_STRONG_KEYWORDS):
            # 仅当已判为列车界面、有 slot_special_shop，或无常规商店刷新键时触发（防止误伤正常商店文字）
            if is_train_surface or special_shop_c >= 1 or ec.counts.get("btn_refresh", 0) == 0:
                return True

        if special_shop_c < 1:
            return False

        if is_train_shop_bond_active(ctx=ec.ctx, board_ledger=bl, policy_engine=pe):
            return True
        power = read_trailblaze_power(ec.ctx)
    except Exception:
        if special_shop_c < 1:
            return False
        power = None

    # 未同步羁绊前：若 slot_special_shop 检出明确开拓力数值，且处于整备/弹窗多卡上下文中（非孤立单卡样本），视为列车商店强信号
    if power is not None and power >= 0:
        counts = ec.counts
        bench_c = counts.get("slot_bench", 0)
        front_c = counts.get("slot_front", 0)
        battle_c = counts.get("btn_battle", 0)
        has_prep_or_modal = (
            bench_c >= 4
            or (bench_c >= 2 and front_c >= 2)
            or battle_c >= 1
            or (2 <= shop_cnt <= 5)
            or (2 <= ec.raw_shop_count <= 5)
        )
        if has_prep_or_modal:
            return True
    return False


def _detect_modal_confirm_signals(ec: StateEvalContext) -> Tuple[bool, bool]:
    """返回 (has_modal_confirm, has_modal_confirm_kw)。"""
    battle_c = ec.counts.get("btn_battle", 0)
    confirm_c = ec.counts.get("btn_confirm", 0)
    has_modal_confirm_kw = False
    modal_kws = _ui_kw("three_card_and_modal", "modal_confirm_keywords")
    for d in getattr(ec.ctx, "detections", ()) or ():
        if d.get("class_name") in ("btn_battle", "btn_confirm"):
            btxt = "".join(str(_extract_card_text(d, ec.ctx) or "").split())
            if btxt and any(kw in btxt for kw in modal_kws if kw):
                has_modal_confirm_kw = True
                break
    has_modal_confirm = (battle_c >= 2) or (confirm_c >= 1) or has_modal_confirm_kw
    return has_modal_confirm, has_modal_confirm_kw


def _det_box_xyxy(det: Dict[str, Any]) -> Optional[Tuple[float, float, float, float]]:
    box = det.get("box")
    if isinstance(box, (list, tuple)) and len(box) >= 4:
        try:
            x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
            if x2 > x1 and y2 > y1:
                return (x1, y1, x2, y2)
        except (TypeError, ValueError):
            return None
    return None


def _box_iou_f(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    if iw <= 0.0 or ih <= 0.0:
        return 0.0
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return (inter / union) if union > 0.0 else 0.0


def _get_effective_refresh_count(ec: StateEvalContext) -> int:
    """统计有效 `btn_refresh` 数量，过滤与右下角 `num_gold`（收起/金币）重叠或错位的假重复刷新框。"""
    cached = ec.extra.get("_cached_eff_refresh_count")
    if isinstance(cached, int):
        return cached

    raw_ref_c = int(ec.counts.get("btn_refresh", 0) or 0)
    if raw_ref_c <= 0:
        ec.extra["_cached_eff_refresh_count"] = 0
        return 0

    bench_c = int(ec.counts.get("slot_bench", 0) or 0)
    buy_exp_c = int(ec.counts.get("btn_buy_exp", 0) or 0)
    battle_c = int(ec.counts.get("btn_battle", 0) or 0)
    if bench_c < 4 or (buy_exp_c < 1 and battle_c < 1):
        ec.extra["_cached_eff_refresh_count"] = raw_ref_c
        return raw_ref_c

    dets = getattr(ec.ctx, "detections", None) or ()
    res = getattr(ec.ctx, "resolution", (1920, 1080))
    sw = float(res[0]) if isinstance(res, (tuple, list)) and len(res) >= 2 and res[0] > 0 else 1920.0
    sh = float(res[1]) if isinstance(res, (tuple, list)) and len(res) >= 2 and res[1] > 0 else 1080.0

    gold_boxes: list[Tuple[float, float, float, float]] = []
    exp_cys: list[float] = []
    battle_y2s: list[float] = []
    bench_y1s: list[float] = []
    ref_boxes: list[Optional[Tuple[float, float, float, float]]] = []
    for d in dets:
        if not isinstance(d, dict):
            continue
        cn = d.get("class_name")
        b = _det_box_xyxy(d)
        if cn == "btn_refresh":
            ref_boxes.append(b)
        elif b is not None:
            if cn == "num_gold":
                gold_boxes.append(b)
            elif cn == "btn_buy_exp":
                exp_cys.append((b[1] + b[3]) * 0.5)
            elif cn == "btn_battle":
                battle_y2s.append(b[3])
            elif cn == "slot_bench":
                bench_y1s.append(b[1])

    if not ref_boxes:
        ec.extra["_cached_eff_refresh_count"] = raw_ref_c
        return raw_ref_c

    has_upper_refresh = any(
        b is not None and ((b[1] + b[3]) * 0.5) < 0.72 * sh
        for b in ref_boxes
    )
    min_bench_y1 = min(bench_y1s) if bench_y1s else sh

    eff_cnt = 0
    for b in ref_boxes:
        if b is None:
            eff_cnt += 1
            continue
        cx = (b[0] + b[2]) * 0.5
        cy = (b[1] + b[3]) * 0.5
        if any(
            _box_iou_f(b, gb) >= 0.35 or (gb[0] <= cx <= gb[2] and gb[1] <= cy <= gb[3])
            for gb in gold_boxes
        ):
            continue
        if has_upper_refresh and cx >= 0.74 * sw and cy >= 0.75 * sh and b[1] >= 0.70 * sh:
            aligned_dock = (
                any(abs(cy - ecy) <= 0.10 * sh for ecy in exp_cys)
                or cy >= (min_bench_y1 - 0.03 * sh)
            )
            below_battle = (not battle_y2s) or any(cy > by2 for by2 in battle_y2s)
            if aligned_dock and below_battle:
                continue
        eff_cnt += 1

    ec.extra["_cached_eff_refresh_count"] = eff_cnt
    return eff_cnt


def _has_affix_ban_modal_signal(ec: StateEvalContext) -> bool:
    """判定当前帧是否命中奇遇/词缀禁用类弹窗关键词（如「苍龙灌世 / 冲洗掉一个敌人词缀 / 选择禁用」）。"""
    kws = _ui_kw("special_multi_select", "affix_ban_modal_keywords")
    if not kws:
        return False
    all_texts = _get_cached_all_texts(ec.ctx, ec.extra)
    if not all_texts:
        return False
    merged = "".join("".join(str(t).split()) for t in all_texts if t)
    if not merged:
        return False
    return any(kw in merged for kw in kws if kw)


def _has_instant_modal_override(ec: StateEvalContext) -> bool:
    """判定是否存在明确即时中断弹窗强信号，用于阻止 SHOP_DECISION / COMBAT 抢跑。"""
    if _has_train_shop_strong_signal(ec) or _has_affix_ban_modal_signal(ec):
        return True
    shop_cnt = _get_non_boss_shop_count(ec)
    if not (2 <= shop_cnt <= 5 or 2 <= ec.raw_shop_count <= 5):
        return False
    ref_c = _get_effective_refresh_count(ec)
    buy_exp_c = ec.counts.get("btn_buy_exp", 0)
    battle_c = ec.counts.get("btn_battle", 0)
    confirm_c = ec.counts.get("btn_confirm", 0)
    _, has_modal_confirm_kw = _detect_modal_confirm_signals(ec)
    if confirm_c >= 1:
        return True
    if ref_c == 0:
        return has_modal_confirm_kw or battle_c >= 2
    # 当背景泄漏 1 个 btn_refresh 时，仅在真实商店(btn_buy_exp>=1)伴随明确弹窗确认信号时触发覆盖
    return ref_c <= 1 and buy_exp_c >= 1 and (has_modal_confirm_kw or battle_c >= 2)


def _eval_shop_decision(ec: StateEvalContext) -> ScorerResult:
    if _has_instant_modal_override(ec):
        return ec.zero_res
    spec = STATE_SIGNAL_SPECS[StateID.SHOP_DECISION]
    bench_c = ec.counts.get("slot_bench", 0)
    raw_ref_c = ec.counts.get("btn_refresh", 0)
    ref_c = _get_effective_refresh_count(ec)
    buy_exp_c = ec.counts.get("btn_buy_exp", 0)
    shop_cnt = _get_non_boss_shop_count(ec)
    has_gold_anchor = (
        ec.counts.get("num_gold", 0) >= 1
        or buy_exp_c >= 1
        or raw_ref_c > ref_c
    )
    has_prep = (
        bench_c >= 5
        and has_gold_anchor
        and ec.counts.get("btn_battle", 0) >= 1
    )
    if not has_prep or ref_c != 1 or not (1 <= shop_cnt <= 5 or buy_exp_c >= 1):
        return ec.zero_res
    return _compute_weighted_score(ec.ctx, ec.extra, ec.weights, ec.w_cfg, spec.base_score, ec.has_valid_shop)


def _eval_special_multi_select(ec: StateEvalContext) -> ScorerResult:
    if _has_tea_break_partner(ec):
        return ec.zero_res
    counts = ec.counts
    bench_c = counts.get("slot_bench", 0)
    front_c = counts.get("slot_front", 0)
    ref_c = _get_effective_refresh_count(ec)
    battle_c = counts.get("btn_battle", 0)

    # 列车商店或奇遇词缀禁用弹窗强信号：直接高置信抢占常规商店与战斗整备
    if _has_train_shop_strong_signal(ec) or _has_affix_ban_modal_signal(ec):
        return _compute_weighted_score(ec.ctx, ec.extra, ec.weights, ec.w_cfg, 0.985, ec.has_valid_shop)

    has_prep_bg = (
        (bench_c >= 4 or (bench_c >= 2 and front_c >= 2))
        and (counts.get("num_gold", 0) >= 1 or counts.get("btn_buy_exp", 0) >= 1)
        and battle_c >= 1
    )
    has_modal_confirm, has_modal_confirm_kw = _detect_modal_confirm_signals(ec)
    has_cards = 2 <= ec.shop_count <= 5 or 2 <= ec.raw_shop_count <= 5
    if not has_cards:
        return ec.zero_res

    # 当半透明背景漏检出 1 个 btn_refresh 时，若存在明确 btn_confirm 或真实商店(btn_buy_exp>=1)伴随弹窗确认信号，仍允许识别为即时弹窗
    if ref_c != 0:
        confirm_c = counts.get("btn_confirm", 0)
        buy_exp_c = counts.get("btn_buy_exp", 0)
        if ref_c <= 1 and (
            confirm_c >= 1
            or (
                buy_exp_c >= 1
                and (
                    (has_prep_bg and has_modal_confirm)
                    or (has_modal_confirm and battle_c >= 2 and ec.has_valid_shop)
                )
            )
        ):
            base_s = 0.97 if (has_modal_confirm_kw or confirm_c >= 1) else 0.96
            return _compute_weighted_score(ec.ctx, ec.extra, ec.weights, ec.w_cfg, base_s, ec.has_valid_shop)
        return ec.zero_res

    # 无 slot_special_shop 且 ref_c == 0 时，必须具备整备背景 (has_prep_bg) 或双按钮弹窗且卡牌内容有效 (battle_c>=2 & has_valid_shop)，
    # 防止无刷新的单确认键投资环境 (ENV_SELECT) 或含空 OCR 假卡的结算层 (SETTLEMENT) 被误判劫持。
    if has_prep_bg or (has_modal_confirm and battle_c >= 2 and ec.has_valid_shop):
        base_s = 0.97 if has_modal_confirm_kw else 0.96
        return _compute_weighted_score(ec.ctx, ec.extra, ec.weights, ec.w_cfg, base_s, ec.has_valid_shop)
    return ec.zero_res


def _eval_supply(ec: StateEvalContext) -> ScorerResult:
    counts = ec.counts
    # 战斗中检出 btn_auto_battle 时严禁误判为补给页面
    if counts.get("btn_auto_battle", 0) > 0:
        return ec.zero_res
    if counts.get("slot_bench", 0) >= 4 or counts.get("slot_front", 0) >= 4 or counts.get("num_pop", 0) > 0:
        return ec.zero_res
    item_c = counts.get("slot_item", 0)
    is_stage_supply = _match_stage_schedule(ec, "supply_stages")
    if 0 <= ec.raw_shop_count <= 5 and 1 <= item_c <= 10:
        # 纯装备补给 (raw_shop_count == 0) 防止战斗/切屏单帧误检 1 个孤立 slot_item 即以 0.96 强抢占：
        # 必须至少满足以下之一：>=2 个装备槽、存在底部确认/刷新按钮、或当前正处于已知补给阶段
        if ec.raw_shop_count == 0 and item_c < 2:
            has_supply_anchor = (
                counts.get("btn_battle", 0) >= 1
                or counts.get("btn_refresh", 0) >= 1
                or counts.get("btn_confirm", 0) >= 1
                or is_stage_supply
            )
            if not has_supply_anchor:
                return ec.zero_res
        base_s = 0.98 if is_stage_supply else 0.96
        return _compute_weighted_score(ec.ctx, ec.extra, ec.weights, ec.w_cfg, base_s, ec.has_valid_shop)
    if ec.raw_shop_count >= 5:
        base_s = 0.97 if is_stage_supply else 0.94
        return _compute_weighted_score(ec.ctx, ec.extra, ec.weights, ec.w_cfg, base_s, ec.has_valid_shop)
    return ec.zero_res


def _eval_armament_box(ec: StateEvalContext) -> ScorerResult:
    return ec.zero_res


def _eval_combat(ec: StateEvalContext) -> ScorerResult:
    if _has_instant_modal_override(ec):
        return ec.zero_res
    counts = ec.counts
    if _get_non_boss_shop_count(ec) >= 2 or (
        counts.get("btn_refresh", 0) >= 1 and counts.get("btn_buy_exp", 0) >= 1
    ):
        return ec.zero_res
    has_board = (
        counts.get("slot_bench", 0) >= 4
        and (
            counts.get("slot_front", 0) >= 4
            or (
                counts.get("slot_front", 0) >= 2
                and (
                    counts.get("num_gold", 0) >= 1
                    or counts.get("num_pop", 0) >= 1
                    or counts.get("btn_buy_exp", 0) >= 1
                )
            )
        )
        and counts.get("btn_battle", 0) >= 1
    )
    if not has_board:
        return ec.zero_res
    return _compute_weighted_score(ec.ctx, ec.extra, ec.weights, ec.w_cfg, 0.95, ec.has_valid_shop)


def _eval_encounter(ec: StateEvalContext) -> ScorerResult:
    spec = STATE_SIGNAL_SPECS[StateID.ENCOUNTER]
    if any(ec.counts.get(k, 0) > 0 for k in spec.forbidden_classes):
        return ec.zero_res
    non_boss_cards = _get_non_boss_shop_cards(ec)
    if len(non_boss_cards) != 2:
        return ec.zero_res
    if not ec.has_valid_shop:
        return ec.zero_res
    is_stage_encounter = _match_stage_schedule(ec, "encounter_stages")
    if is_stage_encounter:
        base_s = 0.97
    else:
        # 非遭遇阶段节点时：若卡面未出现遭遇特征词，且在环境/策略匹配器取得高匹配度，则不劫持 2 卡三选一
        enc_kws = (
            _ui_kw("encounter", "feature_keywords")
            + _ui_kw("encounter", "high_risk_keywords")
            + _ui_kw("encounter", "low_risk_keywords")
        )
        card_texts = [_extract_card_text(c, ec.ctx) for c in non_boss_cards]
        combined_txt = " ".join(card_texts)
        has_enc_kw = any(kw and kw in combined_txt for kw in enc_kws)
        if not has_enc_kw:
            try:
                from core.season.manager import get_season_manager
                from core.settings import GLOBAL_SETTINGS
                mgr = get_season_manager()
                env_m = getattr(mgr, "environment_matcher", None)
                strat_m = getattr(mgr, "strategy_matcher", None)
                min_conf = float(getattr(GLOBAL_SETTINGS.strategy, "dual_pool_min_conf", 0.70) or 0.70)
                high_env_or_strat = False
                for c, txt in zip(non_boss_cards, card_texts):
                    if not txt:
                        continue
                    tokens = ec.ctx.get_tokens_in_box(c.get("box", [])) if hasattr(ec.ctx, "get_tokens_in_box") else None
                    if env_m is not None:
                        _ei, ec_conf = env_m.match(txt, tokens=tokens)
                        if float(ec_conf) >= min_conf:
                            high_env_or_strat = True
                            break
                    if strat_m is not None:
                        _si, sc_conf = strat_m.match(txt, tokens=tokens)
                        if float(sc_conf) >= min_conf:
                            high_env_or_strat = True
                            break
                if high_env_or_strat:
                    return ec.zero_res
            except Exception:
                pass
        base_s = spec.base_score
    return _compute_weighted_score(
        ec.ctx,
        ec.extra,
        ec.weights,
        ec.w_cfg,
        base_s,
        ec.has_valid_shop,
        ocr_factor=1.0,
    )


def _eval_protagonist_select(ec: StateEvalContext) -> ScorerResult:
    if _has_train_shop_strong_signal(ec) or _has_affix_ban_modal_signal(ec):
        return ec.zero_res
    spec = STATE_SIGNAL_SPECS[StateID.PROTAGONIST_SELECT]
    if any(ec.counts.get(k, 0) > 0 for k in spec.forbidden_classes):
        return ec.zero_res
    # 备战界面右下角出现「选择主角/主角选择」入口键时，说明尚未进入真正的主角光环界面
    # （常见于 1-9/2-7 备战期同时弹出特殊多选弹窗，切勿让 PROTAGONIST_SELECT 抢占 SPECIAL_MULTI_SELECT）
    btn_texts = [
        "".join(str(_extract_card_text(d, ec.ctx) or "").split())
        for d in (getattr(ec.ctx, "detections", ()) or ())
        if isinstance(d, dict) and d.get("class_name") in ("btn_battle", "btn_confirm")
    ]
    if any(("选择主角" in bt or "主角选择" in bt) for bt in btn_texts if bt):
        return ec.zero_res
    shop_cnt = _get_non_boss_shop_count(ec)
    ref_c = ec.counts.get("btn_refresh", 0)
    if ref_c == 0 and any(("确认选择" in bt or "选择禁用" in bt) for bt in btn_texts if bt):
        all_txt = "".join(str(_get_cached_all_texts(ec.ctx, ec.extra) or "").split())
        if "主角光环" not in all_txt and "返回备战界面" not in all_txt:
            return ec.zero_res
    has_real_protag_layout = (
        shop_cnt == 2
        and 0 <= ref_c <= 2
        and ec.counts.get("slot_front", 0) >= 1
        and ec.counts.get("num_gold", 0) >= 1
        and ec.counts.get("btn_battle", 0) >= 1
    )
    if has_real_protag_layout:
        is_boss_stage = _match_stage_schedule(ec, "boss_stages")
        base_s = 0.99 if is_boss_stage else spec.base_score
        return _compute_weighted_score(
            ec.ctx,
            ec.extra,
            ec.weights,
            ec.w_cfg,
            base_s,
            ec.has_valid_shop,
            ocr_factor=1.0,
            keyword="主角光环",
        )
    return ec.zero_res


StateRuleFn = Callable[[StateEvalContext], ScorerResult]

STATE_RULE_DISPATCH: Dict[StateID, StateRuleFn] = {
    StateID.SETTLEMENT: _eval_settlement,
    StateID.TEA_BREAK: _eval_tea_break,
    StateID.LOBBY: _eval_lobby,
    StateID.BOSS_PREVIEW: _eval_boss_preview,
    StateID.ENV_SELECT: _eval_env_select,
    StateID.STRATEGY_SELECT: _eval_strategy_select,
    StateID.SHOP_DECISION: _eval_shop_decision,
    StateID.SPECIAL_MULTI_SELECT: _eval_special_multi_select,
    StateID.SUPPLY: _eval_supply,
    StateID.ARMAMENT_BOX: _eval_armament_box,
    StateID.COMBAT: _eval_combat,
    StateID.ENCOUNTER: _eval_encounter,
    StateID.PROTAGONIST_SELECT: _eval_protagonist_select,
}


def evaluate_state_from_table(state_id: StateID, ec: StateEvalContext) -> ScorerResult:
    """按表驱动分发表执行指定状态的评估函数。"""
    rule_fn = STATE_RULE_DISPATCH.get(state_id)
    if rule_fn is None:
        return ec.zero_res
    return rule_fn(ec)


__all__ = [
    "StateEvalContext",
    "StateEvalSpec",
    "STATE_SIGNAL_SPECS",
    "STATE_RULE_DISPATCH",
    "evaluate_state_from_table",
]
