# -*- coding: utf-8 -*-
"""
core/state_machine/nodes/modals/train_shop.py - 列车商店/特惠购卡弹窗插件
"""
from __future__ import annotations

import logging
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from core.infra.action import ActionExecutor
from core.state_machine.base import ActionResult
from core.state_machine.context import PerceptionContext
from core.state_machine.flows import BudgetPurchaseLoopFlow, BudgetSnapshot
from core.state_machine.nodes.modals.base import (
    SpecialModalContext,
    click_safe_exit,
    det_center,
    fuzzy_match_score,
)
from core.state_machine.nodes.shared_helpers import _extract_slot_ocr_if_needed, _get_card_ocr_text
from core.state_machine.subtasks import click_target, extract_detection_ocr_text, get_ctx_resolution

logger = logging.getLogger("StateNodes.TrainShop")

_RE_INT = re.compile(r"\d+")
_TRAIN_SHOP_BOND_NAMES: Tuple[str, ...] = ("开拓银轨", "星穹列车")
_TRAIN_SHOP_EMBLEM_NAMES: Tuple[str, ...] = ("开拓银轨星徽", "星穹列车星徽")
_TRAIN_SHOP_FALLBACK_MEMBERS: Tuple[str, ...] = (
    "帕姆王",
    "丹恒·饮月",
    "姬子·启行",
    "开拓者",
    "星期日",
    "三月七",
    "瓦尔特",
)
_DEFAULT_PRICE_KEYWORDS: Tuple[str, ...] = ("消耗", "售价", "价格", "开拓力", "点")


def _load_train_bond_members_and_min_bp() -> Tuple[set[str], int]:
    """从 data/bonds.json 动态读取「开拓银轨」(列车商店对应羁绊)成员集与最低激活档位。"""
    members: set[str] = set(_TRAIN_SHOP_FALLBACK_MEMBERS)
    min_bp = 2
    try:
        from core.season.repository import get_data_repository

        bonds = get_data_repository().get_json("bonds.json", default=[])
        if isinstance(bonds, list):
            for entry in bonds:
                if not isinstance(entry, dict):
                    continue
                bname = str(entry.get("name") or "").strip()
                if bname in _TRAIN_SHOP_BOND_NAMES:
                    bps = [int(x) for x in (entry.get("breakpoints") or ()) if isinstance(x, (int, float)) and int(x) > 0]
                    if bps:
                        min_bp = min(bps)
                    parsed_members = {
                        str(ch.get("name") or "").strip()
                        for ch in (entry.get("characters") or ())
                        if isinstance(ch, dict) and str(ch.get("name") or "").strip()
                    }
                    if parsed_members:
                        members = parsed_members
                    break
    except Exception:
        pass
    return members, min_bp


def _is_syn_entry_active(val: Any, min_bp: int) -> bool:
    if isinstance(val, (int, float)):
        return int(val) >= min_bp
    if isinstance(val, dict):
        if int(val.get("active_tier", 0) or 0) > 0:
            return True
        if int(val.get("count", 0) or 0) >= min_bp:
            return True
        return False
    active_tier = getattr(val, "active_tier", None)
    if isinstance(active_tier, (int, float)) and int(active_tier) > 0:
        return True
    cnt = getattr(val, "count", None)
    if isinstance(cnt, (int, float)) and int(cnt) >= min_bp:
        return True
    return False


def is_train_shop_bond_active(
    *,
    ctx: Optional[PerceptionContext] = None,
    board_ledger: Optional[Any] = None,
    policy_engine: Optional[Any] = None,
    match_state: Optional[Any] = None,
) -> bool:
    """判定列车商店对应羁绊（开拓银轨 / 星穹列车）当前是否已在场上激活。"""
    members, min_bp = _load_train_bond_members_and_min_bp()

    def _resolve(name: str) -> str:
        s = str(name or "").strip()
        if not s:
            return ""
        if policy_engine is not None and hasattr(policy_engine, "resolve_role_name"):
            try:
                return str(policy_engine.resolve_role_name(s) or s).strip()
            except Exception:
                pass
        return s

    # 1. 优先检查 PolicyEngine 实时羁绊态
    pe_syns = getattr(policy_engine, "_active_synergies", None) if policy_engine is not None else None
    if isinstance(pe_syns, dict):
        for bname in _TRAIN_SHOP_BOND_NAMES:
            if bname in pe_syns and _is_syn_entry_active(pe_syns[bname], min_bp):
                return True

    # 2. 检查 GLOBAL_MATCH_STATE 实时羁绊与场上角色
    ms = match_state
    if ms is None:
        try:
            from core.state_machine.match_state import GLOBAL_MATCH_STATE

            ms = GLOBAL_MATCH_STATE
        except Exception:
            ms = None
    if ms is not None:
        ms_syns = getattr(ms, "active_synergies", None)
        if isinstance(ms_syns, dict) or hasattr(ms_syns, "items"):
            for bname in _TRAIN_SHOP_BOND_NAMES:
                if bname in ms_syns and _is_syn_entry_active(ms_syns[bname], min_bp):
                    return True
        ms_fields = getattr(ms, "field_units", ()) or ()
        if ms_fields:
            ms_roles: set[str] = set()
            ms_emblem_count = 0
            for u in ms_fields:
                rn = _resolve(getattr(u, "role_name", ""))
                if rn in members:
                    ms_roles.add(rn)
                for eq in (getattr(u, "equipments", ()) or ()) + (getattr(u, "emblems", ()) or ()):
                    if str(eq or "").strip() in _TRAIN_SHOP_EMBLEM_NAMES:
                        ms_emblem_count += 1
            if len(ms_roles) + ms_emblem_count >= min_bp:
                return True

    # 3. 检查 BoardLedger 当前场上槽位（含临时赋能羁绊与佩戴星徽）
    if board_ledger is not None:
        bl_roles: set[str] = set()
        emblem_bonus = 0
        emp_roles: set[str] = set()
        if hasattr(board_ledger, "get_temporary_bond_roles"):
            for bname in _TRAIN_SHOP_BOND_NAMES:
                try:
                    emp_roles.update(_resolve(r) for r in board_ledger.get_temporary_bond_roles(bname))
                except Exception:
                    pass
        for f in getattr(board_ledger, "field_slots", ()) or ():
            if not getattr(f, "is_occupied", False) or getattr(f, "is_placeholder", False):
                continue
            rn = _resolve(getattr(f, "role_name", ""))
            if not rn:
                continue
            has_bond = rn in members or rn in emp_roles
            if not has_bond and policy_engine is not None and hasattr(policy_engine, "_get_effective_role_bonds"):
                try:
                    eb = policy_engine._get_effective_role_bonds(rn, raw_input=getattr(f, "role_name", ""))
                    has_bond = any(b in _TRAIN_SHOP_BOND_NAMES for b in eb)
                except Exception:
                    pass
            if has_bond:
                bl_roles.add(rn)
            for eq in getattr(f, "equipped_items", ()) or ():
                if str(eq or "").strip() in _TRAIN_SHOP_EMBLEM_NAMES:
                    emblem_bonus += 1
        if len(bl_roles) + emblem_bonus >= min_bp:
            return True

    # 4. 兜底检查当前帧 slot_front 实时检测框
    if ctx is not None:
        from core.settings import extract_slot_role_name

        ctx_roles: set[str] = set()
        for d in getattr(ctx, "detections", ()) or ():
            if isinstance(d, dict) and d.get("class_name") == "slot_front" and not d.get("is_empty", False):
                rn = _resolve(extract_slot_role_name(d))
                if rn in members:
                    ctx_roles.add(rn)
        if len(ctx_roles) >= min_bp:
            return True

    return False
_DEFAULT_TRAIN_KEYWORDS: Tuple[str, ...] = (
    "星穹列车",
    "列车",
    "瓦尔特",
    "三月七",
    "星期日",
    "姬子启行",
    "姬子",
    "丹恒",
    "帕姆",
    "启行",
    "开拓",
)
_TRAIN_TITLE_STRONG_KEYWORDS: Tuple[str, ...] = ("星穹列车", "列车商店", "列车", "帕姆")
_TRAIN_EXCLUSIVE_ITEM_KEYWORDS: Tuple[str, ...] = (
    "前台强度",
    "后台强度",
    "速度增幅",
    "幸运一击率",
    "通配符",
)
_MODAL_CONFIRM_HINT_KEYWORDS: Tuple[str, ...] = ("确认选择", "确认", "确定", "认选择")
_EMPTY_SHOP_CARD_NAMES: Tuple[str, ...] = ("", "empty", "unknown", "none", "null", "空")


SHOP_SURFACE_TRAIN: str = "train_shop"
SHOP_SURFACE_REGULAR: str = "regular_shop"
SHOP_SURFACE_UNKNOWN: str = "unknown"

# 列车/开拓商店标题强词（用于「与真实商店区分」的主特征，宁缺毋滥）
# 注意：这里不放孤立的「帕姆 / 列车」，避免左侧伙伴栏/羁绊栏文字把常规商店误判成列车商店。
_TRAIN_SURFACE_TITLE_KEYWORDS: Tuple[str, ...] = ("开拓商店", "列车商店", "星穹列车")
# 列车商店专用关闭词：弹窗自带的退出/返回/关闭按钮
_TRAIN_CLOSE_KEYWORDS: Tuple[str, ...] = ("关闭", "退出", "离开", "取消", "返回", "结束")
_TRAIN_CLOSE_FORBIDDEN: Tuple[str, ...] = (
    "出战", "战斗", "行动中", "购买", "刷新", "升级", "经验", "确认选择",
)
# 列车商店关闭策略轮换表：绝不沿用真实商店右下角 num_gold「收起」
_TRAIN_SHOP_CLOSE_STEPS: Tuple[str, ...] = (
    "ocr_button",     # 1) 弹窗自带「关闭/退出/离开/取消」按钮
    "esc",            # 2) ESC 关闭弹窗
    "x_anchor",       # 3) 右上角叉号主锚点
    "x_anchor_alt",   # 4) 右上角叉号次锚点（面板较宽时）
    "esc_blank",      # 5) ESC + 面板外安全空位兜底
)
_TRAIN_SHOP_CLOSE_X_ANCHOR: Tuple[float, float] = (0.962, 0.078)
_TRAIN_SHOP_CLOSE_X_ANCHOR_ALT: Tuple[float, float] = (0.930, 0.115)


_LEFT_PANEL_MAX_X_RATIO = 0.32


def _right_panel_ocr_text(ctx: Any) -> str:
    """取画面右侧（x >= 0.32*W）的全局 OCR 文本，排除左侧伙伴栏/羁绊栏文字干扰。"""
    tokens = getattr(ctx, "ocr_tokens", None) or []
    res = getattr(ctx, "resolution", (1920, 1080))
    fw = float(res[0]) if isinstance(res, (tuple, list)) and len(res) >= 2 and res[0] else 1920.0
    picked: List[str] = []
    for tok in tokens:
        if not isinstance(tok, dict):
            continue
        text = str(tok.get("text") or "").strip()
        if not text:
            continue
        center = tok.get("center")
        if isinstance(center, (list, tuple)) and len(center) >= 2:
            cx = float(center[0])
        else:
            tb = tok.get("box")
            if not (isinstance(tb, (list, tuple)) and len(tb) >= 4):
                continue
            cx = (float(tb[0]) + float(tb[2])) * 0.5
        if cx < fw * _LEFT_PANEL_MAX_X_RATIO:
            continue
        picked.append(text)
    return "".join(picked)


def _train_title_text(ctx: Any, cards: Sequence[Dict[str, Any]], special_slots: Sequence[Dict[str, Any]], extra: Any) -> str:
    """汇总标题/右侧全局 OCR/开拓力徽章/卡面文本，用于列车商店标题强词判定。"""
    ctx_extra = extra if isinstance(extra, dict) else (getattr(ctx, "extra_info", None) or {})
    right_ocr = _right_panel_ocr_text(ctx) or str(getattr(ctx, "all_ocr_text", "") or "")
    texts = [
        str(ctx_extra.get("_special_header_ocr") or ""),
        str(ctx_extra.get("modal_title_text") or ""),
        right_ocr,
    ]
    for d in list(special_slots) + list(cards):
        # 先取已缓存的卡片 OCR（零成本），缺失时才走局部 OCR，避免热路径重复识别
        texts.append(str(_get_card_ocr_text(d, ctx) or extract_detection_ocr_text(d, ctx) or ""))
    return "".join("".join(t.split()) for t in texts if t)


def classify_shop_surface(
    ctx: Optional[PerceptionContext],
    *,
    extra: Optional[Dict[str, Any]] = None,
    shop_cards: Optional[Sequence[Dict[str, Any]]] = None,
    board_ledger: Optional[Any] = None,
    policy_engine: Optional[Any] = None,
) -> str:
    """判定当前商店界面属于「列车/开拓商店弹窗」还是「常规金币角色商店」。

    主特征优先级（简单、清晰、不易误判）：
    1. 标题强词（开拓商店 / 列车商店 / 星穹列车）+ 无 btn_refresh -> 列车商店；
    2. 存在 slot_special_shop 且检出 slot_shop 卡，且不是「带常驻开拓力 HUD 的常规商店」-> 列车商店；
    3. 标题强词命中 -> 列车商店；
    4. 常规三件套 btn_refresh + btn_buy_exp（且无 slot_special_shop 列车特征）-> 常规商店；
    5. 徽章可见但卡面全漏检：无刷新/买经验键 -> 列车商店弹窗，否则视为常规商店；
    6. 其余未知。

    关闭路径严格按本判定分流：列车商店走弹窗关闭/退出/ESC，常规商店才允许点右下角 num_gold「收起」。
    """
    if ctx is None:
        return SHOP_SURFACE_UNKNOWN
    dets = [d for d in (getattr(ctx, "detections", ()) or ()) if isinstance(d, dict)]
    cards: List[Dict[str, Any]] = (
        [c for c in shop_cards if isinstance(c, dict)]
        if shop_cards is not None
        else [d for d in dets if d.get("class_name") == "slot_shop"]
    )
    ref_c = sum(1 for d in dets if d.get("class_name") == "btn_refresh")
    exp_c = sum(1 for d in dets if d.get("class_name") == "btn_buy_exp")
    bench_c = sum(1 for d in dets if d.get("class_name") == "slot_bench")
    special_slots = [d for d in dets if d.get("class_name") == "slot_special_shop"]
    if not cards and not special_slots:
        return SHOP_SURFACE_UNKNOWN

    title_hit = False
    combined = _train_title_text(ctx, cards, special_slots, extra)
    if combined:
        title_hit = any(kw in combined for kw in _TRAIN_SURFACE_TITLE_KEYWORDS)

    if title_hit and ref_c == 0:
        return SHOP_SURFACE_TRAIN
    if special_slots and cards:
        # 开拓银轨激活后左上角 slot_special_shop 常驻：常规金币商店严禁被误判为列车商店
        if not is_regular_hero_shop_with_hud(
            ctx, extra=extra, shop_cards=cards
        ):
            return SHOP_SURFACE_TRAIN
    if title_hit:
        return SHOP_SURFACE_TRAIN
    if special_slots and not cards:
        # 开拓力徽章可见但卡面全漏检：有常规商店刷新/买经验键 -> 常规商店，否则按列车商店弹窗处理
        if ref_c == 0 and exp_c == 0:
            return SHOP_SURFACE_TRAIN
        return SHOP_SURFACE_REGULAR
    if ref_c >= 1 and exp_c >= 1 and bench_c >= 1 and not special_slots:
        return SHOP_SURFACE_REGULAR
    if ref_c >= 1 and exp_c >= 1:
        return SHOP_SURFACE_REGULAR
    return SHOP_SURFACE_UNKNOWN


def find_train_shop_close_button(
    ctx: Optional[PerceptionContext],
) -> Optional[Dict[str, Any]]:
    """在当帧检出中定位列车商店弹窗自带的「关闭/退出/离开/取消」按钮。"""
    if ctx is None:
        return None
    for d in getattr(ctx, "detections", ()) or ():
        if not isinstance(d, dict):
            continue
        if d.get("class_name") not in ("btn_confirm", "btn_battle"):
            continue
        txt = "".join(str(extract_detection_ocr_text(d, ctx) or "").split())
        if not txt:
            continue
        if any(kw in txt for kw in _TRAIN_CLOSE_FORBIDDEN if kw):
            continue
        if any(kw in txt for kw in _TRAIN_CLOSE_KEYWORDS if kw):
            return d
    return None


def _bump_train_shop_close_streak(ledger: Optional[Any]) -> int:
    streak = 0
    if ledger is not None:
        try:
            streak = int(getattr(ledger, "_train_shop_close_streak", 0) or 0)
        except (TypeError, ValueError):
            streak = 0
    streak += 1
    if ledger is not None:
        try:
            setattr(ledger, "_train_shop_close_streak", streak)
        except Exception:
            pass
    return streak


def reset_train_shop_close_streak(ledger: Optional[Any]) -> None:
    if ledger is not None:
        try:
            setattr(ledger, "_train_shop_close_streak", 0)
        except Exception:
            pass


def close_train_shop_popup(
    executor: ActionExecutor,
    ctx: PerceptionContext,
    *,
    node: Optional[Any] = None,
    board_ledger: Optional[Any] = None,
    reason: str = "",
) -> Tuple[bool, str]:
    """列车商店专用关闭路径：按轮换策略关闭弹窗，绝不点右下角 num_gold「收起」。

    Returns:
        (ok, strategy) —— strategy 为本次采用的关闭策略名，便于日志与单测断言。
    """
    ledger = board_ledger if board_ledger is not None else getattr(node, "board_ledger", None)
    streak = _bump_train_shop_close_streak(ledger)
    idx = min(streak - 1, len(_TRAIN_SHOP_CLOSE_STEPS) - 1)
    strategy = _TRAIN_SHOP_CLOSE_STEPS[idx]
    cap_w, cap_h = get_ctx_resolution(ctx)
    sw = int(cap_w or 1920)
    sh = int(cap_h or 1080)

    def _click_anchor(ax: float, ay: float) -> bool:
        px, py = int(round(sw * ax)), int(round(sh * ay))
        d = 14
        target = {
            "center": (px, py),
            "box": [max(0, px - d), max(0, py - d), min(sw, px + d), min(sh, py + d)],
        }
        return bool(click_target(executor, target, ctx=ctx))

    def _press_esc() -> bool:
        try:
            if hasattr(executor, "press_esc"):
                executor.press_esc()
                return True
            if hasattr(executor, "press_key"):
                executor.press_key(0x1B)
                return True
        except Exception:
            return False
        return False

    ok = False
    if strategy == "ocr_button":
        btn = find_train_shop_close_button(ctx)
        if btn is not None:
            ok = bool(click_target(executor, btn, ctx=ctx))
            strategy = "ocr_button"
        else:
            # 本帧没有可见关闭按钮：直接顺延到 ESC，避免空点击浪费一帧
            ok = _press_esc()
            strategy = "esc"
    elif strategy == "esc":
        ok = _press_esc()
    elif strategy == "x_anchor":
        ok = _click_anchor(*_TRAIN_SHOP_CLOSE_X_ANCHOR)
    elif strategy == "x_anchor_alt":
        ok = _click_anchor(*_TRAIN_SHOP_CLOSE_X_ANCHOR_ALT)
    else:
        ok = _press_esc()
        try:
            click_safe_exit(executor, ctx)
        except Exception:
            pass
        strategy = "esc_blank"

    logger.info(
        "【列车商店】专用关闭策略=%s(第%d次, %s) 成功=%s",
        strategy,
        streak,
        reason or "无法购买/买完退出",
        ok,
    )
    return ok, strategy


def is_regular_hero_shop_with_hud(
    ctx: Optional[PerceptionContext],
    *,
    extra: Optional[Dict[str, Any]] = None,
    shop_cards: Optional[Sequence[Dict[str, Any]]] = None,
) -> bool:
    """判定当前帧是否为携带左上角常驻开拓力 HUD 的常规金币角色商店（而非列车商店弹窗）。

    条件：
    1. 同时存在 btn_refresh >= 1 与 btn_buy_exp >= 1，且无独立弹窗确认键（btn_confirm / 确认选择）；
    2. 标题/全局/特殊槽/卡牌 OCR 未命中明确列车标题强词（星穹列车/列车商店/列车/帕姆）；
    3. 卡牌 OCR 未命中列车商店专属增益商品词条（前台强度/后台强度/速度增幅/幸运一击率/通配符）；
    4. slot_shop 卡牌为高置信已识别常规角色卡（非空占位、视觉相似度高或已通过名牌 OCR 校验）。
    """
    if ctx is None:
        return False
    dets = getattr(ctx, "detections", ()) or ()
    ref_c = 0
    buy_exp_c = 0
    confirm_c = 0
    special_slots: List[Dict[str, Any]] = []
    cards: List[Dict[str, Any]] = list(shop_cards) if shop_cards is not None else []
    need_cards = shop_cards is None

    for d in dets:
        if not isinstance(d, dict):
            continue
        cn = d.get("class_name")
        if cn == "btn_refresh":
            ref_c += 1
        elif cn == "btn_buy_exp":
            buy_exp_c += 1
        elif cn == "btn_confirm":
            confirm_c += 1
        elif cn == "slot_special_shop":
            special_slots.append(d)
        elif cn == "slot_shop" and need_cards:
            cards.append(d)
        if cn in ("btn_battle", "btn_confirm"):
            btxt = "".join(str(extract_detection_ocr_text(d, ctx) or "").split())
            if btxt and any(kw in btxt for kw in _MODAL_CONFIRM_HINT_KEYWORDS):
                return False

    if ref_c < 1 or buy_exp_c < 1 or confirm_c >= 1 or not cards:
        return False

    ctx_extra = extra if isinstance(extra, dict) else (getattr(ctx, "extra_info", None) or {})
    header_txt = str(ctx_extra.get("_special_header_ocr") or "") if isinstance(ctx_extra, dict) else ""
    all_ocr = str(getattr(ctx, "all_ocr_text", "") or "")
    special_txts = [
        str(extract_detection_ocr_text(s, ctx) or _get_card_ocr_text(s, ctx) or "")
        for s in special_slots
    ]
    card_txts = [
        str(extract_detection_ocr_text(c, ctx) or _get_card_ocr_text(c, ctx) or "")
        for c in cards
    ]
    combined = "".join("".join(t.split()) for t in [header_txt, all_ocr, *special_txts, *card_txts] if t)
    if combined and any(kw in combined for kw in _TRAIN_TITLE_STRONG_KEYWORDS):
        return False

    cards_combined = "".join("".join(t.split()) for t in card_txts if t)
    if cards_combined and any(kw in cards_combined for kw in _TRAIN_EXCLUSIVE_ITEM_KEYWORDS):
        return False

    recognized_cnt = 0
    sim_sum = 0.0
    for c in cards:
        match_obj = c.get("match") if isinstance(c.get("match"), dict) else {}
        raw_name = str(
            c.get("name")
            or match_obj.get("friendly_name")
            or match_obj.get("canonical_name")
            or ""
        ).strip()
        is_empty = bool(c.get("is_empty", False)) or (raw_name.lower() in _EMPTY_SHOP_CARD_NAMES)
        try:
            sim = float(c.get("similarity", match_obj.get("similarity", 0.0)) or 0.0)
        except (TypeError, ValueError):
            sim = 0.0
        sim_sum += sim
        if (not is_empty) and (sim >= 0.70 or bool(c.get("ocr_verified", False))):
            recognized_cnt += 1

    total = len(cards)
    mean_sim = sim_sum / total
    if recognized_cnt >= 2 and recognized_cnt * 2 >= total and mean_sim >= 0.65:
        return True
    if total == 1 and recognized_cnt == 1 and mean_sim >= 0.75:
        return True
    return False


def extract_dynamic_price_from_ocr(
    ocr_text: str,
    price_keywords: Optional[Sequence[str]] = None,
) -> Optional[int]:
    """当列车商店商品价格不定时，尝试从当前商品卡 OCR 文本中动态解析价格数字。"""
    txt = str(ocr_text or "").strip()
    if not txt:
        return None
    kws = [re.escape(str(k).strip()) for k in (price_keywords or _DEFAULT_PRICE_KEYWORDS) if str(k).strip()]
    if kws:
        pat = rf"(?:{'|'.join(kws)})\s*[:：]?\s*(\d{{1,2}})|(\d{{1,2}})\s*(?:{'|'.join(kws)})"
        m_ctx = re.search(pat, txt)
        if m_ctx:
            val = int(m_ctx.group(1) or m_ctx.group(2))
            if 1 <= val <= 30:
                return val
    nums = [int(n) for n in _RE_INT.findall(txt) if 1 <= int(n) <= 20]
    if len(nums) == 1:
        return nums[0]
    return None


def read_trailblaze_power(
    ctx: PerceptionContext,
    *,
    fallback_global: bool = False,
) -> Optional[int]:
    """通过 slot_special_shop OCR 读取列车商店专属货币（开拓力）数值。

    Args:
        ctx: 当前帧感知上下文。
        fallback_global: 为 True 时在图标未读出数字的情况下回退读取
            GLOBAL_MATCH_STATE.trailblaze_power（供主动开店决策复用上一帧读数）。
            默认 False，保持状态机「列车商店强信号」既有判定语义不变。
    """
    dets = getattr(ctx, "detections", []) or []
    special_slots = [d for d in dets if d.get("class_name") == "slot_special_shop"]
    if special_slots:
        _extract_slot_ocr_if_needed(special_slots, ctx)
        for s in special_slots:
            txt = extract_detection_ocr_text(s, ctx) or _get_card_ocr_text(s, ctx)
            m = _RE_INT.search(str(txt or ""))
            if m:
                try:
                    return int(m.group(0))
                except ValueError:
                    pass
            val = s.get("currency") if "currency" in s else s.get("value")
            if val is not None:
                try:
                    return int(val)
                except (TypeError, ValueError):
                    pass
    extra = getattr(ctx, "extra_info", None) or {}
    if extra.get("trailblaze_power") is not None:
        try:
            return int(extra["trailblaze_power"])
        except (TypeError, ValueError):
            pass
    if fallback_global:
        try:
            from core.state_machine.match_state import GLOBAL_MATCH_STATE

            ms_power = getattr(GLOBAL_MATCH_STATE, "trailblaze_power", None)
            if ms_power is not None:
                return int(ms_power)
        except Exception:
            pass
    return None


# ---------------------------------------------------------------------------
# 列车商店主动开店（需求：补齐 slot_special_shop 主动入口 + 开拓力读数闭环）
# ---------------------------------------------------------------------------
_TRAIN_SHOP_DEFAULT_MIN_PRICE: int = 15
_TRAIN_SHOP_REOPEN_COOLDOWN_S: float = 4.0
_TRAIN_SHOP_PROBE_COOLDOWN_S: float = 8.0
_TRAIN_SHOP_HUD_MAX_X_RATIO: float = 0.35
_TRAIN_SHOP_HUD_MAX_Y_RATIO: float = 0.45


def get_min_train_shop_item_price(special_cfg: Optional[Dict[str, Any]] = None) -> int:
    """读取列车商店全部 price > 0 商品的最低定价，作为「开拓力是否够买」的主动开店门槛。

    数据来源优先级：调用方传入的 special_cfg（SpecialModalContext.special_cfg）->
    DataRepository 的 special_multi_select_weights.json -> 默认兜底 15。
    """
    train_cfg: Dict[str, Any] = {}
    if isinstance(special_cfg, dict):
        inner = special_cfg.get("train_shop")
        if isinstance(inner, dict):
            train_cfg = inner
        elif "by_title" in special_cfg:
            train_cfg = special_cfg
    if not train_cfg:
        try:
            from core.season.repository import get_data_repository

            data = get_data_repository().get_weights("special_multi_select")
            inner = data.get("train_shop") if isinstance(data, dict) else None
            if isinstance(inner, dict):
                train_cfg = inner
        except Exception:
            train_cfg = {}
    by_title = train_cfg.get("by_title") if isinstance(train_cfg, dict) else None
    prices: List[int] = []
    if isinstance(by_title, dict):
        for meta in by_title.values():
            if not isinstance(meta, dict):
                continue
            try:
                price = int(meta.get("price", 0) or 0)
            except (TypeError, ValueError):
                continue
            if price > 0:
                prices.append(price)
    return min(prices) if prices else _TRAIN_SHOP_DEFAULT_MIN_PRICE


def _ledger_int(board_ledger: Optional[Any], name: str, default: int) -> int:
    """从台账运行态安全读取整型字段（缺失/脏值一律回退默认值）。"""
    if board_ledger is None:
        return default
    try:
        val = getattr(board_ledger, name, default)
        return int(val) if val is not None else default
    except (TypeError, ValueError):
        return default


def _ledger_float(board_ledger: Optional[Any], name: str, default: float = 0.0) -> float:
    """从台账运行态安全读取浮点字段。"""
    if board_ledger is None:
        return default
    try:
        val = getattr(board_ledger, name, default)
        return float(val) if val is not None else default
    except (TypeError, ValueError):
        return default


def record_train_shop_visit(
    board_ledger: Optional[Any],
    round_num: Optional[int],
    power: Optional[int],
) -> None:
    """记录「本回合已逛过列车商店」的访问水位，彻底防反复开关死循环。"""
    if board_ledger is None:
        return
    try:
        setattr(board_ledger, "last_train_shop_visit_round", int(round_num or 0))
        setattr(board_ledger, "last_train_shop_visit_power", None if power is None else int(power))
        setattr(board_ledger, "last_train_shop_open_ts", time.monotonic())
    except Exception:
        pass


def mark_train_shop_open_attempt(
    board_ledger: Optional[Any],
    round_num: Optional[int],
    power: Optional[int] = None,
) -> None:
    """记录一次「主动点击打开列车商店」的尝试（写冷却时间戳与本回合探查标记）。"""
    if board_ledger is None:
        return
    try:
        setattr(board_ledger, "last_train_shop_open_round", int(round_num or 0))
        setattr(board_ledger, "last_train_shop_open_ts", time.monotonic())
        # 新开一次列车商店：重置「弹窗专用关闭」策略轮换水位
        setattr(board_ledger, "_train_shop_close_streak", 0)
        if power is not None:
            setattr(board_ledger, "last_train_shop_attempt_power", int(power))
    except Exception:
        pass


def _pick_train_shop_hud_target(
    special_slots: Sequence[Dict[str, Any]],
    ctx: PerceptionContext,
) -> Optional[Dict[str, Any]]:
    """优先选择备战画面左上角 HUD 区域的开拓力徽章作为点击目标。"""
    if not special_slots:
        return None
    extra = getattr(ctx, "extra_info", None) or {}
    res = getattr(ctx, "resolution", None)
    if not (isinstance(res, (list, tuple)) and len(res) >= 2 and res[0] > 0 and res[1] > 0):
        res = extra.get("resolution") if isinstance(extra, dict) else None
    fw = int(res[0]) if isinstance(res, (list, tuple)) and len(res) >= 2 and res[0] > 0 else 1920
    fh = int(res[1]) if isinstance(res, (list, tuple)) and len(res) >= 2 and res[1] > 0 else 1080

    def _center_of(det: Dict[str, Any]) -> Tuple[float, float]:
        c = det.get("center")
        if isinstance(c, (list, tuple)) and len(c) >= 2:
            return float(c[0]), float(c[1])
        b = det.get("box")
        if isinstance(b, (list, tuple)) and len(b) >= 4:
            return (float(b[0]) + float(b[2])) * 0.5, (float(b[1]) + float(b[3])) * 0.5
        return 0.0, 0.0

    max_hud_x = fw * _TRAIN_SHOP_HUD_MAX_X_RATIO
    max_hud_y = fh * _TRAIN_SHOP_HUD_MAX_Y_RATIO
    valid = [d for d in special_slots if _center_of(d) != (0.0, 0.0)]
    if not valid:
        return None
    hud_slots = [
        d for d in valid
        if _center_of(d)[0] < max_hud_x and _center_of(d)[1] < max_hud_y
    ]
    if hud_slots:
        return min(hud_slots, key=lambda d: (_center_of(d)[1], _center_of(d)[0]))
    return valid[0]


def should_proactively_open_train_shop(
    ctx: PerceptionContext,
    board_ledger: Optional[Any],
    policy_engine: Optional[Any],
    match_state: Optional[Any] = None,
) -> Tuple[bool, Optional[Dict[str, Any]], str]:
    """判断当前帧是否应主动点击左上角 slot_special_shop 打开列车商店。

    三重门控：
    1. 本局列车商店羁绊（开拓银轨 / 星穹列车）已激活；
    2. 画面存在合法 slot_special_shop 徽章，且无展开的 slot_shop 商店/弹窗与 btn_confirm；
    3. 开拓力读数够买最低定价商品，且不违反「每回合只逛一次 + 冷却」防抖水位。

    Returns:
        (should_open, target_detection, reason)
    """
    dets = [d for d in (getattr(ctx, "detections", ()) or ()) if isinstance(d, dict)]
    special_slots: List[Dict[str, Any]] = []
    for d in dets:
        if d.get("class_name") != "slot_special_shop":
            continue
        box = d.get("box")
        if not isinstance(box, (list, tuple)) or len(box) < 4:
            continue
        try:
            x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
        except (TypeError, ValueError):
            continue
        if x2 <= x1 or y2 <= y1:
            continue
        special_slots.append(d)
    if not special_slots:
        return False, None, "未检出合法的 slot_special_shop 开拓力徽章"
    if any(d.get("class_name") == "slot_shop" for d in dets):
        return False, None, "画面已展开 slot_shop 商店/弹窗，无需主动开店"
    if any(d.get("class_name") == "btn_confirm" for d in dets):
        return False, None, "画面存在 btn_confirm 确认态，暂缓主动开店"
    if not is_train_shop_bond_active(
        ctx=ctx,
        board_ledger=board_ledger,
        policy_engine=policy_engine,
        match_state=match_state,
    ):
        return False, None, "本局未激活列车商店羁绊（开拓银轨/星穹列车）"

    target = _pick_train_shop_hud_target(special_slots, ctx)
    if target is None:
        return False, None, "slot_special_shop 徽章坐标非法"

    min_price = get_min_train_shop_item_price()
    power = read_trailblaze_power(ctx, fallback_global=True)
    now = time.monotonic()
    cur_round = _ledger_int(board_ledger, "round_num", 0)
    visited_round = _ledger_int(board_ledger, "last_train_shop_visit_round", -1)
    attempt_round = _ledger_int(board_ledger, "last_train_shop_open_round", -1)
    last_open_ts = _ledger_float(board_ledger, "last_train_shop_open_ts", 0.0)
    last_visit_power = getattr(board_ledger, "last_train_shop_visit_power", None) if board_ledger is not None else None

    if power is not None:
        if power < min_price:
            return (
                False,
                None,
                f"开拓力({power})低于列车商店最低定价({min_price})，暂不主动开店",
            )
        if visited_round == cur_round:
            try:
                grew = last_visit_power is not None and int(power) > int(last_visit_power)
            except (TypeError, ValueError):
                grew = False
            if grew and (now - last_open_ts) >= _TRAIN_SHOP_REOPEN_COOLDOWN_S:
                return (
                    True,
                    target,
                    f"本回合开拓力增长({last_visit_power}->{power})，再次打开列车商店补充购买",
                )
            return False, None, "本回合已逛过列车商店且开拓力未增长，避免反复开关"
        if attempt_round == cur_round and (now - last_open_ts) < _TRAIN_SHOP_REOPEN_COOLDOWN_S:
            return False, None, "刚点击过列车商店入口，冷却中"
        return (
            True,
            target,
            f"开拓力({power})≥最低定价({min_price})，主动打开列车商店",
        )

    # 图标上暂未读出数字：每回合最多主动探查打开 1 次（冷却 8s），由 TrainShopHandler 买完自动关闭并标记
    if attempt_round == cur_round:
        return False, None, "本回合已主动探查过列车商店一次，等待读数"
    if last_open_ts > 0.0 and (now - last_open_ts) < _TRAIN_SHOP_PROBE_COOLDOWN_S:
        return False, None, "开拓力暂未读出，主动探查冷却中"
    return (
        True,
        target,
        "开拓力暂未读出，本回合主动探查打开列车商店一次",
    )


class TrainShopHandler:
    """列车商店插件：4~5 个 slot_shop，按开拓力预算与配置权重购卡，买不起/空库安全退出。"""

    name = "train_shop"
    priority = 30

    def match(self, modal_ctx: SpecialModalContext) -> Optional[Dict[str, Any]]:
        if not (1 <= len(modal_ctx.shop_cards) <= 5):
            # 弹窗已关闭：重置关闭策略轮换水位，下次开店重新从「关闭按钮/ESC」开始
            reset_train_shop_close_streak(
                getattr(getattr(modal_ctx, "node", None), "board_ledger", None)
                or getattr(modal_ctx, "board_ledger", None)
            )
            return None

        node = modal_ctx.node
        ctx = modal_ctx.ctx
        if is_regular_hero_shop_with_hud(
            ctx,
            extra=getattr(ctx, "extra_info", None),
            shop_cards=modal_ctx.shop_cards,
        ):
            return None
        dets = getattr(ctx, "detections", ()) or ()
        special_slots = [d for d in dets if isinstance(d, dict) and d.get("class_name") == "slot_special_shop"]
        has_special_shop = bool(special_slots)
        power = read_trailblaze_power(ctx) if has_special_shop else None
        bond_active = is_train_shop_bond_active(
            ctx=ctx,
            board_ledger=getattr(node, "board_ledger", None),
            policy_engine=getattr(node, "policy_engine", None),
        )

        train_cfg = modal_ctx.special_cfg.get("train_shop") or {}
        kw_section = modal_ctx.ui_keywords.get("train_shop") or {}
        train_kws = list(
            train_cfg.get("trigger_keywords")
            or kw_section.get("trigger_keywords")
            or _DEFAULT_TRAIN_KEYWORDS
        )
        train_titles = list((train_cfg.get("by_title") or {}).keys())

        extra_info = getattr(ctx, "extra_info", None) or {}
        header_ocr = "".join(
            [
                str(extra_info.get("_special_header_ocr") or ""),
                str(extra_info.get("modal_title_text") or ""),
            ]
        )
        special_ocr = "".join(
            str(extract_detection_ocr_text(s, ctx) or _get_card_ocr_text(s, ctx) or "")
            for s in special_slots
        )
        search_text = "".join(
            [
                str(modal_ctx.all_card_text or ""),
                str(modal_ctx.full_ocr_text or ""),
                "".join(header_ocr.split()),
                "".join(special_ocr.split()),
            ]
        )
        strong_title_hit = any(
            kw in search_text for kw in ("开拓商店", "列车商店", "星穹列车", "星穹列车跃迁", "星穹列车，跃迁")
        )
        train_hit = strong_title_hit or any(
            fuzzy_match_score(kw, search_text) >= 0.65 for kw in train_kws if kw
        ) or any(
            fuzzy_match_score(t, search_text) >= 0.65 for t in train_titles if t
        )

        if has_special_shop:
            if bond_active:
                return dict(train_cfg)
            # 若羁绊尚未同步：当台账为空、主羁绊为列车羁绊、或台上已存在至少 1 名列车成员时，
            # 只要开拓力数值或列车关键词命中即放行；若台上已有完整非列车阵容且无任何列车成员，则维持门控。
            bl = getattr(node, "board_ledger", None)
            pe = getattr(node, "policy_engine", None)
            occupied_fields = [
                f for f in (getattr(bl, "field_slots", ()) or ())
                if getattr(f, "is_occupied", False) and not getattr(f, "is_placeholder", False)
            ] if bl is not None else []
            has_any_train_hint = not occupied_fields
            if not has_any_train_hint:
                pe_mb = str(getattr(pe, "main_bond", "") or "").strip()
                if pe_mb in _TRAIN_SHOP_BOND_NAMES:
                    has_any_train_hint = True
                else:
                    members, _ = _load_train_bond_members_and_min_bp()
                    for f in occupied_fields:
                        rn = str(getattr(f, "role_name", "") or "").strip()
                        if pe is not None and hasattr(pe, "resolve_role_name"):
                            try:
                                rn = str(pe.resolve_role_name(rn) or rn).strip()
                            except Exception:
                                pass
                        if rn in members:
                            has_any_train_hint = True
                            break
            if has_any_train_hint and (train_hit or (power is not None and power >= 0)):
                return dict(train_cfg)
            return None

        # 弹窗本身遮挡左上角 slot_special_shop 时（如 1 张居中「星穹列车，跃迁！」的【开拓商店】弹窗），
        # 只要标题明确命中「开拓商店 / 列车商店 / 星穹列车」即放行接管！
        if strong_title_hit or (bond_active and train_hit):
            return dict(train_cfg)
        return None

    def execute(
        self,
        modal_ctx: SpecialModalContext,
        matched: Dict[str, Any],
        executor: ActionExecutor,
    ) -> ActionResult:
        ctx = modal_ctx.ctx
        train_cfg = matched or {}
        power = read_trailblaze_power(ctx)
        visit_ledger = getattr(getattr(modal_ctx, "node", None), "board_ledger", None)
        visit_round = _ledger_int(visit_ledger, "round_num", 0)

        def _mark_visit(power_val: Optional[int]) -> None:
            # 无论买入/退出一律刷新访问水位：同回合不再重复主动开店，彻底防死循环开关
            record_train_shop_visit(visit_ledger, visit_round, power_val)

        raw_by_title = dict(train_cfg.get("by_title") or {})
        ov_train_weights = modal_ctx.special_prefs.get("train_shop_item_weights")
        if isinstance(ov_train_weights, dict):
            for k, v in ov_train_weights.items():
                tk = str(k or "").strip()
                if not tk:
                    continue
                if tk in raw_by_title and isinstance(raw_by_title[tk], dict):
                    merged_meta = dict(raw_by_title[tk])
                    if isinstance(v, dict):
                        merged_meta.update(v)
                    else:
                        try:
                            merged_meta["weight"] = float(v)
                        except (TypeError, ValueError):
                            pass
                    raw_by_title[tk] = merged_meta
                elif isinstance(v, dict):
                    raw_by_title[tk] = dict(v)
                else:
                    try:
                        raw_by_title[tk] = {"weight": float(v), "price": 1}
                    except (TypeError, ValueError):
                        pass
        by_title = raw_by_title

        if not by_title:
            ok_exit, strategy = close_train_shop_popup(
                executor,
                ctx,
                node=getattr(modal_ctx, "node", None),
                board_ledger=visit_ledger,
                reason="商品表为空",
            )
            _mark_visit(power)
            return ActionResult(
                success=True,
                action_type="special_train_shop_exit",
                message=f"列车商店商品表为空(power={power}, db_count=0)，弹窗专用关闭[{strategy}]退出(ok={ok_exit})",
            )

        effective_budget = int(power) if (power is not None and power >= 0) else 0
        has_free_zero_item_in_cfg = any(
            isinstance(m, dict) and int(m.get("price", 0) or 0) == 0 and float(m.get("weight", 0.0) or 0.0) > 0.0
            for m in by_title.values()
        )
        if (power is None or power <= 0) and not has_free_zero_item_in_cfg:
            ok_exit, strategy = close_train_shop_popup(
                executor,
                ctx,
                node=getattr(modal_ctx, "node", None),
                board_ledger=visit_ledger,
                reason="开拓力不足",
            )
            _mark_visit(power)
            return ActionResult(
                success=True,
                action_type="special_train_shop_exit",
                message=f"列车商店开拓力不足(power={power})，弹窗专用关闭[{strategy}]退出(ok={ok_exit})",
            )

        price_kws = (modal_ctx.ui_keywords.get("train_shop") or {}).get("price_keywords") or _DEFAULT_PRICE_KEYWORDS
        winner_holder: Dict[str, Any] = {}
        extra_info = getattr(ctx, "extra_info", None) or {}
        modal_header = "".join(
            [
                str(extra_info.get("_special_header_ocr") or ""),
                str(extra_info.get("modal_title_text") or ""),
                str(modal_ctx.full_ocr_text or ""),
            ]
        )
        is_single_free_warp_modal = (
            len(modal_ctx.shop_cards) == 1
            and any(k in modal_header for k in ("开拓商店", "列车商店", "星穹列车"))
        )

        def _budget_reader(_c: PerceptionContext) -> BudgetSnapshot:
            return BudgetSnapshot(gold=effective_budget, metadata={"power": effective_budget})

        def _scanner(_c: PerceptionContext) -> Sequence[Dict[str, Any]]:
            affordable: List[Dict[str, Any]] = []
            for idx, (card, ocr_txt) in enumerate(modal_ctx.cards_with_ocr):
                clean = "".join(ocr_txt.split())
                if not clean:
                    continue
                matched_title = None
                matched_meta = None
                best_sim = 0.0
                for title, meta in by_title.items():
                    aliases = [title] + list((meta.get("aliases") or []) if isinstance(meta, dict) else [])
                    sim = max((fuzzy_match_score(str(a), clean) for a in aliases if str(a).strip()), default=0.0)
                    if sim >= 0.62 and sim > best_sim:
                        best_sim = sim
                        matched_title = title
                        matched_meta = meta if isinstance(meta, dict) else {"weight": float(meta), "price": 0}
                if matched_title is None or matched_meta is None:
                    continue
                cfg_price = int(matched_meta.get("price", 0) or 0)
                ocr_price = extract_dynamic_price_from_ocr(ocr_txt, price_keywords=price_kws)
                effective_price = ocr_price if ocr_price is not None else cfg_price
                weight = float(matched_meta.get("weight", 0.0) or 0.0)
                # 0 费用免费商品（如「星穹列车，跃迁！」）在 power==0 时也必须允许点击领取！
                if effective_price == 0 or (power is not None and effective_price <= effective_budget):
                    affordable.append({
                        "card": card,
                        "title": matched_title,
                        "price": effective_price,
                        "weight": weight,
                        "match_sim": round(best_sim, 3),
                        "idx": idx,
                        "x": det_center(card)[0],
                    })
            # 单张居中【开拓商店】弹窗（星穹列车，跃迁！ 0 开拓力）：若卡片底部小字 OCR 未扫出，直接点击唯一居中免费跃迁卡
            if not affordable and is_single_free_warp_modal and modal_ctx.cards_with_ocr:
                sole_card, _sole_txt = modal_ctx.cards_with_ocr[0]
                warp_meta = by_title.get("*星穹列车*") if isinstance(by_title.get("*星穹列车*"), dict) else {}
                affordable.append({
                    "card": sole_card,
                    "title": "*星穹列车*",
                    "price": 0,
                    "weight": float(warp_meta.get("weight", 120.0) or 120.0),
                    "match_sim": 1.0,
                    "idx": 0,
                    "x": det_center(sole_card)[0],
                })
            return affordable

        def _planner(
            _budget: BudgetSnapshot,
            candidates: Sequence[Dict[str, Any]],
            _c: PerceptionContext,
        ) -> Optional[Dict[str, Any]]:
            if not candidates:
                return {"stop": True, "reason": "no_affordable_items"}
            ranked = sorted(
                candidates,
                key=lambda x: (x["weight"], x["price"], -x["x"]),
                reverse=True,
            )
            winner = ranked[0]
            winner_holder["winner"] = winner
            return {
                "action_type": "buy_train_item",
                "target": winner["card"],
                "cost": int(winner["price"]),
                "continue_loop": False,
                "reason": winner["title"],
            }

        def _runner(plan: Dict[str, Any], cur_ctx: PerceptionContext, exe: ActionExecutor) -> bool:
            return bool(click_target(exe, plan.get("target"), ctx=cur_ctx))

        flow = BudgetPurchaseLoopFlow(
            budget_reader=_budget_reader,
            scanner=_scanner,
            planner=_planner,
            action_runner=_runner,
            max_iterations=1,
            stop_on_insufficient_budget=True,
            idle_action_type="special_train_shop_exit",
            done_action_type="special_train_shop_bought",
            failed_action_type="special_train_shop_click_failed",
        )
        res = flow.run_detailed(ctx, executor)
        if not res.success:
            winner = winner_holder.get("winner") or {}
            _mark_visit(power)
            return ActionResult(
                success=False,
                action_type="special_train_shop_click_failed",
                message=f"列车商店商品【{winner.get('title', '未知商品')}】点击失败",
            )
        if res.purchases_count <= 0:
            ok_exit, strategy = close_train_shop_popup(
                executor,
                ctx,
                node=getattr(modal_ctx, "node", None),
                board_ledger=visit_ledger,
                reason="无法购买可识别商品",
            )
            _mark_visit(power)
            return ActionResult(
                success=True,
                action_type="special_train_shop_exit",
                message=f"列车商店当前开拓力({power})无法购买任何可识别商品，弹窗专用关闭[{strategy}]退出(ok={ok_exit})",
            )
        winner = winner_holder["winner"]
        _mark_visit(power)
        return ActionResult(
            success=True,
            action_type="special_train_shop_bought",
            message=f"列车商店购买【{winner['title']}】(开拓力={power}, 定价={winner['price']}, 权重={winner['weight']})",
        )


__all__ = [
    "SHOP_SURFACE_REGULAR",
    "SHOP_SURFACE_TRAIN",
    "SHOP_SURFACE_UNKNOWN",
    "TrainShopHandler",
    "classify_shop_surface",
    "close_train_shop_popup",
    "extract_dynamic_price_from_ocr",
    "find_train_shop_close_button",
    "get_min_train_shop_item_price",
    "is_regular_hero_shop_with_hud",
    "is_train_shop_bond_active",
    "mark_train_shop_open_attempt",
    "read_trailblaze_power",
    "record_train_shop_visit",
    "reset_train_shop_close_streak",
    "should_proactively_open_train_shop",
]
