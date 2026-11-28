# -*- coding: utf-8 -*-
"""
core/state_machine/nodes/boss_preview_node.py - 位面首领预览状态节点 (StateID.BOSS_PREVIEW)

负责识别 1~3 张高瘦首领预览卡框（源自实机模板 bossck.png 334x783），
解析各位面首领名称并写入 GLOBAL_MATCH_STATE.set_match_bosses(...)，
同时在开局入口或上一局已结束时执行全链路清表。
"""
from __future__ import annotations

import difflib
import logging
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from core.infra.action import ActionExecutor
from core.season.repository import get_data_repository
from core.state_machine._scorer.types import is_boss_preview_card
from core.state_machine.base import ActionResult, BaseStateNode, StateID
from core.state_machine.context import PerceptionContext
from core.state_machine.nodes.combat_node import reset_match_pipeline
from core.state_machine.nodes.shared_helpers import (
    _card_left_axis,
    _extract_slot_ocr_if_needed,
    _get_card_ocr_text,
)
from core.state_machine.subtasks import (
    click_target,
    extract_detection_ocr_text,
    find_confirm_target,
    get_ctx_resolution,
    is_btn_battle_in_action,
)

logger = logging.getLogger("StateNodes.BossPreview")

_NORM_BOSS_RE = re.compile(r"[\s·•・\.\-_:：,，!！\?？\[\]【】()（）「」『』]+")
_DEFAULT_START_KEYWORDS = (
    "开始博弈",
    "进入货币战争",
    "标准博弈",
    "超频博弈",
    "开始游戏",
    "开启对局",
    "进入对局",
)
_DEFAULT_ADVANCE_KEYWORDS = (
    "下一步",
    "继续",
    "确认",
    "确定",
    "进入",
)
_EXTRA_FACTION_BOSS_MAP: Dict[str, str] = {
    "赤月狩猎集团": "步离战首•呼雷",
}


def _normalize_boss_text(text: str) -> str:
    return _NORM_BOSS_RE.sub("", str(text or "")).strip().lower()


def _resolve_boss_name(raw_text: str, competitors: Sequence[Dict[str, Any]]) -> Optional[str]:
    """根据 bwiki_bosses.json 的 competitors(boss_names / group_name) 解析首领名，未命中则保留清洗后原文本。"""
    cleaned_display = " ".join(str(raw_text or "").split()).strip()
    if not cleaned_display:
        return None

    norm_ocr = _normalize_boss_text(cleaned_display)
    if not norm_ocr:
        return None

    # Pass 1: 直接匹配完整 boss_names
    for comp in competitors:
        if not isinstance(comp, dict):
            continue
        for bname in comp.get("boss_names") or ():
            bs = str(bname or "").strip()
            nb = _normalize_boss_text(bs)
            if nb and nb in norm_ocr:
                return bs

    # Pass 2: 匹配带前缀称号首领的核心短名（如「星核猎手」萨姆 -> 萨姆，云骑骁卫•彦卿 -> 彦卿）
    for comp in competitors:
        if not isinstance(comp, dict):
            continue
        for bname in comp.get("boss_names") or ():
            bs = str(bname or "").strip()
            parts = re.split(r"[•·」』\s]+", bs)
            short = parts[-1].strip() if parts else ""
            ns = _normalize_boss_text(short)
            if len(ns) >= 2 and ns in norm_ocr:
                return bs

    # Pass 3: 匹配竞争对手集团名 group_name，映射到其首位首领名（含补充集团映射如赤月狩猎集团->呼雷）
    for extra_g, extra_b in _EXTRA_FACTION_BOSS_MAP.items():
        if _normalize_boss_text(extra_g) in norm_ocr:
            return extra_b
    for comp in competitors:
        if not isinstance(comp, dict):
            continue
        gname = str(comp.get("group_name") or "").strip()
        ng = _normalize_boss_text(gname)
        if ng and ng in norm_ocr:
            bnames = [str(x).strip() for x in (comp.get("boss_names") or ()) if str(x).strip()]
            return bnames[0] if bnames else gname

    # Pass 4: 模糊查表容错（抵御 OCR 单字/多字误识，如「可可莉亚」->「可可利亚」、「史瓦梦」->「史瓦罗」）
    best_fuzzy_boss: Optional[str] = None
    best_fuzzy_score: float = 0.0
    # 将 OCR 文本按行/空白拆分为片段进行滑窗模糊比对，同时比对整串
    segments = [s for s in re.split(r"[\r\n\t /|]+", cleaned_display) if s.strip()]
    norm_segments = [_normalize_boss_text(seg) for seg in segments if _normalize_boss_text(seg)]
    if norm_ocr not in norm_segments:
        norm_segments.append(norm_ocr)

    for comp in competitors:
        if not isinstance(comp, dict):
            continue
        bnames = [str(x).strip() for x in (comp.get("boss_names") or ()) if str(x).strip()]
        primary_boss = bnames[0] if bnames else str(comp.get("group_name") or "").strip()
        if not primary_boss:
            continue
        cand_keys: List[Tuple[str, str]] = []
        for bs in bnames:
            nb = _normalize_boss_text(bs)
            if len(nb) >= 2:
                cand_keys.append((nb, bs))
            parts = re.split(r"[•·」』\s]+", bs)
            short = parts[-1].strip() if parts else ""
            ns = _normalize_boss_text(short)
            if len(ns) >= 2 and ns != nb:
                cand_keys.append((ns, bs))
        gname = str(comp.get("group_name") or "").strip()
        ng = _normalize_boss_text(gname)
        if len(ng) >= 2:
            cand_keys.append((ng, primary_boss))

        for key_norm, canonical_boss in cand_keys:
            klen = len(key_norm)
            for seg in norm_segments:
                if not seg:
                    continue
                if len(seg) <= klen + 4:
                    ratio = difflib.SequenceMatcher(None, key_norm, seg).ratio()
                else:
                    # 长 OCR 文本中按等长滑窗求最佳局部相似度
                    ratio = 0.0
                    win = klen
                    for i in range(0, len(seg) - win + 1):
                        r = difflib.SequenceMatcher(None, key_norm, seg[i : i + win]).ratio()
                        if r > ratio:
                            ratio = r
                if ratio >= 0.66 and ratio > best_fuzzy_score:
                    best_fuzzy_score = ratio
                    best_fuzzy_boss = canonical_boss

    if best_fuzzy_boss:
        return best_fuzzy_boss

    return cleaned_display


def extract_match_bosses_from_ctx(ctx: Any) -> List[Optional[str]]:
    """从任意含首领预览卡的 PerceptionContext 中 OCR 查表提取 1~3 个位面首领名。"""
    if ctx is None:
        return []
    dets = getattr(ctx, "detections", None) or []
    if not dets:
        return []
    cap_w, cap_h = get_ctx_resolution(ctx)
    eff_w = float(cap_w or 1920)
    eff_h = float(cap_h or 1080)
    raw_boss_cards = [d for d in dets if is_boss_preview_card(d, eff_w, eff_h)]
    if not raw_boss_cards:
        return []
    boss_cards = _dedup_boss_cards(raw_boss_cards)[:3]
    try:
        _extract_slot_ocr_if_needed(boss_cards, ctx, force_full_det=True)
    except TypeError:
        _extract_slot_ocr_if_needed(boss_cards, ctx)
    repo = get_data_repository()
    boss_db = repo.get_json("bwiki_bosses.json", default={})
    competitors = boss_db.get("competitors", []) if isinstance(boss_db, dict) else []
    resolved: List[Optional[str]] = []
    for card in boss_cards:
        raw_txt = _get_card_ocr_text(card, ctx)
        resolved.append(_resolve_boss_name(raw_txt, competitors))
    return resolved


def _dedup_boss_cards(cards: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """对重叠的同一首领卡框按水平中心去重并按从左到右排序。"""
    sorted_cards = sorted(cards, key=_card_left_axis)
    unique: List[Dict[str, Any]] = []
    for c in sorted_cards:
        cx = _card_left_axis(c)
        if any(abs(cx - _card_left_axis(u)) < 40.0 for u in unique):
            continue
        unique.append(c)
    return unique


class BossPreviewStateNode(BaseStateNode):
    """状态 10：位面首领预览状态节点 (StateID.BOSS_PREVIEW)"""

    state_id = StateID.BOSS_PREVIEW

    def __init__(
        self,
        policy_engine: Optional[Any] = None,
        board_ledger: Optional[Any] = None,
        equipment_mgr: Optional[Any] = None,
        refresh_tracker: Optional[Any] = None,
        supply_node: Optional[Any] = None,
        state_machine: Optional[Any] = None,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.policy_engine = policy_engine
        self.board_ledger = board_ledger
        self.equipment_mgr = equipment_mgr
        self.refresh_tracker = refresh_tracker
        self.supply_node = supply_node
        self.state_machine = state_machine

    def step(self, ctx: PerceptionContext, executor: ActionExecutor) -> ActionResult:
        dets = getattr(ctx, "detections", []) or []
        extra = getattr(ctx, "extra_info", None) or {}
        cap_w, cap_h = get_ctx_resolution(ctx)
        eff_w = float(cap_w or 1920)
        eff_h = float(cap_h or 1080)

        repo = get_data_repository()
        lobby_kw = repo.get_ui_keywords("lobby")
        start_kws = tuple(lobby_kw.get("start_game_keywords") or _DEFAULT_START_KEYWORDS)

        battle_btns = [d for d in dets if d.get("class_name") == "btn_battle"]
        matched_start_btn: Optional[Dict[str, Any]] = None
        matched_advance_btn: Optional[Dict[str, Any]] = None
        for btn in battle_btns:
            btxt = "".join(str(extract_detection_ocr_text(btn, ctx) or "").split())
            if btxt and any(kw and kw in btxt for kw in start_kws):
                matched_start_btn = btn
                break
            if btxt and matched_advance_btn is None and any(kw and kw in btxt for kw in _DEFAULT_ADVANCE_KEYWORDS):
                matched_advance_btn = btn

        from core.state_machine.match_state import GLOBAL_MATCH_STATE

        should_reset = bool(
            getattr(GLOBAL_MATCH_STATE, "is_match_ended", False)
            or matched_start_btn is not None
            or extra.get("is_lobby_screen")
            or extra.get("is_match_start_screen")
        )
        if should_reset:
            reset_match_pipeline(
                "boss_preview_start" if matched_start_btn is not None else "boss_preview_new_match",
                board_ledger=self.board_ledger,
                policy_engine=self.policy_engine,
                equipment_mgr=self.equipment_mgr,
                supply_node=self.supply_node,
                refresh_tracker=self.refresh_tracker,
                state_machine=self.state_machine,
            )

        raw_boss_cards = [d for d in dets if is_boss_preview_card(d, eff_w, eff_h)]
        boss_cards = _dedup_boss_cards(raw_boss_cards)[:3]
        if boss_cards:
            try:
                _extract_slot_ocr_if_needed(boss_cards, ctx, force_full_det=True)
            except TypeError:
                _extract_slot_ocr_if_needed(boss_cards, ctx)

        # 顺手同步右侧「本局奇遇」伙伴名称（如 汪汪丹/杨叔）
        for pdet in dets:
            if pdet.get("class_name") == "slot_partner":
                ptxt = str(extract_detection_ocr_text(pdet, ctx) or "").strip()
                if ptxt and hasattr(GLOBAL_MATCH_STATE, "resolve_and_set_partner_from_text"):
                    try:
                        GLOBAL_MATCH_STATE.resolve_and_set_partner_from_text(ptxt)
                    except Exception:
                        pass
                break

        boss_db = repo.get_json("bwiki_bosses.json", default={})
        competitors = boss_db.get("competitors", []) if isinstance(boss_db, dict) else []

        resolved_bosses: List[Optional[str]] = []
        for card in boss_cards:
            raw_txt = _get_card_ocr_text(card, ctx)
            resolved_bosses.append(_resolve_boss_name(raw_txt, competitors))

        # 注：enemy_affixes（敌方词缀）预留待未来视觉模型支持解析后写入 GLOBAL_MATCH_STATE.set_enemy_affixes(...)
        if hasattr(GLOBAL_MATCH_STATE, "set_match_bosses"):
            GLOBAL_MATCH_STATE.set_match_bosses(resolved_bosses)
        else:
            padded = tuple((list(resolved_bosses) + [None, None, None])[:3])
            try:
                GLOBAL_MATCH_STATE.match_bosses = padded
            except Exception:
                pass

        target_btn = matched_start_btn or matched_advance_btn or find_confirm_target(ctx) or (battle_btns[0] if battle_btns else None)
        if target_btn is not None:
            if is_btn_battle_in_action(target_btn, ctx):
                return ActionResult(
                    success=True,
                    action_type="boss_preview_idle",
                    message="首领预览界面按钮处于行动中，保持等待",
                )
            if not click_target(executor, target_btn, ctx=ctx):
                return ActionResult(
                    success=False,
                    action_type="boss_preview_click_failed",
                    message="首领预览推进按钮坐标无效或点击失败",
                )
            boss_summary = " / ".join(b or "未知首领" for b in resolved_bosses) or "无"
            return ActionResult(
                success=True,
                action_type="boss_preview_confirmed",
                message=f"已记录位面首领 [{boss_summary}] 并点击推进",
            )

        # 未检出按钮时兜底点击底部居中安全继续位置
        cx = int(0.5 * eff_w)
        cy = int(0.88 * eff_h)
        fallback_target = {
            "center": (cx, cy),
            "box": [int(0.45 * eff_w), int(0.85 * eff_h), int(0.55 * eff_w), int(0.91 * eff_h)],
        }
        if not click_target(executor, fallback_target, ctx=ctx):
            return ActionResult(
                success=False,
                action_type="boss_preview_click_failed",
                message="首领预览底部兜底坐标点击失败",
            )
        boss_summary = " / ".join(b or "未知首领" for b in resolved_bosses) or "无"
        return ActionResult(
            success=True,
            action_type="boss_preview_confirmed",
            message=f"已记录位面首领 [{boss_summary}] 并点击底部居中继续",
        )


__all__ = [
    "is_boss_preview_card",
    "extract_match_bosses_from_ctx",
    "_resolve_boss_name",
    "BossPreviewStateNode",
]
