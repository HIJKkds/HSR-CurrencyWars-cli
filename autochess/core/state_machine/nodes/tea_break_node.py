# -*- coding: utf-8 -*-
"""
core/state_machine/nodes/tea_break_node.py - 幕间茶歇（幕后茶歇）状态处理节点

核心机制：
1. 判别特征（由 _scorer/state_rules.py 驱动）：
   - 画面左侧存在大比例奇遇伙伴立绘/图样 (is_large_left_partner: slot_partner 且 cx <= 0.55*W, bw >= 0.15*W 或 bh >= 0.25*H)；
   - 无棋盘核心槽位 (slot_front / slot_bench / btn_refresh / btn_buy_exp / num_pop / drop_mineral)；
   - 0 <= btn_battle <= 4（0=淡入动画帧，1=右下角「点击空白处继续」，2~3=「返回」+ 1~2 个增益选项）。
2. 状态内跨帧反应式两步执行：
   - 推进阶段（1 个 btn_battle）：直接点击推进对话；
   - 淡入动画帧（0 个 btn_battle）：先等待，连续达到阈值帧数后轻点右下角空白处防卡死；
   - 选择阶段（2~3 个 btn_battle）：
     * Frame 1：结合 data/tea_break_weights.json 与当前对局状态（GLOBAL_MATCH_STATE 的 hp/gold/stage/partner/主副羁绊）打分选优，点击选中该选项并记录 _pending_option；
     * Frame 2：优先点击检出的「确定/确认」按钮，否则直接点击已选选项方框内部右侧（x1 + confirm_x_ratio * w, cy）完成二次确认，选完后自然回到棋盘（绝不清空对局表）。
"""
from __future__ import annotations

import logging
import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from core.infra.action import ActionExecutor
from core.season.repository import get_data_repository
from core.state_machine._scorer.types import is_large_left_partner
from core.state_machine.base import ActionResult, BaseStateNode, StateID
from core.state_machine.context import PerceptionContext
from core.state_machine.nodes.shared_helpers import _reset_three_card_refresh_state
from core.state_machine.subtasks import (
    click_target,
    extract_detection_ocr_text,
    extract_slots_ocr_if_needed,
    get_ctx_resolution,
)

logger = logging.getLogger("StateNodes.TeaBreak")

_DEFAULT_RETURN_KEYWORDS: Tuple[str, ...] = ("返回", "离开", "不了", "算了", "跳过")
_DEFAULT_CONFIRM_KEYWORDS: Tuple[str, ...] = ("确定", "确认")
_DEFAULT_ADVANCE_KEYWORDS: Tuple[str, ...] = ("点击空白处继续", "点击继续", "空白处继续", "继续")
_PENDING_TTL_SEC: float = 10.0


def load_tea_break_config() -> Dict[str, Any]:
    """从 DataRepository 只读加载 data/tea_break_weights.json 并融合 ui_keywords.yaml 词典。"""
    repo = get_data_repository()
    cfg = repo.get_weights("tea_break") or {}
    if not isinstance(cfg, dict):
        cfg = {}
    kw_sec = repo.get_ui_keywords("tea_break")
    if not isinstance(kw_sec, dict):
        kw_sec = {}

    return_kws = tuple(
        str(k).strip()
        for k in (cfg.get("return_keywords") or kw_sec.get("return_keywords") or _DEFAULT_RETURN_KEYWORDS)
        if str(k).strip()
    )
    confirm_kws = tuple(
        str(k).strip()
        for k in (cfg.get("confirm_keywords") or kw_sec.get("confirm_keywords") or _DEFAULT_CONFIRM_KEYWORDS)
        if str(k).strip()
    )
    advance_kws = tuple(
        str(k).strip()
        for k in (cfg.get("advance_keywords") or kw_sec.get("advance_keywords") or _DEFAULT_ADVANCE_KEYWORDS)
        if str(k).strip()
    )
    confirm_x_ratio = float(cfg.get("confirm_x_ratio", 0.85) or 0.85)
    confirm_x_ratio = max(0.55, min(0.96, confirm_x_ratio))
    zero_btn_fallback = max(1, int(cfg.get("zero_btn_fallback_frames", 3) or 3))

    return {
        "confirm_x_ratio": confirm_x_ratio,
        "zero_btn_fallback_frames": zero_btn_fallback,
        "return_base_weight": float(cfg.get("return_base_weight", 10.0)),
        "default_option_weight": float(cfg.get("default_option_weight", 50.0)),
        "return_keywords": return_kws,
        "confirm_keywords": confirm_kws,
        "advance_keywords": advance_kws,
        "by_option": cfg.get("by_option") if isinstance(cfg.get("by_option"), dict) else {},
    }


def _resolve_match_snapshot(
    match_state: Optional[Any],
    board_ledger: Optional[Any],
    policy_engine: Optional[Any] = None,
) -> Dict[str, Any]:
    """提取当前对局动态上下文（hp / gold / stage / partner / active bonds）。"""
    hp: Optional[int] = None
    gold: Optional[int] = None
    stage: str = ""
    partner_name: str = ""
    active_bonds: set[str] = set()

    if match_state is not None:
        raw_hp = getattr(match_state, "hp", None)
        if raw_hp is not None:
            try:
                hp = int(raw_hp)
            except (TypeError, ValueError):
                pass
        raw_gold = getattr(match_state, "gold", None)
        if raw_gold is not None:
            try:
                gold = int(raw_gold)
            except (TypeError, ValueError):
                pass
        stage = str(getattr(match_state, "stage", "") or "").strip()
        partner_obj = getattr(match_state, "partner", None)
        if partner_obj is not None:
            partner_name = str(
                getattr(partner_obj, "name", None)
                or getattr(partner_obj, "partner_name", None)
                or (partner_obj.get("name") or partner_obj.get("partner_name") if isinstance(partner_obj, dict) else "")
                or ""
            ).strip()
        mb = str(getattr(match_state, "main_bond", "") or "").strip()
        if mb:
            active_bonds.add(mb)
        for sb in (getattr(match_state, "secondary_bonds", ()) or ()):
            sbs = str(sb or "").strip()
            if sbs:
                active_bonds.add(sbs)
        syn_map = getattr(match_state, "active_synergies", None)
        if isinstance(syn_map, dict):
            for bn, cnt in syn_map.items():
                if bn and (cnt is None or (isinstance(cnt, (int, float)) and cnt > 0)):
                    active_bonds.add(str(bn).strip())

    if board_ledger is not None:
        if gold is None:
            lg = getattr(board_ledger, "current_gold", None)
            if lg is not None:
                try:
                    gold = int(lg)
                except (TypeError, ValueError):
                    pass
        if hp is None:
            lh = getattr(board_ledger, "current_hp", getattr(board_ledger, "player_hp", None))
            if lh is not None:
                try:
                    hp = int(lh)
                except (TypeError, ValueError):
                    pass

    if policy_engine is not None:
        pmb = str(getattr(policy_engine, "main_bond", "") or "").strip()
        if pmb:
            active_bonds.add(pmb)
        for psb in (getattr(policy_engine, "secondary_bonds", ()) or ()):
            psbs = str(psb or "").strip()
            if psbs:
                active_bonds.add(psbs)

    return {
        "hp": hp,
        "gold": gold,
        "stage": stage,
        "partner_name": partner_name,
        "active_bonds": active_bonds,
    }


def score_tea_break_option(
    raw_text: str,
    config: Dict[str, Any],
    match_state: Optional[Any] = None,
    board_ledger: Optional[Any] = None,
    policy_engine: Optional[Any] = None,
) -> Tuple[float, str, bool, List[str]]:
    """
    结合数据文件与当前对局状态为幕间茶歇单个选项打分。

    Returns:
        (score, matched_title, is_return_option, reasons)
    """
    clean = "".join(str(raw_text or "").split())
    return_kws = config.get("return_keywords") or _DEFAULT_RETURN_KEYWORDS
    return_base = float(config.get("return_base_weight", 10.0))
    default_opt = float(config.get("default_option_weight", 50.0))

    if clean and any(kw in clean for kw in return_kws if kw):
        # 若选项文案极短或以返回词为核心（排除长描述中偶发包含“返回”字样的情况）
        if len(clean) <= 8 or any(clean == kw or clean.startswith(kw) for kw in return_kws if kw):
            return return_base, "返回", True, ["返回选项"]

    snap = _resolve_match_snapshot(match_state, board_ledger, policy_engine)
    stage = snap["stage"]
    plane_prefix = f"{stage.split('-')[0]}-" if "-" in stage else ""
    cur_partner = snap["partner_name"]
    hp = snap["hp"]
    gold = snap["gold"]
    active_bonds = snap["active_bonds"]

    by_option = config.get("by_option") or {}
    best_match: Optional[Tuple[int, str, Dict[str, Any]]] = None

    if clean and isinstance(by_option, dict):
        for title, entry in by_option.items():
            t = str(title or "").strip()
            if not t or t.startswith("TODO_") or not isinstance(entry, dict):
                continue
            req_partner = str(entry.get("partner") or "").strip()
            if req_partner and cur_partner and req_partner != cur_partner:
                continue

            aliases = [str(a).strip() for a in (entry.get("aliases") or []) if str(a).strip()]
            cands = [t] + aliases
            hit_len = 0
            for c in cands:
                cc = "".join(c.split())
                if not cc:
                    continue
                if cc == clean:
                    hit_len = max(hit_len, len(cc) + 100)
                elif cc in clean:
                    hit_len = max(hit_len, len(cc))
                elif len(clean) >= 2 and clean in cc:
                    hit_len = max(hit_len, len(clean))
            if hit_len > 0:
                if req_partner and cur_partner and req_partner == cur_partner:
                    hit_len += 20
                if best_match is None or hit_len > best_match[0]:
                    best_match = (hit_len, t, entry)

    if best_match is None:
        return default_opt, (clean or "未录入增益选项"), False, ["默认增益分"]

    _hit, matched_title, entry = best_match
    reasons: List[str] = [f"命中配置:{matched_title}"]

    score = float(entry.get("weight", default_opt))
    stage_weights = entry.get("stage_weights")
    if isinstance(stage_weights, dict):
        if stage and stage in stage_weights:
            score = float(stage_weights[stage])
            reasons.append(f"阶段({stage})={score:.1f}")
        elif plane_prefix and plane_prefix in stage_weights:
            score = float(stage_weights[plane_prefix])
            reasons.append(f"位面({plane_prefix})={score:.1f}")

    rules = entry.get("state_rules")
    if isinstance(rules, dict):
        low_hp_th = int(rules.get("low_hp_threshold", 0) or 0)
        low_hp_bonus = float(rules.get("low_hp_bonus", 0.0) or 0.0)
        if hp is not None and low_hp_th > 0 and low_hp_bonus != 0.0 and hp <= low_hp_th:
            score += low_hp_bonus
            reasons.append(f"低血({hp}<={low_hp_th}){low_hp_bonus:+.1f}")

        high_gold_th = int(rules.get("high_gold_threshold", 0) or 0)
        high_gold_bonus = float(rules.get("high_gold_bonus", 0.0) or 0.0)
        if gold is not None and high_gold_th > 0 and high_gold_bonus != 0.0 and gold >= high_gold_th:
            score += high_gold_bonus
            reasons.append(f"高金({gold}>={high_gold_th}){high_gold_bonus:+.1f}")

        low_gold_th = int(rules.get("low_gold_threshold", 0) or 0)
        low_gold_bonus = float(rules.get("low_gold_bonus", 0.0) or 0.0)
        if gold is not None and low_gold_th > 0 and low_gold_bonus != 0.0 and gold <= low_gold_th:
            score += low_gold_bonus
            reasons.append(f"低金({gold}<={low_gold_th}){low_gold_bonus:+.1f}")

        pref_bonds = [str(b).strip() for b in (rules.get("preferred_bonds") or []) if str(b).strip()]
        pref_bonus = float(rules.get("preferred_bond_bonus", 0.0) or 0.0)
        if pref_bonds and pref_bonus != 0.0 and active_bonds:
            hit_bonds = [b for b in pref_bonds if b in active_bonds]
            if hit_bonds:
                score += pref_bonus
                reasons.append(f"羁绊({','.join(hit_bonds)}){pref_bonus:+.1f}")

    return round(score, 2), matched_title, False, reasons


def _box_geometry(det: Dict[str, Any]) -> Tuple[float, float, float, float, float, float]:
    """返回 (x1, y1, x2, y2, cx, cy)。"""
    box = det.get("box")
    if isinstance(box, (list, tuple)) and len(box) >= 4:
        x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
        return x1, y1, x2, y2, (x1 + x2) * 0.5, (y1 + y2) * 0.5
    c = det.get("center") or (0.0, 0.0)
    cx = float(c[0]) if isinstance(c, (list, tuple)) and len(c) >= 1 else 0.0
    cy = float(c[1]) if isinstance(c, (list, tuple)) and len(c) >= 2 else 0.0
    return cx, cy, cx, cy, cx, cy


class TeaBreakStateNode(BaseStateNode):
    """幕间茶歇（幕后茶歇）节点：推进对话 + 跨帧反应式两步选项决策"""

    state_id = StateID.TEA_BREAK

    def __init__(
        self,
        policy_engine: Optional[Any] = None,
        board_ledger: Optional[Any] = None,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.policy_engine = policy_engine
        self.board_ledger = board_ledger
        self._pending_option: Optional[Dict[str, Any]] = None
        self._zero_btn_streak: int = 0

    def reset_runtime_state(self) -> None:
        """开新局或切出重置节点内部反应式缓存。"""
        self._pending_option = None
        self._zero_btn_streak = 0

    def _click_option_right_confirm(
        self,
        executor: ActionExecutor,
        det: Dict[str, Any],
        confirm_x_ratio: float,
        cap_w: Optional[int] = None,
        cap_h: Optional[int] = None,
    ) -> bool:
        """点击选项方框内部右侧区域（用于触发展开后的「确定」按钮）。"""
        x1, y1, x2, y2, cx, cy = _box_geometry(det)
        bw = x2 - x1
        if bw > 4.0:
            tx = int(round(x1 + bw * confirm_x_ratio))
            ty = int(round(cy))
        else:
            tx, ty = int(round(cx)), int(round(cy))
        if tx <= 0 and ty <= 0:
            return False
        try:
            res = executor.click(tx, ty, is_capture_coords=True, cap_w=cap_w, cap_h=cap_h)
        except TypeError:
            res = executor.click(tx, ty)
        if isinstance(res, dict) and res.get("skipped"):
            return False
        return True

    def _find_matching_pending_box(
        self,
        btns: Sequence[Dict[str, Any]],
        pending: Dict[str, Any],
        sh: float,
    ) -> Optional[Dict[str, Any]]:
        p_cx, p_cy = pending.get("center", (0.0, 0.0))
        p_title = str(pending.get("matched_title") or "")
        p_clean = str(pending.get("clean_text") or "")
        max_dist = max(90.0, sh * 0.10)

        best_by_pos: Optional[Tuple[float, Dict[str, Any]]] = None
        for b in btns:
            _x1, _y1, _x2, _y2, cx, cy = _box_geometry(b)
            dist = math.hypot(cx - p_cx, cy - p_cy)
            if dist <= max_dist:
                if best_by_pos is None or dist < best_by_pos[0]:
                    best_by_pos = (dist, b)
        if best_by_pos is not None:
            return best_by_pos[1]

        if p_clean or p_title:
            for b in btns:
                txt = "".join(extract_detection_ocr_text(b).split())
                if not txt:
                    continue
                if (p_clean and p_clean in txt) or (p_title and p_title in txt):
                    return b
        return None

    def step(self, ctx: PerceptionContext, executor: ActionExecutor) -> ActionResult:
        _reset_three_card_refresh_state(self)
        cfg = load_tea_break_config()
        sw, sh = get_ctx_resolution(ctx)

        # 被动同步全局对局临时表（如伙伴信息/血量/阶段），绝不清表
        try:
            from core.state_machine.match_state import GLOBAL_MATCH_STATE
        except Exception:
            GLOBAL_MATCH_STATE = None

        if GLOBAL_MATCH_STATE is not None:
            extra = getattr(ctx, "extra_info", None)
            already_updated = isinstance(extra, dict) and extra.get("_ms_updated_frame_id") == id(ctx)
            if not already_updated:
                try:
                    GLOBAL_MATCH_STATE.update_from_perception(ctx)
                    if isinstance(extra, dict):
                        extra["_ms_updated_frame_id"] = id(ctx)
                except Exception:
                    pass

        dets = getattr(ctx, "detections", []) or []
        btns = [d for d in dets if d.get("class_name") in ("btn_battle", "btn_confirm")]
        btns.sort(key=lambda d: (_box_geometry(d)[5], _box_geometry(d)[4]))

        # 0. 无按钮过渡/淡入动画帧：先等待，连续 N 帧无按钮则轻点右下角空白处防卡死
        if not btns:
            self._zero_btn_streak += 1
            threshold = int(cfg.get("zero_btn_fallback_frames", 3))
            if self._zero_btn_streak >= threshold:
                self._zero_btn_streak = 0
                fx, fy = int(round(sw * 0.85)), int(round(sh * 0.88))
                try:
                    executor.click(fx, fy, is_capture_coords=True, cap_w=sw, cap_h=sh)
                except TypeError:
                    executor.click(fx, fy)
                logger.info("【幕间茶歇】连续 %d 帧无按钮，兜底轻点右下角空白处 (%d, %d) 推进对话", threshold, fx, fy)
                return ActionResult(
                    success=True,
                    action_type="tea_break_fallback_advance",
                    message=f"连续{threshold}帧无按钮，轻点右下角空白处推进",
                )
            return ActionResult(
                success=True,
                action_type="tea_break_wait",
                message=f"幕间茶歇等待按钮出现 ({self._zero_btn_streak}/{threshold})",
            )

        self._zero_btn_streak = 0
        extract_slots_ocr_if_needed(btns, ctx)

        confirm_kws = cfg.get("confirm_keywords") or _DEFAULT_CONFIRM_KEYWORDS
        confirm_x_ratio = float(cfg.get("confirm_x_ratio", 0.85))
        now = time.monotonic()

        # 1. 跨帧反应式第二步：检查是否存在上一帧刚点选中的待确认选项
        if self._pending_option is not None:
            if (now - float(self._pending_option.get("ts", 0.0))) > _PENDING_TTL_SEC:
                self._pending_option = None

        if self._pending_option is not None:
            pending = self._pending_option
            p_cx, p_cy = pending.get("center", (0.0, 0.0))
            p_x1, _p_y1, p_x2, _p_y2 = pending.get("box", (0.0, 0.0, 0.0, 0.0))
            p_w = max(1.0, p_x2 - p_x1)

            # 1a. 优先查找 OCR 明确命中「确定/确认」的按钮
            confirm_cands: List[Tuple[float, Dict[str, Any]]] = []
            for b in btns:
                b_txt = "".join(extract_detection_ocr_text(b).split())
                if b_txt and any(kw in b_txt for kw in confirm_kws if kw):
                    bx1, by1, bx2, by2, bcx, bcy = _box_geometry(b)
                    dist = math.hypot(bcx - p_cx, bcy - p_cy)
                    confirm_cands.append((dist, b))
            if confirm_cands:
                confirm_cands.sort(key=lambda pair: pair[0])
                c_btn = confirm_cands[0][1]
                bx1, _by1, bx2, _by2, _bcx, _bcy = _box_geometry(c_btn)
                bw = bx2 - bx1
                # 若命中的是窄确认子按钮则点中心；若是整个宽选项框（含右侧确定文字）则点其内部右侧
                if bw > 0 and bw >= p_w * 0.65 and bw >= sw * 0.20:
                    ok = self._click_option_right_confirm(executor, c_btn, confirm_x_ratio, cap_w=sw, cap_h=sh)
                else:
                    ok = click_target(executor, c_btn, ctx=ctx)
                self._pending_option = None
                return ActionResult(
                    success=ok,
                    action_type="tea_break_confirm_option",
                    message=f"幕间茶歇二次确认选项【{pending.get('matched_title', '')}】",
                )

            # 1b. 若仍在多选项界面且原选项框还在，直接兜底点击该选项框内部右侧确认（防 OCR 漏扫小字）
            if len(btns) >= 2:
                same_box = self._find_matching_pending_box(btns, pending, sh)
                if same_box is not None:
                    ok = self._click_option_right_confirm(executor, same_box, confirm_x_ratio, cap_w=sw, cap_h=sh)
                    self._pending_option = None
                    return ActionResult(
                        success=ok,
                        action_type="tea_break_confirm_option",
                        message=f"幕间茶歇按右侧坐标兜底确认【{pending.get('matched_title', '')}】",
                    )

            # 1c. 否则说明画面已切回单按钮推进阶段，清除挂起缓存继续走推进逻辑
            self._pending_option = None

        # 2. 推进阶段（单 btn_battle：右下角「点击空白处继续」）
        if len(btns) == 1:
            target = btns[0]
            ok = click_target(executor, target, ctx=ctx)
            txt = "".join(extract_detection_ocr_text(target).split())
            return ActionResult(
                success=ok,
                action_type="tea_break_advance",
                message=f"幕间茶歇推进对话（{txt or '点击空白处继续'}）",
            )

        # 3. 选择阶段（2~4 个 btn_battle：「返回」+ 1~2 个增益选项；无全量文本时直接选较上方的非返回 btn_battle）
        scored_options: List[Tuple[int, float, float, Dict[str, Any], str, bool, List[str], str]] = []
        for idx, b in enumerate(btns):
            raw_txt = extract_detection_ocr_text(b)
            clean_txt = "".join(raw_txt.split())
            score, matched_title, is_ret, reasons = score_tea_break_option(
                raw_txt,
                cfg,
                match_state=GLOBAL_MATCH_STATE,
                board_ledger=self.board_ledger,
                policy_engine=self.policy_engine,
            )
            _x1, _y1, _x2, _y2, _cx, cy = _box_geometry(b)
            # 优先非返回选项，再按配置分，同分/未录入时直接取最靠上的 btn_battle（-cy 最大）
            scored_options.append((0 if is_ret else 1, score, -cy, b, matched_title, is_ret, reasons, clean_txt))

        scored_options.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
        _non_ret, best_score, _neg_cy, best_btn, best_title, best_is_ret, best_reasons, best_clean = scored_options[0]

        ok = click_target(executor, best_btn, ctx=ctx)
        if ok:
            bx1, by1, bx2, by2, bcx, bcy = _box_geometry(best_btn)
            self._pending_option = {
                "box": (bx1, by1, bx2, by2),
                "center": (bcx, bcy),
                "matched_title": best_title,
                "clean_text": best_clean,
                "is_return": best_is_ret,
                "ts": now,
            }
            logger.info(
                "【幕间茶歇】第1步选中选项【%s】(score=%.1f, %s)，待下帧点击框内右侧确认",
                best_title,
                best_score,
                ", ".join(best_reasons),
            )
        return ActionResult(
            success=ok,
            action_type="tea_break_select_option",
            message=f"幕间茶歇选中选项【{best_title}】(分={best_score:.1f})，等待下帧确认",
        )


__all__ = [
    "TeaBreakStateNode",
    "is_large_left_partner",
    "load_tea_break_config",
    "score_tea_break_option",
]
