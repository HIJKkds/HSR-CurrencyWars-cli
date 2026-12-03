# -*- coding: utf-8 -*-
"""
core/state_machine/nodes/tea_break_node.py - 幕间茶歇（幕后茶歇）状态处理节点

核心机制：
1. 判别特征（由 _scorer/state_rules.py 驱动）：
   - 画面左侧存在大比例奇遇伙伴立绘/图样 (is_large_left_partner: slot_partner 且 cx <= 0.55*W, bw >= 0.15*W 或 bh >= 0.25*H)；
   - 无棋盘核心槽位 (slot_front / slot_bench / btn_refresh / btn_buy_exp / num_pop / drop_mineral)；
   - 0 <= btn_battle <= 6（0=淡入动画帧，1=右下角「点击空白处继续」，2~3=「返回」+ 1~2 个增益选项，
     点选后展开的「确定/确认」按钮也常被归为 btn_battle，故上限放宽到 6）。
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


def _box_overlap_ratio(
    a: Sequence[float],
    b: Sequence[float],
) -> float:
    """两框交集面积 / 较小框面积（对「大框包小框」的重合场景比 IoU 更稳健）。"""
    if len(a) < 4 or len(b) < 4:
        return 0.0
    ix1, iy1 = max(float(a[0]), float(b[0])), max(float(a[1]), float(b[1]))
    ix2, iy2 = min(float(a[2]), float(b[2])), min(float(a[3]), float(b[3]))
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    if iw <= 0.0 or ih <= 0.0:
        return 0.0
    inter = iw * ih
    area_a = max(1.0, (float(a[2]) - float(a[0])) * (float(a[3]) - float(a[1])))
    area_b = max(1.0, (float(b[2]) - float(b[0])) * (float(b[3]) - float(b[1])))
    return inter / min(area_a, area_b)

logger = logging.getLogger("StateNodes.TeaBreak")

_DEFAULT_RETURN_KEYWORDS: Tuple[str, ...] = ("返回", "离开", "不了", "算了", "跳过")
_DEFAULT_CONFIRM_KEYWORDS: Tuple[str, ...] = ("确定", "确认")
_DEFAULT_ADVANCE_KEYWORDS: Tuple[str, ...] = ("点击空白处继续", "点击继续", "空白处继续", "继续")
_PENDING_TTL_SEC: float = 10.0
# 「确定/确认」按钮固定锚点兜底（屏幕相对比例）：右下角主锚点 + 底部居中次锚点。
# 仅在 OCR 与选项框右侧坐标都无法命中时轮换使用，绝不因标注框重合/漏检而原地重选选项。
_DEFAULT_CONFIRM_ANCHOR_RATIOS: Tuple[Tuple[float, float], ...] = (
    (0.845, 0.905),
    (0.500, 0.955),
)
# 确认词兜底扫描：只接受「按钮尺寸 + 短文本」的框，避免把长描述里的「确定」字样当成按钮
_CONFIRM_MAX_TEXT_CHARS: int = 8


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

    anchors: List[Tuple[float, float]] = []
    raw_anchors = cfg.get("confirm_anchor_ratios") or kw_sec.get("confirm_anchor_ratios")
    if isinstance(raw_anchors, (list, tuple)):
        for pair in raw_anchors:
            if not isinstance(pair, (list, tuple)) or len(pair) < 2:
                continue
            try:
                ax, ay = float(pair[0]), float(pair[1])
            except (TypeError, ValueError):
                continue
            anchors.append((max(0.05, min(0.98, ax)), max(0.05, min(0.98, ay))))
    if not anchors:
        anchors = list(_DEFAULT_CONFIRM_ANCHOR_RATIOS)

    return {
        "confirm_x_ratio": confirm_x_ratio,
        "confirm_anchor_ratios": anchors,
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
        self._last_confirmed_option: Optional[Dict[str, Any]] = None
        self._zero_btn_streak: int = 0
        self._confirm_anchor_idx: int = 0

    def reset_runtime_state(self) -> None:
        """开新局或切出重置节点内部反应式缓存。"""
        self._pending_option = None
        self._last_confirmed_option = None
        self._zero_btn_streak = 0
        self._confirm_anchor_idx = 0

    def _click_option_right_confirm(
        self,
        executor: ActionExecutor,
        det: Dict[str, Any],
        confirm_x_ratio: float,
        cap_w: Optional[int] = None,
        cap_h: Optional[int] = None,
        confirm_y_ratio: float = 0.50,
    ) -> bool:
        """点击选项方框内部右侧区域（用于触发展开后的「确定」按钮）。"""
        x1, y1, x2, y2, cx, cy = _box_geometry(det)
        bw = x2 - x1
        bh = y2 - y1
        if bw > 4.0:
            tx = int(round(x1 + bw * confirm_x_ratio))
            ty = int(round(y1 + bh * confirm_y_ratio)) if bh > 4.0 else int(round(cy))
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

    def _find_confirm_in_ocr_tokens(
        self,
        ctx: PerceptionContext,
        confirm_keywords: Sequence[str],
        sw: float,
        sh: float,
        *,
        pending: Optional[Dict[str, Any]] = None,
        within_box: Optional[Sequence[float]] = None,
    ) -> Optional[Dict[str, Any]]:
        """在整帧 OCR token 中精确定位短文本「确定/确认」按钮像素坐标。

        解决 YOLO 未单独框出「确定/确认」小按钮、或把整个宽选项条合成一框导致盲猜右侧偏移点偏的问题。
        """
        tokens = list(getattr(ctx, "ocr_tokens", None) or ())
        if not tokens:
            tokens = list(getattr(ctx, "ocr_results", None) or ())
        if not tokens:
            return None

        p_ref_x, p_ref_y = sw * 0.85, sh * 0.85
        if isinstance(pending, dict):
            px1, py1, px2, py2 = pending.get("box", (0.0, 0.0, 0.0, 0.0))
            if px2 > px1 and py2 > py1:
                p_ref_x = float(px2)
                p_ref_y = (float(py1) + float(py2)) * 0.5
            else:
                pc = pending.get("center", (0.0, 0.0))
                if pc and (pc[0] or pc[1]):
                    p_ref_x, p_ref_y = float(pc[0]), float(pc[1])

        wb = tuple(float(v) for v in within_box[:4]) if (within_box and len(within_box) >= 4) else None
        cands: List[Tuple[int, float, Dict[str, Any]]] = []
        for tok in tokens:
            if not isinstance(tok, dict):
                continue
            raw_txt = str(tok.get("text") or tok.get("raw_text") or "")
            txt = "".join(raw_txt.split())
            if not txt or len(txt) > _CONFIRM_MAX_TEXT_CHARS:
                continue
            if not any(kw and kw in txt for kw in confirm_keywords):
                continue
            x1, y1, x2, y2, cx, cy = _box_geometry(tok)
            if cx <= 0.0 and cy <= 0.0:
                continue
            if wb is not None:
                if not (wb[0] - 12.0 <= cx <= wb[2] + 12.0 and wb[1] - 12.0 <= cy <= wb[3] + 12.0):
                    continue
            else:
                # 排除左侧大立绘区域与顶栏标题误命中
                if cx < float(sw) * 0.40 and cy < float(sh) * 0.45:
                    continue
            exact_prio = 0 if txt in ("确定", "确认", "确认选择") else 1
            dist = math.hypot(cx - p_ref_x, cy - p_ref_y)
            target_det = {
                "box": [x1, y1, x2, y2] if (x2 > x1 and y2 > y1) else [cx - 24, cy - 16, cx + 24, cy + 16],
                "center": (int(round(cx)), int(round(cy))),
                "ocr_text": txt,
            }
            cands.append((exact_prio, dist, target_det))
        if not cands:
            return None
        cands.sort(key=lambda item: (item[0], item[1]))
        return cands[0][2]

    @staticmethod
    def _is_standalone_confirm_btn(
        btn: Dict[str, Any],
        confirm_keywords: Sequence[str],
        return_keywords: Sequence[str],
        sw: float,
    ) -> bool:
        """判断检出按钮是否为独立的「确定/确认」按钮（而非包含长描述的选项卡片）。"""
        txt = "".join(str(extract_detection_ocr_text(btn) or "").split())
        if not txt or len(txt) > _CONFIRM_MAX_TEXT_CHARS:
            return False
        if any(kw and kw in txt for kw in return_keywords):
            return False
        if not any(kw and kw in txt for kw in confirm_keywords):
            return False
        x1, _y1, x2, _y2, _cx, _cy = _box_geometry(btn)
        bw = x2 - x1
        # 纯「确定/确认/确认选择」短文案，或非超宽卡片按钮，均视作独立确认键
        if txt in ("确定", "确认", "确认选择"):
            return True
        return bw <= 0.0 or bw < float(sw) * 0.25

    def _click_confirm_anchor(
        self,
        executor: ActionExecutor,
        cfg: Dict[str, Any],
        sw: float,
        sh: float,
    ) -> bool:
        """按「确定/确认」固定锚点兜底点击（右下角优先，轮换次锚点）。

        用于 OCR 与选项框坐标都无法定位确认键的极端帧（标注框重合/确认键漏检），
        保证点选选项后一定有可落地的二次确认点击，绝不原地反复重选选项。
        """
        anchors = cfg.get("confirm_anchor_ratios") or _DEFAULT_CONFIRM_ANCHOR_RATIOS
        if not anchors:
            return False
        idx = int(getattr(self, "_confirm_anchor_idx", 0) or 0) % len(anchors)
        ax, ay = anchors[idx]
        self._confirm_anchor_idx = idx + 1
        tx = int(round(float(sw) * float(ax)))
        ty = int(round(float(sh) * float(ay)))
        if tx <= 0 or ty <= 0:
            return False
        try:
            res = executor.click(tx, ty, is_capture_coords=True, cap_w=int(sw), cap_h=int(sh))
        except TypeError:
            res = executor.click(tx, ty)
        if isinstance(res, dict) and res.get("skipped"):
            return False
        logger.info("【幕间茶歇】按确认锚点(%d, %d)兜底点击确定按钮", tx, ty)
        return True

    def _find_confirm_by_text_fallback(
        self,
        dets: Sequence[Dict[str, Any]],
        btns: Sequence[Dict[str, Any]],
        pending: Dict[str, Any],
        confirm_keywords: Sequence[str],
        sw: float,
        sh: float,
    ) -> List[Tuple[float, Dict[str, Any]]]:
        """确认键类别被误标（非 btn_battle/btn_confirm）时的短文本兜底扫描。

        仅接受位于画面下半区/已选选项框附近、尺寸像按钮、文本 <= 8 字且命中确认词的检出框，
        避免把长描述文本里的「确定」字样当成按钮点击。
        """
        btn_ids = {id(b) for b in btns}
        p_cx, p_cy = pending.get("center", (0.0, 0.0))
        max_dist = max(160.0, float(sh) * 0.18)
        found: List[Tuple[float, Dict[str, Any]]] = []
        for d in dets:
            if not isinstance(d, dict) or id(d) in btn_ids:
                continue
            txt = "".join(str(extract_detection_ocr_text(d) or "").split())
            if not txt or len(txt) > _CONFIRM_MAX_TEXT_CHARS:
                continue
            if not any(kw and kw in txt for kw in confirm_keywords):
                continue
            x1, y1, x2, y2, cx, cy = _box_geometry(d)
            if (x2 - x1) <= 0 or (y2 - y1) <= 0:
                continue
            if cy < float(sh) * 0.45:
                continue
            in_bottom_right_confirm_zone = (cx >= float(sw) * 0.55 and cy >= float(sh) * 0.50)
            dist = math.hypot(cx - p_cx, cy - p_cy)
            if (not in_bottom_right_confirm_zone) and dist > max_dist:
                continue
            found.append((dist, d))
        found.sort(key=lambda pair: pair[0])
        return found

    def _find_matching_pending_box(
        self,
        btns: Sequence[Dict[str, Any]],
        pending: Dict[str, Any],
        sh: float,
        confirm_keywords: Sequence[str] = (),
    ) -> Optional[Dict[str, Any]]:
        """在当帧多按钮中定位「上一帧点选的选项卡片」本体（绝不是确认小按钮/相邻选项）。"""
        p_cx, p_cy = pending.get("center", (0.0, 0.0))
        p_title = str(pending.get("matched_title") or "")
        p_clean = str(pending.get("clean_text") or "")
        p_box = tuple(pending.get("box", (0.0, 0.0, 0.0, 0.0)))
        p_w = max(1.0, float(p_box[2]) - float(p_box[0]))
        max_dist = max(90.0, sh * 0.10)

        best: Optional[Tuple[float, Dict[str, Any]]] = None
        for b in btns:
            btxt = "".join(extract_detection_ocr_text(b).split())
            if btxt and any(kw and kw in btxt for kw in confirm_keywords):
                # 该框是确认键，交由 OCR 确认分支处理，不当作选项卡片
                continue
            x1, y1, x2, y2, cx, cy = _box_geometry(b)
            txt_hit = bool((p_clean and p_clean in btxt) or (p_title and p_title in btxt))
            overlap = _box_overlap_ratio(p_box, (x1, y1, x2, y2))
            # 列对齐 + 纵向部分重叠：允许卡片展开/列表重排导致的位移，但不接受跑到其它列的相邻卡
            same_col = abs(cx - p_cx) <= max(60.0, p_w * 0.35)
            vert_overlap = min(float(y2), float(p_box[3])) - max(float(y1), float(p_box[1]))
            same_band = vert_overlap >= 0.40 * max(1.0, min(float(y2) - float(y1), p_w * 1.2))
            dist_ok = math.hypot(cx - p_cx, cy - p_cy) <= max_dist
            if not (overlap >= 0.30 or txt_hit or (same_col and same_band and dist_ok)):
                continue
            score = (2.0 if txt_hit else 0.0) + overlap
            if best is None or score > best[0]:
                best = (score, b)
        return best[1] if best is not None else None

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
                if self._pending_option is not None:
                    # 已点选选项但本帧按钮全漏检：优先按「确定」锚点兜底，保留挂起状态供下帧重试
                    ok = self._click_confirm_anchor(executor, cfg, sw, sh)
                    logger.info("【幕间茶歇】已点选选项但连续 %d 帧无按钮，按确定锚点兜底点击", threshold)
                    return ActionResult(
                        success=ok,
                        action_type="tea_break_confirm_option",
                        message=f"已选选项【{self._pending_option.get('matched_title', '')}】无按钮帧，按确定锚点兜底确认",
                    )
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
        return_kws = cfg.get("return_keywords") or _DEFAULT_RETURN_KEYWORDS
        confirm_x_ratio = float(cfg.get("confirm_x_ratio", 0.85))
        now = time.monotonic()

        # 1. 跨帧反应式第二步：检查是否存在上一帧刚点选中的待确认选项
        if self._pending_option is not None:
            if (now - float(self._pending_option.get("ts", 0.0))) > _PENDING_TTL_SEC:
                self._pending_option = None
        if self._last_confirmed_option is not None:
            if (now - float(self._last_confirmed_option.get("ts", 0.0))) > _PENDING_TTL_SEC:
                self._last_confirmed_option = None

        if self._pending_option is not None:
            pending = self._pending_option
            p_cx, p_cy = pending.get("center", (0.0, 0.0))
            p_x1, _p_y1, p_x2, _p_y2 = pending.get("box", (0.0, 0.0, 0.0, 0.0))
            p_w = max(1.0, p_x2 - p_x1)

            # 1a. 优先查找 OCR 明确命中「确定/确认」的按钮（窄确认键 > 整帧 OCR token > 宽卡片内确认 token > 短文本兜底）
            confirm_cands: List[Tuple[int, float, Dict[str, Any]]] = []
            for b in btns:
                b_txt = "".join(extract_detection_ocr_text(b).split())
                if b_txt and any(kw in b_txt for kw in confirm_kws if kw):
                    bx1, by1, bx2, by2, bcx, bcy = _box_geometry(b)
                    bw = bx2 - bx1
                    is_wide_card = bool(bw > 0 and bw >= p_w * 0.65 and bw >= sw * 0.20)
                    dist = math.hypot(bcx - p_cx, bcy - p_cy)
                    confirm_cands.append((1 if is_wide_card else 0, dist, b))
            if not confirm_cands:
                fb_cands = self._find_confirm_by_text_fallback(
                    dets, btns, pending, confirm_kws, sw, sh
                )
                confirm_cands = [(0, dist, d) for dist, d in fb_cands]
            if confirm_cands:
                confirm_cands.sort(key=lambda item: (item[0], item[1]))
                is_wide_card, _dist, c_btn = confirm_cands[0]
                if is_wide_card:
                    # 宽选项条先尝试取卡内/全屏精确「确定/确认」OCR token 坐标，找不到再按框内右侧点击
                    tok_target = self._find_confirm_in_ocr_tokens(
                        ctx, confirm_kws, sw, sh, pending=pending, within_box=c_btn.get("box")
                    ) or self._find_confirm_in_ocr_tokens(ctx, confirm_kws, sw, sh, pending=pending)
                    if tok_target is not None:
                        ok = click_target(executor, tok_target, ctx=ctx)
                    else:
                        ok = self._click_option_right_confirm(executor, c_btn, confirm_x_ratio, cap_w=sw, cap_h=sh)
                else:
                    ok = click_target(executor, c_btn, ctx=ctx)
                if not ok:
                    ok = self._click_confirm_anchor(executor, cfg, sw, sh)
                self._last_confirmed_option = {**pending, "retry_count": 1, "ts": now}
                self._pending_option = None
                self._confirm_anchor_idx = 0
                return ActionResult(
                    success=ok,
                    action_type="tea_break_confirm_option",
                    message=f"幕间茶歇二次确认选项【{pending.get('matched_title', '')}】",
                )

            # 1a-ext. YOLO 未单独框出确认键时，扫描整帧 OCR token 精确命中「确定/确认」
            tok_confirm = self._find_confirm_in_ocr_tokens(ctx, confirm_kws, sw, sh, pending=pending)
            if tok_confirm is not None:
                ok = click_target(executor, tok_confirm, ctx=ctx)
                if not ok:
                    ok = self._click_confirm_anchor(executor, cfg, sw, sh)
                self._last_confirmed_option = {**pending, "retry_count": 1, "ts": now}
                self._pending_option = None
                self._confirm_anchor_idx = 0
                return ActionResult(
                    success=ok,
                    action_type="tea_break_confirm_option",
                    message=f"幕间茶歇按 OCR 定位确认选项【{pending.get('matched_title', '')}】",
                )

            # 1b. 无 OCR 命中：只要画面仍是「多选项/二次确认」布局，就直接点已选选项框内部右侧，
            #     匹配不到当帧框时用「上一帧记录的原选项框坐标」兜底（标注框重合/重排也不会原地重选选项）。
            matched = self._find_matching_pending_box(btns, pending, sh, confirm_kws)
            has_recorded_box = (p_x2 > 0.0 or p_x1 > 0.0) and (p_x2 >= p_x1)
            target_box: Optional[Dict[str, Any]] = matched
            if target_box is None and len(btns) >= 2 and has_recorded_box:
                target_box = pending
            if target_box is not None:
                ok = self._click_option_right_confirm(
                    executor, target_box, confirm_x_ratio, cap_w=sw, cap_h=sh
                )
                if not ok:
                    # 记录框坐标非法（极端漏检帧）时按“确定”固定锚点兜底
                    ok = self._click_confirm_anchor(executor, cfg, sw, sh)
                self._last_confirmed_option = {**pending, "retry_count": 1, "ts": now}
                self._pending_option = None
                self._confirm_anchor_idx = 0
                return ActionResult(
                    success=ok,
                    action_type="tea_break_confirm_option",
                    message=f"幕间茶歇按右侧坐标兜底确认【{pending.get('matched_title', '')}】",
                )

            # 1c. 否则说明画面已切回单按钮推进阶段，清除挂起缓存继续走推进逻辑
            self._pending_option = None
            self._last_confirmed_option = None

        # 2. 推进阶段（单 btn_battle：右下角「点击空白处继续」）
        if len(btns) == 1:
            self._last_confirmed_option = None
            target = btns[0]
            ok = click_target(executor, target, ctx=ctx)
            txt = "".join(extract_detection_ocr_text(target).split())
            return ActionResult(
                success=ok,
                action_type="tea_break_advance",
                message=f"幕间茶歇推进对话（{txt or '点击空白处继续'}）",
            )

        # 2.5 画面已出现独立「确定/确认」按钮（例如选项已处于选中态，或上帧确认键晚一帧亮起）：
        #     直接点击该确认键，严禁将其当成普通增益选项在 Step 3 里再选一遍！
        standalone_confirms = [
            b for b in btns if self._is_standalone_confirm_btn(b, confirm_kws, return_kws, sw)
        ]
        if standalone_confirms:
            c_btn = standalone_confirms[-1]
            c_txt = "".join(extract_detection_ocr_text(c_btn).split())
            ok = click_target(executor, c_btn, ctx=ctx)
            if not ok:
                ok = self._click_confirm_anchor(executor, cfg, sw, sh)
            self._last_confirmed_option = None
            self._pending_option = None
            self._confirm_anchor_idx = 0
            return ActionResult(
                success=ok,
                action_type="tea_break_confirm_option",
                message=f"幕间茶歇检测到独立确认按钮【{c_txt or '确认'}】，直接点击确认",
            )

        # 2.6 若上一帧右侧兜底确认未生效、当前仍停留在同一选项界面：
        #     先查整帧 OCR「确定/确认」token，再按阶梯切换确认点（最右侧 -> 右下角锚点 -> 底部锚点），
        #     绝不退回 Step 3 重复点选项卡中心陷入死循环。
        if self._last_confirmed_option is not None:
            last_opt = self._last_confirmed_option
            still_same = self._find_matching_pending_box(btns, last_opt, sh, confirm_kws)
            if still_same is not None:
                tok_confirm = self._find_confirm_in_ocr_tokens(ctx, confirm_kws, sw, sh, pending=last_opt)
                if tok_confirm is not None:
                    ok = click_target(executor, tok_confirm, ctx=ctx)
                    self._last_confirmed_option = None
                    return ActionResult(
                        success=ok,
                        action_type="tea_break_confirm_option",
                        message=f"幕间茶歇复核命中 OCR 确认按钮，确认选项【{last_opt.get('matched_title', '')}】",
                    )
                retry_cnt = int(last_opt.get("retry_count", 1) or 1)
                if retry_cnt == 1:
                    ok = self._click_option_right_confirm(
                        executor,
                        still_same,
                        min(0.94, max(confirm_x_ratio + 0.06, 0.91)),
                        cap_w=sw,
                        cap_h=sh,
                        confirm_y_ratio=0.62,
                    )
                    last_opt["retry_count"] = 2
                    last_opt["ts"] = now
                    return ActionResult(
                        success=ok,
                        action_type="tea_break_confirm_option",
                        message=f"幕间茶歇二次确认未生效，尝试选项最右侧确认【{last_opt.get('matched_title', '')}】",
                    )
                if retry_cnt in (2, 3):
                    ok = self._click_confirm_anchor(executor, cfg, sw, sh)
                    if retry_cnt >= 3:
                        self._last_confirmed_option = None
                    else:
                        last_opt["retry_count"] = retry_cnt + 1
                        last_opt["ts"] = now
                    return ActionResult(
                        success=ok,
                        action_type="tea_break_confirm_option",
                        message=f"幕间茶歇按确认锚点阶梯兜底确认【{last_opt.get('matched_title', '')}】(重试#{retry_cnt})",
                    )
            self._last_confirmed_option = None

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
            self._confirm_anchor_idx = 0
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
