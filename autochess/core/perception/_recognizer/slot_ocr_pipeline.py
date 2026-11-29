# -*- coding: utf-8 -*-
"""
core/perception/_recognizer/slot_ocr_pipeline.py - 局部/批量 Det-skip OCR 识别与解析管线
"""
from __future__ import annotations

from collections import OrderedDict
import hashlib
import logging
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from core.perception.ocr_engine import RapidOCREngine, get_shared_ocr_engine
from core.season.fuzzy_matcher import extract_stage_code
from core.settings import GLOBAL_SETTINGS

logger = logging.getLogger("LiveGameRecognizer")

_RE_POPULATION_SLASH = re.compile(r"([0-9OoSsB]{1,2})\s*[/\\／|Il!]\s*([0-9OoSsB]{1,2})")
_RE_DIGITS = re.compile(r"\d+")
_RE_NUMERIC_TOKEN = re.compile(r"^(?=.*\d)[0-9OoIl|!SsB]+$")
_RE_NUMERIC_SINGLE_CONFUSION = re.compile(r"^[0-9OoIl|!SsB]$")
_RE_TOKEN_PARTS = re.compile(r"[0-9A-Za-z|!]+|[^0-9A-Za-z|!]+")
_RE_NAMEPLATE_CLEAN = re.compile(r"[\s·•・\.\-_:：,，!！\?？\[\]【】()（）「」『』0-9]+")
_OCR_CONFUSION_TRANS = str.maketrans({
    "O": "0",
    "o": "0",
    "I": "1",
    "l": "1",
    "|": "1",
    "!": "1",
    "S": "5",
    "s": "5",
    "B": "8",
})


def should_verify_shop_nameplate(
    match_quality: Optional[Dict[str, Any]] = None,
    *,
    sim: Optional[float] = None,
    margin: Optional[float] = None,
    cos_gap_thresh: float = 0.10,
    deep_metric_cos_gap_thresh: float = 0.08,
) -> bool:
    """判断商店卡是否需要触发底部名牌 OCR 复核。

    仅在 match_quality 处于 uncertain 或 cos_gap 偏低区间时触发，
    替代原先 sim < 0.96 导致几乎全量商店卡误触发无效 OCR 的过宽条件。
    """
    if isinstance(match_quality, dict):
        if bool(match_quality.get("uncertain", False)):
            return True
        backend = str(match_quality.get("backend") or "").strip().lower()
        gap_limit = deep_metric_cos_gap_thresh if "deep_metric" in backend else cos_gap_thresh
        raw_gap = match_quality.get("cos_gap")
        if raw_gap is not None:
            try:
                if float(raw_gap) < float(gap_limit):
                    return True
            except (TypeError, ValueError):
                pass
        return False

    # 兼容无 match_quality 时的保守兜底（严格收敛，不再使用 sim < 0.96）
    if margin is not None:
        try:
            if float(margin) < 0.08:
                return True
        except (TypeError, ValueError):
            pass
    if sim is not None:
        try:
            if float(sim) < 0.65:
                return True
        except (TypeError, ValueError):
            pass
    return False


def _clean_numeric_tokens(text: str, *, allow_single_alpha: bool = False) -> str:
    """仅对包含数字的混淆数字串做纠偏（纯数字/阶段框可选允许单字符混淆），避免将 BOSS 等英文词误转为数字"""
    if not text:
        return ""
    parts = _RE_TOKEN_PARTS.findall(str(text))
    return "".join(
        p.translate(_OCR_CONFUSION_TRANS)
        if (
            _RE_NUMERIC_TOKEN.match(p)
            or (allow_single_alpha and _RE_NUMERIC_SINGLE_CONFUSION.match(p))
        )
        else p
        for p in parts
    )


def _is_single_line_flat_box(box: Sequence[float], frame_h: Optional[int] = None) -> bool:
    """判定检测框是否为单行扁平文本栏（适合 Det-skip），高耸多行面板需走 DBNet（按分辨率高度自适应缩放）"""
    if not box or len(box) < 4:
        return True
    bw = max(1.0, float(box[2]) - float(box[0]))
    bh = max(1.0, float(box[3]) - float(box[1]))
    scale = max(1.0, float(frame_h) / 1080.0) if frame_h and frame_h > 0 else 1.0
    return bh <= (64.0 * scale) and (bh / bw) < 0.35


def _crop_sub_box(box: Sequence[float], rx1: float, ry1: float, rx2: float, ry2: float) -> List[int]:
    x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    return [
        int(round(x1 + bw * rx1)),
        int(round(y1 + bh * ry1)),
        int(round(x1 + bw * rx2)),
        int(round(y1 + bh * ry2)),
    ]


def _select_hud_single_line_box(cname: str, box: Sequence[float]) -> List[int]:
    """针对高耸多行 HUD 框裁剪出精确单行数值子带，让 Det-skip CRNN 直通命中（提速 25~40x）。"""
    if not box or len(box) < 4:
        return [0, 0, 0, 0]
    x1, y1, x2, y2 = [int(round(float(v))) for v in box[:4]]
    bw = max(1.0, float(x2 - x1))
    bh = max(1.0, float(y2 - y1))
    aspect = bh / bw
    if cname == "num_gold" and aspect >= 0.85:
        # 商店折叠金币按钮：中段 (y∈[0.34,0.72], x∈[0.30,0.98]) 为单行大号金币数字
        return _crop_sub_box(box, 0.30, 0.34, 0.98, 0.72)
    if cname == "num_stage" and aspect >= 0.45:
        # 阶段栏两行（上行「备战阶段」，下行「1-7」）：裁下半单行
        return _crop_sub_box(box, 0.05, 0.45, 0.95, 0.98)
    if cname == "num_hp" and aspect >= 0.55:
        # 血量栏（上心形图标，下两位血量数字）：裁下半单行避开心形干扰
        return _crop_sub_box(box, 0.05, 0.48, 0.95, 0.98)
    return [x1, y1, x2, y2]


def parse_population_text(pop_text: str) -> Tuple[Optional[int], Optional[int]]:
    """
    安全解析人口文本 (如 '2/4', '10/10', '3|4', '3l4')，防范 OCR 将斜杠 '/' 误识为
    '|'/'l'/'I'/'1' 或漏识别斜杠变成 '24'/'214' 导致人口识别失败或误判。
    """
    if not pop_text:
        return None, None
    clean = str(pop_text).strip()
    m_slash = _RE_POPULATION_SLASH.search(clean)
    if m_slash:
        left_s = m_slash.group(1).translate(_OCR_CONFUSION_TRANS)
        right_s = m_slash.group(2).translate(_OCR_CONFUSION_TRANS)
        if left_s.isdigit() and right_s.isdigit():
            c_pop, m_pop = int(left_s), int(right_s)
            if 0 <= c_pop <= 12 and 1 <= m_pop <= 12 and c_pop <= m_pop:
                return c_pop, m_pop

    cleaned_num = _clean_numeric_tokens(clean)
    digits = _RE_DIGITS.findall(cleaned_num)
    if len(digits) >= 2:
        c_pop, m_pop = int(digits[0]), int(digits[1])
        if 0 <= c_pop <= 12 and 1 <= m_pop <= 12 and c_pop <= m_pop:
            return c_pop, m_pop

    if len(digits) == 1:
        s = digits[0]
        if len(s) == 2 and 0 <= int(s[0]) <= int(s[1]) and 1 <= int(s[1]) <= 9:
            return int(s[0]), int(s[1])
        if len(s) == 3:
            if s.endswith("10") and 0 <= int(s[0]) <= 10:
                return int(s[0]), 10
            # 斜杠 '/' 被误识为 '1'，例如 "2/4" -> "214", "3/5" -> "315"
            if s[1] == "1" and 0 <= int(s[0]) <= int(s[2]) and 1 <= int(s[2]) <= 9:
                return int(s[0]), int(s[2])
        if s == "1010":
            return 10, 10
        if s == "10110":
            return 10, 10

    return None, None


def parse_ocr_decision(
    class_name: str,
    ocr_text: str,
    ocr_dets: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """按业务规则解析 OCR 文本，给出语义含义与流转建议"""
    clean_text = str(ocr_text or "").strip()
    result: Dict[str, Any] = {
        "raw_text": clean_text,
        "semantic_meaning": clean_text,
        "suggested_state": None,
        "action_advice": None,
        "extracted_value": None,
    }
    if not clean_text:
        return result

    if class_name == "num_gold":
        nums = _RE_DIGITS.findall(clean_text)
        val = int(nums[0]) if nums else None
        result["extracted_value"] = val
        result["suggested_state"] = "State 2 (金币/商店折叠开关)"
        result["action_advice"] = "金币充足" if val is not None and val >= 50 else "积攒利息"

    elif class_name == "num_pop":
        result["extracted_value"] = clean_text
        result["suggested_state"] = "State 7 (上场棋子位管控)"
        result["action_advice"] = f"在场棋子数: {clean_text}"

    elif class_name == "btn_battle":
        clean_no_space = "".join(clean_text.split())
        is_confirm = any(k in clean_no_space for k in ("继续", "确定", "下一页", "下页", "离开", "确认", "选择", "结算", "完成"))
        result["semantic_meaning"] = "结算/推进确认" if is_confirm else "出战/战斗"
        result["suggested_state"] = "State 8 (结算确认)" if is_confirm else "State 9 (自动战斗开启)"

    elif class_name == "num_hp":
        nums = _RE_DIGITS.findall(clean_text)
        val = int(nums[0]) if nums and 0 <= int(nums[0]) <= 999 else None
        result["extracted_value"] = val
        result["suggested_state"] = "全局血量追踪"
        result["action_advice"] = f"当前血量: {val}" if val is not None else clean_text

    elif class_name == "num_stage":
        code = extract_stage_code(clean_text)
        result["extracted_value"] = code or clean_text
        result["suggested_state"] = "全局阶段追踪"
        result["action_advice"] = f"当前阶段: {code}" if code else clean_text

    elif class_name == "slot_partner":
        result["extracted_value"] = clean_text
        result["suggested_state"] = "开局奇遇伙伴识别"
        result["action_advice"] = f"伙伴文本: {clean_text[:24]}"

    elif class_name == "slot_shop":
        result["suggested_state"] = "State 5 (商店卡牌/策略选择)"

    elif class_name == "slot_special_shop":
        nums = _RE_DIGITS.findall(clean_text)
        val = int(nums[0]) if nums else None
        result["extracted_value"] = val
        result["suggested_state"] = "State 4B (特殊多选/列车商店)"
        result["action_advice"] = f"专属货币: {val}" if val is not None else clean_text

    return result


class SlotOcrPipeline:
    """线程安全的 ROI 局部 OCR 缓存与批量旁路推理管线"""

    @staticmethod
    def init_ocr_engine(owner: Any) -> None:
        if not getattr(owner, "enable_ocr", True):
            return
        try:
            owner.ocr_engine = get_shared_ocr_engine() if RapidOCREngine is not None else None
            if owner.ocr_engine is not None and hasattr(owner.ocr_engine, "configure_runtime"):
                owner.ocr_engine.configure_runtime(
                    device=owner.device,
                    intra_op_num_threads=int(getattr(owner, "cpu_threads", 4)),
                )
        except Exception as exc:
            logger.warning(f"RapidOCREngine 初始化失败: {exc}")
            owner.ocr_engine = None

    @classmethod
    def call_ocr_single(
        cls,
        owner: Any,
        frame: np.ndarray,
        box_i: List[int],
        mode: str,
        det_skip: bool,
        clean_conf: bool,
    ) -> Any:
        if mode == "gold":
            fn = getattr(owner.ocr_engine, "extract_gold", None) or getattr(owner.ocr_engine, "extract_numbers")
            try:
                return fn(frame, box=box_i, skip_detection=det_skip, clean_confusions=clean_conf, use_cache=False)
            except TypeError:
                try:
                    return fn(frame, box=box_i, fast_bypass=det_skip, clean_confusions=clean_conf)
                except TypeError:
                    return fn(frame, box=box_i)
        if mode == "number":
            fn = getattr(owner.ocr_engine, "extract_numbers", None)
            if callable(fn):
                try:
                    return fn(frame, box=box_i, skip_detection=det_skip, clean_confusions=clean_conf, use_cache=False)
                except TypeError:
                    try:
                        return fn(frame, box=box_i, skip_detection=det_skip)
                    except TypeError:
                        return fn(frame, box=box_i)
            res = cls.call_ocr_single(owner, frame, box_i, "text", det_skip, clean_conf)
            raw_txt = res[0] if isinstance(res, (tuple, list)) and res else str(res or "")
            cleaned = _clean_numeric_tokens(raw_txt, allow_single_alpha=True) if clean_conf else str(raw_txt)
            nums = _RE_DIGITS.findall(cleaned)
            return int(nums[0]) if nums else None
        try:
            return owner.ocr_engine.recognize_roi(
                frame, box=box_i, skip_detection=det_skip, use_cache=False, clean_confusions=clean_conf
            )
        except TypeError:
            try:
                return owner.ocr_engine.recognize_roi(frame, box=box_i, skip_detection=det_skip, use_cache=False)
            except TypeError:
                try:
                    return owner.ocr_engine.recognize_roi(frame, box=box_i, skip_detection=det_skip)
                except TypeError:
                    return owner.ocr_engine.recognize_roi(frame, box=box_i)

    @staticmethod
    def compute_ocr_cache_key(
        frame: np.ndarray,
        eff_box: Sequence[float],
        mode: str,
        det_skip: bool,
        clean_conf: bool,
    ) -> Optional[Tuple[List[int], Tuple[Any, ...]]]:
        h, w = frame.shape[:2]
        x1 = max(0, min(w - 1, int(round(float(eff_box[0])))))
        y1 = max(0, min(h - 1, int(round(float(eff_box[1])))))
        x2 = max(x1 + 1, min(w, int(round(float(eff_box[2])))))
        y2 = max(y1 + 1, min(h, int(round(float(eff_box[3])))))

        roi = frame[y1:y2, x1:x2]
        if roi.size == 0:
            return None

        # 全通道降采样哈希，避免红/蓝边框变化漏敏感
        sample = np.ascontiguousarray(roi[::2, ::2])
        digest = hashlib.blake2b(memoryview(sample), digest_size=8).digest()
        return [x1, y1, x2, y2], (mode, det_skip, clean_conf, digest)

    @staticmethod
    def _ensure_ocr_memo_locked(owner: Any) -> "OrderedDict[Tuple[Any, ...], Any]":
        memo = getattr(owner, "_roi_ocr_memo", None)
        if not isinstance(memo, OrderedDict):
            memo = OrderedDict()
            owner._roi_ocr_memo = memo
        return memo

    @classmethod
    def ocr_roi_cached(
        cls,
        owner: Any,
        frame: np.ndarray,
        box: Optional[Sequence[float]] = None,
        mode: str = "text",
        *,
        bbox: Optional[Sequence[float]] = None,
        det_skip_override: Optional[bool] = None,
    ) -> Any:
        eff_box = box if box is not None else bbox
        if getattr(owner, "ocr_engine", None) is None or frame is None or frame.size == 0 or not eff_box or len(eff_box) < 4:
            return None if mode in ("gold", "number") else ("", 0.0)

        ocr_cfg = GLOBAL_SETTINGS.ocr
        det_skip = (
            bool(getattr(ocr_cfg, "det_skip", True))
            if det_skip_override is None
            else bool(det_skip_override)
        )
        clean_conf = bool(getattr(ocr_cfg, "clean_confusions", True))

        computed = cls.compute_ocr_cache_key(frame, eff_box, mode, det_skip, clean_conf)
        if computed is None:
            return None if mode in ("gold", "number") else ("", 0.0)
        box_i, cache_key = computed

        lock = owner._get_cache_lock()
        with lock:
            memo = cls._ensure_ocr_memo_locked(owner)
            if cache_key in memo:
                memo.move_to_end(cache_key)
                return memo[cache_key]

        res = cls.call_ocr_single(owner, frame, box_i, mode, det_skip, clean_conf)

        with lock:
            memo = cls._ensure_ocr_memo_locked(owner)
            memo[cache_key] = res
            memo.move_to_end(cache_key)
            while len(memo) > 512:
                memo.popitem(last=False)
        return res

    @classmethod
    def run_ocr_stage(
        cls,
        owner: Any,
        frame: np.ndarray,
        detections: List[Dict[str, Any]],
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        ocr_results: List[Dict[str, Any]] = []
        extra_updates: Dict[str, Any] = {}
        if getattr(owner, "ocr_engine", None) is None:
            return ocr_results, extra_updates

        ocr_cfg = GLOBAL_SETTINGS.ocr
        det_skip = bool(getattr(ocr_cfg, "det_skip", True))
        clean_conf = bool(getattr(ocr_cfg, "clean_confusions", True))
        text_roi_pairs: Dict[int, Tuple[str, float]] = {}

        if det_skip and hasattr(owner.ocr_engine, "recognize_rois_bypass_batch"):
            lock = owner._get_cache_lock()
            missed_entries: List[Tuple[int, str, List[int], Tuple[Any, ...]]] = []
            with lock:
                memo = cls._ensure_ocr_memo_locked(owner)
                for idx_d, det in enumerate(detections):
                    cname_d = det["class_name"]
                    frame_h_batch = int(frame.shape[0]) if hasattr(frame, "shape") and len(frame.shape) >= 2 else 1080
                    is_batch_target = (
                        cname_d in ("num_gold", "num_hp", "num_pop", "btn_battle", "num_stage")
                        or (cname_d == "slot_special_shop" and _is_single_line_flat_box(det["box"], frame_h=frame_h_batch))
                    )
                    if is_batch_target:
                        eff_box = _select_hud_single_line_box(cname_d, det["box"])
                        computed = cls.compute_ocr_cache_key(frame, eff_box, "text", det_skip, clean_conf)
                        if computed is None:
                            text_roi_pairs[idx_d] = ("", 0.0)
                            continue
                        box_i, cache_key = computed
                        if cache_key in memo:
                            memo.move_to_end(cache_key)
                            text_roi_pairs[idx_d] = memo[cache_key]
                        else:
                            missed_entries.append((idx_d, cname_d, box_i, cache_key))

            if len(missed_entries) >= 1:
                missed_boxes = [m[2] for m in missed_entries]
                try:
                    try:
                        batch_pairs = owner.ocr_engine.recognize_rois_bypass_batch(
                            frame, missed_boxes, skip_detection=True, use_cache=False
                        )
                    except TypeError:
                        batch_pairs = owner.ocr_engine.recognize_rois_bypass_batch(
                            frame, missed_boxes, use_cache=False
                        )
                    if (
                        isinstance(batch_pairs, (list, tuple))
                        and len(batch_pairs) == len(missed_entries)
                        and all(isinstance(p, (list, tuple)) and len(p) >= 2 for p in batch_pairs)
                    ):
                        with lock:
                            memo = cls._ensure_ocr_memo_locked(owner)
                            for (idx_d, cname_d, _, cache_key), pair in zip(missed_entries, batch_pairs):
                                raw_s = str(pair[0])
                                if clean_conf and cname_d in ("num_gold", "num_hp", "num_stage", "slot_special_shop"):
                                    raw_s = _clean_numeric_tokens(raw_s, allow_single_alpha=(cname_d in ("num_gold", "num_hp")))
                                res_pair = (raw_s, float(pair[1]))
                                text_roi_pairs[idx_d] = res_pair
                                memo[cache_key] = res_pair
                                memo.move_to_end(cache_key)
                            while len(memo) > 512:
                                memo.popitem(last=False)
                except Exception:
                    pass

        fh_frame, fw_frame = frame.shape[:2]
        has_prep_board_hud = any(
            d.get("class_name") in ("slot_front", "slot_bench", "btn_refresh", "btn_buy_exp")
            for d in detections
        )
        shop_det_count = sum(1 for d in detections if d.get("class_name") == "slot_shop")

        partner_texts: List[str] = []
        special_shop_texts: List[str] = []
        for idx_d, det in enumerate(detections):
            cname = det["class_name"]
            if cname == "num_gold":
                gold_val = None
                if idx_d in text_roi_pairs:
                    g_txt, g_sc = text_roi_pairs[idx_d]
                    g_nums = _RE_DIGITS.findall(str(g_txt or ""))
                    if g_nums and g_sc >= 0.50:
                        cand_g = int(g_nums[0])
                        if 0 <= cand_g <= 999:
                            gold_val = cand_g
                if gold_val is None:
                    gold_val = cls.ocr_roi_cached(owner, frame, det["box"], mode="gold")
                det["extracted_value"] = gold_val
                raw_gold_text = str(gold_val) if gold_val is not None else ""
                det["ocr"] = {
                    "raw_text": raw_gold_text,
                    "decision": parse_ocr_decision("num_gold", raw_gold_text),
                }
                extra_updates["gold"] = gold_val
                ocr_results.append({
                    "class_name": "num_gold",
                    "box": det["box"],
                    "text": raw_gold_text,
                    "value": gold_val,
                })
            elif cname == "num_pop":
                pop_text, pop_score = (
                    text_roi_pairs[idx_d]
                    if idx_d in text_roi_pairs
                    else cls.ocr_roi_cached(owner, frame, det["box"], mode="text")
                )
                current_pop, max_pop = parse_population_text(pop_text)
                if (current_pop is None or max_pop is None) and det_skip:
                    # Det-skip 未解出合法人口时回退至 DBNet 检测 + 稍扩边重试，杜绝人口漏检
                    fb_text, fb_score = cls.ocr_roi_cached(
                        owner, frame, det["box"], mode="text", det_skip_override=False
                    )
                    fb_cur, fb_max = parse_population_text(fb_text)
                    if fb_cur is not None and fb_max is not None:
                        pop_text, pop_score = fb_text, fb_score
                        current_pop, max_pop = fb_cur, fb_max
                    elif det.get("box") and len(det["box"]) >= 4:
                        bx1, by1, bx2, by2 = det["box"][:4]
                        pad_box = [bx1 - 6, by1 - 4, bx2 + 6, by2 + 4]
                        pad_text, pad_score = cls.ocr_roi_cached(
                            owner, frame, pad_box, mode="text", det_skip_override=False
                        )
                        pad_cur, pad_max = parse_population_text(pad_text)
                        if pad_cur is not None and pad_max is not None:
                            pop_text, pop_score = pad_text, pad_score
                            current_pop, max_pop = pad_cur, pad_max
                det["ocr"] = {
                    "raw_text": pop_text,
                    "decision": parse_ocr_decision("num_pop", pop_text),
                }
                pop_tuple = (current_pop, max_pop)
                det["text"] = pop_text
                det["text_score"] = pop_score
                det["population"] = pop_tuple
                extra_updates["population"] = pop_tuple
                extra_updates["current_pop"] = current_pop
                extra_updates["max_pop"] = max_pop
                ocr_results.append({
                    "class_name": "num_pop",
                    "box": det["box"],
                    "text": pop_text,
                    "score": pop_score,
                    "population": pop_tuple,
                })
            elif cname == "btn_battle":
                btn_text, btn_score = (
                    text_roi_pairs[idx_d]
                    if idx_d in text_roi_pairs
                    else cls.ocr_roi_cached(owner, frame, det["box"], mode="text")
                )
                clean_btn_text = str(btn_text or "").strip()
                det["text"] = clean_btn_text
                det["ocr_text"] = clean_btn_text
                det["ocr"] = {
                    "raw_text": clean_btn_text,
                    "decision": parse_ocr_decision("btn_battle", clean_btn_text),
                }
                ocr_results.append({
                    "class_name": "btn_battle",
                    "box": det["box"],
                    "text": clean_btn_text,
                    "score": btn_score,
                })
            elif cname == "num_hp":
                box = det["box"]
                fh, fw = frame.shape[:2]
                bw_hp = max(1.0, float(box[2]) - float(box[0]))
                bh_hp = max(1.0, float(box[3]) - float(box[1]))
                cx_hp = (float(box[0]) + float(box[2])) * 0.5
                cy_hp = (float(box[1]) + float(box[3])) * 0.5
                # 几何防误检：真实血量栏固定在 16:9 画面右上角（远离左上角 stage 栏），偏离过远直接拒收
                in_hp_hud = (fw <= 0 or fh <= 0) or (cx_hp >= fw * 0.55 and cy_hp <= fh * 0.28)
                hp_val = None
                hp_conf = 0.0
                if in_hp_hud:
                    if idx_d in text_roi_pairs:
                        hp_txt_b, hp_conf = text_roi_pairs[idx_d]
                        hp_nums = _RE_DIGITS.findall(str(hp_txt_b or ""))
                        if hp_nums:
                            hp_val = int(hp_nums[0])
                    # 仅当子带批量 CRNN 未读出或读出低置信度个位数 (<10 且 conf<0.75) 时才回退 DBNet 复核
                    if hp_val is None or (isinstance(hp_val, int) and hp_val < 10 and hp_conf < 0.75):
                        hp_sub = _select_hud_single_line_box("num_hp", box)
                        hp_det = cls.ocr_roi_cached(owner, frame, hp_sub, mode="number", det_skip_override=False)
                        if hp_det is None:
                            hp_det = cls.ocr_roi_cached(owner, frame, box, mode="number", det_skip_override=False)
                        if hp_det is not None:
                            hp_val = hp_det
                if hp_val is not None:
                    try:
                        hp_int = int(hp_val)
                        if not (0 <= hp_int <= 200):
                            hp_int = None
                    except (TypeError, ValueError):
                        hp_int = None
                else:
                    hp_int = None
                if not in_hp_hud:
                    hp_int = None
                det["extracted_value"] = hp_int
                raw_hp_text = str(hp_int) if hp_int is not None else ""
                det["text"] = raw_hp_text
                det["ocr_text"] = raw_hp_text
                det["ocr"] = {
                    "raw_text": raw_hp_text,
                    "decision": parse_ocr_decision("num_hp", raw_hp_text),
                }
                if hp_int is not None and "hp" not in extra_updates:
                    extra_updates["hp"] = hp_int
                ocr_results.append({
                    "class_name": "num_hp",
                    "box": box,
                    "text": raw_hp_text,
                    "value": hp_int,
                })
            elif cname == "num_stage":
                stage_text, stage_score = (
                    text_roi_pairs[idx_d]
                    if idx_d in text_roi_pairs
                    else cls.ocr_roi_cached(owner, frame, det["box"], mode="text")
                )
                clean_stage_text = (
                    _clean_numeric_tokens(str(stage_text or ""), allow_single_alpha=True) if clean_conf else str(stage_text or "")
                ).strip()
                stage_code = extract_stage_code(clean_stage_text) or ""
                if not stage_code and det_skip:
                    fb_text, fb_score = cls.ocr_roi_cached(
                        owner, frame, det["box"], mode="text", det_skip_override=False
                    )
                    fb_clean = (
                        _clean_numeric_tokens(str(fb_text or ""), allow_single_alpha=True) if clean_conf else str(fb_text or "")
                    ).strip()
                    fb_code = extract_stage_code(fb_clean) or ""
                    if fb_code or (fb_clean and not clean_stage_text):
                        clean_stage_text = fb_clean
                        stage_score = fb_score
                        stage_code = fb_code
                det["text"] = clean_stage_text
                det["ocr_text"] = clean_stage_text
                det["text_score"] = stage_score
                det["stage_code"] = stage_code
                det["ocr"] = {
                    "raw_text": clean_stage_text,
                    "decision": parse_ocr_decision("num_stage", clean_stage_text),
                }
                if stage_code and not extra_updates.get("stage_code"):
                    extra_updates["stage_code"] = stage_code
                ocr_results.append({
                    "class_name": "num_stage",
                    "box": det["box"],
                    "text": clean_stage_text,
                    "score": stage_score,
                    "stage_code": stage_code,
                })
            elif cname == "slot_partner":
                pb = det["box"]
                pbw = max(1.0, float(pb[2]) - float(pb[0])) if len(pb) >= 4 else 0.0
                pbh = max(1.0, float(pb[3]) - float(pb[1])) if len(pb) >= 4 else 0.0
                # 备战画面左上角的小方头像框（无文字，仅图标）跳过 300~460ms CPU DBNet，仅在开局/茶歇等大横幅伙伴框执行 OCR
                is_tiny_prep_avatar = (
                    has_prep_board_hud
                    and fw_frame > 0
                    and fh_frame > 0
                    and pbw < fw_frame * 0.10
                    and pbh < fh_frame * 0.14
                )
                if is_tiny_prep_avatar:
                    partner_text, partner_score = "", 0.0
                else:
                    use_det_skip = det_skip if _is_single_line_flat_box(pb, frame_h=fh_frame) else False
                    partner_text, partner_score = cls.ocr_roi_cached(
                        owner, frame, pb, mode="text", det_skip_override=use_det_skip
                    )
                clean_partner_text = str(partner_text or "").strip()
                det["text"] = clean_partner_text
                det["ocr_text"] = clean_partner_text
                det["text_score"] = partner_score
                det["ocr"] = {
                    "raw_text": clean_partner_text,
                    "decision": parse_ocr_decision("slot_partner", clean_partner_text),
                }
                if clean_partner_text:
                    partner_texts.append(clean_partner_text)
                extra_updates["partner_text"] = " ".join(partner_texts).strip()
                ocr_results.append({
                    "class_name": "slot_partner",
                    "box": det["box"],
                    "text": clean_partner_text,
                    "score": partner_score,
                })
            elif cname == "slot_special_shop":
                sb = det["box"]
                sbw = max(1.0, float(sb[2]) - float(sb[0])) if len(sb) >= 4 else 0.0
                sbh = max(1.0, float(sb[3]) - float(sb[1])) if len(sb) >= 4 else 0.0
                sp_scale = max(1.0, float(fh_frame) / 1080.0) if fh_frame > 0 else 1.0
                # 备战界面偶发的小图标误检框（无弹窗卡片）跳过 DBNet，避免白耗 200ms CPU
                tiny_sp_limit = 95.0 * sp_scale
                sp_cx = (float(sb[0]) + float(sb[2])) * 0.5 if len(sb) >= 4 else 0.0
                sp_cy = (float(sb[1]) + float(sb[3])) * 0.5 if len(sb) >= 4 else 0.0
                # 备战画面左上角常驻「开拓力」HUD 徽章：框再小也必须读出数值（主动开店的读数闭环）
                sp_in_prep_hud = bool(
                    fw_frame > 0 and fh_frame > 0 and sp_cx < fw_frame * 0.35 and sp_cy < fh_frame * 0.45
                )
                # 正常开拓力徽章尺寸下限（1080p 基准 24px），更小的才算画面其它位置的极端噪声误检框
                sp_normal_badge_size = 24.0 * sp_scale
                is_extreme_tiny_sp = max(sbw, sbh) < sp_normal_badge_size
                is_flat_sp = _is_single_line_flat_box(sb, frame_h=fh_frame)
                if (
                    has_prep_board_hud
                    and shop_det_count < 2
                    and max(sbw, sbh) < tiny_sp_limit
                    and is_extreme_tiny_sp
                    and not sp_in_prep_hud
                ):
                    sp_text, sp_score = "", 0.0
                else:
                    # HUD 徽章 / 扁平单行栏优先走轻量 Det-skip（复用批量缓存，避免逐帧 DBNet）
                    prefer_light_det_skip = bool(det_skip and (sp_in_prep_hud or is_flat_sp))
                    sp_text, sp_score = (
                        text_roi_pairs[idx_d]
                        if idx_d in text_roi_pairs
                        else cls.ocr_roi_cached(
                            owner,
                            frame,
                            sb,
                            mode="text",
                            det_skip_override=(det_skip if prefer_light_det_skip else False),
                        )
                    )
                    if not str(sp_text or "").strip() and prefer_light_det_skip:
                        # Det-skip 未读出任何文本时回退一次 DBNet（仅裁切后的徽章小 ROI，代价可控）
                        sp_text, sp_score = cls.ocr_roi_cached(
                            owner,
                            frame,
                            sb,
                            mode="text",
                            det_skip_override=False,
                        )
                clean_sp_text = (
                    _clean_numeric_tokens(str(sp_text or "")) if clean_conf else str(sp_text or "")
                ).strip()
                sp_nums = _RE_DIGITS.findall(clean_sp_text)
                sp_val = int(sp_nums[0]) if sp_nums else None
                det["text"] = clean_sp_text
                det["ocr_text"] = clean_sp_text
                det["text_score"] = sp_score
                if sp_val is not None:
                    det["extracted_value"] = sp_val
                    extra_updates.setdefault("trailblaze_power", sp_val)
                det["ocr"] = {
                    "raw_text": clean_sp_text,
                    "decision": parse_ocr_decision("slot_special_shop", clean_sp_text),
                }
                if clean_sp_text:
                    special_shop_texts.append(clean_sp_text)
                extra_updates["special_shop_texts"] = list(special_shop_texts)
                ocr_results.append({
                    "class_name": "slot_special_shop",
                    "box": det["box"],
                    "text": clean_sp_text,
                    "score": sp_score,
                    "value": sp_val,
                })

        # 上半屏低相似度/空占位弹窗卡（且无常规商店 btn_refresh）时，补充一次带缓存的顶部居中弹窗标题栏 OCR，
        # 精准捕获【开拓商店】/【奇兽花园】/【梦境交织】等覆盖住 slot_special_shop HUD 的弹窗标题（常规战斗帧 0ms 零触发）
        if fh_frame > 0 and fw_frame > 0 and not any(d.get("class_name") == "btn_refresh" for d in detections):
            has_upper_modal_shop = False
            for d in detections:
                if d.get("class_name") != "slot_shop":
                    continue
                b = d.get("box")
                if not isinstance(b, (list, tuple)) or len(b) < 4:
                    continue
                cy_s = (float(b[1]) + float(b[3])) * 0.5
                sim_s = float(d.get("similarity", 0.0) or 0.0)
                if cy_s < fh_frame * 0.58 and (bool(d.get("is_empty", False)) or sim_s < 0.70):
                    has_upper_modal_shop = True
                    break
            if has_upper_modal_shop:
                title_roi = [
                    int(round(fw_frame * 0.34)),
                    int(round(fh_frame * 0.05)),
                    int(round(fw_frame * 0.68)),
                    int(round(fh_frame * 0.14)),
                ]
                mt_text, mt_score = cls.ocr_roi_cached(
                    owner, frame, title_roi, mode="text", det_skip_override=False
                )
                clean_mt = str(mt_text or "").strip()
                if clean_mt and mt_score >= 0.45:
                    extra_updates["modal_title_text"] = clean_mt
                    prev_hdr = str(extra_updates.get("_special_header_ocr") or "").strip()
                    extra_updates["_special_header_ocr"] = (f"{prev_hdr} {clean_mt}").strip()
                    ocr_results.append({
                        "class_name": "modal_title",
                        "box": title_roi,
                        "text": clean_mt,
                        "score": mt_score,
                    })
                    # 若命中【开拓商店/列车商店】且尚未读出开拓力，顺手读弹窗左上角开拓力数值栏
                    if any(k in clean_mt for k in ("开拓商店", "列车商店", "星穹列车")) and "trailblaze_power" not in extra_updates:
                        pow_roi = [
                            int(round(fw_frame * 0.22)),
                            int(round(fh_frame * 0.09)),
                            int(round(fw_frame * 0.36)),
                            int(round(fh_frame * 0.15)),
                        ]
                        pt_text, _pt_score = cls.ocr_roi_cached(
                            owner, frame, pow_roi, mode="text", det_skip_override=True
                        )
                        p_clean = _clean_numeric_tokens(str(pt_text or "")) if clean_conf else str(pt_text or "")
                        p_nums = _RE_DIGITS.findall(p_clean)
                        if p_nums:
                            extra_updates["trailblaze_power"] = int(p_nums[0])

        # 串行调用兜底：若商店卡已附带 match_quality 且尚未经过名牌 OCR 核验，
        # 仅在 uncertain / cos_gap 偏低区间触发底部名牌 OCR 复核。
        for det in detections:
            if det.get("class_name") != "slot_shop":
                continue
            if det.get("is_empty") or det.get("ocr_verified"):
                continue
            mq = det.get("match_quality")
            if isinstance(mq, dict) and cls.should_verify_shop_nameplate(mq):
                try:
                    from core.season.manager import get_season_manager
                    season_mgr = get_season_manager()
                except Exception:
                    season_mgr = None
                if season_mgr is not None:
                    ocr_char, ocr_conf = cls.verify_shop_nameplate_with_ocr(
                        owner, frame, det.get("box"), season_mgr
                    )
                    if ocr_char:
                        det["ocr_nameplate_text"] = ocr_char
                        det["ocr_nameplate_conf"] = round(float(ocr_conf), 4)
                        if ocr_char == det.get("name"):
                            det["similarity"] = round(max(float(det.get("similarity", 0.0) or 0.0), 0.93), 4)
                            det["ocr_verified"] = True
                        elif ocr_conf >= 0.72:
                            det["name"] = ocr_char
                            det["similarity"] = round(max(float(det.get("similarity", 0.0) or 0.0), 0.91), 4)
                            det["ocr_verified"] = True

        return ocr_results, extra_updates

    @staticmethod
    def should_verify_shop_nameplate(
        match_quality: Optional[Dict[str, Any]] = None,
        *,
        sim: Optional[float] = None,
        margin: Optional[float] = None,
        cos_gap_thresh: float = 0.10,
        deep_metric_cos_gap_thresh: float = 0.08,
    ) -> bool:
        return should_verify_shop_nameplate(
            match_quality,
            sim=sim,
            margin=margin,
            cos_gap_thresh=cos_gap_thresh,
            deep_metric_cos_gap_thresh=deep_metric_cos_gap_thresh,
        )

    @classmethod
    def verify_shop_nameplate_with_ocr(
        cls,
        owner: Any,
        frame: np.ndarray,
        box: Optional[Sequence[float]],
        season_mgr: Any,
    ) -> Tuple[Optional[str], float]:
        """对商店角色卡底部名牌区执行轻量 OCR，严格匹配当季已知角色名。"""
        if frame is None or frame.size == 0 or not box or len(box) < 4:
            return None, 0.0
        x1, y1, x2, y2 = [float(v) for v in box[:4]]
        bw, bh = x2 - x1, y2 - y1
        if bw < 48 or bh < 48:
            return None, 0.0
        name_box = [
            x1 + bw * 0.03,
            y1 + bh * 0.72,
            x2 - bw * 0.03,
            y2,
        ]
        try:
            raw_res = cls.ocr_roi_cached(owner, frame, name_box, mode="text")
        except Exception:
            return None, 0.0
        if not isinstance(raw_res, (tuple, list)) or len(raw_res) < 2:
            return None, 0.0
        raw_txt = str(raw_res[0] or "").strip()
        ocr_conf = float(raw_res[1] or 0.0)
        if not raw_txt or ocr_conf < 0.55:
            return None, 0.0

        cleaned = _RE_NAMEPLATE_CLEAN.sub("", raw_txt)
        if len(cleaned) < 2:
            return None, 0.0

        chars_obj = getattr(season_mgr, "characters", None) or {}
        char_names: List[str] = []
        if isinstance(chars_obj, dict):
            char_names = [str(k).strip() for k in chars_obj.keys() if str(k).strip()]
        elif isinstance(chars_obj, list):
            char_names = [str(c.get("name") or "").strip() for c in chars_obj if isinstance(c, dict) and c.get("name")]
        if not char_names:
            return None, 0.0

        best_match: Optional[str] = None
        for cname in sorted(char_names, key=len, reverse=True):
            norm_c = _RE_NAMEPLATE_CLEAN.sub("", cname)
            if len(norm_c) >= 2 and norm_c in cleaned:
                best_match = cname
                break
        if best_match is None:
            resolved = season_mgr.resolve_character_name(raw_txt)
            if resolved and resolved in char_names:
                best_match = resolved
        if best_match is None and ocr_conf >= 0.65:
            for cname in sorted(char_names, key=len, reverse=True):
                norm_c = _RE_NAMEPLATE_CLEAN.sub("", cname)
                if len(norm_c) >= 3 and abs(len(cleaned) - len(norm_c)) <= 1:
                    overlap = sum(1 for ch in norm_c if ch in cleaned)
                    if overlap >= len(norm_c) - 1:
                        best_match = cname
                        break
        return best_match, ocr_conf

    @classmethod
    def recognize_rois_ocr(
        cls,
        owner: Any,
        frame: np.ndarray,
        boxes_or_detections: List[Union[List[int], Dict[str, Any]]],
    ) -> List[Dict[str, Any]]:
        """B 类预留：按需批量局部 Det-skip OCR 接口"""
        if getattr(owner, "ocr_engine", None) is None or frame is None or not boxes_or_detections:
            return []

        ocr_cfg = GLOBAL_SETTINGS.ocr
        det_skip = bool(getattr(ocr_cfg, "det_skip", True))
        clean_conf = bool(getattr(ocr_cfg, "clean_confusions", True))

        boxes: List[List[int]] = []
        cnames: List[str] = []
        memo_pairs: Dict[int, Tuple[str, float]] = {}
        missed_entries: List[Tuple[int, List[int], Tuple[Any, ...]]] = []

        lock = owner._get_cache_lock()
        with lock:
            memo = cls._ensure_ocr_memo_locked(owner)
            for idx_item, item in enumerate(boxes_or_detections):
                is_dict = isinstance(item, dict)
                box = item.get("box", [0, 0, 0, 0]) if is_dict else list(item)
                cname = item.get("class_name", "slot_shop") if is_dict else "slot_shop"
                boxes.append(box)
                cnames.append(cname)
                computed = cls.compute_ocr_cache_key(frame, box, "text", det_skip, clean_conf) if len(box) >= 4 else None
                if computed is None:
                    memo_pairs[idx_item] = ("", 0.0)
                    continue
                box_i, cache_key = computed
                if cache_key in memo:
                    memo.move_to_end(cache_key)
                    memo_pairs[idx_item] = memo[cache_key]
                else:
                    missed_entries.append((idx_item, box_i, cache_key))

        if det_skip and len(missed_entries) > 1 and hasattr(owner.ocr_engine, "recognize_rois_bypass_batch"):
            missed_boxes = [m[1] for m in missed_entries]
            try:
                try:
                    batch_pairs = owner.ocr_engine.recognize_rois_bypass_batch(
                        frame, missed_boxes, skip_detection=True, use_cache=False
                    )
                except TypeError:
                    batch_pairs = owner.ocr_engine.recognize_rois_bypass_batch(
                        frame, missed_boxes, use_cache=False
                    )
                if (
                    isinstance(batch_pairs, (list, tuple))
                    and len(batch_pairs) == len(missed_entries)
                    and all(isinstance(p, (list, tuple)) and len(p) >= 2 for p in batch_pairs)
                ):
                    with lock:
                        memo = cls._ensure_ocr_memo_locked(owner)
                        for (idx_item, _, cache_key), pair in zip(missed_entries, batch_pairs):
                            res_pair = (str(pair[0]), float(pair[1]))
                            memo_pairs[idx_item] = res_pair
                            memo[cache_key] = res_pair
                            memo.move_to_end(cache_key)
                        while len(memo) > 512:
                            memo.popitem(last=False)
            except Exception:
                pass

        results: List[Dict[str, Any]] = []
        for idx_item, (box, cname) in enumerate(zip(boxes, cnames)):
            text, score = (
                memo_pairs[idx_item]
                if idx_item in memo_pairs
                else cls.ocr_roi_cached(owner, frame, box, mode="text")
            )
            results.append({
                "box": box,
                "text": text,
                "score": score,
                "decision": parse_ocr_decision(cname, text),
            })
        return results


__all__ = [
    "_clean_numeric_tokens",
    "_is_single_line_flat_box",
    "should_verify_shop_nameplate",
    "parse_population_text",
    "parse_ocr_decision",
    "SlotOcrPipeline",
]
