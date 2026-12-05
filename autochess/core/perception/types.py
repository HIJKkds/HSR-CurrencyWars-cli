# -*- coding: utf-8 -*-
"""core/perception/types.py - 类型化感知底座（数值读数 / 阶段结果 / 补丁 / 帧契约）。

本模块是感知层唯一的「类型事实源」：`parse_numeric_reading` 是 gold / hp / pop / stage
四类 HUD 数值的唯一严格解析器；`StageOutcome` 让每个识别子阶段独立上报状态；
`DetPatch` 承载并发阶段的只读补丁；`FrameSpec` 记录帧尺寸 / 坐标空间 / DPI 契约。
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Literal, Optional, Sequence, Tuple

__all__ = [
    "NumericKind", "NumericReading", "StageStatus", "StageOutcome", "DetPatch", "FrameSpec",
    "FRAME_SPACES", "merge_det_patches", "parse_numeric_reading", "parse_population_pair",
]

NumericKind = Literal["gold", "hp", "pop", "stage"]
StageStatus = Literal["ok", "degraded", "failed", "skipped"]
FrameSpace = Literal["capture", "client", "screen"]
FRAME_SPACES: Tuple[str, ...] = ("capture", "client", "screen")

# OCR 常见字符混淆（仅对「纯数字候选词元」生效，避免把 BOSS/HP 之类的英文词误转数字）
_CONFUSION_TRANS = str.maketrans({"O": "0", "o": "0", "I": "1", "l": "1", "|": "1", "!": "1", "S": "5", "s": "5", "B": "8"})
_CONFUSION_CHARS = "0123456789OoIl|!SsB"
_RE_NUMERIC_TOKEN = re.compile("^[" + re.escape(_CONFUSION_CHARS) + "]+$")
_RE_TOKEN_PARTS = re.compile(r"[0-9OoIl|!SsB]+|[^0-9OoIl|!SsB]+")
# 千分位分隔符（半角/全角逗号、空格、窄空格、撇号、下划线）仅在右侧恰好是 3 位数字时移除，
# 避免把 "G10 01250" 误并成 1001250
_RE_THOUSANDS = re.compile(r"(?<=\d)(?:[,，\u00a0\u2009\u202f\u0027’_]|\s)(?=\d{3}(?!\d))")
_RE_DIGITS = re.compile(r"\d+")
_RE_INTEGER = re.compile(r"^\d+$")
_RE_CJK = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_RE_POP_SLASH = re.compile(r"(\d{1,2})\s*[/\\／|Il!]\s*(\d{1,2})")
_RE_STAGE_PAIR = re.compile(r"(\d{1,2})\s*[-–—~～]\s*(\d{1,2})")
_RE_FULLWIDTH_DIGITS = {ord(c): str(i) for i, c in enumerate("０１２３４５６７８９")}

# 各类数值的合法区间（越界即 out_of_range，绝不夹带噪声放行）
GOLD_RANGE: Tuple[int, int] = (0, 9_999_999)
HP_RANGE: Tuple[int, int] = (0, 999)
POP_RANGE: Tuple[int, int] = (0, 12)
POP_MAX_RANGE: Tuple[int, int] = (1, 12)
STAGE_MAJOR_RANGE: Tuple[int, int] = (1, 99)
STAGE_MINOR_RANGE: Tuple[int, int] = (1, 12)


@dataclass(frozen=True)
class NumericReading:
    """一次数值读数：成功与失败都显式建模（reason = ok / empty / malformed / out_of_range）。"""

    value: Optional[int]
    confidence: float
    reason: str
    raw_text: str
    pair: Optional[Tuple[int, int]] = None

    @property
    def ok(self) -> bool:
        return self.reason == "ok" and self.value is not None

    def to_dict(self) -> Dict[str, Any]:
        return {"value": self.value, "confidence": round(float(self.confidence), 4), "reason": self.reason,
                "raw_text": self.raw_text, "pair": list(self.pair) if self.pair is not None else None}


@dataclass(frozen=True)
class StageOutcome:
    """单个感知子阶段的执行结果（供 extra_info["stages"] 结构化上报）。"""

    stage: str
    status: StageStatus
    reason: str = ""
    duration_ms: float = 0.0

    def __post_init__(self) -> None:
        if self.status not in ("ok", "degraded", "failed", "skipped"):
            raise ValueError(f"非法 StageStatus: {self.status!r}")

    @property
    def ok(self) -> bool:
        return self.status in ("ok", "skipped")

    def to_dict(self) -> Dict[str, Any]:
        return {"stage": str(self.stage), "status": str(self.status), "reason": str(self.reason or ""),
                "duration_ms": round(max(0.0, float(self.duration_ms)), 3)}


@dataclass(frozen=True)
class DetPatch:
    """并发子线程产出的只读补丁：只描述要写到第几个检测框的哪些字段。"""

    det_index: int
    updates: Dict[str, Any]
    source: str

    def __post_init__(self) -> None:
        if int(self.det_index) < 0:
            raise ValueError(f"DetPatch.det_index 不能为负: {self.det_index!r}")
        if not isinstance(self.updates, dict):
            raise TypeError("DetPatch.updates 必须是 dict")

    def apply(self, detections: Sequence[Dict[str, Any]]) -> bool:
        """把补丁合并到目标检测框；索引越界或对象非法时安全跳过并返回 False。"""
        idx = int(self.det_index)
        if idx < 0 or idx >= len(detections) or not isinstance(detections[idx], dict):
            return False
        detections[idx].update(self.updates)
        return True

    def to_dict(self) -> Dict[str, Any]:
        return {"det_index": int(self.det_index), "updates": dict(self.updates), "source": str(self.source)}


def merge_det_patches(detections: List[Dict[str, Any]], patches: Iterable[DetPatch]) -> List[DetPatch]:
    """单线程按给定顺序合并补丁，返回实际生效的补丁列表（顺序即优先级，后者覆盖前者）。"""
    applied: List[DetPatch] = []
    for patch in patches:
        if isinstance(patch, DetPatch) and patch.apply(detections):
            applied.append(patch)
    return applied


@dataclass(frozen=True)
class FrameSpec:
    """帧尺寸 / 坐标空间 / DPI 契约（取代散落各处的隐式约定）。"""

    width: int
    height: int
    space: FrameSpace = "capture"
    dpi_aware: bool = False
    dpi_scale: float = 1.0

    def __post_init__(self) -> None:
        if self.space not in FRAME_SPACES:
            raise ValueError(f"非法 FrameSpec.space: {self.space!r}（仅支持 {FRAME_SPACES}）")
        if int(self.width) <= 0 or int(self.height) <= 0:
            raise ValueError(f"FrameSpec 尺寸必须为正: {self.width!r}x{self.height!r}")

    @property
    def aspect_ratio(self) -> float:
        return float(self.width) / float(self.height)

    @property
    def pixel_count(self) -> int:
        return int(self.width) * int(self.height)

    def is_16_9(self, tolerance: float = 0.01) -> bool:
        return abs(self.aspect_ratio - (16.0 / 9.0)) <= float(tolerance)

    def to_dict(self) -> Dict[str, Any]:
        return {"width": int(self.width), "height": int(self.height), "space": str(self.space),
                "dpi_aware": bool(self.dpi_aware), "dpi_scale": round(float(self.dpi_scale), 4)}


def _fail(raw_text: str, reason: str) -> NumericReading:
    return NumericReading(value=None, confidence=0.0, reason=reason, raw_text=raw_text, pair=None)


def _normalize_text(text: str) -> str:
    """全角数字归一化 + 零宽字符剔除（保留原始间距语义，供千分位识别）。"""
    out = str(text).translate(_RE_FULLWIDTH_DIGITS)
    for ch in ("\u200b", "\u200c", "\u200d", "\ufeff"):
        out = out.replace(ch, "")
    return out


def _clean_numeric_tokens(text: str) -> str:
    """只对「纯混淆数字词元」做 O->0 / I->1 / S->5 / B->8 纠偏，绝不改动英文单词。"""
    if not text:
        return ""
    parts = _RE_TOKEN_PARTS.findall(text)
    return "".join(p.translate(_CONFUSION_TRANS) if _RE_NUMERIC_TOKEN.match(p) else p for p in parts)


def _has_only_numeric_glyphs(text: str) -> bool:
    """判断文本是否本身就是数字串（仅数字与千分位分隔符），用于置信度分级。"""
    stripped = _RE_THOUSANDS.sub("", text).strip()
    return bool(stripped) and bool(_RE_INTEGER.match(stripped))


def _parse_integer(text: str) -> Optional[int]:
    """从一段可能夹杂千分位/混淆字符的文本中抽取唯一整数；抽取不出或有噪声时返回 None。"""
    if not text:
        return None
    candidate = _RE_THOUSANDS.sub("", _clean_numeric_tokens(text)).strip()
    if not candidate:
        return None
    digits = _RE_DIGITS.findall(candidate)
    if not digits:
        return None
    if len(digits) > 1:
        # 多个数字块之间若夹着非分隔符残留，说明混入噪声（如 "12 金币"），严格拒绝而不是猜一个
        residual = re.sub(r"[\s,，\u00a0\u2009\u202f\u0027’_\-–—~～.:：/\\|]+", "", _RE_DIGITS.sub("", candidate))
        if residual.strip():
            return None
    try:
        return int("".join(digits))
    except (TypeError, ValueError):
        return None


def _accept_pop(cur: int, mx: int, *, allow_overcap: bool = False) -> Optional[Tuple[int, int]]:
    lo, hi = POP_RANGE
    lo_max, hi_max = POP_MAX_RANGE
    if not (lo <= cur <= hi and lo_max <= mx <= hi_max):
        return None
    return (cur, mx) if (allow_overcap or cur <= mx) else None


def _split_population_digits(digits: str, *, explicit_separator: bool = False) -> Optional[Tuple[int, int]]:
    """从「斜杠被吞掉」的数字串恢复 (当前人口, 上限)：覆盖 24 / 214 / 410 / 1010 / 12110 等边界。

    explicit_separator=True 表示斜杠确实存在（仅被误识为 "1"），分裂点唯一、不再强制 cur <= max；
    纯粘连形态仍有歧义，必须用 cur <= max 收敛。
    """
    if not digits or not digits.isdigit():
        return None
    n = len(digits)
    if n == 2:
        return _accept_pop(int(digits[0]), int(digits[1]))
    if n == 3:
        if digits.endswith("10"):
            got = _accept_pop(int(digits[0]), 10, allow_overcap=explicit_separator)
            if got is not None:
                return got
        if digits[1] == "1":
            # 斜杠被误识为 "1"："214" -> (2, 4)，"315" -> (3, 5)
            got = _accept_pop(int(digits[0]), int(digits[2]), allow_overcap=True)
            if got is not None:
                return got
        return None
    if n in (4, 5):
        # "1210" / "1010" -> (12, 10) / (10, 10)：上限固定为 2 位 "10"
        if digits.endswith("10"):
            head = digits[:-2]
            if head and head.isdigit():
                got = _accept_pop(int(head), 10, allow_overcap=True)
                if got is not None:
                    return got
        # 斜杠误识为 "1" 的粘连形态："12110" -> "12" + "1" + "10"，"10110" -> "10" + "1" + "10"
        for left_len in (1, 2):
            right_len = n - left_len - 1
            if right_len < 1 or right_len > 2 or digits[left_len] != "1":
                continue
            got = _accept_pop(int(digits[:left_len]), int(digits[left_len + 1:]), allow_overcap=True)
            if got is not None:
                return got
    return None


_RE_POP_TRUE_SLASH_RAW = re.compile(r"([0-9OoIl|!SsB]{1,2})\s*[/\\／]\s*([0-9OoIl|!SsB]{1,2})")
_RE_POP_CONFUSED_SLASH_RAW = re.compile(r"([0-9OoSsB]{1,2})\s*[|Il!]\s*([0-9OoSsB]{1,2})")


def _parse_population(raw: str, normalized: str) -> NumericReading:
    # 1. Split explicit slash (/ \ ／ or confused | I l !) before token confusion cleaning
    m_raw = _RE_POP_TRUE_SLASH_RAW.search(normalized) or _RE_POP_CONFUSED_SLASH_RAW.search(normalized)
    if m_raw:
        cur_s = _clean_numeric_tokens(m_raw.group(1))
        max_s = _clean_numeric_tokens(m_raw.group(2))
        if cur_s.isdigit() and max_s.isdigit():
            cur, mx = int(cur_s), int(max_s)
            if POP_RANGE[0] <= cur <= POP_RANGE[1] and POP_MAX_RANGE[0] <= mx <= POP_MAX_RANGE[1]:
                return NumericReading(value=cur, confidence=0.95, reason="ok", raw_text=raw, pair=(cur, mx))
            return _fail(raw, "out_of_range")
    signature = _clean_numeric_tokens(normalized)
    m = _RE_POP_SLASH.search(signature)
    if m:
        cur_s, max_s = m.group(1), m.group(2)
        if cur_s.isdigit() and max_s.isdigit():
            cur, mx = int(cur_s), int(max_s)
            if POP_RANGE[0] <= cur <= POP_RANGE[1] and POP_MAX_RANGE[0] <= mx <= POP_MAX_RANGE[1]:
                return NumericReading(value=cur, confidence=0.95, reason="ok", raw_text=raw, pair=(cur, mx))
            return _fail(raw, "out_of_range")
    # 2. 无斜杠：从数字粘连串恢复
    digits_groups = _RE_DIGITS.findall(signature)
    if not digits_groups:
        return _fail(raw, "malformed")
    if len(digits_groups) >= 2:
        cur, mx = int(digits_groups[0]), int(digits_groups[1])
        if POP_RANGE[0] <= cur <= POP_RANGE[1] and POP_MAX_RANGE[0] <= mx <= POP_MAX_RANGE[1]:
            return NumericReading(value=cur, confidence=0.9, reason="ok", raw_text=raw, pair=(cur, mx))
        return _fail(raw, "out_of_range")
    pair = _split_population_digits(digits_groups[0])
    if pair is None:
        return _fail(raw, "malformed")
    cur, mx = pair
    return NumericReading(value=cur, confidence=0.8, reason="ok", raw_text=raw, pair=(cur, mx))


def _parse_stage(raw: str, normalized: str) -> NumericReading:
    signature = _clean_numeric_tokens(normalized)
    m = _RE_STAGE_PAIR.search(signature)
    if m:
        major, minor = int(m.group(1)), int(m.group(2))
        if STAGE_MAJOR_RANGE[0] <= major <= STAGE_MAJOR_RANGE[1] and STAGE_MINOR_RANGE[0] <= minor <= STAGE_MINOR_RANGE[1]:
            return NumericReading(value=minor, confidence=0.95, reason="ok", raw_text=raw, pair=(major, minor))
        return _fail(raw, "out_of_range")
    value = _parse_integer(signature)
    if value is None:
        return _fail(raw, "malformed")
    if not (STAGE_MINOR_RANGE[0] <= value <= 99):
        return _fail(raw, "out_of_range")
    confidence = 0.95 if _has_only_numeric_glyphs(normalized) else 0.8
    return NumericReading(value=value, confidence=confidence, reason="ok", raw_text=raw, pair=None)


def parse_population_pair(text: str) -> Optional[Tuple[int, int]]:
    """严格解析人口文本为 (当前, 上限)；无法确定或越界时返回 None。"""
    reading = parse_numeric_reading("pop", text)
    return reading.pair if reading.reason == "ok" else None


def parse_numeric_reading(kind: NumericKind, text: str) -> NumericReading:
    """gold / hp / pop / stage 四类 HUD 数值的唯一严格解析入口。

    契约：千分位完整支持；解析失败绝不静默折算成 0（value=None + 明确 reason）；
    pop 支持斜杠、粘连（"24"）与斜杠被误识为 "1"（"214" / "12110"）等边界；
    hp 做 0~999 区间校验，gold 允许到 7 位（破千不再被拒收）。
    """
    if kind not in ("gold", "hp", "pop", "stage"):
        raise ValueError(f"parse_numeric_reading 不支持的类型: {kind!r}")
    raw = "" if text is None else str(text)
    if not raw.strip():
        return _fail(raw, "empty")
    normalized = _normalize_text(raw).strip()
    if not normalized:
        return _fail(raw, "empty")
    if kind == "pop":
        return _parse_population(raw, normalized)
    if kind == "stage":
        return _parse_stage(raw, normalized)
    # gold / hp：纯整数（可含千分位）；混入中文/英文业务词说明是噪声文本，严格拒绝
    if _RE_CJK.search(normalized):
        return _fail(raw, "malformed")
    value = _parse_integer(normalized)
    if value is None:
        return _fail(raw, "malformed")
    lo, hi = GOLD_RANGE if kind == "gold" else HP_RANGE
    if not (lo <= value <= hi):
        return _fail(raw, "out_of_range")
    confidence = 0.95 if _has_only_numeric_glyphs(normalized) else 0.8
    return NumericReading(value=value, confidence=confidence, reason="ok", raw_text=raw, pair=None)