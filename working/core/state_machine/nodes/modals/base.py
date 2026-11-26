# -*- coding: utf-8 -*-
"""
core/state_machine/nodes/modals/base.py - 特殊多选弹窗插件协议、注册表与共享辅助工具
"""
from __future__ import annotations

import difflib
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, Sequence, Set, Tuple, runtime_checkable

from core.decision.equipment_engine import is_functional_item
from core.infra.action import ActionExecutor
from core.season.repository import get_data_repository
from core.settings import GLOBAL_SETTINGS
from core.state_machine.base import ActionResult
from core.state_machine.context import PerceptionContext
from core.state_machine.subtasks import (
    click_target,
    extract_detection_ocr_text,
    get_ctx_resolution,
)

logger = logging.getLogger("StateNodes.SpecialModals")

_FALLBACK_BG_EXCLUDE_KWS: Tuple[str, ...] = ("出战", "主角选择", "幕间茶歇", "幕后茶歇", "行动中")
_FALLBACK_CONFIRM_KWS: Tuple[str, ...] = ("确认选择", "确认", "确定", "选择", "领取", "认选择")


def get_special_modal_ui_keywords() -> Dict[str, Any]:
    """从 DataRepository 只读获取 special_multi_select UI 词典分组。"""
    try:
        kw = get_data_repository().get_ui_keywords("special_multi_select")
        return kw if isinstance(kw, dict) else {}
    except Exception:
        return {}


def load_modal_config(db_path: Optional[Path], weight_key: str) -> Dict[str, Any]:
    """通过 DataRepository (mtime_ns 缓存) 加载特殊多选权重配置，消除热路径直接读盘。"""
    try:
        if db_path is not None:
            p = Path(db_path)
            data = get_data_repository(p.parent).get_json(p.name, default={})
        else:
            data = get_data_repository().get_weights(weight_key)
        return data if isinstance(data, dict) else {}
    except Exception as exc:
        logger.debug("通过 DataRepository 加载弹窗配置失败 (%s): %s", weight_key, exc)
        return {}


def fuzzy_match_score(keyword: str, text: str) -> float:
    """对中文词条做容错模糊匹配（精确子串返回 1.0，否则滑窗 SequenceMatcher 相似度）。"""
    kw = "".join(str(keyword or "").split())
    txt = "".join(str(text or "").split())
    if not kw or not txt:
        return 0.0
    if kw in txt:
        return 1.0
    klen = len(kw)
    if klen <= 1:
        return 0.0
    best = difflib.SequenceMatcher(None, kw, txt).ratio()
    if len(txt) > klen:
        for i in range(0, len(txt) - klen + 1):
            win = txt[i : i + klen]
            r = difflib.SequenceMatcher(None, kw, win).ratio()
            if r > best:
                best = r
                if best >= 0.99:
                    break
    return best


def det_center(det: Dict[str, Any]) -> Tuple[int, int]:
    """提取检测框中心坐标。"""
    c = det.get("center")
    if isinstance(c, (list, tuple)) and len(c) >= 2 and (c[0] or c[1]):
        return int(c[0]), int(c[1])
    b = det.get("box")
    if isinstance(b, (list, tuple)) and len(b) >= 4 and float(b[2]) > float(b[0]):
        return int(round((float(b[0]) + float(b[2])) * 0.5)), int(round((float(b[1]) + float(b[3])) * 0.5))
    return (0, 0)


def find_modal_confirm_button(ctx: PerceptionContext) -> Optional[Dict[str, Any]]:
    """定位特殊多选弹窗的确认按钮：
    从当前帧所有 btn_battle/btn_confirm 中，排除背景按钮关键词；
    关键词优先从 data/ui_keywords.yaml 读取。
    """
    dets = getattr(ctx, "detections", []) or []
    battle_btns = [d for d in dets if d.get("class_name") in ("btn_battle", "btn_confirm")]
    if not battle_btns:
        return None

    ui_kw = get_special_modal_ui_keywords()
    exclude_kws = tuple(ui_kw.get("bg_battle_exclude_keywords") or _FALLBACK_BG_EXCLUDE_KWS)
    confirm_kws = tuple(ui_kw.get("modal_confirm_keywords") or _FALLBACK_CONFIRM_KWS)

    non_bg_btns: List[Tuple[Dict[str, Any], str]] = []
    no_ocr_btns: List[Dict[str, Any]] = []
    for btn in battle_btns:
        txt = "".join(str(extract_detection_ocr_text(btn, ctx) or "").split())
        if any(kw in txt for kw in exclude_kws if kw):
            continue
        if txt:
            non_bg_btns.append((btn, txt))
        else:
            no_ocr_btns.append(btn)

    if non_bg_btns:
        for btn, txt in non_bg_btns:
            if any(kw in txt for kw in confirm_kws if kw):
                return btn
        return non_bg_btns[0][0]

    if len(battle_btns) >= 2 and no_ocr_btns:
        rightmost = max(battle_btns, key=lambda b: (det_center(b)[0], det_center(b)[1]))
        candidates = [b for b in no_ocr_btns if b is not rightmost]
        if candidates:
            return candidates[0]

    return None


def click_safe_exit(executor: ActionExecutor, ctx: PerceptionContext) -> bool:
    """点击左下角安全空位退出特殊多选弹窗。"""
    cap_w, cap_h = get_ctx_resolution(ctx)
    rx, ry = getattr(GLOBAL_SETTINGS.bench, "bench_zone_sell_left", (0.0475, 0.85))
    px = max(4, int(round(cap_w * float(rx))))
    py = max(4, int(round(cap_h * float(ry))))
    d = 16
    safe_target = {
        "center": (px, py),
        "box": [max(0, px - d), max(0, py - d), min(cap_w, px + d), min(cap_h, py + d)],
    }
    return bool(click_target(executor, safe_target, ctx=ctx))


def resolve_role_name(policy_engine: Any, raw_name: str) -> str:
    clean = str(raw_name or "").strip()
    if not clean:
        return ""
    if policy_engine is not None and hasattr(policy_engine, "resolve_role_name"):
        try:
            r = policy_engine.resolve_role_name(clean)
            if r:
                return str(r).strip()
        except Exception:
            pass
    return clean


def extract_role_from_ocr(text: str, candidate_pool: Sequence[str]) -> Optional[str]:
    """从单张 slot_shop 的 OCR 文本中匹配指定候选池中的角色名。"""
    clean = "".join(str(text or "").split())
    if not clean:
        return None
    for role in sorted(set(candidate_pool), key=len, reverse=True):
        if role and role in clean:
            return role
    return None


def extract_equipment_from_ocr(
    text: str,
    eq_overrides: Dict[str, Any],
    equipment_mgr: Any = None,
) -> Optional[str]:
    """从单张 slot_shop 的 OCR 文本中识别已知装备名称。"""
    clean = "".join(str(text or "").split())
    if not clean:
        return None

    known_names: Set[str] = set()
    if eq_overrides:
        known_names.update(str(k).strip() for k in eq_overrides.keys() if str(k).strip())
    if equipment_mgr is not None:
        for attr in (
            "_equipment_weights",
            "_basic_items",
            "_advanced_items",
            "_advanced_to_components",
            "equipment_weights",
            "advanced_items",
            "basic_items",
        ):
            col = getattr(equipment_mgr, attr, None)
            if isinstance(col, dict):
                known_names.update(str(k).strip() for k in col.keys() if str(k).strip())
            elif isinstance(col, (set, list, tuple)):
                known_names.update(str(k).strip() for k in col if str(k).strip())
        try:
            from core.season.manager import get_season_manager

            mgr = get_season_manager()
            if mgr and getattr(mgr, "equipment", None):
                known_names.update(str(k).strip() for k in mgr.equipment.keys() if str(k).strip())
        except Exception:
            pass

    for eq_name in sorted((n for n in known_names if len(n) >= 2), key=len, reverse=True):
        if eq_name in clean:
            if equipment_mgr is not None and hasattr(equipment_mgr, "resolve_equipment_name"):
                return equipment_mgr.resolve_equipment_name(eq_name) or eq_name
            return eq_name
    return None


def score_equipment_option(
    std_name: str,
    eq_overrides: Dict[str, Any],
    policy_engine: Any = None,
    board_ledger: Any = None,
    equipment_mgr: Any = None,
) -> float:
    """计算装备选择类分支的综合权重（装备自身权重 + 可选覆盖 + 场上角色需求加权）。"""
    score = 0.0
    if std_name in eq_overrides:
        ov = eq_overrides[std_name]
        score = float(ov.get("weight", 0.0) if isinstance(ov, dict) else ov)
    elif equipment_mgr is not None and hasattr(equipment_mgr, "calculate_item_score"):
        try:
            score = float(equipment_mgr.calculate_item_score(std_name))
        except Exception:
            score = 0.0

    if not std_name or is_functional_item(std_name) or equipment_mgr is None:
        return score

    three_kw = get_data_repository().get_ui_keywords("three_card_and_modal")
    emblem_suffix = str(three_kw.get("emblem_suffix") or "星徽")
    main_bond = getattr(policy_engine, "main_bond", None) if policy_engine else None
    if main_bond and f"{main_bond}{emblem_suffix}" == std_name:
        return score + 65.0

    field_slots = list(getattr(board_ledger, "field_slots", []) or []) if board_ledger else []
    field_roles: List[Tuple[float, str]] = []
    seen: Set[str] = set()
    for f in field_slots:
        if not getattr(f, "is_occupied", False):
            continue
        rn = resolve_role_name(policy_engine, getattr(f, "role_name", ""))
        if not rn or rn in seen:
            continue
        seen.add(rn)
        r_sc = float(policy_engine.calculate_role_score(rn)) if policy_engine else 100.0
        field_roles.append((r_sc, rn))
    field_roles.sort(key=lambda x: x[0], reverse=True)

    for carry_idx, (_sc, rn) in enumerate(field_roles):
        opts = equipment_mgr.get_character_optimal_equipments(rn)
        if not opts:
            continue
        carry_decay = max(0.4, 1.0 - carry_idx * 0.2)
        if std_name in opts:
            rank = opts.index(std_name)
            return score + (50.0 + (6 - rank) * 5.0) * carry_decay
        for rank, adv in enumerate(opts):
            comps = equipment_mgr.get_advanced_item_components(adv)
            if comps and (std_name == comps[0] or std_name == comps[1]):
                return score + (15.0 + (6 - rank) * 1.5) * carry_decay
    return score


@dataclass
class SpecialModalContext:
    """特殊多选弹窗处理插件的标准化输入上下文。"""

    node: Any
    ctx: PerceptionContext
    shop_cards: List[Dict[str, Any]]
    cards_with_ocr: List[Tuple[Dict[str, Any], str]]
    all_card_text: str
    full_ocr_text: str
    modal_confirm_btn: Optional[Dict[str, Any]]
    special_cfg: Dict[str, Any] = field(default_factory=dict)
    dreamweave_cfg: Dict[str, Any] = field(default_factory=dict)
    chimera_cfg: Dict[str, Any] = field(default_factory=dict)
    ui_keywords: Dict[str, Any] = field(default_factory=dict)
    special_prefs: Dict[str, Any] = field(default_factory=dict)

    @property
    def policy_engine(self) -> Any:
        return getattr(self.node, "policy_engine", None)

    @property
    def board_ledger(self) -> Any:
        return getattr(self.node, "board_ledger", None)

    @property
    def equipment_mgr(self) -> Any:
        return getattr(self.node, "equipment_mgr", None)


@runtime_checkable
class SpecialModalHandler(Protocol):
    """特殊多选弹窗插件接口协议。"""

    name: str
    priority: int

    def match(self, modal_ctx: SpecialModalContext) -> Optional[Any]:
        ...

    def execute(
        self,
        modal_ctx: SpecialModalContext,
        matched: Any,
        executor: ActionExecutor,
    ) -> ActionResult:
        ...


class SpecialModalRegistry:
    """按优先级与注册顺序调度的特殊多选弹窗插件注册表。"""

    def __init__(self) -> None:
        self._entries: List[Tuple[int, int, SpecialModalHandler]] = []
        self._seq: int = 0

    def register(self, handler: SpecialModalHandler) -> None:
        self._entries = [e for e in self._entries if e[2].name != handler.name]
        self._seq += 1
        self._entries.append((int(handler.priority), self._seq, handler))
        self._entries.sort(key=lambda item: (item[0], item[1]))

    def unregister(self, name: str) -> None:
        self._entries = [e for e in self._entries if e[2].name != name]

    @property
    def handlers(self) -> Tuple[SpecialModalHandler, ...]:
        return tuple(item[2] for item in self._entries)

    def dispatch(
        self,
        modal_ctx: SpecialModalContext,
        executor: ActionExecutor,
    ) -> Optional[ActionResult]:
        for handler in self.handlers:
            matched = handler.match(modal_ctx)
            if matched is not None:
                return handler.execute(modal_ctx, matched, executor)
        return None


__all__ = [
    "SpecialModalContext",
    "SpecialModalHandler",
    "SpecialModalRegistry",
    "click_safe_exit",
    "det_center",
    "extract_equipment_from_ocr",
    "extract_role_from_ocr",
    "find_modal_confirm_button",
    "fuzzy_match_score",
    "get_special_modal_ui_keywords",
    "load_modal_config",
    "resolve_role_name",
    "score_equipment_option",
]
