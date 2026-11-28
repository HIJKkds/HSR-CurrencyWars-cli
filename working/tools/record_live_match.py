# -*- coding: utf-8 -*-
"""
tools/record_live_match.py - 货币战争实战被动观察记录脚本（记录 2/3/4 全流程决策日志）

特点：
- 100% 纯被动只读采集：零鼠标/键盘注入，完全不干扰玩家手动游玩；
- 通过 StarRailCapture (WGC/BitBlt) + LiveGameRecognizer (YOLO + DeepMetric + RapidOCR + 1~4★模板)
  以低开销轮询（默认 0.8s/帧，静止帧自动跳过推理）实时追踪整局状态变化；
- 严格遵守公开发布「账号无关 (Account-Agnostic)」原则：仅记录通用局内状态与操作信号，不写入个人练度偏好；
- 完整覆盖三大核心训练信号（结构化 JSONL 实时落盘，Ctrl+C 安全收尾）：
  (2) 选阵 / 买卖 / 搜牌 / 升本决策 (`prep_decision`)：阶段、血量、金币、人口、商店 5 格、
      前后排与备战席角色/星级变化、模型实时 Top-3 推荐对比、推断的玩家买/卖/D/升本动作；
  (3) 站位 / 装备分配 & 单回合战果 (`combat_enter` / `combat_result`)：进入战斗前最终前/后排站位
      （含奇遇伙伴后排单位如「杨叔」标注 `is_partner_unit`）、星级、装备归属，以及战后 ΔHP 与单回合胜负；
  (4) 特殊弹窗 / 投资环境 / 投资策略 / 奇遇多选一 / 梦境交织 (`modal_opened` / `modal_resolved`)：
      动态锚定卡框上方标题栏 OCR + 全部候选卡全文 + 弹窗关闭后由血量/金币/背包/阵容差值反推的实际选择。

用法：
  A:\StarRailAutoChess\YOLO\.venv\Scripts\python.exe tools/record_live_match.py
  可选参数：
    --interval 0.8      采样间隔秒数（默认 0.8s）
    --backend wgc       截屏后端 wgc / bitblt（默认 wgc，失败自动回退 bitblt）
    --save-modals       弹窗出现时额外保存 JPG 截图便于复盘（默认开启）
    --out <path>        自定义输出 JSONL 路径
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import signal
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.decision.lineup_model_scorer import LineupModelScorer
from core.infra.capture import StarRailCapture
from core.perception._recognizer.slot_ocr_pipeline import parse_population_text
from core.perception.recognizer import LiveGameRecognizer
from core.season.fuzzy_matcher import extract_stage_code
from core.season.manager import get_season_manager

DEFAULT_LOG_DIR = PROJECT_ROOT / "data" / "ml" / "live_match_logs"
PARTNER_FIELD_UNITS: Set[str] = {"杨叔", "ys", "奇遇伙伴·杨叔"}

_MODAL_HEADER_KEYWORDS: Tuple[str, ...] = (
    "投资环境",
    "投资策略",
    "主角光环",
    "梦境交织",
    "进行共舞",
    "幕间茶歇",
    "幕后茶歇",
    "奇遇伙伴",
    "巡海游侠",
    "奇美拉",
    "列车商店",
    "翡翠黑市",
    "补给",
    "星徽",
    "选择",
)
_CONFIRM_KEYWORDS: Tuple[str, ...] = ("确认选择", "确认", "确定", "领取", "选择")
_BATTLE_KEYWORDS: Tuple[str, ...] = ("出战", "战斗", "开始战斗", "开战")
_RE_DIGITS = re.compile(r"\d+")


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="milliseconds")


def _det_center(det: Dict[str, Any]) -> Tuple[int, int]:
    c = det.get("center")
    if isinstance(c, (list, tuple)) and len(c) >= 2 and (c[0] or c[1]):
        return int(c[0]), int(c[1])
    b = det.get("box")
    if isinstance(b, (list, tuple)) and len(b) >= 4:
        return int(round((float(b[0]) + float(b[2])) * 0.5)), int(round((float(b[1]) + float(b[3])) * 0.5))
    return (0, 0)


def _extract_det_ocr_text(det: Dict[str, Any]) -> str:
    ocr = det.get("ocr")
    if isinstance(ocr, dict):
        return str(ocr.get("raw_text") or ocr.get("text") or "").strip()
    if isinstance(ocr, str):
        return ocr.strip()
    return ""


def _parse_int_from_det(det: Optional[Dict[str, Any]], *, max_val: int = 9999) -> Optional[int]:
    if not det:
        return None
    ocr = det.get("ocr")
    if isinstance(ocr, dict) and ocr.get("extracted_value") is not None:
        try:
            v = int(ocr["extracted_value"])
            if 0 <= v <= max_val:
                return v
        except (TypeError, ValueError):
            pass
    txt = _extract_det_ocr_text(det)
    nums = _RE_DIGITS.findall(txt)
    if nums:
        v = int(nums[0])
        if 0 <= v <= max_val:
            return v
    return None


def _frame_thumb_hash(frame: np.ndarray) -> str:
    small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (64, 36), interpolation=cv2.INTER_AREA)
    q = (small // 16).astype(np.uint8)
    return hashlib.blake2b(q.tobytes(), digest_size=8).hexdigest()


class LiveMatchRecorder:
    """被动实战对局观察与 2/3/4 决策日志记录器。"""

    def __init__(
        self,
        *,
        out_path: Path,
        interval: float = 0.8,
        backend: str = "wgc",
        save_modals: bool = True,
    ) -> None:
        self.out_path = Path(out_path)
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self.frames_dir = self.out_path.parent / f"{self.out_path.stem}_frames"
        self.interval = max(0.25, float(interval))
        self.backend = backend
        self.save_modals = bool(save_modals)

        self.season_mgr = get_season_manager()
        self.recognizer = LiveGameRecognizer()
        self.scorer = LineupModelScorer()
        self.capture = StarRailCapture(backend=backend)

        self._running = True
        self._fp = None
        self._event_seq = 0
        self._counts: Counter = Counter()
        self._last_thumb_hash: str = ""

        # 持续状态追踪
        self._phase: str = "unknown"  # prep | combat | modal | settlement | unknown
        self._last_stage: str = ""
        self._last_hp: Optional[int] = None
        self._pending_hp: Optional[int] = None
        self._pending_hp_hits: int = 0
        self._last_gold: Optional[int] = None
        self._last_pop: Tuple[Optional[int], Optional[int]] = (None, None)
        self._partner_name: str = ""
        self._environment: str = ""
        self._strategies: List[str] = []

        # 备战态追踪 (2)
        self._last_prep_sig: Optional[str] = None
        self._last_prep_state: Optional[Dict[str, Any]] = None

        # 战斗态追踪 (3)
        self._combat_enter_state: Optional[Dict[str, Any]] = None
        self._combat_enter_mono: float = 0.0
        self._combat_blank_frames: int = 0
        self._combat_miss_frames: int = 0
        self._round_wins: int = 0
        self._round_losses: int = 0

        # 弹窗追踪 (4)
        self._active_modal: Optional[Dict[str, Any]] = None
        self._modal_miss_frames: int = 0
        self._modal_saved_count: int = 0

        # 结算追踪
        self._settlement_saved: bool = False

    def stop(self) -> None:
        self._running = False

    def _emit(self, event_type: str, payload: Dict[str, Any]) -> None:
        self._event_seq += 1
        self._counts[event_type] += 1
        rec = {
            "seq": self._event_seq,
            "ts": _now_iso(),
            "event": event_type,
            **payload,
        }
        if self._fp is not None:
            self._fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
            self._fp.flush()

    def _ocr_box(self, frame: np.ndarray, box: List[int]) -> str:
        ocr_eng = getattr(self.recognizer, "ocr_engine", None)
        if ocr_eng is None:
            return ""
        try:
            try:
                res = ocr_eng.recognize_roi(frame, box=box, skip_detection=False)
            except TypeError:
                res = ocr_eng.recognize_roi(frame, box=box)
            if isinstance(res, (tuple, list)) and res:
                return str(res[0] or "").strip()
            return str(res or "").strip()
        except Exception:
            return ""

    def _extract_modal_header(self, frame: np.ndarray, cards: List[Dict[str, Any]]) -> str:
        """复用与 SpecialMultiSelectStateNode 完全一致的动态标题栏相对定位，绝非写死绝对像素。"""
        boxes = [c.get("box") for c in cards if isinstance(c.get("box"), (list, tuple)) and len(c["box"]) >= 4]
        if not boxes:
            return ""
        fh, fw = frame.shape[:2]
        min_x = min(int(round(float(b[0]))) for b in boxes)
        max_x = max(int(round(float(b[2]))) for b in boxes)
        min_y = min(int(round(float(b[1]))) for b in boxes)
        if min_y <= 16:
            return ""
        hx1 = max(0, min_x - int(round(fw * 0.08)))
        hx2 = min(fw, max_x + int(round(fw * 0.08)))
        hy1 = max(0, min_y - int(round(fh * 0.28)))
        hy2 = min(fh, max(hy1 + 1, min_y + 12))
        if hx2 <= hx1 or hy2 <= hy1:
            return ""
        return self._ocr_box(frame, [hx1, hy1, hx2, hy2])

    def _compute_active_bonds(self, front_units: List[Dict[str, Any]], back_units: List[Dict[str, Any]]) -> Dict[str, int]:
        counts: Counter = Counter()
        seen: Set[str] = set()
        chars = getattr(self.season_mgr, "characters", None) or {}
        for u in front_units + back_units:
            if u.get("is_partner_unit"):
                continue
            r = str(u.get("role") or "").strip()
            if not r or r in seen:
                continue
            seen.add(r)
            meta = chars.get(r)
            if meta is None:
                continue
            bonds = getattr(meta, "multi_bonds", None) or (meta.get("multi_bonds") if isinstance(meta, dict) else [])
            for b in bonds or ():
                bs = str(b or "").strip()
                if bs:
                    counts[bs] += 1
            ind = getattr(meta, "independent_bond", None) if not isinstance(meta, dict) else meta.get("independent_bond")
            if ind:
                counts[str(ind).strip()] += 1
        return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))

    def _parse_frame_state(self, frame: np.ndarray, rec: Dict[str, Any]) -> Dict[str, Any]:
        h, w = frame.shape[:2]
        dets: List[Dict[str, Any]] = list(rec.get("detections") or ())
        by_cls: Dict[str, List[Dict[str, Any]]] = {}
        for d in dets:
            by_cls.setdefault(str(d.get("class_name") or ""), []).append(d)

        # 1. HUD 数值（阶段 / 血量 / 金币 / 人口 / 奇遇伙伴）
        stage = ""
        for sd in by_cls.get("num_stage", ()):
            ocr = sd.get("ocr") or {}
            cand = str(ocr.get("extracted_value") or ocr.get("raw_text") or "").strip()
            parsed = extract_stage_code(cand)
            if parsed:
                stage = parsed
                break
        if stage:
            self._last_stage = stage

        hp = None
        for hd in by_cls.get("num_hp", ()):
            v = _parse_int_from_det(hd, max_val=200)
            if v is not None:
                hp = v
                break
        if hp is not None:
            # 防 OCR 丢十位/截断毛刺（例如 82->2、34->4、23->2、10->1、34->134）：
            # 1) 两位数被截成个位且恰为其个位/十位数字，且差值 >= 9 时，几乎必为 OCR 漏字（除非前值本身 <= 15 且真掉血）
            # 2) 大幅突变 (>30) 需连续 3 帧稳定确认，防止 2 帧残影误写入
            if self._last_hp is None:
                if 1 <= hp <= 120:
                    self._last_hp = hp
            else:
                is_digit_trunc = (
                    self._last_hp >= 10
                    and hp < 10
                    and str(hp) in str(self._last_hp)
                    and (self._last_hp - hp) >= 9
                )
                is_digit_prefix_spike = (hp > 100 and str(self._last_hp) in str(hp) and (hp - self._last_hp) >= 50)
                if is_digit_trunc or is_digit_prefix_spike:
                    # 仅当连续 4 帧且阶段发生推进时才允许接受极端跳变
                    if self._pending_hp == hp:
                        self._pending_hp_hits += 1
                    else:
                        self._pending_hp = hp
                        self._pending_hp_hits = 1
                    if self._pending_hp_hits >= 5 and hp == 0:
                        self._last_hp = 0
                        self._pending_hp = None
                        self._pending_hp_hits = 0
                elif abs(hp - self._last_hp) <= 30 and 0 <= hp <= 120:
                    self._last_hp = hp
                    self._pending_hp = None
                    self._pending_hp_hits = 0
                else:
                    if self._pending_hp == hp:
                        self._pending_hp_hits += 1
                    else:
                        self._pending_hp = hp
                        self._pending_hp_hits = 1
                    if self._pending_hp_hits >= 3 and (hp > 0 or self._last_hp <= 20):
                        self._last_hp = hp
                        self._pending_hp = None
                        self._pending_hp_hits = 0

        gold = None
        for gd in by_cls.get("num_gold", ()):
            v = _parse_int_from_det(gd, max_val=999)
            if v is not None:
                gold = v
                break
        if gold is not None:
            self._last_gold = gold

        pop_cur, pop_max = None, None
        for pd in by_cls.get("num_pop", ()):
            c, m = parse_population_text(_extract_det_ocr_text(pd))
            if c is not None and m is not None:
                pop_cur, pop_max = c, m
                break
        if pop_cur is not None and pop_max is not None:
            self._last_pop = (pop_cur, pop_max)

        for ptd in by_cls.get("slot_partner", ()):
            ptxt = _extract_det_ocr_text(ptd)
            if ptxt and len(ptxt) >= 2:
                self._partner_name = ptxt[:24]
                break

        # 2. 场上角色（分前排 / 后排）+ 穿戴装备关联
        raw_field = [d for d in by_cls.get("slot_front", ()) if not d.get("is_empty", False)]
        raw_bench = [d for d in by_cls.get("slot_bench", ()) if not d.get("is_empty", False)]
        raw_items = [d for d in by_cls.get("slot_item", ()) if not d.get("is_empty", False)]

        # 装备归属：右侧 (x >= 0.80w) 为背包散件/成装，左侧战场区按最近上方 slot_front 关联
        right_zone_x = w * 0.80
        bench_top_y = min((_det_center(b)[1] for b in raw_bench), default=int(h * 0.78)) - int(h * 0.05)

        field_entries: List[Dict[str, Any]] = []
        for fd in raw_field:
            cx, cy = _det_center(fd)
            rname = str(fd.get("name") or "").strip()
            raw_lbl = str(fd.get("raw_label") or "").strip()
            if not rname or rname.lower() == "empty":
                continue
            is_partner_u = (rname in PARTNER_FIELD_UNITS) or (raw_lbl.lower() == "ys")
            if is_partner_u:
                rname = "杨叔"
            field_entries.append({
                "role": rname,
                "star": int(fd.get("star") or fd.get("star_level") or (0 if is_partner_u else 1)),
                "sim": round(float(fd.get("similarity") or 0.0), 4),
                "center": [cx, cy],
                "box": fd.get("box"),
                "equipments": [],
                "is_partner_unit": is_partner_u,
            })

        bag_items: List[str] = []
        for it in raw_items:
            ix, iy = _det_center(it)
            iname = str(it.get("name") or "").strip()
            if not iname or iname.lower() == "empty":
                continue
            if ix >= right_zone_x:
                bag_items.append(iname)
            elif iy < bench_top_y and field_entries:
                # 关联到正上方最近的场上单位（装备位于角色卡正下方）
                best_u = None
                best_dist = 1e18
                for u in field_entries:
                    ux, uy = u["center"]
                    dy = iy - uy
                    dx = abs(ix - ux)
                    if -int(h * 0.02) <= dy <= int(h * 0.14) and dx <= int(w * 0.065):
                        d2 = dx * dx + dy * dy
                        if d2 < best_dist:
                            best_dist = d2
                            best_u = u
                if best_u is not None and len(best_u["equipments"]) < 3:
                    best_u["equipments"].append(iname)

        # 前/后排 Y 轴分割（与 PlacementEngine 一致）
        all_y = [u["center"][1] for u in field_entries]
        if field_entries and (max(all_y) - min(all_y)) > max(55.0, h * 0.08):
            split_y = (min(all_y) + max(all_y)) * 0.5
        else:
            split_y = h * 0.54

        front_units: List[Dict[str, Any]] = []
        back_units: List[Dict[str, Any]] = []
        for u in sorted(field_entries, key=lambda x: x["center"][0]):
            clean_u = {
                "role": u["role"],
                "star": u["star"],
                "sim": u["sim"],
                "equipments": u["equipments"],
            }
            if u["is_partner_unit"]:
                clean_u["is_partner_unit"] = True
                # 奇遇伙伴杨叔固定属于后排单位
                back_units.append(clean_u)
            elif u["center"][1] <= split_y:
                front_units.append(clean_u)
            else:
                back_units.append(clean_u)

        bench_units: List[Dict[str, Any]] = []
        for bd in sorted(raw_bench, key=lambda d: _det_center(d)[0]):
            rname = str(bd.get("name") or "").strip()
            if not rname or rname.lower() == "empty":
                continue
            bench_units.append({
                "role": rname,
                "star": int(bd.get("star") or bd.get("star_level") or 1),
                "sim": round(float(bd.get("similarity") or 0.0), 4),
            })

        # 3. 商店 / 弹窗候选卡（按中心去重，避免 YOLO 对同一张卡输出重叠双框）
        raw_shop_dets = sorted(by_cls.get("slot_shop", ()), key=lambda d: -float(d.get("conf") or 0.0))
        shop_dets: List[Dict[str, Any]] = []
        for sd in raw_shop_dets:
            sx, sy = _det_center(sd)
            if any(abs(sx - _det_center(ex)[0]) < w * 0.06 and abs(sy - _det_center(ex)[1]) < h * 0.08 for ex in shop_dets):
                continue
            shop_dets.append(sd)
        shop_dets.sort(key=lambda d: _det_center(d)[0])

        shop_cards: List[Dict[str, Any]] = []
        for sd in shop_dets:
            shop_cards.append({
                "role": "" if sd.get("is_empty") else str(sd.get("name") or "").strip(),
                "sim": round(float(sd.get("similarity") or 0.0), 4),
                "ocr": _extract_det_ocr_text(sd),
                "box": sd.get("box"),
            })

        # 4. 判定当前界面阶段：prep / combat / modal / unknown
        # 关键布局特征（实测货币战争 16:9 界面）：
        # - 常规 5 格商店栏固定在画面顶部 (avg_cy ≈ 0.18h~0.30h)，且同屏可见「刷新」「购买经验」「出战」；
        # - 真实弹窗（投资策略/投资环境/补给阶段/梦境交织/奇美拉/茶歇/列车商店）卡片位于画面中下部 (avg_cy >= 0.34h)，
        #   且通常无「刷新/购买经验」或伴随非「出战」类确认按钮（确认/确认选择/领取）。
        has_refresh = len(by_cls.get("btn_refresh", ())) > 0
        has_buy_exp = len(by_cls.get("btn_buy_exp", ())) > 0
        has_auto_combat = len(by_cls.get("flag_auto_combat", ())) > 0
        has_special_shop = len(by_cls.get("slot_special_shop", ())) > 0
        battle_btns = by_cls.get("btn_battle", ())
        battle_txts = ["".join(_extract_det_ocr_text(b).split()) for b in battle_btns]
        has_battle_btn = any(any(k in t for k in _BATTLE_KEYWORDS) for t in battle_txts)
        has_modal_confirm = any(
            any(k in t for k in _CONFIRM_KEYWORDS) and not any(bk in t for bk in _BATTLE_KEYWORDS)
            for t in battle_txts
        )
        avg_shop_cy = (
            sum(_det_center(c)[1] for c in shop_dets) / float(len(shop_dets))
            if shop_dets
            else 0.0
        )
        is_top_normal_shop = (
            bool(shop_dets)
            and (avg_shop_cy < h * 0.33)
            and (has_refresh or has_buy_exp or has_battle_btn)
            and not has_modal_confirm
        )

        is_modal = False
        if has_special_shop and len(shop_dets) >= 2 and not is_top_normal_shop:
            is_modal = True
        elif len(shop_dets) >= 2 and not is_top_normal_shop:
            if has_modal_confirm or len(battle_btns) >= 2:
                # 兼容半透明弹窗（如梦境交织/奇美拉）：即便卡片偏上或背后透出备战 HUD，带「确认选择」即弹窗
                is_modal = True
            elif avg_shop_cy >= h * 0.33 and (not has_refresh and not has_buy_exp):
                is_modal = True

        if is_modal:
            phase = "modal"
        elif has_auto_combat and not has_battle_btn and not has_refresh:
            phase = "combat"
        elif has_refresh or has_buy_exp or has_battle_btn or is_top_normal_shop or raw_bench or raw_field:
            if not has_refresh and not has_buy_exp and not has_battle_btn and not is_top_normal_shop and len(raw_bench) == 0:
                phase = "combat"
            else:
                phase = "prep"
        else:
            phase = "unknown"

        active_bonds = self._compute_active_bonds(front_units, back_units)
        plane = 1
        if self._last_stage and "-" in self._last_stage:
            try:
                plane = int(self._last_stage.split("-")[0])
            except ValueError:
                plane = 1

        return {
            "phase": phase,
            "stage": self._last_stage,
            "plane": plane,
            "hp": self._last_hp,
            "gold": self._last_gold,
            "pop": list(self._last_pop) if self._last_pop[0] is not None else None,
            "partner": self._partner_name,
            "environment": self._environment,
            "strategies": list(self._strategies),
            "front_units": front_units,
            "back_units": back_units,
            "bench_units": bench_units,
            "bag_items": sorted(bag_items),
            "active_bonds": active_bonds,
            "shop_cards": shop_cards,
            "_raw_shop_dets": shop_dets,
            "_has_battle_btn": has_battle_btn,
            "_has_auto_combat": has_auto_combat,
        }

    def _get_model_top3(self, state: Dict[str, Any]) -> List[Dict[str, Any]]:
        if not self.scorer or not getattr(self.scorer, "has_guides", False):
            return []
        owned: List[str] = []
        for u in state["front_units"] + state["back_units"] + state["bench_units"]:
            if not u.get("is_partner_unit") and u.get("role"):
                owned.append(u["role"])
        try:
            top = self.scorer.recommend_top_guides(
                owned,
                stage_plane=int(state.get("plane") or 1),
                environment=str(state.get("environment") or ""),
                strategies=list(state.get("strategies") or ()),
                items=list(state.get("bag_items") or ()),
                top_k=3,
            )
            return [
                {
                    "guide_id": getattr(g, "guide_id", ""),
                    "title": getattr(g, "title", ""),
                    "main_bond": getattr(g, "main_bond", ""),
                    "score": round(float(sc), 4),
                }
                for g, sc in top
            ]
        except Exception:
            return []

    @staticmethod
    def _prep_signature(state: Dict[str, Any]) -> str:
        key_obj = {
            "stage": state["stage"],
            "hp": state["hp"],
            "gold": state["gold"],
            "pop": state["pop"],
            "front": [(u["role"], u["star"], tuple(u["equipments"])) for u in state["front_units"]],
            "back": [(u["role"], u["star"], tuple(u["equipments"])) for u in state["back_units"]],
            "bench": [(u["role"], u["star"]) for u in state["bench_units"]],
            "bag": tuple(state["bag_items"]),
            "shop": [c["role"] or c["ocr"][:12] for c in state["shop_cards"]],
        }
        return json.dumps(key_obj, ensure_ascii=False, sort_keys=True)

    @staticmethod
    def _infer_prep_actions(prev: Optional[Dict[str, Any]], cur: Dict[str, Any]) -> Dict[str, Any]:
        if prev is None:
            return {"actions": ["init_prep"], "gold_delta": 0}

        actions: List[str] = []
        g_prev, g_cur = prev.get("gold"), cur.get("gold")
        gold_delta = (g_cur - g_prev) if (g_prev is not None and g_cur is not None) else 0

        def _role_counter(st: Dict[str, Any]) -> Counter:
            c: Counter = Counter()
            for u in st["front_units"] + st["back_units"] + st["bench_units"]:
                if not u.get("is_partner_unit") and u.get("role"):
                    # 粗估张数：1★=1, 2★=3, 3★=9
                    copies = {1: 1, 2: 3, 3: 9, 4: 27}.get(int(u.get("star") or 1), 1)
                    c[u["role"]] += copies
            return c

        rc_prev = _role_counter(prev)
        rc_cur = _role_counter(cur)
        added_roles = [r for r in rc_cur if rc_cur[r] > rc_prev[r]]
        removed_roles = [r for r in rc_prev if rc_prev[r] > rc_cur[r]]

        prev_shop_roles = Counter(c["role"] for c in prev.get("shop_cards", ()) if c.get("role"))
        cur_shop_roles = Counter(c["role"] for c in cur.get("shop_cards", ()) if c.get("role"))
        shop_removed = list((prev_shop_roles - cur_shop_roles).elements())
        shop_added = list((cur_shop_roles - prev_shop_roles).elements())

        if prev.get("stage") != cur.get("stage") and cur.get("stage"):
            actions.append("new_round")
        if added_roles:
            actions.append("buy_or_gain_unit")
        if removed_roles and gold_delta > 0:
            actions.append("sell_unit")
        if len(shop_added) >= 3 and gold_delta <= -2 and not added_roles and prev.get("stage") == cur.get("stage"):
            actions.append("reroll_shop")
        p_prev, p_cur = prev.get("pop"), cur.get("pop")
        if p_prev and p_cur and p_cur[1] > p_prev[1]:
            actions.append("level_up")
        elif gold_delta == -4 and not added_roles and not shop_added and prev.get("stage") == cur.get("stage"):
            actions.append("buy_exp")

        prev_eq = [(u["role"], tuple(u["equipments"])) for u in prev["front_units"] + prev["back_units"]]
        cur_eq = [(u["role"], tuple(u["equipments"])) for u in cur["front_units"] + cur["back_units"]]
        if prev_eq != cur_eq and (len(cur["bag_items"]) < len(prev["bag_items"]) or prev_eq != cur_eq):
            actions.append("equip_or_reposition")

        if not actions:
            actions.append("state_update")

        return {
            "actions": actions,
            "gold_delta": gold_delta,
            "added_roles": added_roles,
            "removed_roles": removed_roles,
            "shop_disappeared": shop_removed,
        }

    def _public_state(self, state: Dict[str, Any]) -> Dict[str, Any]:
        return {k: v for k, v in state.items() if not k.startswith("_")}

    def _handle_modal_open_or_update(self, frame: np.ndarray, state: Dict[str, Any]) -> None:
        raw_dets = state["_raw_shop_dets"]
        header_txt = self._extract_modal_header(frame, raw_dets)
        options: List[Dict[str, Any]] = []
        for idx, sd in enumerate(raw_dets):
            box = sd.get("box")
            card_ocr = _extract_det_ocr_text(sd)
            if (not card_ocr or len(card_ocr) < 3) and isinstance(box, (list, tuple)) and len(box) >= 4:
                card_ocr = self._ocr_box(frame, [int(v) for v in box])
            options.append({
                "index": idx,
                "metric_name": "" if sd.get("is_empty") else str(sd.get("name") or ""),
                "metric_sim": round(float(sd.get("similarity") or 0.0), 4),
                "ocr_text": card_ocr,
                "is_selected": "已选择" in card_ocr,
                "box": box,
            })

        sig = f"{header_txt[:30]}|" + "|".join(o["ocr_text"][:16] for o in options)
        if self._active_modal is None:
            saved_img = ""
            if self.save_modals and self._modal_saved_count < 60:
                self.frames_dir.mkdir(parents=True, exist_ok=True)
                self._modal_saved_count += 1
                img_p = self.frames_dir / f"modal_{self._modal_saved_count:03d}_{self._last_stage or 'unk'}.jpg"
                ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
                if ok:
                    buf.tofile(str(img_p))
                    saved_img = img_p.name
            self._active_modal = {
                "opened_ts": _now_iso(),
                "opened_mono": time.monotonic(),
                "stage": self._last_stage,
                "header_text": header_txt,
                "options": options,
                "selected_seen": [o["ocr_text"][:32] for o in options if o["is_selected"]],
                "pre_state": self._public_state(self._last_prep_state) if self._last_prep_state else None,
                "sig": sig,
                "snapshot": saved_img,
            }
            self._emit("modal_opened", {
                "stage": self._last_stage,
                "hp": self._last_hp,
                "gold": self._last_gold,
                "header_text": header_txt,
                "options": [{k: v for k, v in o.items() if k != "box"} for o in options],
                "snapshot": saved_img,
                "model_top3": self._get_model_top3(state),
            })
            opt_brief = " / ".join((o["ocr_text"][:14] or o["metric_name"] or "?") for o in options)
            print(f"  [4-弹窗] {self._last_stage or '?'} 标题={header_txt[:20]!r} 选项=[{opt_brief}]")
        else:
            # 更新玩家在关闭前高亮/勾选的选项（例如梦境交织「已选择」）
            sel_now = [o["ocr_text"][:32] for o in options if o["is_selected"]]
            if sel_now:
                self._active_modal["selected_seen"] = sel_now
            if header_txt and not self._active_modal["header_text"]:
                self._active_modal["header_text"] = header_txt

    def _resolve_active_modal(self, cur_state: Dict[str, Any]) -> None:
        m = self._active_modal
        if m is None:
            return
        self._active_modal = None
        dur = round(time.monotonic() - float(m["opened_mono"]), 2)
        pre = m.get("pre_state") or {}
        inferred = self._infer_prep_actions(pre, cur_state) if pre else {}
        pre_bag = Counter(pre.get("bag_items") or ())
        cur_bag = Counter(cur_state.get("bag_items") or ())
        new_items = list((cur_bag - pre_bag).elements())

        # 若为投资环境/投资策略，尝试从标题和已选记录更新上下文
        hdr = str(m.get("header_text") or "")
        if "投资环境" in hdr and m.get("selected_seen"):
            self._environment = m["selected_seen"][0]
        elif "投资策略" in hdr and m.get("selected_seen"):
            for s in m["selected_seen"]:
                if s not in self._strategies:
                    self._strategies.append(s)

        self._emit("modal_resolved", {
            "stage": cur_state.get("stage") or m.get("stage"),
            "duration_s": dur,
            "header_text": hdr,
            "selected_seen": m.get("selected_seen") or [],
            "new_bag_items": new_items,
            "post_diff": inferred,
            "post_gold": cur_state.get("gold"),
            "post_hp": cur_state.get("hp"),
            "post_partner": cur_state.get("partner"),
        })
        print(
            f"  [4-已选] 耗时={dur}s 已选={m.get('selected_seen') or '待差值反推'} "
            f"新增装备={new_items} 金币Δ={inferred.get('gold_delta', 0)}"
        )

    def _try_check_settlement(self, frame: np.ndarray) -> bool:
        if self._settlement_saved:
            return False
        h, w = frame.shape[:2]
        # 快速检测右上/左上部文字是否为结算界面
        top_txt = self._ocr_box(frame, [int(w * 0.14), int(h * 0.18), int(w * 0.45), int(h * 0.36)])
        if any(k in top_txt for k in ("对局胜利", "对局失败", "对局未完成", "触发晋升赛")):
            self._settlement_saved = True
            self.frames_dir.mkdir(parents=True, exist_ok=True)
            img_p = self.frames_dir / f"settlement_{datetime.now().strftime('%H%M%S')}.png"
            ok, buf = cv2.imencode(".png", frame)
            if ok:
                buf.tofile(str(img_p))
            parsed: Optional[Dict[str, Any]] = None
            try:
                from tools.parse_settlement_screenshots import SettlementScreenshotParser

                sp = SettlementScreenshotParser()
                parsed = sp.parse_image(img_p)
            except Exception as exc:
                parsed = {"parse_error": str(exc)}
            self._emit("settlement_detected", {
                "snapshot": str(img_p),
                "parsed": parsed,
            })
            print(f"\n[结算] 已检测到对局结算并保存归档 -> {img_p.name}")
            return True
        return False

    def step_once(self, frame: np.ndarray) -> None:
        th = _frame_thumb_hash(frame)
        if th == self._last_thumb_hash:
            return
        self._last_thumb_hash = th

        rec = self.recognizer.recognize(frame, run_ocr=True, run_metric=True, skip_if_static=False)
        state = self._parse_frame_state(frame, rec)
        phase = state["phase"]

        # 弹窗处理 (4)
        if phase == "modal":
            self._modal_miss_frames = 0
            self._combat_blank_frames = 0
            self._handle_modal_open_or_update(frame, state)
            self._phase = "modal"
            return
        elif self._active_modal is not None:
            self._modal_miss_frames += 1
            if self._modal_miss_frames >= 2 and phase in ("prep", "combat"):
                self._resolve_active_modal(state)

        # 战斗开始 / 结束检测 (3)：兼容自动战斗 (flag_auto_combat) 与纯手动战斗 (备战 HUD 消失 >=2 帧且非结算页)
        if phase == "unknown" and self._last_prep_state is not None and self._combat_enter_state is None:
            if self._try_check_settlement(frame):
                self._phase = "settlement"
                return
            self._combat_blank_frames += 1
            if self._combat_blank_frames >= 2:
                phase = "combat"
        else:
            self._combat_blank_frames = 0

        if phase == "combat":
            self._combat_miss_frames = 0
            if self._combat_enter_state is None and (self._last_prep_state is not None or state["front_units"] or state["back_units"]):
                snap = self._last_prep_state or state
                self._combat_enter_state = self._public_state(snap)
                self._combat_enter_mono = time.monotonic()
                self._emit("combat_enter", {
                    "stage": snap.get("stage") or self._last_stage,
                    "hp_before": snap.get("hp"),
                    "gold": snap.get("gold"),
                    "pop": snap.get("pop"),
                    "partner": snap.get("partner"),
                    "front_units": snap.get("front_units"),
                    "back_units": snap.get("back_units"),
                    "bench_units": snap.get("bench_units"),
                    "bag_items": snap.get("bag_items"),
                    "active_bonds": snap.get("active_bonds"),
                    "model_top3": self._get_model_top3(snap),
                })
                f_n = len(snap.get("front_units") or ())
                b_n = len(snap.get("back_units") or ())
                eq_n = sum(len(u.get("equipments") or ()) for u in (snap.get("front_units") or []) + (snap.get("back_units") or []))
                print(
                    f"  [3-开战] {snap.get('stage') or '?'} HP={snap.get('hp')} "
                    f"前排={f_n} 后排={b_n} 装备={eq_n}"
                )
            self._phase = "combat"
            return

        if phase == "prep":
            # 若刚结束战斗回到备战，结算单回合胜负与 ΔHP (3)
            if self._combat_enter_state is not None:
                self._combat_miss_frames += 1
                enter = self._combat_enter_state
                stage_changed = bool(state.get("stage") and enter.get("stage") and state.get("stage") != enter.get("stage"))
                combat_dur = round(time.monotonic() - self._combat_enter_mono, 1)
                if self._combat_miss_frames >= 2 or stage_changed:
                    self._combat_enter_state = None
                    hp_b = enter.get("hp")
                    hp_a = state.get("hp")
                    hp_delta = (hp_a - hp_b) if (hp_b is not None and hp_a is not None) else None
                    # 同阶段且耗时 < 15s 且血量无变化，多为切出查看详情/菜单而非真实战斗，过滤掉
                    if (not stage_changed) and combat_dur < 15.0 and (hp_delta is None or hp_delta == 0):
                        pass
                    else:
                        outcome = "unknown"
                        if hp_delta is not None:
                            outcome = "win" if hp_delta >= 0 else "loss"
                            if outcome == "win":
                                self._round_wins += 1
                            else:
                                self._round_losses += 1
                        self._emit("combat_result", {
                            "prev_stage": enter.get("stage"),
                            "next_stage": state.get("stage"),
                            "combat_duration_s": combat_dur,
                            "hp_before": hp_b,
                            "hp_after": hp_a,
                            "hp_delta": hp_delta,
                            "round_outcome": outcome,
                        })
                        print(
                            f"  [3-战果] {enter.get('stage') or '?'} -> {state.get('stage') or '?'} "
                            f"结果={outcome} HP:{hp_b}->{hp_a} (Δ={hp_delta}, {combat_dur}s)"
                        )

            # 备战决策 diff 记录 (2)
            sig = self._prep_signature(state)
            if sig != self._last_prep_sig:
                inferred = self._infer_prep_actions(self._last_prep_state, state)
                model_top3 = self._get_model_top3(state)
                pub = self._public_state(state)
                self._emit("prep_decision", {
                    **pub,
                    "inferred": inferred,
                    "model_top3": model_top3,
                })
                self._last_prep_sig = sig
                self._last_prep_state = state
                top1 = model_top3[0]["title"][:16] if model_top3 else "-"
                print(
                    f"[2-备战] {state['stage'] or '?'} HP={state['hp']} G={state['gold']} "
                    f"人口={state['pop']} 前{len(state['front_units'])}/后{len(state['back_units'])}/备{len(state['bench_units'])} "
                    f"动作={inferred['actions']} 模型Top1={top1}"
                )
            self._phase = "prep"
            return

        # unknown 状态时抽检是否为结算界面
        if phase == "unknown":
            self._try_check_settlement(frame)
            self._phase = "unknown"

    def run(self) -> int:
        print("=" * 68)
        print("  货币战争 2/3/4 实战被动记录器（零干扰 · 账号无关通用格式）")
        print(f"  输出日志: {self.out_path}")
        print(f"  采样间隔: {self.interval:.2f}s | 截屏后端: {self.backend}")
        print("  按 Ctrl+C 随时安全结束并写入对局汇总")
        print("=" * 68)

        started = False
        try:
            started = self.capture.start()
        except Exception as exc:
            print(f"[Warn] {self.backend} 启动异常: {exc}")
        if not started and self.backend != "bitblt":
            print("[Info] WGC 未就绪，自动切换 BitBlt 截屏后端...")
            self.capture.set_capture_backend("bitblt", restart_if_running=False)
            started = self.capture.start()

        if not started:
            print("[Info] 尚未检测到《崩坏：星穹铁道》窗口，等待游戏窗口出现（每 2 秒重试）...")

        with self.out_path.open("a", encoding="utf-8") as fp:
            self._fp = fp
            self._emit("session_start", {
                "account_agnostic": True,
                "interval_s": self.interval,
                "backend": self.capture.get_capture_backend(),
                "model_ready": bool(getattr(self.scorer, "is_model_ready", False) or getattr(self.scorer, "has_guides", False)),
            })

            while self._running:
                t0 = time.monotonic()
                if not started:
                    try:
                        started = self.capture.start()
                    except Exception:
                        started = False
                    if not started:
                        time.sleep(2.0)
                        continue
                    print("[OK] 已连接到《崩坏：星穹铁道》窗口，开始被动记录...")

                frame = self.capture.get_latest_frame(timeout=1.5)
                if frame is None:
                    frame = self.capture.capture_single_frame_bitblt()
                if frame is not None and getattr(frame, "size", 0) > 0:
                    try:
                        self.step_once(frame)
                    except Exception as exc:
                        print(f"[Warn] 单帧解析跳过: {exc}")

                elapsed = time.monotonic() - t0
                sleep_s = max(0.05, self.interval - elapsed)
                # 分段睡眠确保 Ctrl+C 秒响应
                end_t = time.monotonic() + sleep_s
                while self._running and time.monotonic() < end_t:
                    time.sleep(min(0.15, max(0.01, end_t - time.monotonic())))

            self._emit("session_end", {
                "counts": dict(self._counts),
                "round_wins": self._round_wins,
                "round_losses": self._round_losses,
                "last_stage": self._last_stage,
                "last_hp": self._last_hp,
            })
            self._fp = None

        try:
            self.capture.stop()
        except Exception:
            pass

        print("\n" + "=" * 68)
        print(f"  记录完成！日志已保存 -> {self.out_path}")
        print(
            f"  事件统计: 备战决策(2)={self._counts['prep_decision']} | "
            f"开战/战果(3)={self._counts['combat_enter']}/{self._counts['combat_result']} "
            f"(胜{self._round_wins}/负{self._round_losses}) | "
            f"弹窗(4)={self._counts['modal_opened']}/{self._counts['modal_resolved']}"
        )
        print("=" * 68)
        return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="货币战争实战被动观察记录器（记录 2/3/4 决策日志）")
    ap.add_argument("--interval", type=float, default=0.8, help="采样间隔秒数（默认 0.8s）")
    ap.add_argument("--backend", type=str, default="wgc", choices=("wgc", "bitblt"), help="截屏后端")
    ap.add_argument("--no-save-modals", action="store_true", help="不保存弹窗参考截图")
    ap.add_argument("--out", type=str, default="", help="输出 JSONL 文件路径")
    args = ap.parse_args(argv)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_p = Path(args.out) if args.out else (DEFAULT_LOG_DIR / f"match_{ts}.jsonl")

    recorder = LiveMatchRecorder(
        out_path=out_p,
        interval=args.interval,
        backend=args.backend,
        save_modals=not args.no_save_modals,
    )

    def _on_sigint(_sig: int, _frame: Any) -> None:
        print("\n[Signal] 收到停止信号，正在安全落盘...")
        recorder.stop()

    signal.signal(signal.SIGINT, _on_sigint)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _on_sigint)
    return recorder.run()


if __name__ == "__main__":
    raise SystemExit(main())
