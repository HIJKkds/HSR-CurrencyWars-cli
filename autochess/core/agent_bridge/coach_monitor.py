# -*- coding: utf-8 -*-
"""
core/agent_bridge/coach_monitor.py - 方案 B+A 战略监考、关键里程碑截屏、日志清洗、跨局黑箱概率记忆与实时指导总线

核心职责：
1. 结构化知识库查询（`currency_wars_s2_kb.json`）：S2 核心机制、装备三分类铁律、专辅门控、避坑指南与 14 张高难 A8_20 精选主 C 档案卡；
2. 关键阶段实机截图抓拍（`CoachMilestoneRecorder`）：在 `boss_preview`（3 首领+伙伴+词缀）、`env_select`、`strategy_select`、
   `protagonist_select`、`stage_2_1`、`stage_3_1`、`low_hp_alert`、`settlement` 自动保存 1280x720 清晰 JPEG，供多模态 LLM 肉眼读词缀与局势；
3. 战略日志清洗（`read_clean_strategic_logs`）：彻底剔除战斗中轮询、unknown/动画过渡刷屏、确认冷却与底层启动日志，并折叠连续重复项，极致省 Token；
4. 跨局黑箱概率统计（`coach_match_memory.jsonl` -> `coach_empirical_stats.json`）：汇总多局真实对局按主 C、词缀、首领、主 C×词缀、主羁绊的经验胜率与翻车原因；
5. 实时指导注入（`coach_guidance.json` -> `CurrencyWarPolicyEngine`）：LLM 下发主 C 锁定、主/副羁绊、必拿/禁拿卡、运营节奏，运行器热加载立即生效。
"""
from __future__ import annotations

import json
import logging
import math
import re
import shutil
import threading
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from core.infra.atomic_io import atomic_write_json
from core.infra.config import get_captures_dir, get_data_dir

logger = logging.getLogger("AgentBridge.Coach")

_KB_LOCK = threading.Lock()
_KB_CACHE: Optional[Dict[str, Any]] = None
_KB_MTIME: float = 0.0

_GUIDANCE_LOCK = threading.Lock()
_MEMORY_LOCK = threading.Lock()

# ---------------------------------------------------------------------------
# 1. 路径解析 SSOT
# ---------------------------------------------------------------------------
def get_kb_path() -> Path:
    return get_data_dir() / "knowledge" / "currency_wars_s2_kb.json"


def get_milestone_root() -> Path:
    return get_captures_dir() / "coach_milestones"


def get_coach_guidance_path() -> Path:
    return get_data_dir() / "sessions" / "coach_guidance.json"


def get_match_memory_path() -> Path:
    return get_data_dir() / "ml" / "coach_match_memory.jsonl"


def get_empirical_stats_path() -> Path:
    return get_data_dir() / "ml" / "coach_empirical_stats.json"


def get_default_api_log_path() -> Path:
    return Path(__file__).resolve().parents[2] / "logs" / "api_server.log"


# ---------------------------------------------------------------------------
# 2. 结构化知识库 & 主 C 档案卡查询
# ---------------------------------------------------------------------------
def load_s2_knowledge_base(*, force_reload: bool = False) -> Dict[str, Any]:
    global _KB_CACHE, _KB_MTIME
    path = get_kb_path()
    with _KB_LOCK:
        if not path.exists():
            return {"ok": False, "error": f"Knowledge base not found: {path}"}
        mtime = float(path.stat().st_mtime)
        if not force_reload and _KB_CACHE is not None and abs(mtime - _KB_MTIME) < 1e-6:
            return _KB_CACHE
        data = json.loads(path.read_text(encoding="utf-8"))
        _KB_CACHE = data
        _KB_MTIME = mtime
        return data


def query_s2_knowledge_base(section: str = "") -> Dict[str, Any]:
    """查询 S2 机制知识库；传 section 可按分节读取（如 mechanics / equipment_three_bucket_law / multimodal_vision_reading_guide）。"""
    kb = load_s2_knowledge_base()
    if kb.get("ok") is False:
        return kb
    sec = str(section or "").strip()
    mech = kb.get("mechanics") or {}
    if not sec:
        return {
            "ok": True,
            "kind": "kb",
            "season": kb.get("season"),
            "purpose": kb.get("purpose"),
            "mechanics": mech,
            "available_sections": sorted(list(mech.keys()) + ["mechanics", "carry_dossiers"]),
            "available_dossiers": [d.get("carry") for d in (kb.get("carry_dossiers") or ()) if d.get("carry")],
        }
    if sec in kb:
        return {"ok": True, "kind": "kb", "section": sec, "data": kb[sec]}
    if sec in mech:
        return {"ok": True, "kind": "kb", "section": sec, "data": mech[sec]}
    return {
        "ok": False,
        "kind": "kb",
        "error": f"Unknown KB section: {sec}",
        "available_sections": sorted(list(mech.keys()) + ["carry_dossiers"]),
    }


def query_carry_dossier(name: str = "") -> Dict[str, Any]:
    """查询精选高难 A8_20 主 C 档案卡（留空返回全部主 C 精简总表）。"""
    kb = load_s2_knowledge_base()
    if kb.get("ok") is False:
        return kb
    dossiers = kb.get("carry_dossiers") or []
    q = str(name or "").strip()
    if not q:
        summary_rows = [
            {
                "carry": d.get("carry"),
                "tier": d.get("tier"),
                "cost": d.get("cost"),
                "playstyle": d.get("playstyle"),
                "main_bonds": d.get("main_bonds"),
                "mandatory_partners": d.get("mandatory_partners"),
                "bis_top3": (d.get("bis_offensive_items") or [])[:3],
            }
            for d in dossiers
        ]
        return {
            "ok": True,
            "kind": "dossier",
            "count": len(summary_rows),
            "dossiers": summary_rows,
            "guide_quality_warnings": (kb.get("mechanics") or {}).get("guide_quality_warnings") or [],
        }

    q_norm = q.replace("•", "·").replace("・", "·").lower()
    exact = [d for d in dossiers if str(d.get("carry") or "").replace("•", "·").lower() == q_norm]
    if exact:
        return {"ok": True, "kind": "dossier", "dossier": exact[0]}
    fuzzy = [
        d for d in dossiers
        if q_norm in str(d.get("carry") or "").lower()
        or any(q_norm in str(b).lower() for b in (d.get("main_bonds") or ()))
        or any(q_norm in str(p).lower() for p in (d.get("mandatory_partners") or ()) + (d.get("preferred_supports") or ()))
    ]
    if fuzzy:
        return {"ok": True, "kind": "dossier", "matches": fuzzy}
    return {
        "ok": False,
        "kind": "dossier",
        "error": f"No carry dossier matched '{q}'",
        "available": [d.get("carry") for d in dossiers],
    }


# ---------------------------------------------------------------------------
# 3. 战略日志清洗管线（剔除战斗中轮询、unknown 刷屏、底层噪音、连续重复）
# ---------------------------------------------------------------------------
_NOISE_PATTERNS: Tuple[str, ...] = (
    "combat_running",
    "combat_idle",
    "combat_in_progress",
    "auto_battle_toggled_v",
    "战斗行动中",
    "行动中，保持等待",
    "等待战斗结束",
    "未匹配到高置信度对局状态",
    "界面元素正在动态加载",
    "前后帧目标分布差距过大",
    "[unknown] :",
    "combat_recheck_wait",
    "confirm_cooldown",
    "shop_close_wait",
    "uvicorn",
    "GET /api/",
    "POST /api/",
    "faiss.loader",
    "RapidOCREngine",
    "SeasonAssetManager",
    "DirectOnnxYoloRunner",
    "ArcFace",
    "DeepMetricEngine",
    "只读阵容模型引擎",
    "bad_cases 滚动清理",
    "HTTP/1.1",
)

_HIGH_SIGNAL_PATTERNS: Tuple[str, ...] = (
    "[shop_decision]",
    "[combat]",
    "[boss_preview]",
    "[env_select]",
    "[strategy_select]",
    "[protagonist_select]",
    "[special_multi_select]",
    "[supply]",
    "[encounter]",
    "[tea_break]",
    "[settlement]",
    "shop_buy",
    "bench_cleanup_sell",
    "deploy_drag",
    "swap_drag",
    "equip_",
    "wrench",
    "buy_exp",
    "shop_refreshed",
    "combat_started",
    "settlement_confirmed",
    "env_selected",
    "strategy_selected",
    "protagonist_selected",
    "唯一主 C",
    "锁阵",
    "主角光环",
    "备战席已满",
    "动作熔断",
    "unstuck_",
    "CoachGuidance",
    "CoachMilestone",
    "主控调度",
    "告警",
)

_LOG_TS_RE = re.compile(
    r"^(?:\d{4}-\d{2}-\d{2}\s+)?(\d{2}:\d{2}:\d{2})(?:[.,]\d+)?\s+\[[^\]]+\]\s+(?:[A-Za-z0-9_.-]+:\s+)?(.*)$"
)


def clean_strategic_log_lines(
    raw_lines: Sequence[str],
    *,
    limit: int = 80,
    keep_unmatched: bool = False,
) -> Dict[str, Any]:
    """清洗原始日志行：过滤战斗内/unknown/系统启动噪音，并折叠连续重复事件（×N）以极致节省 LLM Token。"""
    dropped = 0
    filtered: List[Tuple[str, str]] = []  # (hhmmss, normalized_body)

    for raw in raw_lines:
        line = str(raw or "").strip()
        if not line:
            continue
        if any(pat in line for pat in _NOISE_PATTERNS):
            dropped += 1
            continue
        if not keep_unmatched and not any(pat in line for pat in _HIGH_SIGNAL_PATTERNS):
            dropped += 1
            continue
        m = _LOG_TS_RE.match(line)
        if m:
            hhmmss = m.group(1)
            body = m.group(2).strip()
        else:
            hhmmss = ""
            body = line
        if not body:
            dropped += 1
            continue
        filtered.append((hhmmss, body))

    # 折叠连续重复消息（例如连续刷商店或连续点击同一类动作）
    collapsed: List[str] = []
    idx = 0
    n = len(filtered)
    while idx < n:
        ts, body = filtered[idx]
        count = 1
        while idx + count < n and filtered[idx + count][1] == body:
            count += 1
        prefix = f"{ts} " if ts else ""
        if count > 1:
            collapsed.append(f"{prefix}{body} (×{count})")
        else:
            collapsed.append(f"{prefix}{body}")
        idx += count

    if limit > 0 and len(collapsed) > limit:
        collapsed = collapsed[-limit:]

    return {
        "raw_lines_scanned": len(raw_lines),
        "kept_lines": len(collapsed),
        "dropped_noise_lines": dropped,
        "lines": collapsed,
    }


def read_clean_strategic_logs(
    *,
    log_path: Optional[Path] = None,
    since_offset: int = 0,
    max_bytes: int = 256 * 1024,
    limit: int = 80,
) -> Dict[str, Any]:
    """增量读取并清洗 `api_server.log` 中的战略日志（支持 `since_offset` 游标防重复喂给 LLM）。"""
    path = Path(log_path) if log_path is not None else get_default_api_log_path()
    if not path.exists():
        return {
            "ok": True,
            "log_path": str(path),
            "raw_lines_scanned": 0,
            "kept_lines": 0,
            "dropped_noise_lines": 0,
            "next_offset": 0,
            "next_byte_offset": 0,
            "lines": [],
        }

    file_size = path.stat().st_size
    start_pos = int(since_offset) if (0 < int(since_offset) <= file_size) else max(0, file_size - int(max_bytes))
    with path.open("rb") as f:
        f.seek(start_pos)
        raw_bytes = f.read()
        end_pos = f.tell()

    text = raw_bytes.decode("utf-8", errors="replace")
    raw_lines = text.splitlines()
    # 若从文件中间截断读取，丢弃可能残缺的第一行
    if start_pos > 0 and int(since_offset) <= 0 and raw_lines:
        raw_lines = raw_lines[1:]

    cleaned = clean_strategic_log_lines(raw_lines, limit=limit)
    cleaned["ok"] = True
    cleaned["log_path"] = str(path)
    cleaned["next_offset"] = end_pos
    cleaned["next_byte_offset"] = end_pos
    return cleaned


# ---------------------------------------------------------------------------
# 4. 关键阶段实机截图抓拍（供多模态 LLM 读取词缀、3 Boss、环境/策略、结算）
# ---------------------------------------------------------------------------
class CoachMilestoneRecorder:
    """在关键战略阶段自动保存 1280×720 清晰 JPEG 截图，供多模态 LLM 读取 YOLO 看不到的词缀/首领/文案。"""

    MAX_WIDTH = 1280
    JPEG_QUALITY = 86
    MAX_KEEP_MATCHES = 20

    def __init__(self, root_dir: Optional[Path] = None) -> None:
        self.root_dir = Path(root_dir) if root_dir is not None else get_milestone_root()
        self._lock = threading.Lock()
        self._captured_keys: Dict[str, set] = {}  # match_id -> set(milestone_key)
        self._seq_by_match: Dict[str, int] = {}

    @staticmethod
    def _sanitize_id(raw: str) -> str:
        clean = re.sub(r"[^A-Za-z0-9_\-]+", "_", str(raw or "").strip()).strip("_")
        return clean or datetime.now().strftime("match_%Y%m%d_%H%M%S")

    @classmethod
    def _encode_milestone_jpeg(cls, frame: np.ndarray) -> Optional[bytes]:
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            return None
        h, w = frame.shape[:2]
        out_img = frame
        if w > cls.MAX_WIDTH:
            scale = cls.MAX_WIDTH / float(w)
            new_h = max(1, int(round(h * scale)))
            out_img = cv2.resize(frame, (cls.MAX_WIDTH, new_h), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", out_img, [int(cv2.IMWRITE_JPEG_QUALITY), int(cls.JPEG_QUALITY)])
        return bytes(buf) if ok else None

    @staticmethod
    def resolve_milestone_key(
        *,
        state_id: str,
        stage: str = "",
        hp: Optional[int] = None,
        round_num: int = 1,
        captured_already: Optional[set] = None,
    ) -> Optional[Tuple[str, str]]:
        """判定当前画面是否命中值得多模态 LLM 读图的里程碑，返回 `(milestone_key, reason)` 或 None。"""
        st = str(state_id or "").strip().lower()
        stage_s = str(stage or "").strip()
        seen = captured_already or set()

        if st == "boss_preview":
            return ("boss_preview", "局前 3 首领预览/奇遇伙伴/词缀界面（高优先 VLM 读图）")
        if st == "env_select":
            return ("env_select", "投资环境三选一界面")
        if st == "strategy_select":
            plane = stage_s.split("-")[0] if "-" in stage_s else ("1" if round_num <= 7 else ("2" if round_num <= 14 else "3"))
            return (f"strategy_select_p{plane}", f"位面 {plane} 投资策略三选一界面")
        if st == "protagonist_select":
            return ("protagonist_select", "主角光环选择界面")
        if st == "settlement":
            return ("settlement", "对局结算界面（用于记录最终段位、血量与跨局黑箱统计）")
        if st in ("shop_decision", "combat"):
            if stage_s in ("2-1", "2-2") and "stage_2_1" not in seen:
                return ("stage_2_1", "进入位面 2 首次备战（检查主 C 锁核、换下过渡纯主 C 与输出装集中）")
            if stage_s in ("3-1", "3-2") and "stage_3_1" not in seen:
                return ("stage_3_1", "进入位面 3 首次备战（终局追 3★ 或拉人口决断）")
            if hp is not None and 0 < int(hp) <= 45 and "low_hp_alert" not in seen:
                return ("low_hp_alert", f"低血预警（HP={hp}，检查是否需要止血搜卡或调整站位）")
        return None

    def capture_explicit(
        self,
        frame: np.ndarray,
        *,
        tag: str,
        match_id: str = "",
        state_id: str = "",
        stage: str = "",
        hp: Optional[int] = None,
        reason: str = "",
        allow_duplicate: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """将当前帧保存为里程碑清晰 JPEG，并更新 `index.json` 与全局 `latest.json`。"""
        mid = self._sanitize_id(match_id)
        key = self._sanitize_id(tag)
        with self._lock:
            seen = self._captured_keys.setdefault(mid, set())
            if not allow_duplicate and key in seen:
                return None

            jpg_bytes = self._encode_milestone_jpeg(frame)
            if not jpg_bytes:
                return None

            match_dir = self.root_dir / mid
            match_dir.mkdir(parents=True, exist_ok=True)
            seq = self._seq_by_match.get(mid, 0) + 1
            self._seq_by_match[mid] = seq
            fname = f"{seq:02d}_{key}.jpg"
            img_path = match_dir / fname
            img_path.write_bytes(jpg_bytes)
            seen.add(key)

            entry = {
                "seq": seq,
                "key": key,
                "match_id": mid,
                "state_id": state_id,
                "stage": stage,
                "hp": hp,
                "reason": reason or key,
                "path": str(img_path),
                "captured_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "size_kb": round(len(jpg_bytes) / 1024.0, 1),
            }

            idx_path = match_dir / "index.json"
            existing: List[Dict[str, Any]] = []
            if idx_path.exists():
                try:
                    raw = json.loads(idx_path.read_text(encoding="utf-8"))
                    if isinstance(raw, list):
                        existing = raw
                except Exception:
                    existing = []
            existing.append(entry)
            atomic_write_json(idx_path, existing, indent=2)
            atomic_write_json(
                self.root_dir / "latest.json",
                {"latest_match_id": mid, "latest_entry": entry, "entries": existing},
                indent=2,
            )
            self._prune_old_matches_locked()
            return entry

    def maybe_capture_milestone(
        self,
        frame: Optional[np.ndarray],
        *,
        state_id: str,
        stage: str = "",
        hp: Optional[int] = None,
        round_num: int = 1,
        match_id: str = "",
    ) -> Optional[Dict[str, Any]]:
        if frame is None:
            return None
        mid = self._sanitize_id(match_id)
        with self._lock:
            seen = self._captured_keys.setdefault(mid, set())
            hit = self.resolve_milestone_key(
                state_id=state_id,
                stage=stage,
                hp=hp,
                round_num=round_num,
                captured_already=seen,
            )
        if hit is None:
            return None
        key, reason = hit
        return self.capture_explicit(
            frame,
            tag=key,
            match_id=mid,
            state_id=state_id,
            stage=stage,
            hp=hp,
            reason=reason,
            allow_duplicate=False,
        )

    def _prune_old_matches_locked(self) -> None:
        try:
            dirs = [p for p in self.root_dir.iterdir() if p.is_dir()]
            if len(dirs) <= self.MAX_KEEP_MATCHES:
                return
            dirs.sort(key=lambda p: p.stat().st_mtime)
            for old in dirs[: len(dirs) - self.MAX_KEEP_MATCHES]:
                shutil.rmtree(old, ignore_errors=True)
        except Exception:
            pass


_GLOBAL_MILESTONE_RECORDER: Optional[CoachMilestoneRecorder] = None


def get_milestone_recorder() -> CoachMilestoneRecorder:
    global _GLOBAL_MILESTONE_RECORDER
    if _GLOBAL_MILESTONE_RECORDER is None:
        _GLOBAL_MILESTONE_RECORDER = CoachMilestoneRecorder()
    return _GLOBAL_MILESTONE_RECORDER


def list_recent_milestones(
    *,
    match_id: str = "",
    since_seq: int = 0,
    root_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """列出最近一局（或指定 match_id）的里程碑截图清单，便于多模态 LLM 按需读图。"""
    rdir = Path(root_dir) if root_dir is not None else get_milestone_root()
    if match_id:
        idx_p = rdir / CoachMilestoneRecorder._sanitize_id(match_id) / "index.json"
        if not idx_p.exists():
            return {"match_id": match_id, "milestones": [], "latest_seq": 0}
        entries = json.loads(idx_p.read_text(encoding="utf-8"))
        mid = CoachMilestoneRecorder._sanitize_id(match_id)
    else:
        latest_p = rdir / "latest.json"
        if not latest_p.exists():
            return {"match_id": "", "milestones": [], "latest_seq": 0}
        data = json.loads(latest_p.read_text(encoding="utf-8"))
        mid = str(data.get("latest_match_id") or "")
        entries = list(data.get("entries") or [])

    filtered = [
        e for e in entries
        if int(e.get("seq", 0) or 0) > int(since_seq or 0)
        and Path(str(e.get("path") or "")).exists()
    ]
    latest_seq = max((int(e.get("seq", 0) or 0) for e in entries), default=0)
    return {
        "match_id": mid,
        "latest_seq": latest_seq,
        "milestones": filtered,
    }


# ---------------------------------------------------------------------------
# 5. 多局黑箱经验概率统计（Real-Match Empirical Black-Box Memory）
# ---------------------------------------------------------------------------
def _wilson_lower_bound(wins: int, total: int, z: float = 1.28) -> float:
    """80% 单侧 Wilson 下界（小样本保守估计，防 1 战 1 胜被高估为 100%）。"""
    if total <= 0:
        return 0.0
    p = wins / float(total)
    denom = 1.0 + (z * z) / total
    center = p + (z * z) / (2.0 * total)
    margin = z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)
    return round(max(0.0, (center - margin) / denom), 4)


def load_coach_match_records(memory_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    path = Path(memory_path) if memory_path is not None else get_match_memory_path()
    if not path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                rows.append(obj)
        except Exception:
            continue
    return rows


def compute_blackbox_empirical_stats(
    records: Optional[Sequence[Dict[str, Any]]] = None,
    *,
    memory_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """汇总多局真实对局记录，输出按主 C / 词缀 / 首领 / 主 C×词缀 / 主羁绊的经验黑箱概率表。"""
    rows = list(records) if records is not None else load_coach_match_records(memory_path)
    n = len(rows)
    if n == 0:
        return {
            "ok": True,
            "total_matches": 0,
            "overall": {"clear_rate": None, "sss_rate": None, "avg_final_hp": None},
            "by_carry": {},
            "by_affix": {},
            "by_boss": {},
            "by_carry_x_affix": {},
            "by_main_bond": {},
            "top_failure_causes": {},
            "recent_lessons": [],
        }

    def _agg_bucket(items: List[Tuple[bool, bool, float, str]]) -> Dict[str, Any]:
        tot = len(items)
        clears = sum(1 for c, _s, _h, _f in items if c)
        ssss = sum(1 for _c, s, _h, _f in items if s)
        avg_hp = round(sum(h for _c, _s, h, _f in items) / tot, 1)
        fails = Counter(f for c, _s, _h, f in items if (not c) and f)
        out = {
            "n": tot,
            "clears": clears,
            "clear_rate": round(clears / tot, 4),
            "wilson_lb": _wilson_lower_bound(clears, tot),
            "sss_rate": round(ssss / tot, 4),
            "avg_hp": avg_hp,
        }
        if fails:
            out["top_failures"] = dict(fails.most_common(3))
        return out

    by_carry: Dict[str, List[Tuple[bool, bool, float, str]]] = defaultdict(list)
    by_affix: Dict[str, List[Tuple[bool, bool, float, str]]] = defaultdict(list)
    by_boss: Dict[str, List[Tuple[bool, bool, float, str]]] = defaultdict(list)
    by_cx: Dict[str, List[Tuple[bool, bool, float, str]]] = defaultdict(list)
    by_bond: Dict[str, List[Tuple[bool, bool, float, str]]] = defaultdict(list)
    all_fails: Counter = Counter()

    clears_all = 0
    sss_all = 0
    hp_sum = 0.0
    lessons: List[Dict[str, Any]] = []

    for r in rows:
        cleared = bool(r.get("cleared", False))
        grade = str(r.get("rank_grade") or "").strip().upper()
        is_sss = grade == "SSS"
        hp = float(r.get("final_hp", 0) or 0)
        fail_cause = str(r.get("failure_cause") or "").strip()
        entry = (cleared, is_sss, hp, fail_cause)

        if cleared:
            clears_all += 1
        if is_sss:
            sss_all += 1
        hp_sum += hp
        if (not cleared) and fail_cause:
            all_fails[fail_cause] += 1

        carry = str(r.get("primary_carry") or "").strip()
        bond = str(r.get("main_bond") or "").strip()
        affixes = [str(a).strip() for a in (r.get("affixes") or ()) if str(a).strip()]
        bosses = [str(b).strip() for b in (r.get("bosses") or ()) if str(b).strip()]

        if carry:
            by_carry[carry].append(entry)
        if bond:
            by_bond[bond].append(entry)
        for a in affixes:
            by_affix[a].append(entry)
            if carry:
                by_cx[f"{carry} | {a}"].append(entry)
        for b in bosses:
            by_boss[b].append(entry)

        lesson_txt = str(r.get("key_lessons") or r.get("lesson") or "").strip()
        if lesson_txt:
            lessons.append({
                "match_id": r.get("match_id", ""),
                "carry": carry,
                "cleared": cleared,
                "grade": grade,
                "lesson": lesson_txt,
            })

    return {
        "ok": True,
        "total_matches": n,
        "overall": {
            "clears": clears_all,
            "clear_rate": round(clears_all / n, 4),
            "sss_rate": round(sss_all / n, 4),
            "avg_final_hp": round(hp_sum / n, 1),
        },
        "by_carry": {k: _agg_bucket(v) for k, v in sorted(by_carry.items(), key=lambda kv: (-len(kv[1]), kv[0]))},
        "by_affix": {k: _agg_bucket(v) for k, v in sorted(by_affix.items(), key=lambda kv: (-len(kv[1]), kv[0]))},
        "by_boss": {k: _agg_bucket(v) for k, v in sorted(by_boss.items(), key=lambda kv: (-len(kv[1]), kv[0]))},
        "by_carry_x_affix": {k: _agg_bucket(v) for k, v in sorted(by_cx.items(), key=lambda kv: (-len(kv[1]), kv[0]))[:40]},
        "by_main_bond": {k: _agg_bucket(v) for k, v in sorted(by_bond.items(), key=lambda kv: (-len(kv[1]), kv[0]))},
        "top_failure_causes": dict(all_fails.most_common(8)),
        "recent_lessons": lessons[-8:],
    }


def record_coach_match(
    record: Dict[str, Any],
    *,
    memory_path: Optional[Path] = None,
    stats_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """写入一局由多模态 LLM 总结的真实对局记录（含词缀/首领/主C/装备/结果/教训），并实时重算黑箱经验概率表。"""
    mpath = Path(memory_path) if memory_path is not None else get_match_memory_path()
    spath = Path(stats_path) if stats_path is not None else get_empirical_stats_path()
    mpath.parent.mkdir(parents=True, exist_ok=True)

    rec = dict(record or {})
    mid = str(rec.get("match_id") or "").strip() or datetime.now().strftime("match_%Y%m%d_%H%M%S")
    rec["match_id"] = mid
    rec["recorded_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with _MEMORY_LOCK:
        existing = load_coach_match_records(mpath)
        replaced = False
        for i, row in enumerate(existing):
            if str(row.get("match_id") or "") == mid:
                existing[i] = rec
                replaced = True
                break
        if not replaced:
            existing.append(rec)

        tmp = mpath.with_suffix(".jsonl.tmp")
        tmp.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in existing) + "\n",
            encoding="utf-8",
        )
        tmp.replace(mpath)
        stats = compute_blackbox_empirical_stats(existing)
        atomic_write_json(spath, stats, indent=2)

    return {
        "ok": True,
        "match_id": mid,
        "replaced": replaced,
        "total_matches": stats["total_matches"],
        "overall": stats["overall"],
        "stats_path": str(spath),
    }


# ---------------------------------------------------------------------------
# 6. 实时战略指导总线（LLM Coach -> coach_guidance.json -> CurrencyWarPolicyEngine）
# ---------------------------------------------------------------------------
def write_coach_guidance(
    guidance: Dict[str, Any],
    *,
    guidance_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """将 LLM 生成的结构化战略指导持久化（运行中的 autochess 引擎将自动热加载生效）。"""
    path = Path(guidance_path) if guidance_path is not None else get_coach_guidance_path()
    payload: Dict[str, Any] = {
        "active": True,
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "updated_ts": round(time.time(), 3),
        "match_id": str(guidance.get("match_id") or "").strip(),
        "primary_carry": str(guidance.get("primary_carry") or "").strip(),
        "main_bond": str(guidance.get("main_bond") or "").strip(),
        "support_bonds": [str(x).strip() for x in (guidance.get("support_bonds") or ()) if str(x).strip()],
        "preferred_roles": [str(x).strip() for x in (guidance.get("preferred_roles") or ()) if str(x).strip()],
        "forbidden_roles": [str(x).strip() for x in (guidance.get("forbidden_roles") or ()) if str(x).strip()],
        "priority_items": [str(x).strip() for x in (guidance.get("priority_items") or ()) if str(x).strip()],
        "avoid_items": [str(x).strip() for x in (guidance.get("avoid_items") or ()) if str(x).strip()],
        "tempo_mode": str(guidance.get("tempo_mode") or "auto").strip(),
        "bosses_observed": [str(x).strip() for x in (guidance.get("bosses_observed") or ()) if str(x).strip()],
        "affixes_observed": [str(x).strip() for x in (guidance.get("affixes_observed") or ()) if str(x).strip()],
        "reasoning": str(guidance.get("reasoning") or "").strip(),
    }
    with _GUIDANCE_LOCK:
        atomic_write_json(path, payload, indent=2)
    return {"ok": True, "path": str(path), "guidance": payload}


def read_coach_guidance(*, guidance_path: Optional[Path] = None) -> Dict[str, Any]:
    path = Path(guidance_path) if guidance_path is not None else get_coach_guidance_path()
    if not path.exists():
        return {"active": False}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {"active": False}
    except Exception:
        return {"active": False}


def clear_coach_guidance(*, guidance_path: Optional[Path] = None) -> Dict[str, Any]:
    path = Path(guidance_path) if guidance_path is not None else get_coach_guidance_path()
    payload = {"active": False, "cleared_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
    with _GUIDANCE_LOCK:
        atomic_write_json(path, payload, indent=2)
    return {"ok": True, "path": str(path), "active": False}


def apply_coach_guidance_to_policy(policy_engine: Any, guidance: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """将结构化 LLM 战略指导安全注入运行中的 CurrencyWarPolicyEngine。"""
    if policy_engine is None or not isinstance(guidance, dict):
        return {"applied": False}
    if not guidance.get("active", False):
        if hasattr(policy_engine, "coach_preferred_roles") and isinstance(policy_engine.coach_preferred_roles, set):
            policy_engine.coach_preferred_roles.clear()
        if hasattr(policy_engine, "coach_forbidden_roles") and isinstance(policy_engine.coach_forbidden_roles, set):
            policy_engine.coach_forbidden_roles.clear()
        if hasattr(policy_engine, "coach_priority_items"):
            policy_engine.coach_priority_items = []
        if hasattr(policy_engine, "coach_avoid_items"):
            policy_engine.coach_avoid_items = []
        if hasattr(policy_engine, "coach_guidance_meta"):
            policy_engine.coach_guidance_meta = {}
        return {"applied": False, "cleared": True}

    def _resolve(name: str) -> str:
        fn = getattr(policy_engine, "resolve_role_name", None)
        if callable(fn):
            try:
                r = fn(name)
                if r:
                    return str(r).strip()
            except Exception:
                pass
        return str(name or "").strip()

    applied_fields: List[str] = []
    pc = _resolve(str(guidance.get("primary_carry") or "").strip())
    mb = str(guidance.get("main_bond") or "").strip()
    sbs = [str(x).strip() for x in (guidance.get("support_bonds") or ()) if str(x).strip()]
    pref = [_resolve(str(x).strip()) for x in (guidance.get("preferred_roles") or ()) if str(x).strip()]
    forb = [_resolve(str(x).strip()) for x in (guidance.get("forbidden_roles") or ()) if str(x).strip()]
    prio_items = [str(x).strip() for x in (guidance.get("priority_items") or ()) if str(x).strip()]
    avoid_items = [str(x).strip() for x in (guidance.get("avoid_items") or ()) if str(x).strip()]
    tempo = str(guidance.get("tempo_mode") or "").strip()

    if mb:
        if hasattr(policy_engine, "main_bond"):
            policy_engine.main_bond = mb
        if hasattr(policy_engine, "client_override_bonds"):
            cur_b = set(getattr(policy_engine, "client_override_bonds", None) or ())
            cur_b.add(mb)
            cur_b.update(sbs)
            policy_engine.client_override_bonds = cur_b
        applied_fields.append(f"main_bond={mb}")
    if sbs:
        if hasattr(policy_engine, "support_bonds"):
            policy_engine.support_bonds = list(sbs)
        if hasattr(policy_engine, "support_bond"):
            policy_engine.support_bond = sbs[0]
        applied_fields.append(f"support_bonds={sbs}")

    wanted_chars = list(dict.fromkeys(([pc] if pc else []) + pref))
    if wanted_chars:
        if hasattr(policy_engine, "coach_preferred_roles"):
            policy_engine.coach_preferred_roles = set(wanted_chars)
        if hasattr(policy_engine, "client_override_characters"):
            cur_ov = set(getattr(policy_engine, "client_override_characters", None) or ())
            cur_ov.update(wanted_chars)
            policy_engine.client_override_characters = cur_ov
        applied_fields.append(f"preferred={wanted_chars}")

    if forb:
        if hasattr(policy_engine, "coach_forbidden_roles"):
            policy_engine.coach_forbidden_roles = set(forb)
            applied_fields.append(f"forbidden={forb}")
        elif hasattr(policy_engine, "client_forbidden_characters"):
            cur_fb = set(getattr(policy_engine, "client_forbidden_characters", None) or ())
            cur_fb.update(forb)
            policy_engine.client_forbidden_characters = cur_fb
            applied_fields.append(f"forbidden={forb}")

    if prio_items and hasattr(policy_engine, "coach_priority_items"):
        policy_engine.coach_priority_items = list(prio_items)
        applied_fields.append(f"priority_items={prio_items}")
    if avoid_items and hasattr(policy_engine, "coach_avoid_items"):
        policy_engine.coach_avoid_items = list(avoid_items)
        applied_fields.append(f"avoid_items={avoid_items}")

    if tempo and tempo in ("auto", "fast_8", "reroll_low", "stabilize") and hasattr(policy_engine, "tempo_mode"):
        policy_engine.tempo_mode = tempo
        applied_fields.append(f"tempo={tempo}")

    if hasattr(policy_engine, "coach_guidance_meta"):
        policy_engine.coach_guidance_meta = {
            "match_id": str(guidance.get("match_id") or ""),
            "updated_at": str(guidance.get("updated_at") or ""),
            "bosses_observed": list(guidance.get("bosses_observed") or []),
            "affixes_observed": list(guidance.get("affixes_observed") or []),
            "reasoning": str(guidance.get("reasoning") or ""),
        }

    # 锁定核心主 C 到 LineupCommitmentManager（若存在）
    if pc and hasattr(policy_engine, "lineup_commitment") and policy_engine.lineup_commitment is not None:
        try:
            lc = policy_engine.lineup_commitment
            if hasattr(lc, "commit_guide"):
                lc.commit_guide(
                    f"llm_coach_{pc}",
                    title=f"LLM Coach: {pc}",
                    main_bond=mb or getattr(policy_engine, "main_bond", "") or "",
                    carry_roles=[pc],
                    final_roles=list(dict.fromkeys([pc] + pref)),
                )
                applied_fields.append(f"locked_carry={pc}")
        except Exception:
            pass

    return {"applied": bool(applied_fields), "fields": applied_fields}


__all__ = [
    "CoachMilestoneRecorder",
    "apply_coach_guidance_to_policy",
    "clean_strategic_log_lines",
    "clear_coach_guidance",
    "compute_blackbox_empirical_stats",
    "get_coach_guidance_path",
    "get_empirical_stats_path",
    "get_kb_path",
    "get_match_memory_path",
    "get_milestone_recorder",
    "get_milestone_root",
    "list_recent_milestones",
    "load_coach_match_records",
    "load_s2_knowledge_base",
    "query_carry_dossier",
    "query_s2_knowledge_base",
    "read_clean_strategic_logs",
    "read_coach_guidance",
    "record_coach_match",
    "write_coach_guidance",
]
