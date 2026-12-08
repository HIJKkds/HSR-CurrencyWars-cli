# -*- coding: utf-8 -*-
"""core/agent_bridge/coach_monitor.py - Coach/Monitor SSOT：关键节点结构化文本快照、清洗战略日志、 跨局黑箱概率记忆、跨对局公共复盘经验与实时指导总线（text-first，读图仅为按需兜底）。"""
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
def _read_json(path: Path, default: Any) -> Any:
    try: return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception: return default
def _str_list(value: Any) -> List[str]:
    return [str(x).strip() for x in (value or ()) if str(x).strip()]
def _pick_path(value: Optional[Path], default_fn: Any) -> Path:
    return Path(value) if value is not None else default_fn()
def _int_arg(value: Any, default: int) -> int:
    try: return int(value)
    except (TypeError, ValueError): return default


# 1. 路径解析 SSOT ------------------------------------------------------------------
def get_kb_path() -> Path: return get_data_dir() / "knowledge" / "currency_wars_s2_kb.json"
def get_milestone_root() -> Path: return get_captures_dir() / "coach_milestones"
def get_coach_guidance_path() -> Path: return get_data_dir() / "sessions" / "coach_guidance.json"
def get_match_memory_path() -> Path: return get_data_dir() / "ml" / "coach_match_memory.jsonl"
def get_empirical_stats_path() -> Path: return get_data_dir() / "ml" / "coach_empirical_stats.json"
def get_agent_lessons_path() -> Path: return get_data_dir() / "knowledge" / "agent_lessons_memory.md"
def get_default_api_log_path() -> Path: return Path(__file__).resolve().parents[2] / "logs" / "api_server.log"


# 2. 结构化知识库 & 主 C 档案卡 --------------------------------------------------------
def load_s2_knowledge_base(*, force_reload: bool = False) -> Dict[str, Any]:
    global _KB_CACHE, _KB_MTIME
    path = get_kb_path()
    with _KB_LOCK:
        if not path.exists(): return {"ok": False, "error": f"Knowledge base not found: {path}"}
        mtime = float(path.stat().st_mtime)
        if not force_reload and _KB_CACHE is not None and abs(mtime - _KB_MTIME) < 1e-6: return _KB_CACHE
        _KB_CACHE = json.loads(path.read_text(encoding="utf-8"))
        _KB_MTIME = mtime
        return _KB_CACHE
_S2_PRIOR_SECTIONS: Dict[str, str] = {
    "emblem_synergy": "emblem_synergy_priors.json",
    "equipment_scaling": "equipment_scaling_curves.json",
    "investment_conflicts": "investment_synergy_conflicts.json",
    "special_entities": "special_entities_and_modals.json",
    "bond_viability": "bond_viability_priors.json",
    "account_power_spikes": "account_power_spikes.json",
    "affix_priors": "affix_priors.json",
}
_KB_EXTRA_TOP_SECTIONS: Tuple[str, ...] = (
    "reading_policy",
    "carry_dossiers",
    "v2_2_distilled_rules",
    "v3_phase1_ssot_index",
    "s2_trial_viable_comp_compendium",
)


def _load_s2_prior_section(sec: str) -> Optional[Dict[str, Any]]:
    fname = _S2_PRIOR_SECTIONS.get(sec)
    if not fname:
        return None
    path = get_data_dir() / "ml" / "priors" / fname
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {"items": data}
    except Exception:
        return None


def query_s2_knowledge_base(section: str = "") -> Dict[str, Any]:
    kb = load_s2_knowledge_base()
    if kb.get("ok") is False: return kb
    mech = kb.get("mechanics") or {}
    sec = str(section or "").strip()
    top_extra = [k for k in _KB_EXTRA_TOP_SECTIONS if k in kb]
    prior_secs = [k for k, fn in _S2_PRIOR_SECTIONS.items() if (get_data_dir() / "ml" / "priors" / fn).is_file()]
    names = sorted(set(list(mech.keys()) + top_extra + prior_secs))
    if sec in ("index", "toc", "list"):
        sec_index = [
            {"section": k, "group": "mechanics", "chars": len(json.dumps(v, ensure_ascii=False))}
            for k, v in mech.items()
        ]
        for k in top_extra:
            if k == "carry_dossiers":
                sec_index.append({"section": k, "group": "kb_top", "count": len(kb.get(k) or ()), "tip": "建议改用 cw_query(kind='dossier', name='<主C>') 或 kind='playbook' 按需查询"})
            else:
                sec_index.append({"section": k, "group": "kb_top", "chars": len(json.dumps(kb[k], ensure_ascii=False))})
        for pk in prior_secs:
            p_path = get_data_dir() / "ml" / "priors" / _S2_PRIOR_SECTIONS[pk]
            sec_index.append({"section": pk, "group": "s2_priors", "chars": int(p_path.stat().st_size)})
        return {
            "ok": True,
            "kind": "kb",
            "section": "index",
            "season": kb.get("season"),
            "purpose": kb.get("purpose"),
            "sections": sec_index,
            "available_sections": sorted(names + ["mechanics", "index"]),
            "available_dossiers": [d.get("carry") for d in (kb.get("carry_dossiers") or ()) if d.get("carry")],
        }
    if not sec:
        return {"ok": True, "kind": "kb", "season": kb.get("season"), "purpose": kb.get("purpose"), "mechanics": mech, "available_sections": sorted(names + ["mechanics", "index"]),
                "available_dossiers": [d.get("carry") for d in (kb.get("carry_dossiers") or ()) if d.get("carry")],
                "s2_trial_comps_count": len((kb.get("s2_trial_viable_comp_compendium") or {}).get("comps") or ())}
    if sec in kb: return {"ok": True, "kind": "kb", "section": sec, "data": kb[sec]}
    if sec in mech: return {"ok": True, "kind": "kb", "section": sec, "data": mech[sec]}
    prior_data = _load_s2_prior_section(sec)
    if prior_data is not None:
        return {"ok": True, "kind": "kb", "section": sec, "source": f"ml/priors/{_S2_PRIOR_SECTIONS[sec]}", "data": prior_data}
    return {"ok": False, "kind": "kb", "error": f"Unknown KB section: {sec}", "available_sections": names}
def query_carry_dossier(name: str = "") -> Dict[str, Any]:
    kb = load_s2_knowledge_base()
    if kb.get("ok") is False: return kb
    dossiers = kb.get("carry_dossiers") or []
    q = str(name or "").strip()
    if not q:
        rows = [{"carry": d.get("carry"), "tier": d.get("tier"), "cost": d.get("cost"), "playstyle": d.get("playstyle"), "main_bonds": d.get("main_bonds"), "mandatory_partners": d.get("mandatory_partners"),
                 "bis_top3": (d.get("bis_offensive_items") or [])[:3]} for d in dossiers]
        return {"ok": True, "kind": "dossier", "count": len(rows), "dossiers": rows, "guide_quality_warnings": (kb.get("mechanics") or {}).get("guide_quality_warnings") or []}
    q_norm = q.replace("•", "·").replace("・", "·").lower()
    exact = [d for d in dossiers if str(d.get("carry") or "").replace("•", "·").lower() == q_norm]
    if exact: return {"ok": True, "kind": "dossier", "dossier": exact[0]}
    fuzzy = [d for d in dossiers if q_norm in str(d.get("carry") or "").lower() or any(q_norm in str(b).lower() for b in (d.get("main_bonds") or ())) or any(q_norm in str(p).lower()
                    for p in list(d.get("mandatory_partners") or ()) + list(d.get("preferred_supports") or ()))]
    if fuzzy: return {"ok": True, "kind": "dossier", "matches": fuzzy}
    return {"ok": False, "kind": "dossier", "error": f"No carry dossier matched '{q}'", "available": [d.get("carry") for d in dossiers]}


# 3. 战略日志清洗管线（剔除战斗轮询 / unknown 刷屏 / 底层噪音 / 连续重复）------------------
_NOISE_PATTERNS: Tuple[str, ...] = ("combat_running", "combat_idle", "combat_in_progress", "auto_battle_toggled_v", "战斗行动中", "行动中，保持等待", "等待战斗结束", "未匹配到高置信度对局状态", "界面元素正在动态加载", "前后帧目标分布差距过大", "[unknown] :",
    "combat_recheck_wait", "confirm_cooldown", "shop_close_wait", "uvicorn", "GET /api/", "POST /api/", "faiss.loader", "RapidOCREngine", "SeasonAssetManager", "DirectOnnxYoloRunner", "ArcFace", "DeepMetricEngine",
    "只读阵容模型引擎", "bad_cases 滚动清理", "HTTP/1.1")
_HIGH_SIGNAL_PATTERNS: Tuple[str, ...] = ("[shop_decision]", "[combat]", "[boss_preview]", "[env_select]", "[strategy_select]", "[protagonist_select]", "[special_multi_select]", "[supply]", "[encounter]",
    "[tea_break]", "[settlement]", "shop_buy", "bench_cleanup_sell", "deploy_drag", "swap_drag", "equip_", "wrench", "buy_exp", "shop_refreshed", "combat_started", "settlement_confirmed", "env_selected",
    "strategy_selected", "protagonist_selected", "唯一主 C", "锁阵", "主角光环", "备战席已满", "动作熔断", "unstuck_", "CoachGuidance", "CoachMilestone", "主控调度", "告警")
_LOG_TS_RE = re.compile(r"^(?:\d{4}-\d{2}-\d{2}\s+)?(\d{2}:\d{2}:\d{2})(?:[.,]\d+)?\s+\[[^\]]+\]\s+(?:[A-Za-z0-9_.-]+:\s+)?(.*)$")
def clean_strategic_log_lines(raw_lines: Sequence[str], *, limit: int = 80, keep_unmatched: bool = False) -> Dict[str, Any]:
    dropped = 0
    filtered: List[Tuple[str, str]] = []  # (hhmmss, normalized_body)
    for raw in raw_lines:
        line = str(raw or "").strip()
        if not line: continue
        if any(pat in line for pat in _NOISE_PATTERNS) or (not keep_unmatched and not any(pat in line for pat in _HIGH_SIGNAL_PATTERNS)):
            dropped += 1
            continue
        m = _LOG_TS_RE.match(line)
        hhmmss, body = (m.group(1), m.group(2).strip()) if m else ("", line)
        if not body:
            dropped += 1
            continue
        filtered.append((hhmmss, body))
    collapsed: List[str] = []
    idx, n = 0, len(filtered)
    while idx < n:
        ts, body = filtered[idx]
        count = 1
        while idx + count < n and filtered[idx + count][1] == body: count += 1
        prefix = f"{ts} " if ts else ""
        collapsed.append(f"{prefix}{body} (×{count})" if count > 1 else f"{prefix}{body}")
        idx += count
    if limit > 0 and len(collapsed) > limit: collapsed = collapsed[-limit:]
    return {"raw_lines_scanned": len(raw_lines), "kept_lines": len(collapsed), "dropped_noise_lines": dropped, "lines": collapsed}
def read_clean_strategic_logs(*, log_path: Optional[Path] = None, since_offset: int = 0, max_bytes: int = 256 * 1024, limit: int = 80) -> Dict[str, Any]:
    """增量读取并清洗战略日志（游标是字节偏移，只有落在行边界上首行才完整）。

    - 首行丢弃：读取窗口起点之**前一字节**不是换行，说明首行只是续行片段（首次尾部窗口读取、
      日志被截断/轮转后回退、或上次读到半行），必须丢弃，否则会污染战略日志内容。
    - truncated：本次读取没能从请求游标开始（日志被轮转/截断成更短，或游标滑出窗口），
      调用方应重置游标；`rotated` / `window_start_offset` 给出更细的归因。
    """
    path = _pick_path(log_path, get_default_api_log_path)
    base: Dict[str, Any] = {"ok": True, "log_path": str(path), "raw_lines_scanned": 0, "kept_lines": 0, "dropped_noise_lines": 0,
                            "next_offset": 0, "next_byte_offset": 0, "truncated": False, "rotated": False, "dropped_first_line": False, "lines": []}
    if not path.exists():
        return base
    try:
        file_size = path.stat().st_size
    except OSError:
        return base
    since = int(since_offset or 0)
    window_bytes = max(1, int(max_bytes or 256 * 1024))
    tail_start = max(0, file_size - window_bytes)
    rotated = since > file_size  # 日志被轮转/截断：记录偏移已超过当前文件大小
    start_pos = max(since, tail_start) if (0 < since <= file_size) else tail_start
    window_clamped = (0 < since <= file_size) and (start_pos > since)
    dropped_first = starts_mid_line = False
    with path.open("rb") as f:
        if start_pos > 0:
            # 只有前一个字节是换行时，起点才是完整行边界
            f.seek(start_pos - 1)
            starts_mid_line = f.read(1) not in (b"\n", b"\r")
        f.seek(start_pos)
        raw_bytes, end_pos = f.read(), f.tell()
    raw_lines = raw_bytes.decode("utf-8", errors="replace").splitlines()
    if starts_mid_line and raw_lines:
        raw_lines = raw_lines[1:]  # 丢弃残缺首行
        dropped_first = True
    cleaned = clean_strategic_log_lines(raw_lines, limit=limit)
    cleaned.update({"ok": True, "log_path": str(path), "next_offset": end_pos, "next_byte_offset": end_pos,
                    "truncated": bool(rotated or start_pos < since or window_clamped), "rotated": bool(rotated),
                    "dropped_first_line": bool(dropped_first), "window_start_offset": int(start_pos), "file_size": int(file_size)})
    return cleaned


# 4. 关键节点结构化文本快照（文本优先）+ 按需兜底截图 ------------------------------------
_TEXT_ONLY_MODAL_STATES: Tuple[str, ...] = ("env_select", "strategy_select", "protagonist_select")
_STRUCTURED_SUMMARY_SPINE: Tuple[str, ...] = ("state_id", "stage", "round_num", "hp", "gold", "pop", "current_pop", "max_pop", "bosses",
    "affixes", "partner", "modal_title", "modal_cards", "board_front", "board_back", "bench", "shop", "bag", "in_action", "auto_battle_visible", "auto_combat", "screen_fluctuating")
# 自动战斗 / 画面波动期间一律禁止读图（硬门控）：任一为真即静默等待
AUTO_COMBAT_NO_IMAGE_FLAGS: Tuple[str, ...] = ("auto_combat", "auto_battle_visible", "in_action", "screen_fluctuating")
MILESTONE_READING_POLICY: str = "text_first"
MILESTONE_READING_POLICY_NOTE: str = ("优先直接阅读 milestones[].summary 与 strategic_logs 完成判断；" "仅当 needs_image_review=true 时才按需打开该条 path 截图兜底核验。")
def clean_text_list(value: Any, *, limit: int = 0) -> List[str]:
    if value is None: return []
    raw_items: Sequence[Any] = ([value] if isinstance(value, str) else (list(value) if isinstance(value, (list, tuple, set)) else [value]))
    out: List[str] = []
    for item in raw_items:
        txt = str(item or "").strip()
        if not txt or txt in out: continue
        out.append(txt)
        if limit and len(out) >= int(limit): break
    return out
def has_structured_card_text(value: Any) -> bool:
    if value is None: return False
    if isinstance(value, str): return bool(value.strip())
    if isinstance(value, dict): return any(has_structured_card_text(v) for v in value.values())
    if isinstance(value, (list, tuple)): return any(has_structured_card_text(v) for v in value)
    return bool(str(value).strip())
def read_detection_text_no_ocr(det: Any, ctx: Any = None) -> str:
    if not isinstance(det, dict): return ""
    for key in ("ocr_text", "text", "raw_text"):
        val = det.get(key)
        if val is not None and str(val).strip(): return str(val).strip()
    ocr, box = det.get("ocr"), det.get("box")
    if isinstance(ocr, dict):
        for key in ("raw_text", "text"):
            if ocr.get(key) is not None and str(ocr.get(key)).strip(): return str(ocr.get(key)).strip()
    elif isinstance(ocr, str) and ocr.strip(): return ocr.strip()
    if ctx is not None and box and len(box) >= 4 and hasattr(ctx, "get_text_in_box"):
        try: return str(ctx.get_text_in_box(box) or "").strip()
        except Exception: return ""
    return ""
_ROW_BACK_LABEL: str = "后排"
def format_board_unit_label(slot: Any) -> str:
    if slot is None or not getattr(slot, "is_occupied", False): return ""
    if bool(getattr(slot, "is_empty", False)): return ""
    role = str(getattr(slot, "role_name", "") or "").strip()
    if not role: return ""
    star = _int_arg(getattr(slot, "star", 1) or 0, 1)
    label = f"{role}★{star}" if star >= 1 else role
    items = [str(it).strip() for it in (getattr(slot, "equipped_items", []) or []) if str(it or "").strip()]
    return label + ("[" + "/".join(items) + "]" if items else "")
def split_field_unit_labels(slots: Any) -> Dict[str, List[str]]:
    front: List[str] = []
    back: List[str] = []
    for slot in list(slots or ()):
        label = format_board_unit_label(slot)
        if not label: continue
        (back if _ROW_BACK_LABEL in str(getattr(slot, "row", "") or "") else front).append(label)
    return {"front": front, "back": back}
def format_bench_unit_labels(slots: Any) -> List[str]:
    return [label for label in (format_board_unit_label(s) for s in list(slots or ())) if label]
class CoachMilestoneRecorder:
    """关键战略节点记录器：恒定落盘结构化文本快照，截图仅在需要时按需生成/读取。"""
    MAX_WIDTH = 1280
    JPEG_QUALITY = 86
    MAX_KEEP_MATCHES = 20
    def __init__(self, root_dir: Optional[Path] = None) -> None:
        self.root_dir = _pick_path(root_dir, get_milestone_root)
        self._lock = threading.Lock()
        self._captured_keys: Dict[str, set] = {}  # match_id -> set(milestone_key)
        self._seq_by_match: Dict[str, int] = {}
    @staticmethod
    def _sanitize_id(raw: str) -> str:
        clean = re.sub(r"[^A-Za-z0-9_\-]+", "_", str(raw or "").strip()).strip("_")
        return clean or datetime.now().strftime("match_%Y%m%d_%H%M%S")
    @classmethod
    def _encode_milestone_jpeg(cls, frame: np.ndarray) -> Optional[bytes]:
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0: return None
        h, w = frame.shape[:2]
        out_img = frame
        if w > cls.MAX_WIDTH:
            new_h = max(1, int(round(h * (cls.MAX_WIDTH / float(w)))))
            out_img = cv2.resize(frame, (cls.MAX_WIDTH, new_h), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", out_img, [int(cv2.IMWRITE_JPEG_QUALITY), int(cls.JPEG_QUALITY)])
        return bytes(buf) if ok else None
    @staticmethod
    def resolve_milestone_key(*, state_id: str, stage: str = "", hp: Optional[int] = None, round_num: int = 1, captured_already: Optional[set] = None) -> Optional[Tuple[str, str]]:
        st, stage_s = str(state_id or "").strip().lower(), str(stage or "").strip()
        seen = captured_already or set()
        if st == "boss_preview": return ("boss_preview", "局前 3 首领/奇遇伙伴/敌方词缀预览（优先读 summary 文本）")
        if st == "env_select": return ("env_select", "投资环境三选一（先读 modal_cards 文本）")
        if st == "strategy_select":
            plane = (stage_s.split("-")[0] if "-" in stage_s else ("1" if round_num <= 7 else ("2" if round_num <= 14 else "3")))
            return (f"strategy_select_p{plane}", f"位面 {plane} 投资策略三选一（先读 modal_cards 文本）")
        if st == "protagonist_select": return ("protagonist_select", "主角光环选择（先读 modal_cards 文本）")
        if st == "settlement": return ("settlement", "对局结算界面（记录最终段位、血量与跨局黑箱统计）")
        if st in ("shop_decision", "combat"):
            if stage_s in ("2-1", "2-2") and "stage_2_1" not in seen:
                return ("stage_2_1", "进入位面 2 首次备战（检查主 C 锁核、换下过渡纯主 C 与输出装集中）")
            if stage_s in ("3-1", "3-2") and "stage_3_1" not in seen:
                return ("stage_3_1", "进入位面 3 首次备战（终局追 3★ 或拉人口决断）")
            if hp is not None and 0 < int(hp) <= 45 and "low_hp_alert" not in seen:
                return ("low_hp_alert", f"低血预警（HP={hp}，检查是否需要止血搜卡或调整站位）")
        return None
    @staticmethod
    def normalize_structured_summary(structured_summary: Optional[Dict[str, Any]], *, state_id: str = "", stage: str = "", hp: Optional[int] = None, round_num: int = 1) -> Dict[str, Any]:
        raw: Dict[str, Any] = dict(structured_summary) if isinstance(structured_summary, dict) else {}
        summary: Dict[str, Any] = {key: raw.get(key) for key in _STRUCTURED_SUMMARY_SPINE}
        summary["state_id"] = str(raw.get("state_id") or state_id or "").strip()
        summary["stage"] = str(raw.get("stage") or stage or "").strip()
        try: summary["round_num"] = int(raw.get("round_num") or round_num or 1)
        except (TypeError, ValueError): summary["round_num"] = int(round_num or 1)
        summary["hp"] = raw.get("hp") if raw.get("hp") is not None else hp
        for key in ("bosses", "affixes", "board_front", "board_back", "bench", "shop", "bag"):
            summary[key] = clean_text_list(raw.get(key))
        summary["partner"] = str(raw.get("partner") or "").strip()
        summary["modal_title"] = str(raw.get("modal_title") or "").strip()
        cards = raw.get("modal_cards")
        summary["modal_cards"] = (" / ".join(clean_text_list(cards)) if isinstance(cards, (list, tuple)) else str(cards or "").strip())[:500]
        summary["gold"], summary["current_pop"], summary["max_pop"] = (raw.get("gold"), raw.get("current_pop"), raw.get("max_pop"))
        for flag in AUTO_COMBAT_NO_IMAGE_FLAGS:
            summary[flag] = None if raw.get(flag) is None else bool(raw.get(flag))
        summary["pop"] = str(raw.get("pop") or "").strip()
        if not summary["pop"] and (summary["current_pop"] is not None or summary["max_pop"] is not None):
            summary["pop"] = "%s/%s" % (summary["current_pop"], summary["max_pop"])
        summary["board"] = {"front": summary["board_front"], "back": summary["board_back"], "bench": summary["bench"], "shop": summary["shop"], "bag": summary["bag"]}
        extra = {k: v for k, v in raw.items() if k not in summary and v not in (None, "", [], {})}
        if extra: summary["extra"] = extra
        return summary
    @staticmethod
    def derive_image_review(summary: Optional[Dict[str, Any]], *, state_id: str = "") -> Tuple[bool, str]:
        data: Dict[str, Any] = summary if isinstance(summary, dict) else {}
        st = str(state_id or data.get("state_id") or "").strip().lower()
        if st == "combat" or any(bool(data.get(flag)) for flag in AUTO_COMBAT_NO_IMAGE_FLAGS): return False, ""
        if st == "unknown": return True, "state_id=unknown：画面未归类到已知节点，建议按需读图核验"
        if st == "boss_preview":
            missing = [k for k in ("bosses", "affixes") if not clean_text_list(data.get(k))]
            return ((True, "boss_preview 结构化文本快照未能识别 " + "/".join(missing) + "，建议按需读图兜底") if missing else (False, ""))
        if st in _TEXT_ONLY_MODAL_STATES:
            return ((False, "") if has_structured_card_text(data.get("modal_cards")) else (True, f"{st} 弹窗 modal_cards 文本为空或缺失，建议按需读图核对卡面"))
        return False, ""
    def capture_explicit(self, frame: Optional[np.ndarray], *, tag: str, match_id: str = "", state_id: str = "", stage: str = "", hp: Optional[int] = None, round_num: int = 1,
        reason: str = "", allow_duplicate: bool = False, structured_summary: Optional[Dict[str, Any]] = None, save_image: bool = True) -> Optional[Dict[str, Any]]:
        mid, key = self._sanitize_id(match_id), self._sanitize_id(tag)
        summary = self.normalize_structured_summary(structured_summary, state_id=state_id, stage=stage, hp=hp, round_num=round_num)
        needs_review, review_reason = self.derive_image_review(summary, state_id=state_id)
        summary["needs_image_review"], summary["image_review_reason"] = needs_review, review_reason
        with self._lock:
            seen = self._captured_keys.setdefault(mid, set())
            if not allow_duplicate and key in seen: return None
            jpg_bytes = self._encode_milestone_jpeg(frame) if (save_image and frame is not None) else None
            if jpg_bytes is None and structured_summary is None: return None  # 不产生空记录
            match_dir = self.root_dir / mid
            match_dir.mkdir(parents=True, exist_ok=True)
            seq = self._seq_by_match.get(mid, 0) + 1
            self._seq_by_match[mid] = seq
            img_path: Optional[Path] = None
            if jpg_bytes:
                img_path = match_dir / f"{seq:02d}_{key}.jpg"
                img_path.write_bytes(jpg_bytes)
            seen.add(key)
            entry: Dict[str, Any] = { "seq": seq, "key": key, "match_id": mid, "state_id": summary.get("state_id") or state_id, "stage": summary.get("stage") or stage,
                "hp": summary.get("hp") if summary.get("hp") is not None else hp, "round_num": summary.get("round_num"), "reason": reason or key, "path": str(img_path) if img_path is not None else "",
                "has_image": img_path is not None, "text_only": img_path is None, "summary": summary, "needs_image_review": needs_review, "image_review_reason": review_reason,
                "captured_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "size_kb": round(len(jpg_bytes) / 1024.0, 1) if jpg_bytes else 0.0}
            idx_path = match_dir / "index.json"
            raw = _read_json(idx_path, None)
            existing: List[Dict[str, Any]] = raw if isinstance(raw, list) else []
            existing.append(entry)
            atomic_write_json(idx_path, existing, indent=2)
            atomic_write_json(self.root_dir / "latest.json", {"latest_match_id": mid, "latest_entry": entry, "entries": existing}, indent=2)
            self._prune_old_matches_locked()
            return entry
    def maybe_capture_milestone(self, frame: Optional[np.ndarray], *, state_id: str, stage: str = "", hp: Optional[int] = None, round_num: int = 1, match_id: str = "",
        structured_summary: Optional[Dict[str, Any]] = None, save_image: bool = True) -> Optional[Dict[str, Any]]:
        if frame is None and structured_summary is None: return None
        mid = self._sanitize_id(match_id)
        with self._lock:
            seen = self._captured_keys.setdefault(mid, set())
            hit = self.resolve_milestone_key(state_id=state_id, stage=stage, hp=hp, round_num=round_num, captured_already=seen)
        if hit is None: return None
        key, reason = hit
        return self.capture_explicit(frame, tag=key, match_id=mid, state_id=state_id, stage=stage, hp=hp, round_num=round_num, reason=reason, allow_duplicate=False,
            structured_summary=structured_summary, save_image=save_image)
    def _prune_old_matches_locked(self) -> None:
        try:
            dirs = [p for p in self.root_dir.iterdir() if p.is_dir()]
            if len(dirs) <= self.MAX_KEEP_MATCHES: return
            dirs.sort(key=lambda p: p.stat().st_mtime)
            for old in dirs[: len(dirs) - self.MAX_KEEP_MATCHES]: shutil.rmtree(old, ignore_errors=True)
        except Exception: pass
_GLOBAL_MILESTONE_RECORDER: Optional[CoachMilestoneRecorder] = None
def get_milestone_recorder() -> CoachMilestoneRecorder:
    global _GLOBAL_MILESTONE_RECORDER
    if _GLOBAL_MILESTONE_RECORDER is None: _GLOBAL_MILESTONE_RECORDER = CoachMilestoneRecorder()
    return _GLOBAL_MILESTONE_RECORDER
def list_recent_milestones(*, match_id: str = "", since_seq: int = 0, root_dir: Optional[Path] = None) -> Dict[str, Any]:
    rdir = _pick_path(root_dir, get_milestone_root)
    mid = CoachMilestoneRecorder._sanitize_id(match_id) if match_id else ""
    if match_id:
        raw_entries = _read_json(rdir / mid / "index.json", [])
        entries = list(raw_entries) if isinstance(raw_entries, list) else []
    else:
        data = _read_json(rdir / "latest.json", {})
        mid, entries = str(data.get("latest_match_id") or ""), list(data.get("entries") or [])
    filtered: List[Dict[str, Any]] = []
    for entry in entries:
        if not isinstance(entry, dict) or int(entry.get("seq", 0) or 0) <= int(since_seq or 0): continue
        raw_path = str(entry.get("path") or "").strip()
        # 纯文本里程碑（未落盘截图）同样必须对 Agent 可见；有截图的则要求文件仍在
        if raw_path and not Path(raw_path).exists(): continue
        filtered.append(entry)
    latest_seq = max((int(e.get("seq", 0) or 0) for e in entries if isinstance(e, dict)), default=0)
    review_entries = [e for e in filtered if bool(e.get("needs_image_review"))]
    return {"match_id": mid, "latest_seq": latest_seq, "reading_policy": MILESTONE_READING_POLICY, "reading_policy_note": MILESTONE_READING_POLICY_NOTE, "total": len(filtered),
            "needs_image_review_count": len(review_entries), "needs_image_review_keys": [str(e.get("key") or "") for e in review_entries], "milestones": filtered}
def poll_coach_dashboard(*, match_id: str = "", since_seq: int = 0, since_offset: int = 0, limit: int = 60, log_path: Optional[Path] = None, root_dir: Optional[Path] = None, memory_path: Optional[Path] = None,
) -> Dict[str, Any]:
    milestones = list_recent_milestones(match_id=match_id, since_seq=since_seq, root_dir=root_dir)
    logs = read_clean_strategic_logs(log_path=log_path, since_offset=since_offset, limit=limit)
    stats = compute_blackbox_empirical_stats(memory_path=memory_path)
    entries = [e for e in (milestones.get("milestones") or ()) if isinstance(e, dict)]
    review_entries = [e for e in entries if bool(e.get("needs_image_review"))]
    lessons_path = get_agent_lessons_path()
    try: public_lessons_count = len(_load_agent_lesson_entries(lessons_path))
    except Exception: public_lessons_count = 0
    return {"ok": True, "reading_policy": MILESTONE_READING_POLICY, "reading_policy_note": MILESTONE_READING_POLICY_NOTE, "public_lessons_path": str(lessons_path), "public_lessons_count": public_lessons_count,
            "match_id": milestones.get("match_id", "") or str(match_id or ""), "milestones": milestones, "milestone_overview": { "total": len(entries), "text_ready": len(entries) - len(review_entries),
                "needs_image_review": len(review_entries), "review_targets": [{"key": e.get("key"), "state_id": e.get("state_id"), "reason": e.get("image_review_reason"),
                                    "path": str(e.get("path") or "")} for e in review_entries]}, "strategic_logs": logs,
            # 顶层镜像：日志被截断/轮转时 Agent 必须重置 since_offset（strategic_logs.next_offset 即新游标）
            "strategic_logs_truncated": bool(logs.get("truncated")), "active_guidance": read_coach_guidance(),
            "blackbox_overview": {"total_matches": stats.get("total_matches", 0), "overall": stats.get("overall", {}), "top_failure_causes": stats.get("top_failure_causes", {})}}


# 5. 多局黑箱经验概率统计 --------------------------------------------------------------
def _wilson_lower_bound(wins: int, total: int, z: float = 1.28) -> float:
    if total <= 0: return 0.0
    p, denom = wins / float(total), 1.0 + (z * z) / total
    center = p + (z * z) / (2.0 * total)
    margin = z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)
    return round(max(0.0, (center - margin) / denom), 4)
def load_coach_match_records(memory_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    path = _pick_path(memory_path, get_match_memory_path)
    if not path.exists(): return []
    rows: List[Dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if not s: continue
        try: obj = json.loads(s)
        except Exception: continue
        if isinstance(obj, dict): rows.append(obj)
    return rows
def compute_blackbox_empirical_stats(records: Optional[Sequence[Dict[str, Any]]] = None, *, memory_path: Optional[Path] = None) -> Dict[str, Any]:
    rows = list(records) if records is not None else load_coach_match_records(memory_path)
    n = len(rows)
    if n == 0:
        return {"ok": True, "total_matches": 0, "overall": {"clear_rate": None, "sss_rate": None, "avg_final_hp": None}, "by_carry": {}, "by_affix": {}, "by_boss": {}, "by_carry_x_affix": {},
                "by_main_bond": {}, "top_failure_causes": {}, "recent_lessons": []}
    def agg(items: List[Tuple[bool, bool, float, str]]) -> Dict[str, Any]:
        tot = len(items)
        clears = sum(1 for c, _s, _h, _f in items if c)
        sss = sum(1 for _c, s, _h, _f in items if s)
        conf = "high" if tot >= 10 else ("medium" if tot >= 5 else "low_sample")
        out = {"n": tot, "confidence": conf, "clears": clears, "clear_rate": round(clears / tot, 4), "wilson_lb": _wilson_lower_bound(clears, tot), "sss_rate": round(sss / tot, 4),
               "avg_hp": round(sum(h for _c, _s, h, _f in items) / tot, 1)}
        fails = Counter(f for c, _s, _h, f in items if (not c) and f)
        if fails: out["top_failures"] = dict(fails.most_common(3))
        return out
    def ranked(bucket: Dict[str, list], top: int = 0) -> Dict[str, Any]:
        ordered = sorted(bucket.items(), key=lambda kv: (-len(kv[1]), kv[0]))
        return {k: agg(v) for k, v in (ordered[:top] if top else ordered)}
    by_carry, by_affix, by_boss, by_cx, by_bond = (defaultdict(list) for _ in range(5))
    all_fails: Counter = Counter()
    clears_all = sss_all = 0
    hp_sum = 0.0
    lessons: List[Dict[str, Any]] = []
    for r in rows:
        cleared = bool(r.get("cleared", False))
        grade = str(r.get("rank_grade") or "").strip().upper()
        is_sss, hp = grade == "SSS", float(r.get("final_hp", 0) or 0)
        fail_cause = str(r.get("failure_cause") or "").strip()
        entry = (cleared, is_sss, hp, fail_cause)
        clears_all += 1 if cleared else 0
        sss_all += 1 if is_sss else 0
        hp_sum += hp
        if (not cleared) and fail_cause: all_fails[fail_cause] += 1
        carry, bond = str(r.get("primary_carry") or "").strip(), str(r.get("main_bond") or "").strip()
        affixes = [str(a).strip() for a in (r.get("affixes") or ()) if str(a).strip()]
        bosses = [str(b).strip() for b in (r.get("bosses") or ()) if str(b).strip()]
        if carry: by_carry[carry].append(entry)
        if bond: by_bond[bond].append(entry)
        for a in affixes:
            by_affix[a].append(entry)
            if carry: by_cx[f"{carry} | {a}"].append(entry)
        for b in bosses: by_boss[b].append(entry)
        lesson_txt = _normalize_lesson_text(r.get("key_lessons") or r.get("lesson"))
        if lesson_txt:
            lessons.append({"match_id": r.get("match_id", ""), "carry": carry, "cleared": cleared, "grade": grade, "lesson": lesson_txt})
    return {"ok": True, "total_matches": n, "overall": {"clears": clears_all, "clear_rate": round(clears_all / n, 4), "sss_rate": round(sss_all / n, 4), "avg_final_hp": round(hp_sum / n, 1)},
            "by_carry": ranked(by_carry), "by_affix": ranked(by_affix), "by_boss": ranked(by_boss), "by_carry_x_affix": ranked(by_cx, 40), "by_main_bond": ranked(by_bond),
            "top_failure_causes": dict(all_fails.most_common(8)), "recent_lessons": lessons[-8:]}
def record_coach_match(record: Dict[str, Any], *, memory_path: Optional[Path] = None, stats_path: Optional[Path] = None, sync_public_lessons: bool = True, lessons_path: Optional[Path] = None) -> Dict[str, Any]:
    mpath, spath = _pick_path(memory_path, get_match_memory_path), _pick_path(stats_path, get_empirical_stats_path)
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
                existing[i], replaced = rec, True
                break
        if not replaced: existing.append(rec)
        tmp = mpath.with_suffix(".jsonl.tmp")
        tmp.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in existing) + "\n", encoding="utf-8")
        tmp.replace(mpath)
        stats = compute_blackbox_empirical_stats(existing)
        atomic_write_json(spath, stats, indent=2)
    public_lesson: Optional[Dict[str, Any]] = None
    lesson_txt = _normalize_lesson_text(rec.get("key_lessons") or rec.get("lesson"))
    should_sync = bool(sync_public_lessons) and bool(lesson_txt)
    if should_sync and memory_path is not None and lessons_path is None: should_sync = False  # 不污染真实记忆
    if should_sync:
        public_lesson = record_agent_lesson(lesson_txt, match_id=mid, primary_carry=str(rec.get("primary_carry") or "").strip(), main_bond=str(rec.get("main_bond") or "").strip(),
            outcome="cleared" if bool(rec.get("cleared")) else "failed", rank_grade=str(rec.get("rank_grade") or "").strip(), pinned=False, lessons_path=lessons_path, overwrite_existing=False)
    return {"ok": True, "match_id": mid, "replaced": replaced, "total_matches": stats["total_matches"], "overall": stats["overall"], "stats_path": str(spath), "public_lesson": public_lesson}


# 5b. 跨对局公共复盘经验记忆（agent_lessons_memory.md）-----------------------------------
# 三轮硬约束：单条正文 <=140 字、文件最多 15 条、单次读取 <=1500 字（硬上限 2400）。
AGENT_LESSONS_DEFAULT_MAX_CHARS: int = 1500
AGENT_LESSONS_HARD_MAX_CHARS: int = 2400
AGENT_LESSON_ENTRY_MAX_CHARS: int = 140
AGENT_LESSONS_MAX_ENTRIES: int = 15
_LESSON_TABLE_HEAD: Tuple[str, ...] = ("| # | 置顶 | 更新时间 | 对局 | 主C | 主羁绊 | 结果 | 段位 | 教训 |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
_LESSON_COLUMNS: Tuple[str, ...] = ("index", "pinned", "updated_at", "match_id", "primary_carry", "main_bond", "outcome", "rank_grade", "lesson")
_LESSON_FOOTER: str = "<!-- 本文件由 core.agent_bridge.coach_monitor 自动维护，请勿手工调整表格列数。 -->"
_AGENT_LESSONS_HEADER: Tuple[str, ...] = ("# 跨对局公共复盘经验记忆（agent_lessons_memory.md）\n\n" "> **字数纪律（硬约束）**：单条教训正文 <= %d 字；全文件最多 %d 条（超出按 FIFO 淘汰最旧的非置顶条目）。\n" "> **读取上限**：单次读取默认 <= %d 字（绝对硬上限 %d 字），避免撑爆模型上下文。\n"
    "> **写入规范**：开局用 read_agent_lessons() 读一次（建议 max_chars=1500）；" "每局结算用 record_agent_lesson() 精炼写入 1 条 <=140 字的可复用教训。\n" "> **真实性**：只记录真实发生过的对局结论，严禁编造对局、编造数值或写入未经实战验证的猜想。\n"
    "> **文件顺序即优先级**：置顶条目在前，其余按更新时间倒序；新增/淘汰均由 record_agent_lesson() 自动维护。\n" "> 手工编辑请保持下方 9 列表格结构（# / 置顶 / 更新时间 / 对局 / 主C / 主羁绊 / 结果 / 段位 / 教训），置顶列填 ★ 即视为置顶。\n\n" "## 记忆条目\n"
    % (AGENT_LESSON_ENTRY_MAX_CHARS, AGENT_LESSONS_MAX_ENTRIES, AGENT_LESSONS_DEFAULT_MAX_CHARS, AGENT_LESSONS_HARD_MAX_CHARS)).split("\n")
def _normalize_lesson_text(value: Any) -> str:
    """将字符串或字符串列表规范为干净的单行中文复盘文本，绝不写入 Python list repr。"""
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        parts = [str(x).strip() for x in value if str(x or "").strip()]
        return "；".join(parts)
    return str(value).strip()
def _lesson_cell(value: Any) -> str:
    return " ".join(_normalize_lesson_text(value).replace("|", "／").replace("\r", " ").replace("\n", " ").split()).strip()
def _render_agent_lessons_md(entries: Sequence[Dict[str, Any]]) -> str:
    lines = list(_AGENT_LESSONS_HEADER) + list(_LESSON_TABLE_HEAD)
    rows = list(entries or ())
    for i, entry in enumerate(rows, 1):
        lines.append("| %d | %s | %s | %s | %s | %s | %s | %s | %s |" % (int(i), "★" if entry.get("pinned") else "", _lesson_cell(entry.get("updated_at")),
            _lesson_cell(entry.get("match_id")), _lesson_cell(entry.get("primary_carry")), _lesson_cell(entry.get("main_bond")), _lesson_cell(entry.get("outcome")),
            _lesson_cell(entry.get("rank_grade")), _lesson_cell(entry.get("lesson"))))
    if not rows:
        lines.extend(["", "_暂无记录：每局结算调用 record_agent_lesson() 精炼写入 1 条可复用教训。_"])
    lines.extend(["", _LESSON_FOOTER, ""])
    return "\n".join(lines)
def _sort_agent_lessons(entries: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    entries.sort(key=lambda e: str(e.get("updated_at") or ""), reverse=True)
    entries.sort(key=lambda e: 0 if e.get("pinned") else 1)
    return entries
def _parse_agent_lesson_entries(text: str) -> List[Dict[str, Any]]:
    entries: List[Dict[str, Any]] = []
    for raw in str(text or "").splitlines():
        line = raw.strip()
        if not line.startswith("|") or not line.endswith("|"): continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) != len(_LESSON_COLUMNS): continue
        if cells[0] in ("#", "") and "置顶" in cells[1]: continue
        if set(cells[0]) <= set("-: ") and set(cells[1]) <= set("-: "): continue
        if not cells[8] and not cells[3]: continue
        entries.append({"match_id": cells[3], "pinned": bool(cells[1]), "updated_at": cells[2], "primary_carry": cells[4], "main_bond": cells[5], "outcome": cells[6],
                        "rank_grade": cells[7], "lesson": cells[8][:AGENT_LESSON_ENTRY_MAX_CHARS]})
    return _sort_agent_lessons(entries)
def _load_agent_lesson_entries(path: Path) -> List[Dict[str, Any]]:
    p = Path(path)
    if not p.is_file(): return []
    try: return _parse_agent_lesson_entries(p.read_text(encoding="utf-8", errors="replace"))
    except Exception: return []
def _write_agent_lessons_atomic(path: Path, entries: Sequence[Dict[str, Any]]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(_render_agent_lessons_md(entries), encoding="utf-8")
    tmp.replace(p)
def _render_agent_lesson_text(entry: Dict[str, Any]) -> str:
    head_parts = [p for p in (str(entry.get("primary_carry") or "").strip(), str(entry.get("main_bond") or "").strip()) if p]
    prefix = ("[置顶] " if entry.get("pinned") else "- ") + ("/".join(head_parts) or "通用")
    result = " ".join(p for p in (str(entry.get("outcome") or "").strip(), str(entry.get("rank_grade") or "").strip()) if p)
    if result: prefix += " " + result
    mid = str(entry.get("match_id") or "").strip()
    if mid: prefix += " (" + mid + ")"
    return prefix + ": " + str(entry.get("lesson") or "").strip()
def read_agent_lessons(*, lessons_path: Optional[Path] = None, query: str = "", limit: int = AGENT_LESSONS_MAX_ENTRIES, max_chars: int = AGENT_LESSONS_DEFAULT_MAX_CHARS) -> Dict[str, Any]:
    path = _pick_path(lessons_path, get_agent_lessons_path)
    eff_max = int(min(max(200, _int_arg(max_chars, AGENT_LESSONS_DEFAULT_MAX_CHARS)), AGENT_LESSONS_HARD_MAX_CHARS))
    cap = max(1, min(_int_arg(limit, AGENT_LESSONS_MAX_ENTRIES), AGENT_LESSONS_MAX_ENTRIES))
    all_entries = _load_agent_lesson_entries(path)
    q = str(query or "").strip().lower()
    matched = ([e for e in all_entries if any(q in str(e.get(k) or "").lower() for k in ("match_id", "primary_carry", "main_bond", "outcome", "rank_grade", "lesson"))] if q else list(all_entries))
    picked: List[Dict[str, Any]] = []
    lines: List[str] = []
    used = 0
    clipped = False
    for entry in matched:
        if len(picked) >= cap: break
        line = _render_agent_lesson_text(entry)
        sep = 1 if lines else 0
        if used + len(line) + sep <= eff_max:
            lines.append(line)
            picked.append(dict(entry))
            used += len(line) + sep
            continue
        remain = eff_max - used - sep
        if remain >= 40:
            lines.append(line[:remain])
            picked.append(dict(entry))
            used, clipped = eff_max, True
        break
    text = "\n".join(lines)
    if len(text) > eff_max:
        text, clipped = text[:eff_max], True
    return {"ok": True, "path": str(path), "total_entries": len(all_entries), "returned_entries": len(picked), "char_count": len(text), "max_chars": eff_max, "entry_max_chars": AGENT_LESSON_ENTRY_MAX_CHARS,
            "max_entries": AGENT_LESSONS_MAX_ENTRIES, "truncated": bool(clipped), "entries": picked, "text": text}
def record_agent_lesson(lesson: Any, *, match_id: str = "", primary_carry: str = "", main_bond: str = "", outcome: str = "", rank_grade: str = "", pinned: bool = False, lessons_path: Optional[Path] = None,
    overwrite_existing: bool = True,
) -> Dict[str, Any]:
    path = _pick_path(lessons_path, get_agent_lessons_path)
    body = _lesson_cell(lesson)
    if not body: return {"ok": False, "error": "empty_lesson"}
    truncated = len(body) > AGENT_LESSON_ENTRY_MAX_CHARS
    if truncated: body = body[:AGENT_LESSON_ENTRY_MAX_CHARS].strip()
    mid = str(match_id or "").strip()
    entry: Dict[str, Any] = { "match_id": mid, "pinned": bool(pinned), "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "primary_carry": _lesson_cell(primary_carry), "main_bond": _lesson_cell(main_bond),
        "outcome": _lesson_cell(outcome), "rank_grade": _lesson_cell(rank_grade), "lesson": body}
    with _MEMORY_LOCK:
        entries = _load_agent_lesson_entries(path)
        replaced = False
        for i, old in enumerate(entries):
            same_mid = bool(mid) and str(old.get("match_id") or "") == mid
            same_body = str(old.get("lesson") or "") == body
            if same_mid and not overwrite_existing:
                return {"ok": True, "path": str(path), "entry": dict(old), "replaced": False, "skipped": True,
                        "reason": "existing_match_lesson", "truncated": False, "pruned_count": 0, "total_entries": len(entries)}
            if same_mid or same_body:
                entries[i], replaced = entry, True
                break
        if not replaced: entries.append(entry)
        _sort_agent_lessons(entries)
        pruned = 0
        while len(entries) > AGENT_LESSONS_MAX_ENTRIES:
            victim = next((i for i in range(len(entries) - 1, -1, -1) if not entries[i].get("pinned")), None)
            if victim is None: break
            entries.pop(victim)
            pruned += 1
        rendered = _render_agent_lessons_md(entries)
        _write_agent_lessons_atomic(path, entries)
    return {"ok": True, "path": str(path), "entry": entry, "replaced": replaced, "truncated": truncated, "pruned_count": pruned, "total_entries": len(entries), "char_count": len(rendered)}
def prune_agent_lessons(*, keep: int = 10, match_id: str = "", clear_non_pinned: bool = False, lessons_path: Optional[Path] = None) -> Dict[str, Any]:
    path = _pick_path(lessons_path, get_agent_lessons_path)
    mid = str(match_id or "").strip()
    with _MEMORY_LOCK:
        entries = _load_agent_lesson_entries(path)
        before = len(entries)
        if mid:
            entries = [e for e in entries if str(e.get("match_id") or "") != mid]
        elif clear_non_pinned:
            entries = [e for e in entries if e.get("pinned")]
        else:
            k = max(0, _int_arg(keep, 10))
            entries = ([e for e in entries if e.get("pinned")] + [e for e in entries if not e.get("pinned")][:k])
        _sort_agent_lessons(entries)
        _write_agent_lessons_atomic(path, entries)
    return {"ok": True, "path": str(path), "removed": max(0, before - len(entries)), "remaining": len(entries)}


# 6. 实时战略指导总线（LLM Coach -> coach_guidance.json -> CurrencyWarPolicyEngine）-------
def write_coach_guidance(guidance: Dict[str, Any], *, guidance_path: Optional[Path] = None) -> Dict[str, Any]:
    path = _pick_path(guidance_path, get_coach_guidance_path)
    payload: Dict[str, Any] = { "active": True, "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "updated_ts": round(time.time(), 3), "match_id": str(guidance.get("match_id") or "").strip(),
        "primary_carry": str(guidance.get("primary_carry") or "").strip(), "main_bond": str(guidance.get("main_bond") or "").strip(), "support_bonds": _str_list(guidance.get("support_bonds")),
        "preferred_roles": _str_list(guidance.get("preferred_roles")), "forbidden_roles": _str_list(guidance.get("forbidden_roles")), "priority_items": _str_list(guidance.get("priority_items")),
        "avoid_items": _str_list(guidance.get("avoid_items")), "tempo_mode": str(guidance.get("tempo_mode") or "auto").strip(), "bosses_observed": _str_list(guidance.get("bosses_observed")),
        "affixes_observed": _str_list(guidance.get("affixes_observed")), "reasoning": str(guidance.get("reasoning") or "").strip()}
    with _GUIDANCE_LOCK: atomic_write_json(path, payload, indent=2)
    return {"ok": True, "path": str(path), "guidance": payload}
def read_coach_guidance(*, guidance_path: Optional[Path] = None) -> Dict[str, Any]:
    path = _pick_path(guidance_path, get_coach_guidance_path)
    if not path.exists(): return {"active": False}
    data = _read_json(path, None)
    return data if isinstance(data, dict) else {"active": False}
def clear_coach_guidance(*, guidance_path: Optional[Path] = None) -> Dict[str, Any]:
    path = _pick_path(guidance_path, get_coach_guidance_path)
    payload = {"active": False, "cleared_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
    with _GUIDANCE_LOCK: atomic_write_json(path, payload, indent=2)
    return {"ok": True, "path": str(path), "active": False}
def apply_coach_guidance_to_policy(policy_engine: Any, guidance: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """将结构化 LLM 战略指导安全注入运行中的 CurrencyWarPolicyEngine。"""
    if policy_engine is None or not isinstance(guidance, dict): return {"applied": False}
    if not guidance.get("active", False):
        for name in ("coach_preferred_roles", "coach_forbidden_roles"):
            cur = getattr(policy_engine, name, None)
            if isinstance(cur, set): cur.clear()
        for name in ("coach_priority_items", "coach_avoid_items"):
            if hasattr(policy_engine, name): setattr(policy_engine, name, [])
        if hasattr(policy_engine, "coach_guidance_meta"): policy_engine.coach_guidance_meta = {}
        return {"applied": False, "cleared": True}
    def _resolve(name: str) -> str:
        fn = getattr(policy_engine, "resolve_role_name", None)
        if callable(fn):
            try:
                r = fn(name)
                if r: return str(r).strip()
            except Exception: pass
        return str(name or "").strip()
    def _set(name: str, value: Any) -> bool:
        if not hasattr(policy_engine, name): return False
        setattr(policy_engine, name, value)
        return True
    def _union(name: str, values: List[str]) -> None:
        cur = set(getattr(policy_engine, name, None) or ())
        cur.update(values)
        setattr(policy_engine, name, cur)
    fields: List[str] = []
    pc = _resolve(str(guidance.get("primary_carry") or "").strip())
    mb, tempo = str(guidance.get("main_bond") or "").strip(), str(guidance.get("tempo_mode") or "").strip()
    sbs = _str_list(guidance.get("support_bonds"))
    pref = [_resolve(x) for x in _str_list(guidance.get("preferred_roles"))]
    forb = [_resolve(x) for x in _str_list(guidance.get("forbidden_roles"))]
    prio_items, avoid_items = _str_list(guidance.get("priority_items")), _str_list(guidance.get("avoid_items"))
    if mb:
        _set("main_bond", mb)
        if hasattr(policy_engine, "client_override_bonds"): _union("client_override_bonds", [mb] + sbs)
        fields.append(f"main_bond={mb}")
    if sbs:
        _set("support_bonds", list(sbs))
        _set("support_bond", sbs[0])
        fields.append(f"support_bonds={sbs}")
    wanted_chars = list(dict.fromkeys(([pc] if pc else []) + pref))
    if wanted_chars:
        _set("coach_preferred_roles", set(wanted_chars))
        if hasattr(policy_engine, "client_override_characters"): _union("client_override_characters", wanted_chars)
        fields.append(f"preferred={wanted_chars}")
    if forb:
        if _set("coach_forbidden_roles", set(forb)): fields.append(f"forbidden={forb}")
        elif hasattr(policy_engine, "client_forbidden_characters"):
            _union("client_forbidden_characters", forb)
            fields.append(f"forbidden={forb}")
    if prio_items and _set("coach_priority_items", list(prio_items)): fields.append(f"priority_items={prio_items}")
    if avoid_items and _set("coach_avoid_items", list(avoid_items)): fields.append(f"avoid_items={avoid_items}")
    if tempo and tempo in ("auto", "fast_8", "reroll_low", "stabilize") and _set("tempo_mode", tempo):
        fields.append(f"tempo={tempo}")
    if hasattr(policy_engine, "coach_guidance_meta"):
        policy_engine.coach_guidance_meta = { "match_id": str(guidance.get("match_id") or ""), "updated_at": str(guidance.get("updated_at") or ""), "bosses_observed": list(guidance.get("bosses_observed") or []),
            "affixes_observed": list(guidance.get("affixes_observed") or []), "reasoning": str(guidance.get("reasoning") or "")}
    # 锁定核心主 C 到 LineupCommitmentManager（若存在）
    if pc and hasattr(policy_engine, "lineup_commitment") and policy_engine.lineup_commitment is not None:
        try:
            lc = policy_engine.lineup_commitment
            if hasattr(lc, "commit_guide"):
                lc.commit_guide(f"llm_coach_{pc}", title=f"LLM Coach: {pc}", main_bond=mb or getattr(policy_engine, "main_bond", "") or "", carry_roles=[pc], final_roles=list(dict.fromkeys([pc] + pref)))
                fields.append(f"locked_carry={pc}")
        except Exception: pass
    return {"applied": bool(fields), "fields": fields}


__all__ = [
    "AGENT_LESSON_ENTRY_MAX_CHARS", "AGENT_LESSONS_DEFAULT_MAX_CHARS", "AGENT_LESSONS_HARD_MAX_CHARS", "AGENT_LESSONS_MAX_ENTRIES", "AUTO_COMBAT_NO_IMAGE_FLAGS", "CoachMilestoneRecorder", "MILESTONE_READING_POLICY", "MILESTONE_READING_POLICY_NOTE",
    "apply_coach_guidance_to_policy", "clean_strategic_log_lines", "clean_text_list", "format_bench_unit_labels", "format_board_unit_label", "clear_coach_guidance", "compute_blackbox_empirical_stats", "get_agent_lessons_path",
    "get_coach_guidance_path", "get_empirical_stats_path", "get_kb_path", "get_match_memory_path", "get_milestone_recorder", "get_milestone_root", "has_structured_card_text", "list_recent_milestones",
    "load_coach_match_records", "load_s2_knowledge_base", "poll_coach_dashboard", "prune_agent_lessons", "query_carry_dossier", "query_s2_knowledge_base", "read_agent_lessons", "read_clean_strategic_logs",
    "read_coach_guidance", "read_detection_text_no_ocr", "record_agent_lesson", "record_coach_match", "split_field_unit_labels", "write_coach_guidance"]
