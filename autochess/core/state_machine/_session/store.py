from __future__ import annotations
import atexit
import json
import logging
import os
import threading
import time
import uuid
import weakref
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import copy
from dataclasses import dataclass, field
from core.infra.atomic_io import atomic_write_json
from core.infra.config import get_data_dir

def fast_copy(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, int, float, str, bytes)):
        return obj
    if isinstance(obj, list):
        return [fast_copy(x) for x in obj]
    if isinstance(obj, dict):
        return {k: fast_copy(v) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return tuple(fast_copy(x) for x in obj)
    if isinstance(obj, set):
        return {fast_copy(x) for x in obj}
    return copy.deepcopy(obj)

def expand_environment_identifiers(items: Any) -> Tuple[str, ...]:
    return tuple(str(x).strip() for x in (items or ()) if str(x or "").strip())

def expand_strategy_identifiers(items: Any) -> Tuple[str, ...]:
    return tuple(str(x).strip() for x in (items or ()) if str(x or "").strip())

@dataclass
class MinimalMatchState:
    match_id: str = ""
    round_id: Tuple[int, int] = (1, 1)
    assigned_partner_id: str = ""
    env_ids: List[str] = field(default_factory=list)
    strategy_ids: List[str] = field(default_factory=list)
    protagonist_state: Dict[str, Any] = field(default_factory=dict)
    wildcard_emblems: Dict[str, int] = field(default_factory=dict)
    board_units: Dict[str, Any] = field(default_factory=dict)
logger = logging.getLogger("StateMachine.SessionStore")
def _resolve_active_season_id() -> str:
    try:
        from core.season.manager import get_season_manager
        mgr = get_season_manager(); sid = str(getattr(getattr(mgr, "manifest", None), "season_id", "") or "").strip()
        if sid: return sid
    except Exception: pass
    return "season_2"
def _partner_names(name: Any, variant_id: Any, display_label: Any) -> set:
    return {str(v or "").strip() for v in (name, variant_id, display_label)} - {""}
def _match_scope_defaults() -> Dict[str, Any]:
    return {"hp": None, "gold": None, "current_pop": None, "max_pop": None, "trailblaze_power": None, "stage": "", "assigned_partner": "", "partner": None, "investment_environments": [], "investment_strategies": [], "main_bond": "", "secondary_bonds": [], "temporary_role_bonds": {}, "active_synergies": {}, "match_bosses": [None, None, None], "current_boss": None, "enemy_affixes": [], "selected_chimeras": [], "bag_items": [], "bag_emblems": [], "equipped_emblems": {}, "status": "in_progress", "end_reason": ""}
class MatchSessionStore:
    STATE_FILENAME = "active_match_state.json"; EVENTS_FILENAME = "active_match_events.jsonl"
    _ACTIVE_STORES_LOCK = threading.Lock(); _ACTIVE_STORES: "weakref.WeakSet[MatchSessionStore]" = weakref.WeakSet()
    def __init__(self, session_dir: Optional[Union[str, Path]] = None) -> None:
        self._lock, self._io_lock = threading.RLock(), threading.Lock()
        self._cond = threading.Condition(self._lock); self.session_dir: Path = (Path(session_dir) if session_dir is not None else (get_data_dir() / "sessions"))
        self.state_file, self.events_file = self.session_dir / self.STATE_FILENAME, self.session_dir / self.EVENTS_FILENAME
        self._state: Dict[str, Any] = self._build_default_state(); self._dirty: bool = False
        self._dirty_seq, self._flushed_seq, self._written_seq, self._closed = 0, 0, 0, False
        self._writer_thread: Optional[threading.Thread] = None; self._last_synced_rt_sig: Optional[Tuple[str, int]] = None; self._dir_seen: bool = self.session_dir.exists()
        with self._ACTIVE_STORES_LOCK: self._ACTIVE_STORES.add(self)
    @staticmethod
    def _partner_entry(name: Any, variant_id: Any, display_label: Any) -> Optional[Dict[str, str]]:
        nm = str(name or "").strip(); vid = str(variant_id or nm or "").strip(); label = str(display_label or vid or nm or "").strip()
        return {"name": nm or label, "variant_id": vid or nm, "display_label": label or nm} if (nm or vid or label) else None
    @staticmethod
    def _coerce_partner_dict(value: Any) -> Optional[Dict[str, str]]:
        if value is None: return None
        if isinstance(value, dict):
            return MatchSessionStore._partner_entry(value.get("name") or value.get("partner_name") or value.get("display_label") or value.get("variant_id") or "", value.get("variant_id"), value.get("display_label"))
        to_dict = getattr(value, "to_dict", None)
        if callable(to_dict):
            try: raw_d = to_dict()
            except Exception: raw_d = None
            if isinstance(raw_d, dict): return MatchSessionStore._coerce_partner_dict(raw_d)
        if hasattr(value, "name") or hasattr(value, "display_label") or hasattr(value, "variant_id"):
            return MatchSessionStore._partner_entry(getattr(value, "name", "") or getattr(value, "display_label", "") or getattr(value, "variant_id", ""), getattr(value, "variant_id", ""), getattr(value, "display_label", ""))
        return None
    @staticmethod
    def _coerce_partner_label(value: Any) -> str:
        if value is None: return ""
        if isinstance(value, str): return value.strip()
        p_dict = MatchSessionStore._coerce_partner_dict(value)
        if p_dict is not None: return str(p_dict.get("name") or p_dict.get("display_label") or p_dict.get("variant_id") or "").strip()
        return "" if isinstance(value, dict) else str(value).strip()
    @staticmethod
    def _dict_names(d: Dict[str, Any]) -> set: return _partner_names(d.get("name"), d.get("variant_id"), d.get("display_label"))
    @staticmethod
    def _make_json_safe(obj: Any) -> Any:
        if obj is None or isinstance(obj, (bool, int, float, str)): return obj
        if isinstance(obj, Path): return str(obj)
        if isinstance(obj, dict): return {str(k): (MatchSessionStore._make_json_safe(v) if not (str(k) in ("partner", "assigned_partner") and v is not None and not isinstance(v, (str, dict))) else (MatchSessionStore._coerce_partner_dict(v) or MatchSessionStore._make_json_safe(v))) for k, v in obj.items()}
        if isinstance(obj, (list, tuple, set)): return [MatchSessionStore._make_json_safe(v) for v in obj]
        to_dict = getattr(obj, "to_dict", None)
        if callable(to_dict):
            try: return MatchSessionStore._make_json_safe(to_dict())
            except Exception: pass
        p_dict = MatchSessionStore._coerce_partner_dict(obj) if (hasattr(obj, "variant_id") or hasattr(obj, "display_label")) else None
        return p_dict if p_dict is not None else str(obj)
    @staticmethod
    def _build_default_state(assigned_partner: Any = "", season_id: Optional[str] = None, match_id: Optional[str] = None,) -> Dict[str, Any]:
        eff_season_id = str(season_id).strip() if season_id else _resolve_active_season_id(); eff_match_id = str(match_id).strip() if match_id else f"match_{uuid.uuid4().hex[:12]}"
        p_dict = MatchSessionStore._coerce_partner_dict(assigned_partner)
        state: Dict[str, Any] = {"match_id": eff_match_id, "status": "in_progress", "end_reason": "", "season_id": eff_season_id, "round_num": 1, "current_state": ""}
        state.update(_match_scope_defaults()); state.pop("partner", None)
        state.update({"assigned_partner": MatchSessionStore._coerce_partner_label(assigned_partner), "protagonist_selections": [], "board_ledger": {}, "production_ledger": {}, "updated_at": time.time()})
        if p_dict is not None: state["partner"] = p_dict
        return state
    @property
    def state(self) -> Dict[str, Any]:
        with self._lock: return fast_copy(self._state)
    def get_state(self) -> Dict[str, Any]: return self.state
    def _touch_locked(self, sync_flush: bool = False, touch: bool = True) -> Dict[str, Any]:
        if touch: self._state["updated_at"] = time.time()
        self._persist_state_locked() if sync_flush else self._mark_dirty_locked()
        return fast_copy(self._state)
    @staticmethod
    def _append_unique_aliases(values: List[Any], raw_items: Any, expander: Any, seen: Optional[set] = None) -> set:
        seen_aliases = set(expander(values)) if seen is None else seen
        for raw in raw_items:
            item = str(raw or "").strip()
            if not item: continue
            aliases = expander((item,))
            if any(a in seen_aliases for a in aliases): continue
            values.append(item); seen_aliases.update(aliases)
        return seen_aliases
    def _write_snapshot_to_disk(self, state_snap: Dict[str, Any], target_seq: int, *, create_dir: bool = True,) -> None:
        with self._io_lock:
            if target_seq < self._written_seq: return
            if create_dir or not self.session_dir.exists():
                if not create_dir and self._dir_seen: self._written_seq = max(self._written_seq, target_seq); return
                self.session_dir.mkdir(parents = True, exist_ok = True); self._dir_seen = True
            atomic_write_json(self.state_file, state_snap, indent = 2); self._written_seq = max(self._written_seq, target_seq)
    def _persist_state_locked(self) -> None:
        self._dirty_seq += 1; target_seq = self._dirty_seq; snap = fast_copy(self._state)
        try: self._write_snapshot_to_disk(snap, target_seq, create_dir = True)
        except Exception as exc: logger.warning("sync flush of active_match_state.json failed (seq=%s), keep dirty for retry: %s", target_seq, exc,); self._dirty = True; return
        self._flushed_seq = max(self._flushed_seq, target_seq); self._dirty = self._dirty_seq > self._flushed_seq
    def _ensure_writer_thread_locked(self) -> None:
        if self._closed: return
        if self._writer_thread is None or not self._writer_thread.is_alive():
            t = threading.Thread(target = self._writer_loop, name = f"MatchSessionWriter-{id(self):x}", daemon = True,); self._writer_thread = t; t.start()
    def _writer_loop(self) -> None:
        while True:
            with self._lock:
                while not self._closed and self._dirty_seq <= self._flushed_seq: self._cond.wait(timeout = 0.5)
                if self._dirty_seq <= self._flushed_seq: return
                if not self._closed: self._cond.wait(timeout = 0.02)
                if self._dirty_seq <= self._flushed_seq:
                    if self._closed: return
                    continue
                target_seq = self._dirty_seq; snap = fast_copy(self._state)
            try: self._write_snapshot_to_disk(snap, target_seq, create_dir = False); write_ok = True
            except Exception as exc: write_ok = False; logger.warning("async flush of active_match_state.json failed (seq=%s), flushed_seq not advanced: %s", target_seq, exc,)
            with self._lock:
                if write_ok: self._flushed_seq = max(self._flushed_seq, target_seq)
                self._dirty = self._dirty_seq > self._flushed_seq; self._cond.notify_all()
                if self._closed and not self._dirty: return
                if not write_ok: self._cond.wait(timeout = 0.5)
    def _mark_dirty_locked(self) -> None:
        self._dirty_seq += 1; self._dirty = True
        self._ensure_writer_thread_locked(); self._cond.notify_all()
    def flush(self) -> None:
        while True:
            with self._lock:
                if self._dirty_seq <= self._flushed_seq: self._dirty = False; return
                target_seq = self._dirty_seq; snap = fast_copy(self._state)
            try: self._write_snapshot_to_disk(snap, target_seq)
            except Exception as exc:
                logger.warning("explicit flush of active_match_state.json failed (seq=%s), flushed_seq not advanced: %s", target_seq, exc,)
                with self._lock: self._dirty = True
                return
            with self._lock:
                self._flushed_seq = max(self._flushed_seq, target_seq); self._dirty = self._dirty_seq > self._flushed_seq
                self._cond.notify_all()
                if not self._dirty: return
    def close(self) -> None:
        try: self.flush()
        except Exception: pass
        with self._lock: self._closed = True; self._cond.notify_all(); wt = self._writer_thread
        if wt is not None and wt.is_alive() and wt is not threading.current_thread(): wt.join(timeout = 1.0)
    def __enter__(self) -> "MatchSessionStore": return self
    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None: self.close()
    def _flush_peer_stores(self) -> None:
        try: my_path = self.state_file.resolve()
        except OSError: my_path = self.state_file
        with self._ACTIVE_STORES_LOCK: peers = list(self._ACTIVE_STORES)
        for peer in peers:
            try: peer_path = peer.state_file.resolve()
            except OSError: peer_path = peer.state_file
            if peer_path != my_path: continue
            try: peer.flush()
            except Exception: pass
    def _events_archive_path(self, match_id: str) -> Path: safe = "".join(ch for ch in str(match_id or "").strip() if ch.isalnum() or ch in ("-", "_", ".")); return self.session_dir / f"events_{safe or 'unknown'}.jsonl"
    def _archive_events_locked(self, previous_match_id: str = "") -> bool:
        try:
            if not self.events_file.exists(): return True
            try: data = self.events_file.read_text(encoding = "utf-8")
            except OSError as exc: logger.warning("read previous events log failed, keep file untouched (%s): %s", self.events_file, exc,); return False
            if not data.strip(): return True
            archive = self._events_archive_path(previous_match_id)
            try:
                with open(archive, "a", encoding = "utf-8") as fp: fp.write(data if data.endswith("\n") else data + "\n")
            except OSError as exc: logger.warning("archive previous events log failed, keep appending (%s): %s", archive, exc,); return False
            return True
        except Exception as exc: logger.warning("archive previous events log crashed, keep appending: %s", exc); return False
    def start_new_match(self, assigned_partner: Any = "", season_id: Optional[str] = None, match_id: Optional[str] = None,) -> Dict[str, Any]:
        with self._lock:
            self.session_dir.mkdir(parents = True, exist_ok = True); self._dir_seen = True
            prev_match_id = str((self._state or {}).get("match_id", "") or ""); can_truncate = self._archive_events_locked(prev_match_id)
            self._state = self._build_default_state(assigned_partner = assigned_partner, season_id = season_id, match_id = match_id,); self._last_synced_rt_sig = None
            if can_truncate: open(self.events_file, "w", encoding = "utf-8").close()
            self._persist_state_locked(); return fast_copy(self._state)
    def _apply_assigned_partner_locked(self, raw_ap: Any, has_partner_kw: bool) -> None:
        if raw_ap is None:
            self._state["assigned_partner"] = ""
            if not has_partner_kw: self._state["partner"] = None
            return
        if isinstance(raw_ap, str):
            ap_label = raw_ap.strip(); self._state["assigned_partner"] = ap_label
            existing_p = self._state.get("partner")
            if not has_partner_kw and (not ap_label or (isinstance(existing_p, dict) and ap_label not in self._dict_names(existing_p))): self._state["partner"] = None
            return
        p_dict = self._coerce_partner_dict(raw_ap); self._state["assigned_partner"] = self._coerce_partner_label(raw_ap)
        if not has_partner_kw: self._state["partner"] = p_dict
    def _apply_partner_locked(self, raw_p: Any, has_assigned_kw: bool) -> None:
        if raw_p is None:
            self._state["partner"] = None
            if not has_assigned_kw: self._state["assigned_partner"] = ""
            return
        p_dict = self._coerce_partner_dict(raw_p); existing_ap = str(self._state.get("assigned_partner") or "").strip()
        if p_dict is not None:
            self._state["partner"] = p_dict
            if not has_assigned_kw and (not existing_ap or existing_ap not in self._dict_names(p_dict)): self._state["assigned_partner"] = self._coerce_partner_label(p_dict)
            return
        if isinstance(raw_p, dict):
            self._state["partner"] = None
            return
        p_str = str(raw_p).strip(); self._state["partner"] = p_str or None
        if not has_assigned_kw and p_str and (not existing_ap or existing_ap != p_str): self._state["assigned_partner"] = p_str
    def update_context(self, ** kwargs: Any) -> Dict[str, Any]:
        sync_flush = bool(kwargs.pop("sync", False))
        with self._lock:
            has_ap = "assigned_partner" in kwargs; has_p = "partner" in kwargs
            for key, value in kwargs.items():
                if key not in ("assigned_partner", "partner"): self._state[key] = fast_copy(value)
            if has_ap: self._apply_assigned_partner_locked(kwargs["assigned_partner"], has_p)
            if has_p: self._apply_partner_locked(kwargs["partner"], has_ap)
            return self._touch_locked(sync_flush, touch = "updated_at" not in kwargs)
    def record_event(self, event_type: str, payload: Optional[Dict[str, Any]] = None, ** kwargs: Any,) -> None:
        with self._lock:
            self.session_dir.mkdir(parents = True, exist_ok = True); self._dir_seen = True
            event_payload: Dict[str, Any] = fast_copy(payload) if isinstance(payload, dict) else {}; raw_round = kwargs.pop("round_num", None)
            if raw_round is None: raw_round = event_payload.get("round_num", self._state.get("round_num", 1))
            try: round_num = int(raw_round) if raw_round is not None else 1
            except (TypeError, ValueError): round_num = int(self._state.get("round_num", 1) or 1)
            if kwargs: event_payload.update(fast_copy(kwargs))
            event_payload = self._make_json_safe(event_payload); ts = time.time()
            record = {"timestamp": ts, "event_type": str(event_type), "round_num": round_num, "payload": event_payload,}
            with open(self.events_file, "a", encoding = "utf-8") as fp: fp.write(json.dumps(record, ensure_ascii = False) + "\n"); fp.flush()
            self._apply_event_to_state_locked(str(event_type), round_num, event_payload, ts); self._state["updated_at"] = ts
            self._mark_dirty_locked()
    def _apply_event_to_state_locked(self, event_type: str, round_num: int, payload: Dict[str, Any], ts: float,) -> None:
        if event_type == "partner_assigned":
            raw_partner = payload.get("partner"); raw_ap = payload.get("assigned_partner")
            p_dict = self._coerce_partner_dict(raw_partner) or self._coerce_partner_dict(raw_ap); partner_label = self._coerce_partner_label(raw_partner if raw_partner is not None else raw_ap)
            if not partner_label and payload.get("partner_name"): partner_label = str(payload.get("partner_name") or "").strip()
            if partner_label: self._state["assigned_partner"] = partner_label
            if p_dict is not None: self._state["partner"] = p_dict
            elif payload.get("partner_name") or payload.get("variant_id"): self._state["partner"] = {"name": str(payload.get("partner_name") or partner_label).strip(), "variant_id": str(payload.get("variant_id") or partner_label).strip(), "display_label": partner_label or str(payload.get("variant_id") or payload.get("partner_name") or "").strip(),}
            elif partner_label and isinstance(self._state.get("partner"), dict) and partner_label not in self._dict_names(self._state["partner"]): self._state["partner"] = None
            if payload.get("main_bond"): self._state["main_bond"] = str(payload["main_bond"]).strip()
        elif event_type == "env_selected":
            env_name = str(payload.get("name") or payload.get("title") or payload.get("environment") or "").strip(); envs = self._state.setdefault("investment_environments", [])
            if env_name: self._append_unique_aliases(envs, (env_name,), expand_environment_identifiers)
        elif event_type == "strategy_selected":
            strat_name = str(payload.get("name") or payload.get("title") or payload.get("strategy") or "").strip(); strats = self._state.setdefault("investment_strategies", [])
            if strat_name: self._append_unique_aliases(strats, (strat_name,), expand_strategy_identifiers)
        elif event_type == "protagonist_selected": self._state.setdefault("protagonist_selections", []).append({"timestamp": ts, "round_num": round_num, ** fast_copy(payload)})
        elif event_type == "round_started": self._state["round_num"] = round_num
        elif event_type == "match_completed": self._state["status"] = "completed"
    def _sync_from_match_state_locked(self, match_state: Optional[Any] = None) -> bool:
        if match_state is None:
            from core.state_machine.match_state import GLOBAL_MATCH_STATE as match_state
        ms_snap = match_state.to_dict() if hasattr(match_state, "to_dict") else {}
        if not isinstance(ms_snap, dict) or not ms_snap: return False
        new_mid = str(ms_snap.get("match_id") or ""); new_ver = int(ms_snap.get("version") or 0)
        sig = (new_mid, new_ver); prev_synced_mid = str(self._state.get("_synced_runtime_match_id") or "")
        if prev_synced_mid and new_mid and new_mid != prev_synced_mid: self._state.update(_match_scope_defaults())
        if new_mid: self._state["_synced_runtime_match_id"] = new_mid; self._state["match_id"] = new_mid
        self._state["match_runtime_state"] = ms_snap
        self._state.update({k: ms_snap[k] for k in ("hp", "gold", "current_pop", "max_pop", "trailblaze_power") if ms_snap.get(k) is not None})
        if ms_snap.get("stage"): self._state["stage"] = ms_snap["stage"]
        partner_dict = ms_snap.get("partner")
        if isinstance(partner_dict, dict):
            self._state["partner"] = partner_dict; p_label = str(partner_dict.get("display_label") or partner_dict.get("name") or partner_dict.get("variant_id") or "").strip()
            if p_label: self._state["assigned_partner"] = p_label
        raw_envs = list(ms_snap.get("investment_environments") or ()) or ([ms_snap.get("investment_environment")] if ms_snap.get("investment_environment") else [])
        self._append_unique_aliases(self._state.setdefault("investment_environments", []), raw_envs, expand_environment_identifiers)
        self._append_unique_aliases(self._state.setdefault("investment_strategies", []), ms_snap.get("investment_strategies") or (), expand_strategy_identifiers)
        if ms_snap.get("main_bond"): self._state["main_bond"] = str(ms_snap["main_bond"])
        if isinstance(ms_snap.get("secondary_bonds"), list) and ms_snap["secondary_bonds"]: self._state["secondary_bonds"] = list(ms_snap["secondary_bonds"])
        for keys, kind, conv in ((("match_bosses", "enemy_affixes", "selected_chimeras", "bag_items", "bag_emblems"), list, list), (("temporary_role_bonds", "equipped_emblems"), dict, fast_copy)):
            for key in keys:
                if isinstance(ms_snap.get(key), kind): self._state[key] = conv(ms_snap[key])
        if ms_snap.get("current_boss") is not None: self._state["current_boss"] = ms_snap["current_boss"]
        cur_syn = self._state.get("active_synergies")
        if isinstance(ms_snap.get("active_synergies"), dict) and ms_snap["active_synergies"] and not (isinstance(cur_syn, dict) and any(isinstance(v, dict) for v in cur_syn.values())): self._state["active_synergies"] = fast_copy(ms_snap["active_synergies"])
        if ms_snap.get("is_match_ended"): self._state["status"] = "ended"; self._state["end_reason"] = ms_snap.get("end_reason", "")
        changed = sig != self._last_synced_rt_sig; self._last_synced_rt_sig = sig
        return changed
    def sync_from_match_state(self, match_state: Optional[Any] = None) -> None:
        with self._lock:
            try:
                if self._sync_from_match_state_locked(match_state): self._touch_locked()
            except Exception: pass
    @staticmethod
    def _serialize_active_synergies(raw_syn: Any) -> Dict[str, Any]:
        serialized_syn: Dict[str, Any] = {}
        if not isinstance(raw_syn, dict): return serialized_syn
        for key, val in raw_syn.items():
            if hasattr(val, "model_dump"):
                try: serialized_syn[str(key)] = val.model_dump(mode = "json")
                except TypeError: serialized_syn[str(key)] = val.model_dump()
            elif hasattr(val, "dict"): serialized_syn[str(key)] = val.dict()
            elif isinstance(val, dict): serialized_syn[str(key)] = fast_copy(val)
            else: serialized_syn[str(key)] = str(val)
        return serialized_syn
    def sync_from_runtime(self, board_ledger: Any = None, policy_engine: Any = None, production_ledger: Any = None, synergy_engine: Any = None, equipment_mgr: Any = None, current_state: str = "",) -> Dict[str, Any]:
        with self._lock:
            if current_state: self._state["current_state"] = str(current_state)
            try: self._sync_from_match_state_locked(None)
            except Exception: pass
            if board_ledger is not None:
                rnd = getattr(board_ledger, "round_num", None)
                if rnd is not None: self._state["round_num"] = int(rnd)
                if hasattr(board_ledger, "to_snapshot_dict"): self._state["board_ledger"] = board_ledger.to_snapshot_dict()
            if production_ledger is not None:
                if board_ledger is None:
                    rnd = getattr(production_ledger, "round_num", None)
                    if rnd is not None: self._state["round_num"] = int(rnd)
                if hasattr(production_ledger, "to_snapshot_dict"): self._state["production_ledger"] = production_ledger.to_snapshot_dict()
            if policy_engine is not None:
                self._state["main_bond"] = str(getattr(policy_engine, "main_bond", "") or "")
                self._state["secondary_bonds"] = [str(b) for b in (getattr(policy_engine, "secondary_bonds", []) or []) if b]
                cm = getattr(policy_engine, "lineup_commitment", None)
                cm_st = getattr(cm, "state", None) if cm is not None else None
                if cm_st is not None:
                    self._state["lineup_commitment"] = {
                        "locked_guide_id": str(getattr(cm_st, "locked_guide_id", "") or ""),
                        "locked_primary_carry": str(getattr(cm_st, "locked_primary_carry", "") or ""),
                        "locked_main_bond": str(getattr(cm_st, "locked_main_bond", "") or ""),
                        "target_core_roles": list(getattr(cm_st, "target_core_roles", ()) or ()),
                        "stage_roles": list(getattr(cm_st, "stage_roles", ()) or ()),
                    }
            if equipment_mgr is not None:
                eq_by_role = getattr(equipment_mgr, "_hero_equipped_items_by_role", None)
                if isinstance(eq_by_role, dict) and eq_by_role:
                    self._state["hero_equipped_items_by_role"] = {
                        str(k): [str(it) for it in (v or ()) if str(it or "").strip()]
                        for k, v in eq_by_role.items() if str(k or "").strip() and v
                    }
            if synergy_engine is not None:
                raw_syn = (synergy_engine.get_active_synergies() if hasattr(synergy_engine, "get_active_synergies") else getattr(synergy_engine, "_active_synergies", {}))
                self._state["active_synergies"] = self._serialize_active_synergies(raw_syn)
            return self._touch_locked()
    def load_recoverable_session(self, max_age_sec: float = 14400.0) -> Optional[Dict[str, Any]]:
        self._flush_peer_stores(); self.flush()
        with self._lock:
            if not self.state_file.exists(): return None
            try: raw_text = self.state_file.read_text(encoding = "utf-8"); data = json.loads(raw_text)
            except Exception as exc: logger.warning("读取会话快照失败 (%s): %s", self.state_file, exc); return None
            if not isinstance(data, dict) or data.get("status") != "in_progress": return None
            try: updated_at = float(data.get("updated_at", 0.0) or 0.0)
            except (TypeError, ValueError): return None
            if updated_at <= 0.0 or (time.time() - updated_at) > float(max_age_sec): return None
            return data
    @staticmethod
    def _restore_ledger(ledger: Any, snap: Any, data: Dict[str, Any]) -> None:
        if ledger is None: return
        if isinstance(snap, dict) and snap and hasattr(ledger, "restore_from_snapshot"): ledger.restore_from_snapshot(snap)
        elif "round_num" in data and hasattr(ledger, "round_num"): ledger.round_num = int(data.get("round_num") or 1)
    def get_saved_session_summary(self, max_age_sec: float = 86400.0) -> Dict[str, Any]:
        data = self.load_recoverable_session(max_age_sec = max_age_sec)
        if not isinstance(data, dict):
            return {"exists": False}
        bl = data.get("board_ledger") if isinstance(data.get("board_ledger"), dict) else {}
        raw_fields = bl.get("field_slots") if isinstance(bl.get("field_slots"), list) else []
        field_roles: List[Dict[str, Any]] = []
        for s in raw_fields:
            if isinstance(s, dict) and s.get("is_occupied") and s.get("role_name"):
                field_roles.append({
                    "role_name": str(s.get("role_name") or ""),
                    "star": max(1, int(s.get("star", 1) or 1)),
                    "items": [str(it) for it in (s.get("equipped_items") or ()) if str(it or "").strip()],
                })
        cm_d = data.get("lineup_commitment") if isinstance(data.get("lineup_commitment"), dict) else {}
        stage_s = str(data.get("stage") or "").strip()
        round_n = int(data.get("round_num") or 1)
        main_b = str(data.get("main_bond") or cm_d.get("locked_main_bond") or "").strip()
        locked_c = str(cm_d.get("locked_primary_carry") or "").strip()
        envs = [str(x) for x in (data.get("investment_environments") or ()) if str(x or "").strip()]
        strats = [str(x) for x in (data.get("investment_strategies") or ()) if str(x or "").strip()]
        # 仅当包含真实对局进度（关卡/回合>1/场上棋子/主羁绊/策略/环境）时才呈现为可续打存档
        has_progress = bool(stage_s or round_n > 1 or field_roles or main_b or locked_c or envs or strats)
        if not has_progress:
            return {"exists": False}
        return {
            "exists": True,
            "match_id": str(data.get("match_id") or ""),
            "status": str(data.get("status") or "in_progress"),
            "stage": stage_s,
            "round_num": round_n,
            "hp": data.get("hp"),
            "gold": data.get("gold") if data.get("gold") is not None else bl.get("current_gold"),
            "current_pop": data.get("current_pop") if data.get("current_pop") is not None else (bl.get("current_pop") or len(field_roles)),
            "max_pop": data.get("max_pop") if data.get("max_pop") is not None else bl.get("max_capacity"),
            "main_bond": main_b,
            "secondary_bonds": [str(b) for b in (data.get("secondary_bonds") or ()) if str(b or "").strip()],
            "locked_primary_carry": locked_c,
            "field_roles": field_roles,
            "environments": envs,
            "strategies": strats,
            "updated_at": float(data.get("updated_at") or 0.0),
        }

    def delete_saved_session(self) -> bool:
        self._flush_peer_stores(); self.flush()
        deleted = False
        with self._lock:
            with self._io_lock:
                for fp in (self.state_file, self.events_file):
                    try:
                        if fp.exists():
                            fp.unlink()
                            deleted = True
                    except Exception as exc:
                        logger.warning("delete session file failed (%s): %s", fp, exc)
            self._state = self._build_default_state()
            self._dirty = False
            self._dirty_seq = self._flushed_seq = self._written_seq = 0
            self._last_synced_rt_sig = None
        return deleted

    def restore_to_runtime(self, board_ledger: Any = None, policy_engine: Any = None, production_ledger: Any = None, equipment_mgr: Any = None, snapshot: Optional[Dict[str, Any]] = None,) -> bool:
        data = fast_copy(snapshot) if snapshot is not None else self.load_recoverable_session(max_age_sec = 86400.0)
        if not isinstance(data, dict) or not data: return False
        with self._lock:
            raw_ap = data.get("assigned_partner"); raw_p = data.get("partner")
            p_dict = self._coerce_partner_dict(raw_p) if raw_p is not None else None; ap_dict = self._coerce_partner_dict(raw_ap) if raw_ap is not None else None
            if p_dict is None and ap_dict is not None: p_dict = ap_dict
            ap_label = self._coerce_partner_label(raw_ap) or (self._coerce_partner_label(p_dict) if p_dict is not None else "")
            merged = self._build_default_state(assigned_partner = ap_label, season_id = data.get("season_id") or None,); merged.update(data); merged["assigned_partner"] = ap_label
            if p_dict is not None: merged["partner"] = p_dict
            elif "partner" in merged and merged["partner"] is not None and not isinstance(merged["partner"], dict): merged["partner"] = str(merged["partner"]).strip() or None
            try:
                from core.state_machine.match_state import GLOBAL_MATCH_STATE
                GLOBAL_MATCH_STATE.restore_from_session_snapshot(merged)
                if getattr(GLOBAL_MATCH_STATE, "match_id", ""): merged["_synced_runtime_match_id"] = str(GLOBAL_MATCH_STATE.match_id); self._last_synced_rt_sig = (str(GLOBAL_MATCH_STATE.match_id), int(GLOBAL_MATCH_STATE.version),)
            except Exception as exc: logger.debug("回写 GLOBAL_MATCH_STATE 失败: %s", exc)
            self._state = merged
            self._restore_ledger(board_ledger, data.get("board_ledger"), data)
            self._restore_ledger(production_ledger, data.get("production_ledger"), data)
            if policy_engine is not None:
                if "main_bond" in data: policy_engine.main_bond = str(data.get("main_bond") or "")
                if isinstance(data.get("secondary_bonds"), list): policy_engine.secondary_bonds = [str(b) for b in data["secondary_bonds"] if b]
                cm_data = data.get("lineup_commitment")
                cm = getattr(policy_engine, "lineup_commitment", None)
                cm_st = getattr(cm, "state", None) if cm is not None else None
                if isinstance(cm_data, dict) and cm_st is not None:
                    if cm_data.get("locked_guide_id"): cm_st.locked_guide_id = str(cm_data["locked_guide_id"])
                    if cm_data.get("locked_primary_carry"): cm_st.locked_primary_carry = str(cm_data["locked_primary_carry"])
                    if cm_data.get("locked_main_bond"): cm_st.locked_main_bond = str(cm_data["locked_main_bond"])
                    if isinstance(cm_data.get("target_core_roles"), list): cm_st.target_core_roles = tuple(str(r) for r in cm_data["target_core_roles"] if r)
                    if isinstance(cm_data.get("stage_roles"), list): cm_st.stage_roles = tuple(str(r) for r in cm_data["stage_roles"] if r)
            if equipment_mgr is not None:
                eq_by_role = data.get("hero_equipped_items_by_role")
                if isinstance(eq_by_role, dict) and hasattr(equipment_mgr, "_hero_equipped_items_by_role"):
                    equipment_mgr._hero_equipped_items_by_role = {
                        str(k): [str(it) for it in (v or ()) if str(it or "").strip()]
                        for k, v in eq_by_role.items() if str(k or "").strip() and isinstance(v, list)
                    }
            return True
    @staticmethod
    def _safe_int(value: Any, default: int) -> int:
        try: return int(value)
        except (TypeError, ValueError): return default
    def get_minimal_state(self) -> MinimalMatchState:
        with self._lock:
            s = self._state; ps_raw = s.get("protagonist_selections"); raw_rid = s.get("round_id")
            if isinstance(raw_rid, (tuple, list)) and len(raw_rid) >= 2:
                try: round_id = (int(raw_rid[0]), int(raw_rid[1]))
                except (TypeError, ValueError): round_id = (1, 1)
            else: round_id = (self._safe_int(s.get("stage", 1) or 1, 1), self._safe_int(s.get("round_num", 1) or 1, 1))
            wildcards: Dict[str, int] = {}; raw_wc = s.get("wildcard_emblems")
            for k, v in (raw_wc.items() if isinstance(raw_wc, dict) else ()):
                cnt = self._safe_int(v, 0)
                if cnt > 0: wildcards[str(k)] = cnt
            raw_syn = s.get("active_synergies")
            for bname, sval in (raw_syn.items() if isinstance(raw_syn, dict) else ()):
                wc = self._safe_int(sval.get("wildcard_count", 0) or 0, 0) if isinstance(sval, dict) else 0
                if wc > 0: wildcards[str(bname)] = max(wildcards.get(str(bname), 0), wc)
            raw_bu = s.get("board_units"); bl = s.get("board_ledger")
            def _slots(key: str) -> List[Dict[str, Any]]: return [{"role_name": str(slot.get("role_name", "")), "star": int(slot.get("star", 1) or 1)} for slot in (bl.get(key) or ()) if isinstance(slot, dict) and slot.get("is_occupied") and slot.get("role_name")]
            board_units = fast_copy(raw_bu) if isinstance(raw_bu, dict) and raw_bu else ({"field": _slots("field_slots"), "bench": _slots("bench_slots")} if isinstance(bl, dict) and bl else {})
            ap_id = self._coerce_partner_label(s.get("assigned_partner")) or self._coerce_partner_label(s.get("partner"))
            return MinimalMatchState(match_id = str(s.get("match_id", "") or ""), round_id = round_id, assigned_partner_id = ap_id, env_ids = [str(x) for x in (s.get("investment_environments") or ()) if x], strategy_ids = [str(x) for x in (s.get("investment_strategies") or ()) if x], protagonist_state = {"selected_options": fast_copy(ps_raw)} if isinstance(ps_raw, list) else {}, wildcard_emblems = wildcards, board_units = board_units,)
    def complete_match(self) -> None:
        with self._lock: self.record_event("match_completed", {"match_id": str(self._state.get("match_id", ""))},)
        self.flush()
def _close_all_active_stores() -> None:
    with MatchSessionStore._ACTIVE_STORES_LOCK: stores = list(MatchSessionStore._ACTIVE_STORES)
    for store in stores:
        try: store.close()
        except Exception: pass
atexit.register(_close_all_active_stores); __all__ = ["MatchSessionStore",]
