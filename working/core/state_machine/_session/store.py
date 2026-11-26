# -*- coding: utf-8 -*-
"""
core/state_machine/_session/store.py - 单局对局状态持久化与断点恢复存储 (MatchSessionStore)

职责边界：
- 专注原子级快照 (`active_match_state.json`)、审计日志 (`active_match_events.jsonl`) 与 RuntimePolicyModifiers 编译；
- GLOBAL_MATCH_STATE 确立为运行期内存 SSOT，`restore_to_runtime()` 恢复快照后同步回写 `GLOBAL_MATCH_STATE` 闭环；
- 严格遵守锁获取偏序：`MatchSessionStore._lock` -> `MatchRuntimeState._lock` -> `BoardLedger._lock`。
"""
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

from core.infra.config import get_data_dir
from core.state_machine._session.alias_expander import (
    expand_environment_identifiers,
    expand_strategy_identifiers,
)
from core.state_machine._session.modifier_engine import (
    MinimalMatchState,
    RuntimePolicyModifiers,
    compile_runtime_modifiers,
    fast_copy,
)

logger = logging.getLogger("StateMachine.SessionStore")


def _resolve_active_season_id() -> str:
    """动态解析当前激活赛季 ID，避免硬编码旧赛季名。"""
    try:
        from core.season.manager import get_season_manager

        mgr = get_season_manager()
        sid = str(getattr(getattr(mgr, "manifest", None), "season_id", "") or "").strip()
        if sid:
            return sid
    except Exception:
        pass
    return "season_2"


class MatchSessionStore:
    """线程安全的单局对局状态持久化存储与恢复器（脏标记 + 守护线程合并异步原子落盘）"""

    STATE_FILENAME = "active_match_state.json"
    EVENTS_FILENAME = "active_match_events.jsonl"

    _ACTIVE_STORES_LOCK = threading.Lock()
    _ACTIVE_STORES: "weakref.WeakSet[MatchSessionStore]" = weakref.WeakSet()

    def __init__(self, session_dir: Optional[Union[str, Path]] = None) -> None:
        self._lock = threading.RLock()
        self._io_lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self.session_dir: Path = (
            Path(session_dir) if session_dir is not None else (get_data_dir() / "sessions")
        )
        self.state_file: Path = self.session_dir / self.STATE_FILENAME
        self.events_file: Path = self.session_dir / self.EVENTS_FILENAME
        self._state: Dict[str, Any] = self._build_default_state()
        self._dirty: bool = False
        self._dirty_seq: int = 0
        self._flushed_seq: int = 0
        self._written_seq: int = 0
        self._closed: bool = False
        self._writer_thread: Optional[threading.Thread] = None
        self._last_synced_rt_sig: Optional[Tuple[str, int]] = None
        self._dir_seen: bool = self.session_dir.exists()
        with self._ACTIVE_STORES_LOCK:
            self._ACTIVE_STORES.add(self)

    @staticmethod
    def _coerce_partner_dict(value: Any) -> Optional[Dict[str, str]]:
        if value is None:
            return None
        if isinstance(value, dict):
            name = str(
                value.get("name")
                or value.get("partner_name")
                or value.get("display_label")
                or value.get("variant_id")
                or ""
            ).strip()
            vid = str(value.get("variant_id") or name or "").strip()
            label = str(value.get("display_label") or vid or name or "").strip()
            if not (name or vid or label):
                return None
            return {"name": name or label, "variant_id": vid or name, "display_label": label or name}
        if hasattr(value, "to_dict") and callable(value.to_dict):
            try:
                raw_d = value.to_dict()
                if isinstance(raw_d, dict):
                    return MatchSessionStore._coerce_partner_dict(raw_d)
            except Exception:
                pass
        if hasattr(value, "name") or hasattr(value, "display_label") or hasattr(value, "variant_id"):
            name = str(
                getattr(value, "name", "")
                or getattr(value, "display_label", "")
                or getattr(value, "variant_id", "")
                or ""
            ).strip()
            vid = str(getattr(value, "variant_id", "") or name or "").strip()
            label = str(getattr(value, "display_label", "") or vid or name or "").strip()
            if not (name or vid or label):
                return None
            return {"name": name or label, "variant_id": vid or name, "display_label": label or name}
        return None

    @staticmethod
    def _coerce_partner_label(value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, str):
            return value.strip()
        p_dict = MatchSessionStore._coerce_partner_dict(value)
        if p_dict is not None:
            return str(p_dict.get("name") or p_dict.get("display_label") or p_dict.get("variant_id") or "").strip()
        if isinstance(value, dict):
            return ""
        return str(value).strip()

    @staticmethod
    def _make_json_safe(obj: Any) -> Any:
        if obj is None or isinstance(obj, (bool, int, float, str)):
            return obj
        if isinstance(obj, Path):
            return str(obj)
        if isinstance(obj, dict):
            out: Dict[str, Any] = {}
            for k, v in obj.items():
                ks = str(k)
                if ks in ("partner", "assigned_partner") and v is not None and not isinstance(v, (str, dict)):
                    p_dict = MatchSessionStore._coerce_partner_dict(v)
                    out[ks] = p_dict if p_dict is not None else MatchSessionStore._make_json_safe(v)
                else:
                    out[ks] = MatchSessionStore._make_json_safe(v)
            return out
        if isinstance(obj, (list, tuple, set)):
            return [MatchSessionStore._make_json_safe(v) for v in obj]
        if hasattr(obj, "to_dict") and callable(obj.to_dict):
            try:
                return MatchSessionStore._make_json_safe(obj.to_dict())
            except Exception:
                pass
        if hasattr(obj, "variant_id") or hasattr(obj, "display_label"):
            p_dict = MatchSessionStore._coerce_partner_dict(obj)
            if p_dict is not None:
                return p_dict
        return str(obj)

    @staticmethod
    def _build_default_state(
        assigned_partner: Any = "",
        season_id: Optional[str] = None,
        match_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        eff_season_id = str(season_id).strip() if season_id else _resolve_active_season_id()
        eff_match_id = str(match_id).strip() if match_id else f"match_{uuid.uuid4().hex[:12]}"
        p_dict = MatchSessionStore._coerce_partner_dict(assigned_partner)
        state: Dict[str, Any] = {
            "match_id": eff_match_id,
            "status": "in_progress",
            "end_reason": "",
            "season_id": eff_season_id,
            "round_num": 1,
            "current_state": "",
            "hp": None,
            "gold": None,
            "current_pop": None,
            "max_pop": None,
            "trailblaze_power": None,
            "stage": "",
            "assigned_partner": MatchSessionStore._coerce_partner_label(assigned_partner),
            "investment_environments": [],
            "investment_strategies": [],
            "main_bond": "",
            "secondary_bonds": [],
            "temporary_role_bonds": {},
            "active_synergies": {},
            "match_bosses": [None, None, None],
            "current_boss": None,
            "enemy_affixes": [],
            "selected_chimeras": [],
            "bag_items": [],
            "bag_emblems": [],
            "equipped_emblems": {},
            "protagonist_selections": [],
            "board_ledger": {},
            "production_ledger": {},
            "updated_at": time.time(),
        }
        if p_dict is not None:
            state["partner"] = p_dict
        return state

    @property
    def state(self) -> Dict[str, Any]:
        with self._lock:
            return fast_copy(self._state)

    def get_state(self) -> Dict[str, Any]:
        return self.state

    def _write_snapshot_to_disk(
        self,
        state_snap: Dict[str, Any],
        target_seq: int,
        *,
        create_dir: bool = True,
    ) -> None:
        """在独立 _io_lock 下使用同目录临时文件 + os.replace() 原子落盘 active_match_state.json"""
        with self._io_lock:
            if target_seq < self._written_seq:
                return
            if create_dir:
                self.session_dir.mkdir(parents=True, exist_ok=True)
                self._dir_seen = True
            elif not self.session_dir.exists():
                if self._dir_seen:
                    # 目录曾存在但已被外部清理（如测试 TemporaryDirectory 退出），放弃异步落盘避免重建空目录
                    self._written_seq = max(self._written_seq, target_seq)
                    return
                self.session_dir.mkdir(parents=True, exist_ok=True)
                self._dir_seen = True
            tmp_path = self.session_dir / f"{self.STATE_FILENAME}.{os.getpid()}.{threading.get_ident()}.tmp"
            serialized = json.dumps(state_snap, ensure_ascii=False, indent=2)
            try:
                with open(tmp_path, "w", encoding="utf-8") as fp:
                    fp.write(serialized)
                    fp.flush()
                os.replace(tmp_path, self.state_file)
                self._written_seq = max(self._written_seq, target_seq)
            finally:
                if tmp_path.exists():
                    try:
                        tmp_path.unlink()
                    except OSError:
                        pass

    def _persist_state_locked(self) -> None:
        """同步原子落盘（兼容显式落盘调用）。"""
        self._dirty_seq += 1
        target_seq = self._dirty_seq
        snap = fast_copy(self._state)
        self._write_snapshot_to_disk(snap, target_seq, create_dir=True)
        self._flushed_seq = max(self._flushed_seq, target_seq)
        self._dirty = self._dirty_seq > self._flushed_seq

    def _ensure_writer_thread_locked(self) -> None:
        if self._closed:
            return
        if self._writer_thread is None or not self._writer_thread.is_alive():
            t = threading.Thread(
                target=self._writer_loop,
                name=f"MatchSessionWriter-{id(self):x}",
                daemon=True,
            )
            self._writer_thread = t
            t.start()

    def _writer_loop(self) -> None:
        """后台守护线程：短窗口合并脏更新并在锁外执行原子写盘，确保主线程 0ms 磁盘阻塞。"""
        while True:
            with self._lock:
                while not self._closed and self._dirty_seq <= self._flushed_seq:
                    self._cond.wait(timeout=0.5)
                if self._dirty_seq <= self._flushed_seq:
                    if self._closed:
                        return
                    continue
                if not self._closed:
                    # 20ms 合并窗口：聚合单帧内多次状态更新为一次磁盘写入，同时避免测试临时目录瞬时竞态
                    self._cond.wait(timeout=0.02)
                if self._dirty_seq <= self._flushed_seq:
                    if self._closed:
                        return
                    continue
                target_seq = self._dirty_seq
                snap = fast_copy(self._state)
            try:
                self._write_snapshot_to_disk(snap, target_seq, create_dir=False)
            except Exception as exc:
                logger.debug("异步落盘 active_match_state.json 失败: %s", exc)
            with self._lock:
                self._flushed_seq = max(self._flushed_seq, target_seq)
                self._dirty = self._dirty_seq > self._flushed_seq
                self._cond.notify_all()
                if self._closed and not self._dirty:
                    return

    def _mark_dirty_locked(self) -> None:
        """主线程 O(1) 脏标记入队：仅内存更新并唤醒后台写线程，0ms 磁盘阻塞。"""
        self._dirty_seq += 1
        self._dirty = True
        self._ensure_writer_thread_locked()
        self._cond.notify_all()

    def flush(self) -> None:
        """同步冲刷所有挂起的脏状态到磁盘，确保跨实例/重启立即可读。"""
        while True:
            with self._lock:
                if self._dirty_seq <= self._flushed_seq:
                    self._dirty = False
                    return
                target_seq = self._dirty_seq
                snap = fast_copy(self._state)
            self._write_snapshot_to_disk(snap, target_seq)
            with self._lock:
                self._flushed_seq = max(self._flushed_seq, target_seq)
                self._dirty = self._dirty_seq > self._flushed_seq
                self._cond.notify_all()
                if not self._dirty:
                    return

    def close(self) -> None:
        """安全冲刷并停止后台落盘守护线程。"""
        try:
            self.flush()
        except Exception:
            pass
        with self._lock:
            self._closed = True
            self._cond.notify_all()
            wt = self._writer_thread
        if wt is not None and wt.is_alive() and wt is not threading.current_thread():
            wt.join(timeout=1.0)

    def __enter__(self) -> "MatchSessionStore":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def _flush_peer_stores(self) -> None:
        """冲刷同目录/同路径下的其他活跃 MatchSessionStore 实例，保证多实例单测立即可读。"""
        try:
            my_path = self.state_file.resolve()
        except OSError:
            my_path = self.state_file
        with self._ACTIVE_STORES_LOCK:
            peers = list(self._ACTIVE_STORES)
        for peer in peers:
            try:
                peer_path = peer.state_file.resolve()
            except OSError:
                peer_path = peer.state_file
            if peer_path == my_path:
                try:
                    peer.flush()
                except Exception:
                    pass

    def start_new_match(
        self,
        assigned_partner: Any = "",
        season_id: Optional[str] = None,
        match_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """初始化新对局上下文，重置事件日志并原子持久化初始状态"""
        with self._lock:
            self.session_dir.mkdir(parents=True, exist_ok=True)
            self._dir_seen = True
            self._state = self._build_default_state(
                assigned_partner=assigned_partner,
                season_id=season_id,
                match_id=match_id,
            )
            self._last_synced_rt_sig = None
            with open(self.events_file, "w", encoding="utf-8") as fp:
                fp.write("")
                fp.flush()
            self._persist_state_locked()
            return fast_copy(self._state)

    def update_context(self, **kwargs: Any) -> Dict[str, Any]:
        """更新单局状态字典字段并触发异步合并原子落盘（传 sync=True 可强制同步落盘）"""
        sync_flush = bool(kwargs.pop("sync", False))
        with self._lock:
            has_ap = "assigned_partner" in kwargs
            has_p = "partner" in kwargs

            for key, value in kwargs.items():
                if key in ("assigned_partner", "partner"):
                    continue
                self._state[key] = fast_copy(value)

            if has_ap:
                raw_ap = kwargs["assigned_partner"]
                if raw_ap is None:
                    self._state["assigned_partner"] = ""
                    if not has_p:
                        self._state["partner"] = None
                elif isinstance(raw_ap, str):
                    ap_label = raw_ap.strip()
                    self._state["assigned_partner"] = ap_label
                    if not has_p:
                        if not ap_label:
                            self._state["partner"] = None
                        else:
                            existing_p = self._state.get("partner")
                            if isinstance(existing_p, dict):
                                existing_names = {
                                    str(existing_p.get("name") or "").strip(),
                                    str(existing_p.get("variant_id") or "").strip(),
                                    str(existing_p.get("display_label") or "").strip(),
                                } - {""}
                                if ap_label not in existing_names:
                                    self._state["partner"] = None
                else:
                    p_dict = self._coerce_partner_dict(raw_ap)
                    ap_label = self._coerce_partner_label(raw_ap)
                    self._state["assigned_partner"] = ap_label
                    if not has_p:
                        self._state["partner"] = p_dict

            if has_p:
                raw_p = kwargs["partner"]
                if raw_p is None:
                    self._state["partner"] = None
                    if not has_ap:
                        self._state["assigned_partner"] = ""
                else:
                    p_dict = self._coerce_partner_dict(raw_p)
                    if p_dict is not None:
                        self._state["partner"] = p_dict
                        if not has_ap:
                            existing_ap = str(self._state.get("assigned_partner") or "").strip()
                            valid_labels = {
                                str(p_dict.get("name") or "").strip(),
                                str(p_dict.get("variant_id") or "").strip(),
                                str(p_dict.get("display_label") or "").strip(),
                            } - {""}
                            if not existing_ap or existing_ap not in valid_labels:
                                self._state["assigned_partner"] = self._coerce_partner_label(p_dict)
                    elif isinstance(raw_p, dict):
                        self._state["partner"] = None
                    else:
                        p_str = str(raw_p).strip()
                        self._state["partner"] = p_str or None
                        if not has_ap and p_str:
                            existing_ap = str(self._state.get("assigned_partner") or "").strip()
                            if not existing_ap or existing_ap != p_str:
                                self._state["assigned_partner"] = p_str

            if "updated_at" not in kwargs:
                self._state["updated_at"] = time.time()
            if sync_flush:
                self._persist_state_locked()
            else:
                self._mark_dirty_locked()
            return fast_copy(self._state)

    def record_event(
        self,
        event_type: str,
        payload: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        """追加写入一条事件至 active_match_events.jsonl，并同步更新内存上下文与快照"""
        with self._lock:
            self.session_dir.mkdir(parents=True, exist_ok=True)
            self._dir_seen = True
            event_payload: Dict[str, Any] = fast_copy(payload) if isinstance(payload, dict) else {}
            raw_round = kwargs.pop("round_num", None)
            if raw_round is None:
                raw_round = event_payload.get("round_num", self._state.get("round_num", 1))
            try:
                round_num = int(raw_round) if raw_round is not None else 1
            except (TypeError, ValueError):
                round_num = int(self._state.get("round_num", 1) or 1)
            if kwargs:
                event_payload.update(fast_copy(kwargs))
            event_payload = self._make_json_safe(event_payload)

            ts = time.time()
            record = {
                "timestamp": ts,
                "event_type": str(event_type),
                "round_num": round_num,
                "payload": event_payload,
            }
            with open(self.events_file, "a", encoding="utf-8") as fp:
                fp.write(json.dumps(record, ensure_ascii=False) + "\n")
                fp.flush()

            self._apply_event_to_state_locked(str(event_type), round_num, event_payload, ts)
            self._state["updated_at"] = ts
            self._mark_dirty_locked()

    def _apply_event_to_state_locked(
        self,
        event_type: str,
        round_num: int,
        payload: Dict[str, Any],
        ts: float,
    ) -> None:
        """将结构化事件增量归并到 active_match_state 上下文"""
        if event_type == "partner_assigned":
            raw_partner = payload.get("partner")
            raw_ap = payload.get("assigned_partner")
            p_dict = self._coerce_partner_dict(raw_partner) or self._coerce_partner_dict(raw_ap)
            partner_label = self._coerce_partner_label(raw_partner if raw_partner is not None else raw_ap)
            if not partner_label and payload.get("partner_name"):
                partner_label = str(payload.get("partner_name") or "").strip()
            if partner_label:
                self._state["assigned_partner"] = partner_label
            if p_dict is not None:
                self._state["partner"] = p_dict
            elif payload.get("partner_name") or payload.get("variant_id"):
                self._state["partner"] = {
                    "name": str(payload.get("partner_name") or partner_label).strip(),
                    "variant_id": str(payload.get("variant_id") or partner_label).strip(),
                    "display_label": partner_label or str(payload.get("variant_id") or payload.get("partner_name") or "").strip(),
                }
            elif partner_label:
                existing_p = self._state.get("partner")
                if isinstance(existing_p, dict):
                    existing_names = {
                        str(existing_p.get("name") or "").strip(),
                        str(existing_p.get("variant_id") or "").strip(),
                        str(existing_p.get("display_label") or "").strip(),
                    } - {""}
                    if partner_label not in existing_names:
                        self._state["partner"] = None
            if payload.get("main_bond"):
                self._state["main_bond"] = str(payload["main_bond"]).strip()

        elif event_type == "env_selected":
            env_name = str(
                payload.get("name") or payload.get("title") or payload.get("environment") or ""
            ).strip()
            envs = self._state.setdefault("investment_environments", [])
            if env_name:
                seen_env_aliases = set(expand_environment_identifiers(envs))
                env_aliases = expand_environment_identifiers((env_name,))
                if not any(a in seen_env_aliases for a in env_aliases):
                    envs.append(env_name)

        elif event_type == "strategy_selected":
            strat_name = str(
                payload.get("name") or payload.get("title") or payload.get("strategy") or ""
            ).strip()
            strats = self._state.setdefault("investment_strategies", [])
            if strat_name:
                seen_strat_aliases = set(expand_strategy_identifiers(strats))
                strat_aliases = expand_strategy_identifiers((strat_name,))
                if not any(a in seen_strat_aliases for a in strat_aliases):
                    strats.append(strat_name)

        elif event_type == "protagonist_selected":
            selected = self._state.setdefault("protagonist_selections", [])
            selected.append({"timestamp": ts, "round_num": round_num, **fast_copy(payload)})

        elif event_type == "round_started":
            self._state["round_num"] = round_num

        elif event_type == "match_completed":
            self._state["status"] = "completed"

    def _sync_from_match_state_locked(self, match_state: Optional[Any] = None) -> bool:
        """零磁盘 I/O：将 MatchRuntimeState v2 内存 SSOT 同步进当前会话状态"""
        if match_state is None:
            from core.state_machine.match_state import GLOBAL_MATCH_STATE

            match_state = GLOBAL_MATCH_STATE
        ms_snap = match_state.to_dict() if hasattr(match_state, "to_dict") else {}
        if not isinstance(ms_snap, dict) or not ms_snap:
            return False

        new_mid = str(ms_snap.get("match_id") or "")
        new_ver = int(ms_snap.get("version") or 0)
        sig = (new_mid, new_ver)
        prev_synced_mid = str(self._state.get("_synced_runtime_match_id") or "")
        if prev_synced_mid and new_mid and new_mid != prev_synced_mid:
            self._state["hp"] = None
            self._state["gold"] = None
            self._state["current_pop"] = None
            self._state["max_pop"] = None
            self._state["trailblaze_power"] = None
            self._state["stage"] = ""
            self._state["assigned_partner"] = ""
            self._state["partner"] = None
            self._state["investment_environments"] = []
            self._state["investment_strategies"] = []
            self._state["main_bond"] = ""
            self._state["secondary_bonds"] = []
            self._state["temporary_role_bonds"] = {}
            self._state["active_synergies"] = {}
            self._state["match_bosses"] = [None, None, None]
            self._state["current_boss"] = None
            self._state["enemy_affixes"] = []
            self._state["selected_chimeras"] = []
            self._state["bag_items"] = []
            self._state["bag_emblems"] = []
            self._state["equipped_emblems"] = {}
            self._state["status"] = "in_progress"
            self._state["end_reason"] = ""
        if new_mid:
            self._state["_synced_runtime_match_id"] = new_mid
            self._state["match_id"] = new_mid

        self._state["match_runtime_state"] = ms_snap
        if ms_snap.get("hp") is not None:
            self._state["hp"] = ms_snap["hp"]
        for k in ("gold", "current_pop", "max_pop", "trailblaze_power"):
            if ms_snap.get(k) is not None:
                self._state[k] = ms_snap[k]
        if ms_snap.get("stage"):
            self._state["stage"] = ms_snap["stage"]

        partner_dict = ms_snap.get("partner")
        if isinstance(partner_dict, dict):
            self._state["partner"] = partner_dict
            p_label = str(
                partner_dict.get("display_label")
                or partner_dict.get("name")
                or partner_dict.get("variant_id")
                or ""
            ).strip()
            if p_label:
                self._state["assigned_partner"] = p_label

        envs = self._state.setdefault("investment_environments", [])
        seen_env_aliases = set(expand_environment_identifiers(envs))
        raw_envs = list(ms_snap.get("investment_environments") or ())
        if not raw_envs and ms_snap.get("investment_environment"):
            raw_envs = [ms_snap.get("investment_environment")]
        for inv_env_raw in raw_envs:
            inv_env = str(inv_env_raw or "").strip()
            if inv_env:
                env_aliases = expand_environment_identifiers((inv_env,))
                if not any(a in seen_env_aliases for a in env_aliases):
                    envs.append(inv_env)
                    seen_env_aliases.update(env_aliases)

        strats = self._state.setdefault("investment_strategies", [])
        seen_strat_aliases = set(expand_strategy_identifiers(strats))
        for st in ms_snap.get("investment_strategies") or ():
            st_clean = str(st or "").strip()
            if st_clean:
                strat_aliases = expand_strategy_identifiers((st_clean,))
                if not any(a in seen_strat_aliases for a in strat_aliases):
                    strats.append(st_clean)
                    seen_strat_aliases.update(strat_aliases)

        if ms_snap.get("main_bond"):
            self._state["main_bond"] = str(ms_snap["main_bond"])
        if ms_snap.get("secondary_bonds"):
            self._state["secondary_bonds"] = list(ms_snap["secondary_bonds"])
        if isinstance(ms_snap.get("temporary_role_bonds"), dict):
            self._state["temporary_role_bonds"] = fast_copy(ms_snap["temporary_role_bonds"])
        if isinstance(ms_snap.get("match_bosses"), list):
            self._state["match_bosses"] = list(ms_snap["match_bosses"])
        if ms_snap.get("current_boss") is not None:
            self._state["current_boss"] = ms_snap["current_boss"]
        if isinstance(ms_snap.get("enemy_affixes"), list):
            self._state["enemy_affixes"] = list(ms_snap["enemy_affixes"])
        if isinstance(ms_snap.get("selected_chimeras"), list):
            self._state["selected_chimeras"] = list(ms_snap["selected_chimeras"])
        if isinstance(ms_snap.get("bag_items"), list):
            self._state["bag_items"] = list(ms_snap["bag_items"])
        if isinstance(ms_snap.get("bag_emblems"), list):
            self._state["bag_emblems"] = list(ms_snap["bag_emblems"])
        if isinstance(ms_snap.get("equipped_emblems"), dict):
            self._state["equipped_emblems"] = fast_copy(ms_snap["equipped_emblems"])
        if isinstance(ms_snap.get("active_synergies"), dict) and ms_snap["active_synergies"]:
            cur_syn = self._state.get("active_synergies")
            if not isinstance(cur_syn, dict) or not any(isinstance(v, dict) for v in cur_syn.values()):
                self._state["active_synergies"] = fast_copy(ms_snap["active_synergies"])

        if ms_snap.get("is_match_ended"):
            self._state["status"] = "ended"
            self._state["end_reason"] = ms_snap.get("end_reason", "")

        changed = sig != self._last_synced_rt_sig
        self._last_synced_rt_sig = sig
        return changed

    def sync_from_match_state(self, match_state: Optional[Any] = None) -> None:
        """轻量内存级同步：同步 GLOBAL_MATCH_STATE v2 字段并在变更时标记异步落盘（0ms 磁盘阻塞）"""
        with self._lock:
            try:
                if self._sync_from_match_state_locked(match_state):
                    self._state["updated_at"] = time.time()
                    self._mark_dirty_locked()
            except Exception:
                pass

    def sync_from_runtime(
        self,
        board_ledger: Any = None,
        policy_engine: Any = None,
        production_ledger: Any = None,
        synergy_engine: Any = None,
        current_state: str = "",
    ) -> Dict[str, Any]:
        """从运行时台账、策略引擎与羁绊引擎采样快照并触发后台异步合并落盘（主线程 0ms 磁盘阻塞）"""
        with self._lock:
            if current_state:
                self._state["current_state"] = str(current_state)

            try:
                self._sync_from_match_state_locked(None)
            except Exception:
                pass

            if board_ledger is not None:
                rnd = getattr(board_ledger, "round_num", None)
                if rnd is not None:
                    self._state["round_num"] = int(rnd)
                if hasattr(board_ledger, "to_snapshot_dict"):
                    self._state["board_ledger"] = board_ledger.to_snapshot_dict()

            if production_ledger is not None:
                if board_ledger is None:
                    rnd = getattr(production_ledger, "round_num", None)
                    if rnd is not None:
                        self._state["round_num"] = int(rnd)
                if hasattr(production_ledger, "to_snapshot_dict"):
                    self._state["production_ledger"] = production_ledger.to_snapshot_dict()

            if policy_engine is not None:
                self._state["main_bond"] = str(getattr(policy_engine, "main_bond", "") or "")
                sec = getattr(policy_engine, "secondary_bonds", []) or []
                self._state["secondary_bonds"] = [str(b) for b in sec if b]

            if synergy_engine is not None:
                raw_syn = (
                    synergy_engine.get_active_synergies()
                    if hasattr(synergy_engine, "get_active_synergies")
                    else getattr(synergy_engine, "_active_synergies", {})
                )
                serialized_syn: Dict[str, Any] = {}
                if isinstance(raw_syn, dict):
                    for key, val in raw_syn.items():
                        if hasattr(val, "model_dump"):
                            try:
                                serialized_syn[str(key)] = val.model_dump(mode="json")
                            except TypeError:
                                serialized_syn[str(key)] = val.model_dump()
                        elif hasattr(val, "dict"):
                            serialized_syn[str(key)] = val.dict()
                        elif isinstance(val, dict):
                            serialized_syn[str(key)] = fast_copy(val)
                        else:
                            serialized_syn[str(key)] = str(val)
                self._state["active_synergies"] = serialized_syn

            self._state["updated_at"] = time.time()
            self._mark_dirty_locked()
            return fast_copy(self._state)

    def load_recoverable_session(self, max_age_sec: float = 14400.0) -> Optional[Dict[str, Any]]:
        """先冲刷挂起异步写入，再读取未超时且 status == 'in_progress' 的可恢复对局快照"""
        self._flush_peer_stores()
        self.flush()
        with self._lock:
            if not self.state_file.exists():
                return None
            try:
                raw_text = self.state_file.read_text(encoding="utf-8")
                data = json.loads(raw_text)
            except Exception as exc:
                logger.warning("读取会话快照失败 (%s): %s", self.state_file, exc)
                return None

            if not isinstance(data, dict):
                return None
            if data.get("status") != "in_progress":
                return None

            try:
                updated_at = float(data.get("updated_at", 0.0) or 0.0)
            except (TypeError, ValueError):
                return None
            if updated_at <= 0.0 or (time.time() - updated_at) > float(max_age_sec):
                return None

            return data

    def restore_to_runtime(
        self,
        board_ledger: Any = None,
        policy_engine: Any = None,
        production_ledger: Any = None,
        snapshot: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """将可恢复快照恢复至运行时台账、策略引擎与 GLOBAL_MATCH_STATE (SSOT 闭环)。"""
        data = fast_copy(snapshot) if snapshot is not None else self.load_recoverable_session()
        if not isinstance(data, dict) or not data:
            return False

        with self._lock:
            raw_ap = data.get("assigned_partner")
            raw_p = data.get("partner")
            p_dict = self._coerce_partner_dict(raw_p) if raw_p is not None else None
            ap_dict = self._coerce_partner_dict(raw_ap) if raw_ap is not None else None
            if p_dict is None and ap_dict is not None:
                p_dict = ap_dict

            ap_label = self._coerce_partner_label(raw_ap)
            if not ap_label and p_dict is not None:
                ap_label = self._coerce_partner_label(p_dict)

            merged = self._build_default_state(
                assigned_partner=ap_label,
                season_id=data.get("season_id") or None,
            )
            merged.update(data)
            merged["assigned_partner"] = ap_label
            if p_dict is not None:
                merged["partner"] = p_dict
            elif "partner" in merged and merged["partner"] is not None and not isinstance(merged["partner"], dict):
                merged["partner"] = str(merged["partner"]).strip() or None

            # 先回写内存 SSOT (GLOBAL_MATCH_STATE)，保证后续帧不会用旧 match_id 反向清空恢复字段
            try:
                from core.state_machine.match_state import GLOBAL_MATCH_STATE

                GLOBAL_MATCH_STATE.restore_from_session_snapshot(merged)
                if getattr(GLOBAL_MATCH_STATE, "match_id", ""):
                    merged["_synced_runtime_match_id"] = str(GLOBAL_MATCH_STATE.match_id)
                    self._last_synced_rt_sig = (
                        str(GLOBAL_MATCH_STATE.match_id),
                        int(GLOBAL_MATCH_STATE.version),
                    )
            except Exception as exc:
                logger.debug("回写 GLOBAL_MATCH_STATE 失败: %s", exc)

            self._state = merged

            if board_ledger is not None:
                bl_snap = data.get("board_ledger")
                if isinstance(bl_snap, dict) and bl_snap and hasattr(board_ledger, "restore_from_snapshot"):
                    board_ledger.restore_from_snapshot(bl_snap)
                elif "round_num" in data and hasattr(board_ledger, "round_num"):
                    board_ledger.round_num = int(data.get("round_num") or 1)

            if production_ledger is not None:
                pl_snap = data.get("production_ledger")
                if isinstance(pl_snap, dict) and pl_snap and hasattr(production_ledger, "restore_from_snapshot"):
                    production_ledger.restore_from_snapshot(pl_snap)
                elif "round_num" in data and hasattr(production_ledger, "round_num"):
                    production_ledger.round_num = int(data.get("round_num") or 1)

            if policy_engine is not None:
                if "main_bond" in data:
                    policy_engine.main_bond = str(data.get("main_bond") or "")
                if isinstance(data.get("secondary_bonds"), list):
                    policy_engine.secondary_bonds = [str(b) for b in data["secondary_bonds"] if b]

            return True

    def get_minimal_state(self) -> MinimalMatchState:
        """从当前会话状态提取最小化事实快照（不修改现有状态字典）"""
        with self._lock:
            s = self._state
            raw_rid = s.get("round_id")
            if isinstance(raw_rid, (tuple, list)) and len(raw_rid) >= 2:
                try:
                    round_id = (int(raw_rid[0]), int(raw_rid[1]))
                except (TypeError, ValueError):
                    round_id = (1, 1)
            else:
                try:
                    stage_num = int(s.get("stage", 1) or 1)
                except (TypeError, ValueError):
                    stage_num = 1
                try:
                    round_num = int(s.get("round_num", 1) or 1)
                except (TypeError, ValueError):
                    round_num = 1
                round_id = (stage_num, round_num)

            ps_raw = s.get("protagonist_selections")
            protagonist_state = {"selected_options": fast_copy(ps_raw)} if isinstance(ps_raw, list) else {}

            wildcards: Dict[str, int] = {}
            raw_wc = s.get("wildcard_emblems")
            if isinstance(raw_wc, dict):
                for k, v in raw_wc.items():
                    try:
                        cnt = int(v)
                    except (TypeError, ValueError):
                        continue
                    if cnt > 0:
                        wildcards[str(k)] = cnt
            raw_syn = s.get("active_synergies")
            if isinstance(raw_syn, dict):
                for bname, sval in raw_syn.items():
                    if isinstance(sval, dict):
                        try:
                            wc = int(sval.get("wildcard_count", 0) or 0)
                        except (TypeError, ValueError):
                            wc = 0
                        if wc > 0:
                            wildcards[str(bname)] = max(wildcards.get(str(bname), 0), wc)

            raw_bu = s.get("board_units")
            if isinstance(raw_bu, dict) and raw_bu:
                board_units = fast_copy(raw_bu)
            else:
                bl = s.get("board_ledger")
                if isinstance(bl, dict) and bl:
                    board_units = {
                        "field": [
                            {
                                "role_name": str(slot.get("role_name", "")),
                                "star": int(slot.get("star", 1) or 1),
                            }
                            for slot in (bl.get("field_slots") or ())
                            if isinstance(slot, dict) and slot.get("is_occupied") and slot.get("role_name")
                        ],
                        "bench": [
                            {
                                "role_name": str(slot.get("role_name", "")),
                                "star": int(slot.get("star", 1) or 1),
                            }
                            for slot in (bl.get("bench_slots") or ())
                            if isinstance(slot, dict) and slot.get("is_occupied") and slot.get("role_name")
                        ],
                    }
                else:
                    board_units = {}

            ap_id = self._coerce_partner_label(s.get("assigned_partner")) or self._coerce_partner_label(s.get("partner"))
            return MinimalMatchState(
                match_id=str(s.get("match_id", "") or ""),
                round_id=round_id,
                assigned_partner_id=ap_id,
                env_ids=[str(x) for x in (s.get("investment_environments") or ()) if x],
                strategy_ids=[str(x) for x in (s.get("investment_strategies") or ()) if x],
                protagonist_state=protagonist_state,
                wildcard_emblems=wildcards,
                board_units=board_units,
            )

    def compute_runtime_modifiers(
        self,
        tempo_mode: Optional[str] = None,
        match_state: Optional[Any] = None,
    ) -> RuntimePolicyModifiers:
        """基于缓存配置在 <20us 内将当前对局事实与节奏模式归约为 RuntimePolicyModifiers"""
        with self._lock:
            snap = fast_copy(self._state)
        return compile_runtime_modifiers(
            snap,
            tempo_mode=tempo_mode,
            match_state=match_state,
        )

    def complete_match(self) -> None:
        """标记对局结束并同步冲刷状态与完成事件至磁盘"""
        with self._lock:
            self.record_event(
                "match_completed",
                {"match_id": str(self._state.get("match_id", ""))},
            )
        self.flush()


def _close_all_active_stores() -> None:
    """进程退出钩子：确保所有活跃 MatchSessionStore 同步冲刷并干净退出后台写线程。"""
    with MatchSessionStore._ACTIVE_STORES_LOCK:
        stores = list(MatchSessionStore._ACTIVE_STORES)
    for store in stores:
        try:
            store.close()
        except Exception:
            pass


atexit.register(_close_all_active_stores)


__all__ = [
    "MatchSessionStore",
]
