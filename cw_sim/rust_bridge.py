# -*- coding: utf-8 -*-
"""Python <-> Rust (`cw_sim_fast`) bridge for 100x+ offline simulation throughput."""
from __future__ import annotations

import atexit
import json
import math
import os
import queue
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from cw_sim.agents import (
    DEFAULT_CARRY_PARTNERS,
    DEFAULT_CONDITIONAL_SUPPORTS,
    DEFAULT_EXCELLENT_SUPPORTS,
    DEFAULT_POLICY_DNA,
    SOFT_BONUS_ROLES,
    SOFT_CARRY_EXEMPT_ROLES,
    SOFT_EXCELLENT_SUSTAIN_BONUS,
    SOFT_EXCELLENT_SUSTAIN_ROLES,
    SOFT_EXTRA_ROLE_PENALTIES,
)
from cw_sim.card_pool import SharedCardPool
from cw_sim.combat_model import (
    AFFIX_ECONOMY_PRESSURE_SET,
    AFFIX_EQUIP_URGENCY_SET,
    AFFIX_NEGATIVE_RULES,
    AFFIX_SURVIVAL_PRESSURE_SET,
    BACK_ROW_ONLY_ITEMS,
    CARRY_BOND_TAGS,
    CONDITIONAL_TANK_ITEMS,
    DualAxisCombatModel,
    FRONT_ROW_ONLY_ITEMS,
    MASK_PATH_BONDS,
    SOLO_BOND_TAGS,
    SUPPORT_BOND_TAGS,
    SUPPORT_ONLY_NON_CARRY_ITEMS,
    SUSTAIN_ROLE_TAGS,
    TRAP_BOND_TAGS,
    VULNERABILITY_AURA_ITEMS,
    _DEFENSIVE_BONDS,
    _NON_COMBAT_SHARED_BONDS,
    _TIER_BOND_DPS_CAP,
    _TIER_BOND_EHP_CAP,
    _TIER_DPS_WEIGHT,
    _TIER_EHP_WEIGHT,
    _TIER_SOLO_DPS_SCALE,
    _TIER_TRAP_DPS_CAP,
    _bond_effect_tiers,
    build_cost_stat_index,
    canonical_affix_name,
    character_damage_profile,
    character_role_flags,
    derive_carry_late_sets,
    derive_hp_drain_counter_carries,
    derive_mechanism_bonds,
    derive_specialist_support_rules,
    derive_universal_support_roles,
    is_viable_late_carry,
    normalize_tags,
    resolve_boss_mechanic,
)
from cw_sim.data_loader import SimDataBundle, load_sim_data
from cw_sim.effect_parser import parse_adventure_effect, parse_modal_effect
from cw_sim.schemas import AHA_BOND_BASE_SCORE, SimMatchSummary, resolve_realism_config

# Bitflag constants mirrored from cw-core/src/sim/types.rs
CF_CARRY = 1 << 0
CF_SUPPORT = 1 << 1
CF_SUSTAIN = 1 << 2
CF_PURE_CARRY = 1 << 3
CF_VIABLE_LATE = 1 << 4
CF_UNIVERSAL_SUPPORT = 1 << 5
CF_SHIELD = 1 << 6
CF_HEALER = 1 << 7
CF_AHA = 1 << 8
CF_HP_DRAIN = 1 << 9
CF_EXCELLENT_SUPPORT = 1 << 10
CF_SOFT_EXEMPT = 1 << 11
CF_SOFT_BONUS = 1 << 12

IF_BASIC = 1 << 0
IF_ADVANCED = 1 << 1
IF_EMBLEM = 1 << 2
IF_DICE = 1 << 3
IF_TRASH = 1 << 4
IF_DEFENSIVE_SUPPORT = 1 << 5
IF_CONDITIONAL_TANK = 1 << 6
IF_MASK_ITEM = 1 << 7
IF_VULN_AURA = 1 << 8
IF_FRONT_ONLY = 1 << 9
IF_BACK_ONLY = 1 << 10
IF_DEF_BASIC = 1 << 11

BF_TRAP = 1 << 0
BF_SOLO = 1 << 1
BF_DEFENSIVE = 1 << 2
BF_CARRY = 1 << 3
BF_SUPPORT = 1 << 4
BF_MECHANISM = 1 << 5
BF_NON_COMBAT_SHARED = 1 << 6
BF_MAIN_SKIP = 1 << 7

MF_ECON = 1 << 0
MF_SURV = 1 << 1
MF_EQUIP = 1 << 2
MF_LOSS_RISK = 1 << 3
MF_ECON_LATE = 1 << 4
MF_OFFENSE = 1 << 5
MF_AVOID_CARRY = 1 << 6
MF_PREFER_LOW = 1 << 7

_MODAL_KIND_ID = {
    "env_select": 0,
    "strategy_select": 1,
    "supply": 2,
    "encounter": 3,
    "tea_break": 4,
    "chimera_garden": 5,
    "protagonist_halo": 6,
    "train_shop": 7,
    "equipment_reforge": 8,
    "boss_preview": 9,
}

_NODE_TYPE_ID = {"combat": 0, "supply": 1, "encounter": 2, "boss": 3}

_COMPILED_CACHE: Dict[int, Tuple[Any, Dict[str, Any], Dict[str, int]]] = {}

# Rust stores bond / character membership as u64 bitmasks, so a compiled bundle can address at
# most 64 distinct bonds and 64 distinct characters. Anything beyond that would silently corrupt
# the masks on the Rust side, so validate here and fail loudly instead of overflow-ing.
MASK_DOMAIN_LIMIT = 64
# Upper bound for a single `--serve` request/response round-trip: a deadlocked or wedged worker
# must never block the caller forever. Override with CW_SIM_FAST_TIMEOUT_S (seconds).
DEFAULT_WORKER_TIMEOUT_S = 300.0
# Keep only the tail of the worker's stderr: enough for diagnostics, never unbounded growth.
STDERR_TAIL_LIMIT = 4096
# A pipe write smaller than the OS pipe buffer (Windows anonymous pipes default to 4096 bytes) can
# never block, so only larger frames need the bounded background writer.
INLINE_WRITE_BYTES = 4096
#: Python <-> Rust NDJSON worker protocol version (bundle + job frames carry it; responses are
#: checked when the worker echoes it). Bump together with cw-core's `cw_sim_fast` worker.
SIM_PROTOCOL_VERSION = 1


def _float_or(value: Any, default: float) -> float:
    """Numeric unwrap without erasing a legitimate 0: `float(x or 1.0)` turned a real 0.0
    (e.g. a multiplier that disables a buff) into the neutral default, silently changing the
    simulation. `None` / non-numeric still fall back to `default`."""
    if value is None:
        return float(default)
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _validate_protocol_version(resp: Dict[str, Any], context: str = "worker response") -> None:
    """Reject a worker whose protocol version does not match this Python bridge.

    Older workers ignore the extra `protocol_version` field (serde skips unknown keys) and
    therefore never echo it back: that is tolerated as legacy compatibility. A worker that DOES
    report a different integer is incompatible (bitmask layout / frame semantics drift), so fail
    loudly instead of silently producing wrong simulation numbers.
    """
    raw = resp.get("protocol_version")
    if raw is None:
        return
    try:
        version = int(raw)
    except (TypeError, ValueError):
        raise RuntimeError(
            "cw_sim_fast %s reported an invalid protocol_version=%r (expected %d)"
            % (context, raw, SIM_PROTOCOL_VERSION)
        )
    if version != SIM_PROTOCOL_VERSION:
        raise RuntimeError(
            "cw_sim_fast %s protocol_version=%d does not match the Python bridge protocol_version=%d; "
            "rebuild cw-core (`cargo build --release --bin cw_sim_fast`) instead of mixing versions"
            % (context, version, SIM_PROTOCOL_VERSION)
        )


def _worker_timeout_s() -> float:
    raw = str(os.environ.get("CW_SIM_FAST_TIMEOUT_S", "") or "").strip()
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return DEFAULT_WORKER_TIMEOUT_S
    return value if value > 0.0 else DEFAULT_WORKER_TIMEOUT_S


def _validate_mask_domain(label: str, names: Sequence[str], limit: int = MASK_DOMAIN_LIMIT) -> None:
    """Reject bitmask-indexed domains that a 64-bit Rust mask cannot represent."""
    count = len(names)
    if count <= limit:
        return
    raise ValueError(
        "cw_sim_fast compiled bundle: %s has %d entries but the Rust side stores them in a u64 "
        "bitmask (max %d); refusing to compile instead of silently overflowing" % (label, count, limit)
    )


def _append_tail(tail: bytearray, lock: "threading.Lock", chunk: bytes) -> None:
    """Append to a bounded stderr tail; one buffer per worker generation so a stale pump
    thread can never pollute the diagnostics of a freshly restarted worker."""
    with lock:
        tail.extend(chunk)
        overflow = len(tail) - STDERR_TAIL_LIMIT
        if overflow > 0:
            del tail[:overflow]


def _close_streams(streams: Sequence[Any]) -> None:
    """Close pipe wrappers, tolerating writers that are already gone."""
    for stream in streams:
        try:
            stream.close()
        except (OSError, ValueError):
            pass


class _WorkerFailure(RuntimeError):
    """Retry signal: the worker transport broke, so tear the process down and retry once."""


def _write_payload(proc: subprocess.Popen[bytes], payload: bytes, timeout_s: float, label: str,
                   io_lock: Optional["threading.Lock"] = None) -> None:
    """Write one NDJSON frame to the worker's stdin without ever blocking the caller forever.

    A wedged worker stops draining stdin; once a frame exceeds the OS pipe buffer the raw write
    blocks while holding the buffered-stream lock. Small frames are written inline (they always
    fit in the pipe buffer), larger ones through a bounded daemon writer so the timeout still
    applies. `io_lock` serialises every write against the timeout teardown's `close()`, so a
    pipe is never closed while a writer is still inside it (which corrupts or deadlocks the
    buffered stream).
    """
    stream = proc.stdin
    if stream is None:
        raise _WorkerFailure("worker stdin is unavailable")
    if len(payload) <= INLINE_WRITE_BYTES:
        try:
            if io_lock is None:
                stream.write(payload)
                stream.flush()
            else:
                with io_lock:
                    stream.write(payload)
                    stream.flush()
        except (BrokenPipeError, OSError, ValueError) as exc:
            raise _WorkerFailure("failed to %s (%s: %s)" % (label, type(exc).__name__, exc)) from exc
        return
    state: Dict[str, Any] = {}
    done = threading.Event()

    def _writer() -> None:
        try:
            if io_lock is None:
                stream.write(payload)
                stream.flush()
            else:
                with io_lock:
                    stream.write(payload)
                    stream.flush()
        except (BrokenPipeError, OSError, ValueError) as exc:
            state["error"] = exc
        finally:
            done.set()

    threading.Thread(target=_writer, daemon=True).start()
    if not done.wait(timeout_s):
        raise _WorkerFailure("timed out after %.1fs while trying to %s" % (timeout_s, label))
    error = state.get("error")
    if error is not None:
        raise _WorkerFailure("failed to %s (%s: %s)" % (label, type(error).__name__, error))


def _close_stdin_serialized(stream: Any, io_lock: Optional["threading.Lock"]) -> None:
    """Close stdin from a daemon thread, waiting for any in-flight pipe write to finish.

    Never closes a stream another thread is writing to: the write side may be wedged on a full
    pipe, so the wait is off the request path and the caller's `kill()` fallback unblocks it.
    """
    try:
        if io_lock is None:
            stream.close()
        else:
            with io_lock:
                stream.close()
    except (OSError, ValueError):
        pass


class _PersistentRustWorker:
    """Keeps a single `cw_sim_fast --serve` process alive per compiled bundle (zero subprocess/bundle-parse overhead)."""

    def __init__(self, bin_path: Path, compiled_bundle: Dict[str, Any]) -> None:
        self._bin_path = bin_path
        self._bundle_line = (json.dumps({**compiled_bundle, "protocol_version": SIM_PROTOCOL_VERSION},
                                        ensure_ascii=False) + "\n").encode("utf-8")
        self._lock = threading.Lock()
        # Serialises every stdin write against the timeout teardown's close(), so a pipe is never
        # closed while a writer is still blocked inside it.
        self._stdin_io_lock = threading.Lock()
        self._proc: Optional[subprocess.Popen[bytes]] = None
        self._stdout_queue = None
        self._stderr_tail = bytearray()
        self._stderr_lock = threading.Lock()
        self._pumps: List[threading.Thread] = []

    # ------------------------------------------------------------------ diagnostics
    def stderr_tail(self, limit: int = 2048) -> str:
        with self._stderr_lock:
            text = bytes(self._stderr_tail).decode("utf-8", "replace")
        text = text.strip()
        return text[-limit:] if limit > 0 else text

    def _append_stderr(self, chunk: bytes) -> None:
        _append_tail(self._stderr_tail, self._stderr_lock, chunk)

    def _failure_detail(self, reason: str) -> str:
        message = "cw_sim_fast --serve worker failed: %s" % reason
        tail = self.stderr_tail()
        if tail:
            message += "\n--- cw_sim_fast stderr (tail) ---\n" + tail
        return message

    # ------------------------------------------------------------------ process lifecycle
    def _start_pumps(self, proc: subprocess.Popen[bytes]) -> None:
        """Drain stdout/stderr continuously so the child can never block on a full pipe."""
        stdout_queue: "queue.Queue" = queue.Queue()
        # Per-generation stderr buffers: a pump thread left over from a killed worker keeps
        # writing to *its own* buffer instead of the diagnostics of the replacement worker.
        stderr_tail = bytearray()
        stderr_lock = threading.Lock()
        self._stdout_queue = stdout_queue
        self._stderr_tail = stderr_tail
        self._stderr_lock = stderr_lock

        def _pump_stdout() -> None:
            try:
                stream = proc.stdout
                while stream is not None:
                    line = stream.readline()
                    if not line:
                        break
                    stdout_queue.put(line)
            except (OSError, ValueError):
                pass
            finally:
                stdout_queue.put(None)

        def _pump_stderr() -> None:
            try:
                stream = proc.stderr
                while stream is not None:
                    chunk = stream.read1(4096) if hasattr(stream, "read1") else stream.read(4096)
                    if not chunk:
                        break
                    _append_tail(stderr_tail, stderr_lock, chunk)
            except (OSError, ValueError):
                pass

        self._pumps = []
        for target in (_pump_stdout, _pump_stderr):
            thread = threading.Thread(target=target, daemon=True)
            thread.start()
            self._pumps.append(thread)

    def _ensure_started(self) -> subprocess.Popen[bytes]:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        self._close_unlocked()
        try:
            proc = subprocess.Popen(
                [str(self._bin_path), "--serve"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        except OSError as exc:
            raise RuntimeError(self._failure_detail("failed to start worker: %s" % exc)) from exc
        self._proc = proc
        self._start_pumps(proc)
        try:
            _write_payload(proc, self._bundle_line, _worker_timeout_s(), "send the compiled bundle", self._stdin_io_lock)
        except _WorkerFailure:
            self._close_unlocked()
            raise
        return proc

    # ------------------------------------------------------------------ request/response
    def _exchange(self, payload: bytes, timeout_s: float) -> Dict[str, Any]:
        proc = self._ensure_started()
        stdout_queue = self._stdout_queue
        if proc.stdin is None or stdout_queue is None:
            raise _WorkerFailure("worker streams are unavailable")
        _write_payload(proc, payload, timeout_s, "write the job", self._stdin_io_lock)
        try:
            line = stdout_queue.get(timeout=timeout_s)
        except queue.Empty:
            raise _WorkerFailure("timed out after %.1fs waiting for the backend response" % timeout_s)
        if line is None:
            raise _WorkerFailure("worker closed stdout (process exited or crashed)")
        try:
            resp = json.loads(line.decode("utf-8", "replace"))
        except ValueError as exc:
            raise _WorkerFailure("malformed backend response JSON: %s" % exc) from exc
        if not isinstance(resp, dict):
            raise _WorkerFailure("unexpected backend response type: %s" % type(resp).__name__)
        # Version drift must fail loudly (never be retried as a transport failure): the bitmask /
        # frame layout differs, so silently accepting it would produce wrong simulation numbers.
        _validate_protocol_version(resp)
        if resp.get("error"):
            raise RuntimeError(self._failure_detail("backend returned error: %s" % resp.get("error")))
        return resp

    def run_job(self, job: Dict[str, Any]) -> Dict[str, Any]:
        payload = (json.dumps({**job, "protocol_version": SIM_PROTOCOL_VERSION}, ensure_ascii=False) + "\n").encode("utf-8")
        timeout_s = _worker_timeout_s()
        with self._lock:
            reason = "unknown failure"
            for _attempt in range(2):
                try:
                    return self._exchange(payload, timeout_s)
                except _WorkerFailure as exc:
                    reason = str(exc)
                    self._close_unlocked()
            raise RuntimeError(self._failure_detail(reason))

    def _close_unlocked(self) -> None:
        proc, self._proc = self._proc, None
        self._stdout_queue = None
        if proc is None:
            return
        killed = False
        try:
            if proc.stdin is not None:
                # Close stdin off-thread: a writer thread stuck in a blocking pipe write holds the
                # buffered-stream lock, so closing inline could deadlock this teardown path. The
                # close itself waits on the same io lock, so it can never race an in-flight write;
                # the wait()/kill() fallback below still guarantees the child goes away.
                threading.Thread(target=_close_stdin_serialized,
                                 args=(proc.stdin, self._stdin_io_lock), daemon=True).start()
            try:
                proc.wait(timeout=1.0)
            except Exception:
                killed = True
                try:
                    proc.kill()
                except (OSError, ValueError):
                    pass
                try:
                    proc.wait(timeout=2.0)
                except Exception:
                    pass
        finally:
            self._pumps = []
            streams = [stream for stream in (proc.stdout, proc.stderr) if stream is not None]
            if killed:
                # A killed process (or its orphaned children) can still hold the pipe write ends, so
                # closing a stream whose pump thread is blocked in read() would stall the caller.
                # Release those handles from a daemon thread instead of blocking the request path.
                threading.Thread(target=_close_streams, args=(streams,), daemon=True).start()
            else:
                _close_streams(streams)

    def close(self) -> None:
        with self._lock:
            self._close_unlocked()


_WORKER_POOL: Dict[Tuple[str, int], Tuple[Any, _PersistentRustWorker]] = {}
_WORKER_POOL_LOCK = threading.Lock()


def _get_persistent_worker(bin_path: Path, bundle: Any, compiled: Dict[str, Any]) -> _PersistentRustWorker:
    key = (str(bin_path), id(bundle))
    with _WORKER_POOL_LOCK:
        hit = _WORKER_POOL.get(key)
        if hit is not None:
            if hit[0] is bundle:
                return hit[1]
            # Same (binary, id) key but a different bundle instance: retire the stale worker first
            # so its process/pipe handles are released before the key is reused.
            try:
                hit[1].close()
            except Exception:
                pass
            _WORKER_POOL.pop(key, None)
        worker = _PersistentRustWorker(bin_path, compiled)
        _WORKER_POOL[key] = (bundle, worker)
        return worker


def _shutdown_workers() -> None:
    with _WORKER_POOL_LOCK:
        workers = list(_WORKER_POOL.values())
        _WORKER_POOL.clear()
    for _, worker in workers:
        try:
            worker.close()
        except Exception:
            pass


atexit.register(_shutdown_workers)



def find_cw_sim_fast_binary() -> Optional[Path]:
    env_bin = os.environ.get("CW_SIM_FAST_BIN", "").strip()
    if env_bin:
        p = Path(env_bin)
        if p.is_file():
            return p
    root = Path(__file__).resolve().parents[1]
    exe = ".exe" if os.name == "nt" else ""
    candidates = [
        root / "cw-core" / "target" / "release" / f"cw_sim_fast{exe}",
        root / "cw_sim" / "bin" / f"cw_sim_fast{exe}",
        root / "cw-core" / "target" / "debug" / f"cw_sim_fast{exe}",
    ]
    for c in candidates:
        if c.is_file():
            return c
    return None


def rust_backend_available() -> bool:
    return find_cw_sim_fast_binary() is not None


def _encode_effect(eff: Dict[str, Any], bond_to_id: Dict[str, int], item_to_id: Dict[str, int]) -> Dict[str, Any]:
    if not isinstance(eff, dict):
        eff = {}
    plane_mults = [1.0, 1.0, 1.0, 1.0]
    raw_pm = eff.get("plane_enemy_mults")
    if isinstance(raw_pm, dict):
        for pk, mv in raw_pm.items():
            try:
                pi = int(pk)
                if 1 <= pi <= 3:
                    plane_mults[pi] = float(mv)
            except (TypeError, ValueError):
                pass
    emb_id = -1
    if eff.get("emblem_bond"):
        emb_name = f"{eff['emblem_bond']}星徽"
        emb_id = item_to_id.get(emb_name, -1)
    bf_mask = 0
    for b in eff.get("bond_focus") or ():
        if b in bond_to_id:
            bf_mask |= 1 << bond_to_id[b]
    grant_b = str(eff.get("grant_bond_hero") or "").strip()
    grant_bid = bond_to_id.get(grant_b, -1)
    return {
        "extra_pop": int(eff.get("extra_pop", 0) or 0),
        "interest_cap_delta": int(eff.get("interest_cap_delta", 0) or 0),
        "round_gold_bonus": int(eff.get("round_gold_bonus", 0) or 0),
        "refresh_cost_delta": int(eff.get("refresh_cost_delta", 0) or 0),
        "free_refreshes": int(eff.get("free_refreshes", 0) or 0),
        "team_dps_mult": _float_or(eff.get("team_dps_mult"), 1.0),
        "team_ehp_mult": _float_or(eff.get("team_ehp_mult"), 1.0),
        "team_power_mult": _float_or(eff.get("team_power_mult"), 1.0),
        "enemy_hp_mult": _float_or(eff.get("enemy_hp_mult"), 1.0),
        "enemy_atk_mult": _float_or(eff.get("enemy_atk_mult"), 1.0),
        "boss_enemy_mult": _float_or(eff.get("boss_enemy_mult"), 1.0),
        "non_boss_enemy_mult": _float_or(eff.get("non_boss_enemy_mult"), 1.0),
        "hp_loss_mult": _float_or(eff.get("hp_loss_mult"), 1.0),
        "enemy_speed_pct": _float_or(eff.get("enemy_speed_pct"), 0.0),
        "countdown_delta_pct": _float_or(eff.get("countdown_delta_pct"), 0.0),
        "combat_countdown_delta_pct": _float_or(eff.get("combat_countdown_delta_pct"), 0.0),
        "boss_countdown_delta_pct": _float_or(eff.get("boss_countdown_delta_pct"), 0.0),
        "initial_hp_delta": int(eff.get("initial_hp_delta", 0) or 0),
        "plane_enemy_mults": plane_mults,
        "exp_cost_delta": _float_or(eff.get("exp_cost_delta"), 0.0),
        "exp_cost_delta_lv8": _float_or(eff.get("exp_cost_delta_lv8"), 0.0),
        "exp_cost_hp": _float_or(eff.get("exp_cost_hp"), 0.0),
        "sold_out_chance": _float_or(eff.get("sold_out_chance"), 0.0),
        "craft_fail_chance": _float_or(eff.get("craft_fail_chance"), 0.0),
        "refresh_cost_restore_refreshes": _float_or(eff.get("refresh_cost_restore_refreshes"), 0.0),
        "delayed_gold_nodes": int(eff.get("delayed_gold_nodes", 0) or 0),
        "delayed_gold_amount": int(eff.get("delayed_gold_amount", 0) or 0),
        "unit_star_bonus": _float_or(eff.get("unit_star_bonus"), 0.0),
        "bond_count_bonus": _float_or(eff.get("bond_count_bonus"), 0.0),
        "generic_buff": _float_or(eff.get("generic_buff"), 1.0),
        "instant_gold": int(eff.get("instant_gold", 0) or 0),
        "instant_exp": int(eff.get("instant_exp", 0) or 0),
        "hp_recover": int(eff.get("hp_recover", 0) or 0),
        "wrench_drop": int(eff.get("wrench_drop", 0) or 0),
        "basic_item_drops": int(eff.get("basic_item_drops", 0) or 0),
        "advanced_item_drops": int(eff.get("advanced_item_drops", 0) or 0),
        "emblem_item_id": emb_id,
        "random_emblem": int(eff.get("random_emblem", 0) or 0),
        "hero_copies": int(eff.get("hero_copies", 0) or 0),
        "bond_focus_mask": bf_mask,
        "bond_power_bonus": _float_or(eff.get("bond_power_bonus"), 1.05),
        "grant_bond_id": grant_bid,
    }


def _sample_range_bounds(spec: Any) -> Tuple[int, int]:
    if isinstance(spec, (list, tuple)) and len(spec) >= 2:
        lo, hi = int(spec[0]), int(spec[1])
        return min(lo, hi), max(lo, hi)
    if isinstance(spec, (int, float)):
        v = max(0, int(spec))
        return v, v
    return 0, 0


def _modal_flags(title: str, desc: str, card: Dict[str, Any]) -> int:
    f = 0
    if any(k in desc for k in ("金币", "刷新", "利息", "免费", "经验")):
        f |= MF_ECON
    if any(k in title or k in desc for k in ("替罪羊", "死神", "守阵", "仰卧", "回复", "生命", "护盾", "治疗", "免战")):
        f |= MF_SURV
    if any(k in desc for k in ("装备", "武装", "散件")):
        f |= MF_EQUIP
    if any(k in desc for k in ("战败", "连败", "消耗", "扣除")):
        f |= MF_LOSS_RISK
    if any(k in desc for k in ("利息", "人口", "经验")):
        f |= MF_ECON_LATE
    if any(k in desc for k in ("伤害", "暴击", "攻击", "终结技")):
        f |= MF_OFFENSE
    if card.get("avoid_main_carry"):
        f |= MF_AVOID_CARRY
    if card.get("prefer_low_weight_role") or title in ("替罪羊", "意志传承", "薪火相传"):
        f |= MF_PREFER_LOW
    return f


def compile_bundle(bundle: SimDataBundle) -> Tuple[Dict[str, Any], Dict[str, int]]:
    bid = id(bundle)
    hit = _COMPILED_CACHE.get(bid)
    if hit is not None and hit[0] is bundle:
        return hit[1], hit[2]

    cm = DualAxisCombatModel(bundle)
    pool = SharedCardPool(bundle)
    mech_bonds = derive_mechanism_bonds(bundle)
    universal_sups = derive_universal_support_roles(bundle)
    spec_rules = derive_specialist_support_rules(bundle)
    hp_drain = derive_hp_drain_counter_carries(bundle)
    cost_stats = build_cost_stat_index(bundle)
    bond_eff_tiers = _bond_effect_tiers(bundle)

    # 1. Bonds (dense 0..N_BONDS)
    all_bond_names = sorted(
        set(bundle.bond_types.keys())
        | {b for sp in bundle.characters.values() for b in sp.bonds}
        | set(bundle.emblems.values())
    )
    # The Rust side packs bond membership into u64 masks: validate before any mask is built.
    _validate_mask_domain("bond names", all_bond_names)
    bond_to_id = {b: i for i, b in enumerate(all_bond_names)}
    bonds_out = []
    for bname in all_bond_names:
        btypes = normalize_tags(bundle.bond_types.get(bname, ()))
        is_trap = bool(btypes & TRAP_BOND_TAGS)
        is_solo = bool(btypes & SOLO_BOND_TAGS)
        is_def = bool((btypes & SUSTAIN_ROLE_TAGS) or bname in _DEFENSIVE_BONDS)
        is_carry_b = bool(btypes & CARRY_BOND_TAGS)
        is_sup_b = bool(btypes & SUPPORT_BOND_TAGS)
        bf = 0
        if is_trap: bf |= BF_TRAP
        if is_solo: bf |= BF_SOLO
        if is_def: bf |= BF_DEFENSIVE
        if is_carry_b: bf |= BF_CARRY
        if is_sup_b: bf |= BF_SUPPORT
        if bname in mech_bonds: bf |= BF_MECHANISM
        if bname in _NON_COMBAT_SHARED_BONDS: bf |= BF_NON_COMBAT_SHARED
        if bname in ("奇兽花园", "幻月游戏"): bf |= BF_MAIN_SKIP

        tiers = sorted(int(t) for t in (bundle.bond_tiers.get(bname) or [2, 4, 6]))
        tmap = bond_eff_tiers.get(bname) or {}
        tdps, tehp = [], []
        for ti, top in enumerate(tiers):
            prog = (ti + 1) / float(max(1, len(tiers)))
            if tmap:
                dp, ep = tmap.get(top, (0.0, 0.0))
                sd = min(_TIER_BOND_DPS_CAP, dp * _TIER_DPS_WEIGHT)
                se = min(_TIER_BOND_EHP_CAP, ep * _TIER_EHP_WEIGHT)
            elif is_trap:
                sd, se = 0.02 * prog, 0.02 * prog
            elif is_def:
                sd, se = 0.06 * prog, 0.34 * prog + 0.036 * top
            elif is_carry_b:
                sd, se = 0.50 * prog + 0.042 * top, 0.08 * prog
            else:
                sd, se = 0.30 * prog + 0.026 * top, 0.10 * prog
            if tmap and se <= 0.0 and is_sup_b:
                se = 0.05 + 0.08 * prog
            if is_trap:
                sd = min(sd, _TIER_TRAP_DPS_CAP)
                se = min(se, _TIER_TRAP_DPS_CAP)
            if is_solo:
                sd *= _TIER_SOLO_DPS_SCALE
            tdps.append(sd)
            tehp.append(se)

        bonds_out.append({
            "id": bond_to_id[bname],
            "name": bname,
            "flags": bf,
            "tiers": tiers,
            "tier_dps": tdps,
            "tier_ehp": tehp,
            "is_break_bond": bname == "击破",
            "is_chimera_bond": bname == "奇兽花园",
            "is_aha_bond": bname == "欢愉",
            "is_mask_path_bond": bname in MASK_PATH_BONDS,
        })

    # 2. Items (basic, advanced, emblems, trash)
    basic_names = sorted(set(bundle.basic_items))
    adv_names = sorted(set(bundle.advanced_items.keys()))
    emblem_names = sorted(set(bundle.emblems.keys()))
    all_item_names = list(basic_names)
    for n in adv_names:
        if n not in all_item_names:
            all_item_names.append(n)
    for n in emblem_names:
        if n not in all_item_names:
            all_item_names.append(n)
    if "垃圾袋" not in all_item_names:
        all_item_names.append("垃圾袋")

    item_to_id = {n: i for i, n in enumerate(all_item_names)}
    basic_set = set(basic_names)
    adv_set = set(adv_names)
    emblem_set = set(emblem_names)
    cats = sorted({str((bundle.advanced_items.get(n) or {}).get("category") or "") for n in adv_names})
    cat_to_id = {c: i for i, c in enumerate(cats)}

    items_out = []
    for name in all_item_names:
        base = name[:-3] if name.endswith("·特权") else name
        f = 0
        b_idx = -1
        if name in basic_set:
            f |= IF_BASIC
            b_idx = basic_names.index(name)
            if name in ("量产型装甲", "生命之花"):
                f |= IF_DEF_BASIC
        if name in adv_set:
            f |= IF_ADVANCED
        emb_bid = -1
        if name in emblem_set or "星徽" in name:
            f |= IF_EMBLEM
            eb = bundle.emblems.get(name)
            if eb and eb in bond_to_id:
                emb_bid = bond_to_id[eb]
        if base == "随便骰子":
            f |= IF_DICE
        if base == "垃圾袋":
            f |= IF_TRASH
        if base in SUPPORT_ONLY_NON_CARRY_ITEMS:
            f |= IF_DEFENSIVE_SUPPORT
        if base in CONDITIONAL_TANK_ITEMS:
            f |= IF_CONDITIONAL_TANK
        if base == "未唱名面具":
            f |= IF_MASK_ITEM
        if base in VULNERABILITY_AURA_ITEMS:
            f |= IF_VULN_AURA
        if base in FRONT_ROW_ONLY_ITEMS:
            f |= IF_FRONT_ONLY
        if base in BACK_ROW_ONLY_ITEMS:
            f |= IF_BACK_ONLY
        cat = str((bundle.advanced_items.get(name) or {}).get("category") or "") if name in adv_set else ""
        items_out.append({
            "id": item_to_id[name],
            "name": name,
            "flags": f,
            "basic_idx": b_idx,
            "emblem_bond_id": emb_bid,
            "category_id": cat_to_id.get(cat, 0),
        })

    n_basic = len(basic_names)
    synth_table = [65535] * (n_basic * n_basic)
    for (a, b), adv in bundle.synthesis_recipes.items():
        if a in basic_set and b in basic_set and adv in item_to_id:
            ia, ib = basic_names.index(a), basic_names.index(b)
            synth_table[ia * n_basic + ib] = item_to_id[adv]
            synth_table[ib * n_basic + ia] = item_to_id[adv]

    # 3. Characters
    char_names = sorted(bundle.characters.keys())
    # Same 64-bit constraint as bonds: fail fast instead of letting Rust masks overflow silently.
    _validate_mask_domain("character names", char_names)
    char_to_id = {n: i for i, n in enumerate(char_names)}
    group_keys = sorted(pool.source_groups.keys())
    group_to_id = {k: i for i, k in enumerate(group_keys)}
    group_caps = [
        int(max(pool._copies_cap_for_name(m) for m in pool.source_groups[k]))
        for k in group_keys
    ]

    chars_by_cost: List[List[int]] = [[] for _ in range(6)]
    chars_out = []
    exc_sup_set = set(DEFAULT_EXCELLENT_SUPPORTS)
    for name in char_names:
        cid = char_to_id[name]
        sp = bundle.characters[name]
        c = max(1, min(5, int(sp.cost)))
        chars_by_cost[c].append(cid)
        flags_d = character_role_flags(sp)
        viable = is_viable_late_carry(name, c, sp.role_types, sp.bonds, bundle=bundle)
        prof = character_damage_profile(sp)
        bmask = cbmask = mbmask = 0
        for b in sp.bonds:
            if b in bond_to_id:
                bit = 1 << bond_to_id[b]
                bmask |= bit
                if b not in _NON_COMBAT_SHARED_BONDS:
                    cbmask |= bit
                if b in mech_bonds:
                    mbmask |= bit
        cf = 0
        if flags_d["is_carry"] or ("主c" in sp.role_types) or ("输出" in sp.role_types): cf |= CF_CARRY
        if flags_d["is_support"] or ("辅助" in sp.role_types): cf |= CF_SUPPORT
        if flags_d["is_sustain"] or ("生存" in sp.role_types) or bool({"治疗", "守护"} & set(sp.bonds)): cf |= CF_SUSTAIN
        if flags_d["is_pure_carry"]: cf |= CF_PURE_CARRY
        if viable: cf |= CF_VIABLE_LATE
        if name in universal_sups: cf |= CF_UNIVERSAL_SUPPORT
        if bool({"守护", "护盾", "存护"} & set(sp.bonds)): cf |= CF_SHIELD
        else: cf |= CF_HEALER
        if sp.is_aha: cf |= CF_AHA
        if name in hp_drain: cf |= CF_HP_DRAIN
        if name in exc_sup_set: cf |= CF_EXCELLENT_SUPPORT
        if name in SOFT_CARRY_EXEMPT_ROLES: cf |= CF_SOFT_EXEMPT
        if name in SOFT_BONUS_ROLES: cf |= CF_SOFT_BONUS

        pref_row = 1 if sp.preferred_row == "back" else (2 if sp.preferred_row == "both" else 0)
        rec_ids = []
        for r_it in sp.recommended_items:
            if r_it in item_to_id:
                rec_ids.append(item_to_id[r_it])
            priv = f"{r_it}·特权"
            if priv in item_to_id:
                rec_ids.append(item_to_id[priv])

        spec_obj = None
        if name in spec_rules:
            sr = spec_rules[name]
            tmask = 0
            for tn in sr["targets"]:
                if tn in char_to_id:
                    tmask |= 1 << char_to_id[tn]
            sig_tid, sig_val = -1, 0.0
            for sn, sv in (sr.get("signature_bonus") or {}).items():
                if sn in char_to_id:
                    sig_tid, sig_val = char_to_id[sn], float(sv)
                    break
            by_st = sr["carry_dps_bonus_by_star"]
            spec_obj = {
                "targets_mask": tmask,
                "carry_dps_bonus_by_star": [0.0, float(by_st.get(1, 0.2)), float(by_st.get(2, 0.3)), float(by_st.get(3, 0.4))],
                "sig_target_id": sig_tid,
                "sig_bonus": sig_val,
                "unmatched_support_mult": float(sr["unmatched_support_mult"]),
                "unmatched_dps_mult": float(sr["unmatched_dps_mult"]),
            }

        chars_out.append({
            "id": cid,
            "name": name,
            "cost": c,
            "preferred_row": pref_row,
            "equip_slots": int(pool.equip_slots_for(name, sp.traits)),
            "base_score": float(sp.base_score or 0.0),
            "dps_factor": float(prof["dps_factor"]),
            "ehp_factor": float(prof["ehp_factor"]),
            "bond_mask": bmask,
            "combat_bond_mask": cbmask,
            "mech_bond_mask": mbmask,
            "flags": cf,
            "source_group_id": group_to_id[pool.source_key(name)],
            "rec_item_ids": rec_ids,
            # 优质生存位显式正向权重在 Rust 端以「负惩罚」折算透传（score -= soft_extra_penalty），
            # 从而在单次桥接内保证 Python 与 Rust 快速引擎对风堇等保活核心给出完全相同的软性先验分。
            "soft_extra_penalty": float(SOFT_EXTRA_ROLE_PENALTIES.get(name, 0.0) - (SOFT_EXCELLENT_SUSTAIN_BONUS if name in SOFT_EXCELLENT_SUSTAIN_ROLES else 0.0)),
            "aha_bond_override_score": float(AHA_BOND_BASE_SCORE if sp.is_aha else 0.0),
            "specialist": spec_obj,
        })

    # 4. Stages
    stages_out = []
    for st in bundle.stage_flow:
        sid = str(st.get("stage_id", "1-1"))
        plane = int(st.get("plane", 1))
        nt_str = str(st.get("node_type", "combat"))
        nt_id = _NODE_TYPE_ID.get(nt_str, 0)
        hp_b, dps_b = cm.stage_power_base(sid, plane=plane)
        drops = st.get("expected_drops") or {}
        glo, ghi = _sample_range_bounds(drops.get("gold", 0))
        elo, ehi = _sample_range_bounds(drops.get("equip_piece", drops.get("items", 0)))
        clo, chi = _sample_range_bounds(drops.get("crystal", drops.get("crystal_heroes", 0)))
        modals = [_MODAL_KIND_ID[m] for m in (st.get("triggers_modal") or ()) if m in _MODAL_KIND_ID]

        # Base income
        inc_cfg = bundle.economy.get("base_round_income", {})
        if nt_str == "boss" and "boss" in inc_cfg:
            base_inc = int(inc_cfg["boss"])
        elif f"plane{plane}" in inc_cfg and isinstance(inc_cfg[f"plane{plane}"], dict):
            try:
                sub = int(sid.split("-")[1])
            except (IndexError, ValueError):
                sub = 1
            rk = f"round{min(5, max(1, sub))}"
            base_inc = int(inc_cfg[f"plane{plane}"].get(rk, 4))
        else:
            base_inc = int(inc_cfg.get(str(plane), 4)) if isinstance(inc_cfg, dict) else 4

        boss_obj = None
        if nt_str == "boss":
            bi = resolve_boss_mechanic(bundle, sid, plane)
            if bi:
                cnt = bi.get("counters") or {}
                cb = sum(1 << bond_to_id[b] for b in cnt.get("counter_bonds", ()) if b in bond_to_id)
                cr = sum(1 << char_to_id[r] for r in cnt.get("counter_roles", ()) if r in char_to_id)
                ab = sum(1 << bond_to_id[b] for b in cnt.get("avoid_bonds", ()) if b in bond_to_id)
                ar = sum(1 << char_to_id[r] for r in cnt.get("avoid_roles", ()) if r in char_to_id)
                boss_obj = {
                    "hp_mult": float(bi.get("hp_mult", 1.35)),
                    "dps_mult": float(bi.get("dps_mult", 1.25)),
                    "counter_bonds_mask": cb,
                    "counter_roles_mask": cr,
                    "avoid_bonds_mask": ab,
                    "avoid_roles_mask": ar,
                    "need_healer": bool(cnt.get("need_healer", False)),
                }
        stages_out.append({
            "stage_id": sid,
            "plane": plane,
            "node_type": nt_id,
            "base_income": base_inc,
            "enemy_hp_base": float(hp_b),
            "enemy_dps_base": float(dps_b),
            "gold_drop_lo": glo, "gold_drop_hi": ghi,
            "equip_drop_lo": elo, "equip_drop_hi": ehi,
            "crystal_drop_lo": clo, "crystal_drop_hi": chi,
            "triggers_modal": modals,
            "boss": boss_obj,
        })

    # 5. Affixes
    affix_names = sorted(bundle.affix_effects.keys())
    affix_to_id = {n: i for i, n in enumerate(affix_names)}
    affixes_out = []
    for aname in affix_names:
        canon = canonical_affix_name(aname)
        rule = AFFIX_NEGATIVE_RULES.get(canon) or {}
        ab_mask = sum(1 << bond_to_id[b] for b in (rule.get("avoid_bonds") or ()) if b in bond_to_id)
        ar_mask = sum(1 << char_to_id[r] for r in (rule.get("avoid_roles") or ()) if r in char_to_id)
        arow = rule.get("avoid_carry_row")
        arow_id = 0 if arow == "front" else (1 if arow == "back" else -1)
        affixes_out.append({
            "id": affix_to_id[aname],
            "name": aname,
            "effect": _encode_effect(bundle.affix_effects.get(aname) or {}, bond_to_id, item_to_id),
            "is_absorb_left": bool(rule.get("absorbs_left_affixes", False)),
            "is_econ_pressure": canon in AFFIX_ECONOMY_PRESSURE_SET,
            "is_surv_pressure": canon in AFFIX_SURVIVAL_PRESSURE_SET,
            "is_equip_urgency": canon in AFFIX_EQUIP_URGENCY_SET,
            "is_bad_start": canon == "开局不利",
            "is_stage_hog": bool(rule.get("require_carry_halo", False)),
            "is_bully_weak": canon == "霸凌弱者",
            "is_discriminate": canon == "区别对待",
            "avoid_bonds_mask": ab_mask,
            "avoid_roles_mask": ar_mask,
            "avoid_carry_row": arow_id,
            "dps_delta": _float_or(rule.get("dps_delta"), 0.0),
            "ehp_delta": _float_or(rule.get("ehp_delta"), 0.0),
            "enemy_dps_delta": _float_or(rule.get("enemy_dps_delta"), 0.0),
            "boss_enemy_dps_delta": _float_or(rule.get("boss_enemy_dps_delta"), 0.0),
            "countdown_delta": _float_or(rule.get("countdown_delta"), 0.0),
            "other_row_relief": _float_or(rule.get("other_row_relief"), 0.0),
            "require_full_carry_items": bool(rule.get("require_full_carry_items", False)),
            "punish_empty_slots": bool(rule.get("punish_empty_slots", False)),
            "punish_idle_bag": bool(rule.get("punish_idle_bag", False)),
            "need_sustain": bool(rule.get("need_sustain", False)),
        })

    # 6. Modal cards
    def _compile_modal_cards(cards: Sequence[Dict[str, Any]], kind: str) -> List[Dict[str, Any]]:
        out = []
        for idx, c in enumerate(cards):
            title = str(c.get("title") or c.get("name") or "").strip()
            desc = str(c.get("description") or c.get("desc") or "")
            txt = f"{title} {desc}"
            mb_mask = 0
            for b, bid_i in bond_to_id.items():
                if b and b != "奇兽花园" and (f"【{b}" in txt or f"{b}概念股" in txt or f"{b}邀请" in txt or f"{b}星徽" in txt):
                    mb_mask |= 1 << bid_i
            sr_mask = sum(1 << char_to_id[r] for r in (c.get("suitable_roles") or ()) if r in char_to_id)
            sb_mask = sum(1 << bond_to_id[b] for b in (c.get("suitable_bonds") or ()) if b in bond_to_id)
            mh = c.get("max_hp_to_pick")
            out.append({
                "id": idx,
                "title": title,
                "weight": _float_or(c.get("weight"), 55.0),
                "flags": _modal_flags(title, desc, c),
                "max_hp_to_pick": int(mh) if mh is not None else -1,
                "mentioned_bonds_mask": mb_mask,
                "suitable_roles_mask": sr_mask,
                "suitable_bonds_mask": sb_mask,
                "is_scapegoat": title == "替罪羊",
                "effect": _encode_effect(parse_modal_effect(title, desc, kind=kind), bond_to_id, item_to_id),
            })
        return out

    env_cards_out = _compile_modal_cards(bundle.env_cards, "env")
    strat_cards_out = _compile_modal_cards(bundle.strategy_cards, "strategy")
    halo_cards_out = _compile_modal_cards(bundle.halo_cards, "halo")

    # Tea break & Chimera & Encounter
    tea_out = []
    for entry in (getattr(bundle, "tea_break_cfg", {}) or {}).get("options") or []:
        t = str(entry.get("title") or entry.get("name") or "").strip()
        if not t or "开启" in t:
            continue
        dw = _float_or(entry.get("weight"), 55.0)
        sw = entry.get("stage_weights") or {}
        rules = entry.get("state_rules") or {}
        thr = rules.get("low_hp_threshold")
        tea_out.append({
            "title": t,
            "stage_weights": [dw, _float_or(sw.get("1-"), dw), _float_or(sw.get("2-"), dw), _float_or(sw.get("3-"), dw)],
            "low_hp_threshold": int(thr) if thr is not None else -1,
            "low_hp_bonus": _float_or(rules.get("low_hp_bonus"), 0.0),
            "effect": _encode_effect(parse_modal_effect(t, str(entry.get("description") or entry.get("desc") or ""), kind="tea_break"), bond_to_id, item_to_id),
        })

    chimera_out = []
    ch_cfg = getattr(bundle, "chimera_cfg", {}) or {}
    ch_dw = _float_or(ch_cfg.get("default_weight"), 60.0)
    for entry in ch_cfg.get("options") or []:
        t = str(entry.get("title") or entry.get("name") or "").strip()
        if not t:
            continue
        dw = _float_or(entry.get("weight"), ch_dw)
        sw = entry.get("stage_weights") or {}
        proto = str(entry.get("prototype_role") or "")
        chimera_out.append({
            "title": t,
            "stage_weights": [dw, _float_or(sw.get("1-"), dw), _float_or(sw.get("2-"), dw), _float_or(sw.get("3-"), dw)],
            "proto_role_id": char_to_id.get(proto, -1),
            "proto_bonus": _float_or(entry.get("prototype_on_field_bonus"), 0.0),
            "effect": _encode_effect(parse_modal_effect(t, str(entry.get("effect_1star") or ""), kind="chimera"), bond_to_id, item_to_id),
        })

    enc_raw = (getattr(bundle, "encounter_cfg", {}) or {}).get("difficulty_tiers") or [
        {"id": "normal", "name": "普通", "enemy_mult": 1.0, "drop_mult": 1.0, "gold_bonus": 0},
        {"id": "danger", "name": "高危", "enemy_mult": 1.45, "drop_mult": 1.75, "gold_bonus": 2},
    ]
    enc_out = []
    for tier in enc_raw:
        dm = _float_or(tier.get("drop_mult"), 1.0)
        enc_out.append({
            "name": str(tier.get("name") or tier.get("id") or "遭遇"),
            "is_high": str(tier.get("id")) in ("danger", "high", "elite"),
            "enemy_mult": _float_or(tier.get("enemy_mult"), 1.0),
            "gold_bonus": int(tier.get("gold_bonus", 0) or 0),
            "items": max(0, int(round(dm))),
        })

    # Difficulties
    diff_map = (bundle.combat_benchmark or {}).get("difficulty_map") or {}
    diffs_out = {}
    for dn, dc in diff_map.items():
        diffs_out[str(dn)] = {
            "name": str(dn),
            "enemy_hp_mult": _float_or(dc.get("enemy_hp_mult"), 1.0),
            "enemy_atk_mult": _float_or(dc.get("enemy_atk_mult"), 1.0),
            "enemy_speed_pct": _float_or(dc.get("enemy_speed_pct"), 0.0),
        }
    if "A8_20" not in diffs_out:
        diffs_out["A8_20"] = {"name": "A8_20", "enemy_hp_mult": 1.0, "enemy_atk_mult": 1.0, "enemy_speed_pct": 0.0}

    # Economy tables
    pop_by_lv = [int(bundle.shop_odds.get("population_by_level", {}).get(str(lv), lv)) for lv in range(12)]
    exp_to_next = [int((bundle.economy.get("exp_to_next_level") or {}).get(str(lv), 0) or 0) for lv in range(12)]
    sell_tbl = [[0] * 4 for _ in range(6)]
    raw_sell = bundle.economy.get("sell_refund_table") or {}
    for c in range(1, 6):
        for st in range(1, 4):
            v = (raw_sell.get(str(c)) or {}).get(str(st))
            copies = 9 if st >= 3 else (3 if st == 2 else 1)
            sell_tbl[c][st] = int(v) if v is not None else max(1, c * copies)
    lv_odds = [[0.0] * 6 for _ in range(12)]
    for lv in range(1, 11):
        om = pool.get_odds_for_level(lv)
        for c in range(1, 6):
            lv_odds[lv][c] = float(om.get(c, 0.0))

    # Partner & conditional masks
    n_chars = len(char_names)
    cp_mask = [0] * n_chars
    cp_rev_mask = [0] * n_chars
    for cn, ps in DEFAULT_CARRY_PARTNERS.items():
        if cn not in char_to_id:
            continue
        cid = char_to_id[cn]
        for p in ps:
            if p in char_to_id:
                pid = char_to_id[p]
                cp_mask[cid] |= 1 << pid
                cp_rev_mask[pid] |= 1 << cid

    cs_mask = [0] * n_chars
    cs_rev_mask = [0] * n_chars
    for sn, ts in DEFAULT_CONDITIONAL_SUPPORTS.items():
        if sn not in char_to_id:
            continue
        sid = char_to_id[sn]
        for t in ts:
            if t in char_to_id:
                tid = char_to_id[t]
                cs_mask[sid] |= 1 << tid
                cs_rev_mask[tid] |= 1 << sid

    # Guide prior flat tables (use -999.0? No, serde_json doesn't support NaN; use None or sentinel?
    # Wait: Rust f64 deserialize doesn't accept JSON NaN; we can encode missing as -999.0? No, wait:
    # Let's check eval_ally_compat in combat.rs: it checks `is_nan()`! Let's check if serde_json accepts null -> no.
    # Let's use a tiny helper or check! Wait: in Rust `Vec<f64>` cannot deserialize `null` or `NaN` from standard JSON.
    # Let's check: we can pass `gp_carry_ally_pmi` with sentinel or update Rust to treat `<= -99.0` as missing!
    gp = bundle.guide_prior or {}
    gp_has = bool(gp)
    u_map = gp.get("universality") or {}
    gp_univ = [float(u_map.get(n, 0.55 if (chars_out[i]["flags"] & CF_SUSTAIN) else 0.50)) for i, n in enumerate(char_names)]
    c_pmi = gp.get("carry_ally_pmi") or {}
    gp_ca = [-999.0] * (n_chars * n_chars)
    for cn, row in c_pmi.items():
        if cn in char_to_id and isinstance(row, dict):
            ci = char_to_id[cn]
            for an, val in row.items():
                if an in char_to_id:
                    gp_ca[ci * n_chars + char_to_id[an]] = float(val)
    b_pmi = gp.get("bond_ally_pmi") or {}
    n_bonds = len(all_bond_names)
    gp_ba = [-999.0] * (n_bonds * n_chars)
    for bn, row in b_pmi.items():
        if bn in bond_to_id and isinstance(row, dict):
            bi = bond_to_id[bn]
            for an, val in row.items():
                if an in char_to_id:
                    gp_ba[bi * n_chars + char_to_id[an]] = float(val)

    icfg = bundle.economy.get("interest") or {}
    mmeta = getattr(bundle, "modal_meta", {}) or {}
    compiled = {
        "chars": chars_out,
        "bonds": bonds_out,
        "items": items_out,
        "basic_item_ids": [item_to_id[n] for n in basic_names],
        "advanced_item_ids": [item_to_id[n] for n in adv_names],
        "emblem_item_ids": [item_to_id[n] for n in emblem_names],
        "trash_item_id": item_to_id["垃圾袋"],
        "n_basic": n_basic,
        "synth_table": synth_table,
        "stages": stages_out,
        "affixes": affixes_out,
        "env_cards": env_cards_out,
        "strategy_cards": strat_cards_out,
        "halo_cards": halo_cards_out,
        "tea_break_options": tea_out,
        "chimera_options": chimera_out,
        "encounter_tiers": enc_out,
        "difficulties": diffs_out,
        "initial_level": int(bundle.economy.get("initial_level", 3)),
        "max_level": int(bundle.economy.get("max_level", 10)),
        "max_hp": int(bundle.combat_benchmark.get("max_team_hp", 100) or 100),
        "refresh_cost": int(bundle.economy.get("refresh_cost", 2)),
        "buy_exp_cost": int(bundle.economy.get("buy_exp_cost", 4)),
        "buy_exp_gain": int(bundle.economy.get("buy_exp_gain", 4)),
        "natural_exp_per_round": int(bundle.economy.get("natural_exp_per_round", 2)),
        "interest_step": int(icfg.get("step", 10)),
        "interest_per_step": int(icfg.get("bonus_per_step", 1)),
        "interest_max_bonus": int(icfg.get("max_bonus", 5)),
        "pop_by_level": pop_by_lv,
        "exp_to_next": exp_to_next,
        "sell_refund": sell_tbl,
        "level_cost_odds": lv_odds,
        "copies_by_cost": [0] + [int(pool.copies_by_cost.get(c, 9)) for c in range(1, 6)],
        "group_caps": group_caps,
        "chars_by_cost": chars_by_cost,
        "shop_slots": int(pool.shop_slots),
        "crystal_drop_independent": bool(pool.crystal_drop_independent_of_shop),
        "supply_option_count": int((getattr(bundle, "supply_cfg", {}) or {}).get("option_count", 4) or 4),
        "env_choices": int(mmeta.get("env_choices", 3) or 3),
        "strategy_choices": int(mmeta.get("strategy_choices", 3) or 3),
        "halo_choices": int(mmeta.get("halo_choices", 3) or 3),
        "chimera_choices": int(mmeta.get("chimera_garden", 3) or 3),
        "halo_refresh_cost": int(mmeta.get("halo_refresh_cost", 1) or 1),
        "cost_stat_dps": [0.0] + [float(cost_stats[c][0]) for c in range(1, 6)],
        "cost_stat_ehp": [0.0] + [float(cost_stats[c][1]) for c in range(1, 6)],
        "combat_sigma": float(cm.sigma),
        "enemy_global_scale": float(cm.enemy_global_scale),
        "default_cp_mask": cp_mask,
        "default_cp_rev_mask": cp_rev_mask,
        "default_cs_mask": cs_mask,
        "default_cs_rev_mask": cs_rev_mask,
        "gp_universality": gp_univ,
        "gp_universal_threshold": float(gp.get("universal_threshold", 0.76)),
        "gp_carry_ally_pmi": gp_ca,
        "gp_bond_ally_pmi": gp_ba,
        "gp_has_prior": gp_has,
    }
    _COMPILED_CACHE[bid] = (bundle, compiled, affix_to_id)
    return compiled, affix_to_id


def run_batch_rust(
    *,
    episodes: int = 50,
    base_seed: int = 42,
    difficulty: str = "A8_20",
    dna: Optional[Dict[str, float]] = None,
    use_random_baseline: bool = False,
    adventure: Optional[str] = None,
    affixes: Optional[List[str]] = None,
    realism: str = "ideal",
    realism_overrides: Optional[Dict[str, Any]] = None,
    workers: int = 0,
    bundle: Optional[SimDataBundle] = None,
) -> Dict[str, Any]:
    bin_path = find_cw_sim_fast_binary()
    if bin_path is None:
        raise FileNotFoundError("cw_sim_fast binary not found; build it with `cargo build --release --bin cw_sim_fast --no-default-features` in cw-core/")
    data = bundle or load_sim_data()
    compiled, affix_to_id = compile_bundle(data)
    merged_dna = dict(DEFAULT_POLICY_DNA)
    if dna:
        for k, v in dna.items():
            if k in merged_dna:
                merged_dna[k] = float(v)
    rcfg = resolve_realism_config(realism, realism_overrides)
    soft_ehp = _float_or(rcfg.enemy_ehp_soft_mult, 1.0)
    if soft_ehp <= 1.0 and 0.0 < float(rcfg.auto_battle_efficiency) < 1.0:
        soft_ehp = round(1.0 / max(0.45, float(rcfg.auto_battle_efficiency)), 4)

    fixed_affix_ids = [affix_to_id[a] for a in (affixes or ()) if a in affix_to_id]
    adv_eff = None
    if adventure:
        bond_to_id = {b["name"]: b["id"] for b in compiled["bonds"]}
        item_to_id = {it["name"]: it["id"] for it in compiled["items"]}
        adv_eff = _encode_effect(parse_adventure_effect(adventure), bond_to_id, item_to_id)

    n_eps = max(1, int(episodes))
    job = {
        "seeds": [int(base_seed) + i for i in range(n_eps)],
        "difficulty": str(difficulty),
        "dna": merged_dna,
        "realism": {
            "name": rcfg.name,
            "auto_affix_count": int(rcfg.auto_affix_count),
            "action_budget_per_round": float(rcfg.action_budget_per_round),
            "shop_ocr_miss_prob": float(rcfg.shop_ocr_miss_prob),
            "drag_fail_prob": float(rcfg.drag_fail_prob),
            "modal_ocr_noise_prob": float(rcfg.modal_ocr_noise_prob),
            "mineral_miss_prob": float(rcfg.mineral_miss_prob),
            "equip_misplace_prob": float(rcfg.equip_misplace_prob),
            "enemy_ehp_soft_mult": max(1.0, soft_ehp),
        },
        "use_random_baseline": bool(use_random_baseline),
        "initial_hp": 100,
        "initial_gold": 6,
        "bench_size": 9,
        "max_bag_items": 10,
        "max_shop_steps_per_round": 24,
        "allow_duplicate_deploy": False,
        "fixed_affix_ids": fixed_affix_ids,
        "adventure_effect": adv_eff,
        "workers": int(workers or 0),
    }

    t0 = time.perf_counter()
    worker = _get_persistent_worker(bin_path, data, compiled)
    resp = worker.run_job(job)
    wall = time.perf_counter() - t0
    summaries: List[SimMatchSummary] = []
    for s in resp["summaries"]:
        summaries.append(
            SimMatchSummary(
                seed=int(s["seed"]),
                difficulty=str(s["difficulty"]),
                cleared=bool(s["cleared"]),
                final_stage=str(s["final_stage"]),
                rounds_played=int(s["rounds_played"]),
                final_hp=int(s["final_hp"]),
                final_level=int(s["final_level"]),
                rank_grade=str(s["rank_grade"]),
                wins=int(s["wins"]),
                losses=int(s["losses"]),
                main_bond=str(s["main_bond"]),
                support_bonds=list(s["support_bonds"]),
                final_board=list(s["final_board"]),
                final_bonds=dict(s["final_bonds"]),
                three_star_units=list(s["three_star_units"]),
                total_gold_earned=int(s["total_gold_earned"]),
                total_refreshes=int(s["total_refreshes"]),
                total_exp_buys=int(s["total_exp_buys"]),
                total_crystal_drops=int(s["total_crystal_drops"]),
                selected_env=s["selected_env"],
                selected_strategies=list(s["selected_strategies"]),
                selected_halos=[tuple(h) for h in s["selected_halos"]],
                selected_adventure=adventure,
                affixes=list(s["affixes"]),
                realism=str(s["realism"]),
                penalty_stats=dict(s["penalty_stats"]),
                traces=[],
            )
        )
    metrics = dict(resp["metrics"])
    metrics["wall_sec_including_ipc"] = round(wall, 4)
    metrics["wall_episodes_per_sec"] = round(n_eps / max(1e-6, wall), 2)
    metrics["backend"] = "rust"
    return {"metrics": metrics, "summaries": summaries, "raw_pool_deltas": [int(s.get("pool_delta", 0)) for s in resp["summaries"]]}
