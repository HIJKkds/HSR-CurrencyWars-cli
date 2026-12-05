from __future__ import annotations
import logging
import time
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple
import numpy as np
from core.state_machine.base import StateID
try:
    import cv2 as _cv2
except Exception:
    _cv2 = None
logger = logging.getLogger('CurrencyWarRunner.ProgressWatchdog')
THUMB_WIDTH, THUMB_HEIGHT = 16, 9
ACTIVE_BATTLE_MAD_THRESHOLD, STATIC_MAD_THRESHOLD = 6.0, 3.5
POST_ACTION_MAD_THRESHOLD, SIGNIFICANT_CHANGE_MAD_THRESHOLD = 4.5, 6.5
ACTION_BREAKER_WINDOW_S, ACTION_BREAKER_MIN_REPEATS = 15.0, 3
PINGPONG_WINDOW_S, PINGPONG_MIN_TRIGGERS = 18.0, 3
SUPPRESSION_TTL_S, QUARANTINE_TTL_S = 15.0, 15.0
UNSTUCK_L1_DELAY_S, UNSTUCK_L2_DELAY_S = 6.0, 10.0
UNSTUCK_L3_DELAY_S, UNSTUCK_L4_DELAY_S = 14.0, 20.0
UNSTUCK_COOLDOWN_S = 15.0
SOFT_CONFIDENCE_MIN, SOFT_CONFIDENCE_MAX = 0.32, 0.50
STAGNATION_WINDOW_FRAMES, STAGNATION_MIN_STATIC_SAMPLES = 6, 1
_UNKNOWN_STATE_KEY = 'unknown'
_AGNOSTIC_STATE_KEYS = frozenset({'', _UNKNOWN_STATE_KEY})
_SOFT_STATE_DENYLIST = frozenset({StateID.LOBBY, StateID.SETTLEMENT, StateID.ARMAMENT_BOX, StateID.UNKNOWN})
ADVANCE_BAND_X, ADVANCE_BAND_Y = (0.35, 0.65), (0.78, 0.95)
SAFE_BLANK_PRIMARY, SAFE_BLANK_SECONDARY = (0.08, 0.88), (0.50, 0.86)
CONFIRM_CLASSES = ('btn_battle', 'btn_confirm')
BATTLE_HUD_CLASSES = ('btn_auto_battle', 'battle_progress', 'combat_progress', 'total_damage', 'damage_panel')
DEFAULT_PINGPONG_ACTIONS = ('unit_row_adjust', 'unit_row_swap', 'unit_replacement')
UNSTUCK_KEYWORD_KEYS = ('safe_advance_keywords', 'forbidden_click_keywords', 'active_battle_keywords')
_RESOURCE_HUD_CLASSES = ('num_gold', 'num_pop', 'btn_buy_exp', 'slot_special_shop')
_RESOURCE_PROGRESS_ACTIONS = frozenset({'buy_exp', 'refresh_shop', 'shop_refreshed', 'buy', 'shop_buy', 'special_train_shop_bought', 'deploy_drag', 'unit_deployment', 'role_replacement_sell', 'bench_cleanup_sell'})
ACTION_ALIAS_GROUPS: Tuple[Tuple[str, ...], ...] = (
    ('unit_deployment', 'deploy_drag', 'deploy_failed', 'front_row_fallback'),
    ('mineral_pickup', 'mineral_picked', 'mineral_click_failed'),
    ('shop_open', 'shop_open_failed'),
    ('open_train_shop', 'train_shop_opened', 'train_shop_open_failed'),
    ('equip_item', 'equip_failed'),
    ('reforge_tool_use', 'use_wrench_detach', 'use_furnace_reforge'),
    ('click_item', 'bench_special_click', 'click_item_failed'),
    ('refresh_shop', 'shop_refreshed', 'shop_refresh_failed'),
    ('buy', 'shop_buy', 'shop_buy_failed', 'shop_buy_ineffective'),
    ('buy_exp', 'buy_exp_failed'),
    ('bench_cleanup_sell', 'unit_sell', 'bench_sell_failed'),
    ('shop_close', 'shop_close_failed', 'shop_close_wait'),
    ('settlement_confirm', 'settlement_confirmed', 'settlement_click_failed'),
    ('strategy_refresh', 'strategy_refreshed', 'strategy_refresh_failed'),
    ('strategy_pick', 'strategy_selected', 'strategy_click_failed', 'strategy_confirm_failed'),
    ('env_refresh', 'env_refreshed', 'env_refresh_failed'),
    ('env_pick', 'env_selected', 'env_click_failed', 'env_confirm_failed'),
    ('combat_started', 'combat_start', 'battle_started', 'combat_click_failed'),
)
def _build_action_alias_map() -> Dict[str, Tuple[str, ...]]:
    groups = [tuple(str(name).strip() for name in group if str(name).strip()) for group in ACTION_ALIAS_GROUPS]
    return {name: group for group in groups for name in group}
ACTION_ALIAS_MAP: Dict[str, Tuple[str, ...]] = _build_action_alias_map()
def action_alias_names(action_type: Any) -> Tuple[str, ...]:
    action = str(action_type or '').strip()
    return ACTION_ALIAS_MAP.get(action, (action,)) if action else ()
def actions_equivalent(action_a: Any, action_b: Any) -> bool:
    return bool(set(action_alias_names(action_a)) & set(action_alias_names(action_b)))
def extract_suppressed_actions(source: Any) -> Set[str]:
    if source is None: return set()
    raw: Any = source
    if not isinstance(source, (set, frozenset, list, tuple)):
        extra = source.get('extra_info', source) if isinstance(source, Mapping) else getattr(source, 'extra_info', None)
        if not isinstance(extra, Mapping): return set()
        raw = extra.get('suppressed_actions')
        if raw is None:
            snapshot = extra.get('progress_watchdog')
            raw = snapshot.get('suppressed_actions') if isinstance(snapshot, Mapping) else None
    if not isinstance(raw, (set, frozenset, list, tuple)): return set()
    return {str(action).strip() for action in raw if str(action).strip()}
def is_action_suppressed(suppressed: Any, action_type: Any) -> bool:
    suppressed_set = {str(a).strip() for a in suppressed if str(a).strip()} if isinstance(suppressed, (set, frozenset)) else extract_suppressed_actions(suppressed)
    target = str(action_type or '').strip()
    if not suppressed_set or not target: return False
    return any(name in suppressed_set for name in action_alias_names(target))
def filter_suppressed_action_names(actions: Iterable[Any], suppressed: Any) -> Tuple[List[str], List[str]]:
    allowed: List[str] = []
    skipped: List[str] = []
    for action in actions or ():
        name = str(action or '').strip()
        if not name: continue
        (skipped if is_action_suppressed(suppressed, name) else allowed).append(name)
    return allowed, skipped
def _norm_text(value: Any) -> str: return ''.join(str(value or '').split())
def _state_key(state_id: Any) -> str: return state_id.value if isinstance(state_id, StateID) else str(state_id or '').strip().lower()
def _resolve_state(state_value: Any) -> Optional[StateID]:
    if isinstance(state_value, StateID): return state_value
    raw = str(state_value or '').strip()
    if not raw: return None
    try: return StateID(raw)
    except ValueError: return None
def _resolve_states(values: Iterable[Any]) -> Set[StateID]: return {sid for sid in (_resolve_state(v) for v in values) if sid is not None}
def _resolve_resolution(resolution: Sequence[int]) -> Tuple[int, int]:
    try: return int(resolution[0]), int(resolution[1])
    except (TypeError, ValueError): return 1920, 1080
def _first_non_none(value: Any, fallback: Any) -> Any: return fallback if value is None else value
def load_unstuck_recovery_keywords() -> Dict[str, Tuple[str, ...]]:
    raw: Any = None
    try:
        from core.season.repository import get_data_repository
        raw = get_data_repository().get_ui_keywords('unstuck_recovery')
    except Exception as exc:
        logger.debug('读取 unstuck_recovery 词典失败: %s', exc)
    if not isinstance(raw, dict): return {}
    return {key: tuple(str(v).strip() for v in raw[key] if str(v).strip()) for key in UNSTUCK_KEYWORD_KEYS if isinstance(raw.get(key), (list, tuple))}
def _first_text(source: Mapping[str, Any], keys: Sequence[str]) -> str:
    for key in keys:
        val = source.get(key)
        if val and str(val).strip(): return str(val).strip()
    return ''
def _detection_text(det: Mapping[str, Any]) -> str:
    if not isinstance(det, Mapping): return ''
    found = _first_text(det, ('ocr_text', 'text', 'raw_text'))
    if found: return found
    ocr_val = det.get('ocr')
    if isinstance(ocr_val, str): return ocr_val.strip()
    if not isinstance(ocr_val, Mapping): return ''
    found = _first_text(ocr_val, ('raw_text', 'text'))
    if found: return found
    tokens = ocr_val.get('tokens')
    if not isinstance(tokens, (list, tuple)): return ''
    return ' '.join(p for p in (str(t.get('text', '')).strip() for t in tokens if isinstance(t, Mapping)) if p).strip()
def _token_text(token: Mapping[str, Any]) -> str: return _first_text(token, ('text', 'raw_text', 'ocr_text')) if isinstance(token, Mapping) else ''
def _token_center(token: Mapping[str, Any]) -> Optional[Tuple[float, float]]:
    if not isinstance(token, Mapping): return None
    center, box = token.get('center'), token.get('box')
    try:
        if isinstance(center, (list, tuple)) and len(center) >= 2: return float(center[0]), float(center[1])
        if isinstance(box, (list, tuple)) and len(box) >= 4: return (float(box[0]) + float(box[2])) / 2.0, (float(box[1]) + float(box[3])) / 2.0
    except (TypeError, ValueError): return None
    return None
def _to_gray(frame: Any) -> Optional[np.ndarray]:
    try: arr = np.asarray(frame)
    except Exception: return None
    if arr.size == 0 or arr.ndim < 2: return None
    if arr.ndim != 3: return np.asarray(arr, dtype=np.float32)
    if arr.shape[2] < 3: return np.asarray(arr[..., 0], dtype=np.float32)
    if _cv2 is not None:
        try: return np.asarray(_cv2.cvtColor(arr, _cv2.COLOR_BGRA2GRAY if arr.shape[2] >= 4 else _cv2.COLOR_BGR2GRAY), dtype=np.float32)
        except Exception: pass
    return arr[..., :3].astype(np.float32).mean(axis=2)
def _extract_thumbnail(frame: Any) -> Optional[np.ndarray]:
    if frame is None: return None
    gray = _to_gray(frame)
    if gray is None: return None
    if _cv2 is not None:
        try: return np.asarray(_cv2.resize(gray, (THUMB_WIDTH, THUMB_HEIGHT), interpolation=_cv2.INTER_AREA), dtype=np.float32)
        except Exception: pass
    h, w = gray.shape[:2]
    if h <= 0 or w <= 0: return None
    ys, xs = np.linspace(0, h - 1, THUMB_HEIGHT).astype(np.int32), np.linspace(0, w - 1, THUMB_WIDTH).astype(np.int32)
    return gray[np.ix_(ys, xs)].astype(np.float32)
@dataclass
class FrameSignature:
    thumb: Optional[np.ndarray] = None
    counts: Tuple[Tuple[str, int], ...] = ()
    has_auto_battle: bool = False
    has_battle_progress: bool = False
    ocr_text: str = ''
    resource_sig: Tuple[Tuple[str, str], ...] = ()
    @property
    def active_battle_hud(self) -> bool: return bool(self.has_auto_battle or self.has_battle_progress)
    def count_map(self) -> Dict[str, int]: return dict(self.counts)
    def same_detection_layout(self, other: Optional['FrameSignature']) -> bool: return other is not None and tuple(self.counts) == tuple(other.counts)
def compute_frame_signature(frame: Any, detections: Optional[Sequence[Mapping[str, Any]]] = None, *, active_battle_keywords: Sequence[str] = (), ocr_text: str = '', ocr_tokens: Optional[Sequence[Mapping[str, Any]]] = None, resource_state: Optional[Mapping[str, Any]] = None) -> FrameSignature:
    counts: Counter = Counter()
    texts: List[str] = []
    res_pairs: List[Tuple[str, str]] = []
    occupancy = {'slot_front': 0, 'slot_bench': 0}
    has_auto = saw_board_slot = False
    for det in detections or ():
        if not isinstance(det, Mapping): continue
        cn = str(det.get('class_name') or '').strip()
        txt = _detection_text(det)
        if txt: texts.append(txt)
        if not cn: continue
        counts[cn] += 1
        if cn == 'btn_auto_battle': has_auto = True
        elif cn in occupancy:
            saw_board_slot = True
            raw_n = str(det.get('name') or det.get('role_name') or '').strip().lower()
            if not (bool(det.get('is_empty', False)) or raw_n in ('empty', '空')): occupancy[cn] += 1
        if txt and cn in _RESOURCE_HUD_CLASSES:
            norm_txt = _norm_text(txt)
            if norm_txt: res_pairs.append((f'det:{cn}', norm_txt))
    if saw_board_slot: res_pairs.append(('board:occ', '%d/%d' % (occupancy['slot_front'], occupancy['slot_bench'])))
    if isinstance(resource_state, Mapping):
        for rk in sorted(resource_state.keys()):
            rv = resource_state.get(rk)
            if rv is None or str(rv).strip() == '': continue
            res_pairs.append((f'state:{rk}', _norm_text(rv)))
    if ocr_text: texts.append(str(ocr_text))
    for token in ocr_tokens or ():
        txt = _token_text(token)
        if txt: texts.append(txt)
    blob = _norm_text(' '.join(texts))
    kws = tuple(_norm_text(k) for k in (active_battle_keywords or ()) if _norm_text(k))
    has_progress = (bool(blob) and any(k in blob for k in kws)) or any(cn in BATTLE_HUD_CLASSES for cn in counts if cn != 'btn_auto_battle')
    if has_auto and (counts.get('slot_shop', 0) >= 2 or counts.get('btn_refresh', 0) >= 1):
        has_auto = False
    return FrameSignature(thumb=_extract_thumbnail(frame), counts=tuple(sorted(counts.items())), has_auto_battle=has_auto, has_battle_progress=bool(has_progress), ocr_text=blob, resource_sig=tuple(sorted(set(res_pairs))))
def compute_frame_mad(previous: Optional[FrameSignature], current: Optional[FrameSignature]) -> float:
    if previous is None or current is None or previous.thumb is None or current.thumb is None: return 0.0
    try: return float(np.mean(np.abs(np.asarray(current.thumb) - np.asarray(previous.thumb))))
    except Exception: return 0.0
@dataclass
class FrameObservation:
    ts: float
    signature: FrameSignature
    frame_mad: float
    is_active_battle: bool
    is_static: bool
    static_duration_s: float = 0.0
@dataclass
class ActionRecord:
    state_id: str
    action_type: str
    target_sig: Any
    ts: float
    pre_thumb: Optional[np.ndarray] = None
    pre_counts: Tuple[Tuple[str, int], ...] = ()
    pre_resource_sig: Tuple[Tuple[str, str], ...] = ()
    post_mad: Optional[float] = None
    counts_changed: Optional[bool] = None
    resource_changed: Optional[bool] = None
    consumed: bool = False
    @property
    def evaluated(self) -> bool: return self.post_mad is not None or self.counts_changed is not None
    @property
    def effective(self) -> bool:
        if self.post_mad is not None and self.post_mad >= POST_ACTION_MAD_THRESHOLD: return True
        if self.counts_changed: return True
        return bool(self.resource_changed and self.action_type in _RESOURCE_PROGRESS_ACTIONS)
def _purge_expired(entries: Dict[Tuple[str, str], float], now: float) -> Dict[Tuple[str, str], float]:
    for key in [k for k, until in entries.items() if until <= now]: entries.pop(key, None)
    return dict(entries)
def _recent_records(records: Iterable[ActionRecord], now: float, window_s: float, *, skip_consumed: bool = False) -> List[ActionRecord]:
    recent = [r for r in records if r.evaluated and (not skip_consumed or not r.consumed) and (now - r.ts) <= window_s]
    recent.sort(key=lambda r: r.ts)
    return recent
def _trailing_ineffective(records: List[ActionRecord]) -> List[ActionRecord]:
    trailing: List[ActionRecord] = []
    for record in reversed(records):
        if record.effective: break
        trailing.append(record)
    return trailing
class _SuppressionBook:
    """Shared (state, action) -> expiry store behind every suppression/quarantine API."""
    def __init__(self, *, suppression_ttl_s: float = SUPPRESSION_TTL_S, quarantine_ttl_s: float = QUARANTINE_TTL_S) -> None:
        self.suppression_ttl_s = float(suppression_ttl_s)
        self.quarantine_ttl_s = float(quarantine_ttl_s)
        self._suppressed: Dict[Tuple[str, str], float] = {}
        self._quarantine: Dict[Tuple[str, str], float] = {}
        self._last_state_key, self._last_round = None, None
        self.trip_count: int = 0
    def _now(self, ts: Optional[float] = None) -> float: return float(ts if ts is not None else time.monotonic())
    def _current_state_key(self, state_key: Any = None) -> Optional[str]: return _state_key(state_key) if state_key is not None else self._last_state_key
    @staticmethod
    def _select_by_state(entries: Mapping[Tuple[str, str], float], current: Optional[str]) -> Set[str]:
        return {action for (skey, action) in entries if current is None or skey == current or skey in _AGNOSTIC_STATE_KEYS}
    def _collect_suppressed(self, now: float) -> Dict[Tuple[str, str], float]: return _purge_expired(self._suppressed, now)
    def _collect_quarantined(self, now: float) -> Dict[Tuple[str, str], float]: return _purge_expired(self._quarantine, now)
    def _expire_quarantine(self, now: float) -> None: self._collect_quarantined(now)
    def _suppress(self, action_type: str, now: float, *, reason: str = '', state_key: Any = None) -> bool:
        action = str(action_type or '').strip()
        if not action: return False
        key = (_state_key(state_key) if state_key is not None else (self._last_state_key or ''), action)
        self._quarantine[key] = now + self.quarantine_ttl_s
        if self._suppressed.get(key, 0.0) > now + 0.05: return False
        self._suppressed[key] = now + self.suppression_ttl_s
        self.trip_count += 1
        logger.debug('动作[%s@%s] 进入熔断抑制 (TTL=%.1fs, reason=%s)', action, key[0] or '-', self.suppression_ttl_s, reason)
        return True
    def is_suppressed(self, action_type: str, ts: Optional[float] = None, *, state_key: Any = None) -> bool:
        now, action = self._now(ts), str(action_type or '').strip()
        current, entries = self._current_state_key(state_key), self._collect_suppressed(now)
        if current is None: return any(name == action for (_skey, name) in entries)
        selected = self._select_by_state(entries, current)
        return action in selected or bool(set(action_alias_names(action)) & selected)
    def get_suppressed_actions(self, ts: Optional[float] = None, *, state_key: Any = None) -> Set[str]:
        return self._select_by_state(self._collect_suppressed(self._now(ts)), self._current_state_key(state_key) if state_key is not None else None)
    def get_quarantined_actions(self, ts: Optional[float] = None, *, state_key: Any = None) -> Set[str]:
        return self._select_by_state(self._collect_quarantined(self._now(ts)), self._current_state_key(state_key) if state_key is not None else None)
    def get_blocked_actions(self, ts: Optional[float] = None, *, state_key: Any = None) -> Set[str]:
        now, current = self._now(ts), self._current_state_key(state_key)
        raw = self._select_by_state(self._collect_suppressed(now), current) | self._select_by_state(self._collect_quarantined(now), current)
        return {alias for action in raw for alias in action_alias_names(action)}
    def is_blocked(self, action_type: str, ts: Optional[float] = None, *, state_key: Any = None) -> bool: return is_action_suppressed(self.get_blocked_actions(ts, state_key=state_key), action_type)
    def is_action_blocked(self, action_type: Any, ts: Optional[float] = None, *, state_key: Any = None) -> bool: return self.is_blocked(str(action_type or ''), ts, state_key=state_key)
    def clear_suppressions(self, reason: str = '', *, clear_quarantine: bool = True) -> None:
        if self._suppressed or (clear_quarantine and self._quarantine): logger.debug('清空动作熔断抑制/隔离集合 (reason=%s, suppressed=%d, quarantine=%d, clear_quarantine=%s)', reason, len(self._suppressed), len(self._quarantine), clear_quarantine)
        self._suppressed.clear()
        if clear_quarantine: self._quarantine.clear()
    def notify_visual_change(self, reason: str = 'frame_change') -> None:
        if self._suppressed: logger.debug('画面变化解除短时抑制集合 (reason=%s)', reason)
        self._suppressed.clear()
    def notify_state_change(self, state_id: Any, ts: Optional[float] = None, *, stable: bool = False) -> None:
        key, prev = _state_key(state_id), self._last_state_key
        self._last_state_key = key
        if prev is None or key == prev: return
        if key != _UNKNOWN_STATE_KEY and prev != _UNKNOWN_STATE_KEY: self.clear_suppressions('state_change', clear_quarantine=bool(stable))
    def notify_round_change(self, round_num: Any) -> None:
        try: value = int(round_num)
        except (TypeError, ValueError): return
        if self._last_round is not None and value != self._last_round: self.clear_suppressions('new_round')
        self._last_round = value
    def reset_book(self) -> None:
        self._suppressed.clear()
        self._quarantine.clear()
        self._last_state_key = self._last_round = None
        self.trip_count = 0
class ActionCircuitBreaker(_SuppressionBook):
    def __init__(self, *, window_s: float = ACTION_BREAKER_WINDOW_S, min_repeats: int = ACTION_BREAKER_MIN_REPEATS, pingpong_window_s: float = PINGPONG_WINDOW_S, pingpong_min_triggers: int = PINGPONG_MIN_TRIGGERS, suppression_ttl_s: float = SUPPRESSION_TTL_S, quarantine_ttl_s: float = QUARANTINE_TTL_S, pingpong_actions: Optional[Sequence[str]] = None, max_history: int = 96) -> None:
        super().__init__(suppression_ttl_s=suppression_ttl_s, quarantine_ttl_s=quarantine_ttl_s)
        self.window_s, self.min_repeats = float(window_s), max(2, int(min_repeats))
        self.pingpong_window_s, self.pingpong_min_triggers = float(pingpong_window_s), max(2, int(pingpong_min_triggers))
        self.pingpong_actions = tuple(pingpong_actions or DEFAULT_PINGPONG_ACTIONS)
        self.max_history = max(8, int(max_history))
        self._history: List[ActionRecord] = []
        self._last_counts: Tuple[Tuple[str, int], ...] = ()
        self._last_resource_sig: Tuple[Tuple[str, str], ...] = ()
    def record_action(self, state_id: Any, action_type: str, target_sig: Any = None, ts: Optional[float] = None, pre_thumb: Optional[np.ndarray] = None, pre_counts: Optional[Tuple[Tuple[str, int], ...]] = None, pre_resource_sig: Optional[Tuple[Tuple[str, str], ...]] = None) -> ActionRecord:
        record = ActionRecord(state_id=_state_key(state_id), action_type=str(action_type or '').strip(), target_sig=target_sig, ts=float(ts if ts is not None else time.monotonic()), pre_thumb=pre_thumb, pre_counts=tuple(pre_counts) if pre_counts is not None else tuple(self._last_counts), pre_resource_sig=tuple(pre_resource_sig) if pre_resource_sig is not None else tuple(self._last_resource_sig))
        self._history.append(record)
        self._trim_history()
        return record
    def update_frame(self, signature: FrameSignature, ts: Optional[float] = None) -> int:
        now = float(ts if ts is not None else time.monotonic())
        for record in self._history:
            if record.post_mad is not None or record.consumed: continue
            if record.ts >= now - 1e-9: continue
            if record.pre_thumb is not None and signature.thumb is not None:
                try: record.post_mad = float(np.mean(np.abs(np.asarray(signature.thumb) - np.asarray(record.pre_thumb))))
                except Exception: record.post_mad = 0.0
            record.counts_changed = tuple(record.pre_counts) != tuple(signature.counts)
            if record.pre_resource_sig and signature.resource_sig: record.resource_changed = tuple(record.pre_resource_sig) != tuple(signature.resource_sig)
            else: record.resource_changed = False
        self._last_counts, self._last_resource_sig = tuple(signature.counts), tuple(signature.resource_sig)
        return self._detect_breakers(now)
    def _trim_history(self) -> None:
        if len(self._history) > self.max_history: self._history = self._history[len(self._history) - self.max_history:]
    def _group_history(self) -> Dict[Tuple[str, str], List[ActionRecord]]:
        grouped: Dict[Tuple[str, str], List[ActionRecord]] = defaultdict(list)
        for record in self._history:
            if record.action_type: grouped[(record.state_id, record.action_type)].append(record)
        return grouped
    def _detect_breakers(self, now: float) -> int:
        trips = 0
        for _key, records in self._group_history().items():
            recent = _recent_records(records, now, self.window_s, skip_consumed=True)
            if len(recent) < self.min_repeats: continue
            trailing = _trailing_ineffective(recent)
            if len(trailing) < self.min_repeats: continue
            target = trailing[0]
            if self._suppress(target.action_type, now, reason='repeated_ineffective', state_key=target.state_id):
                trips += 1
                logger.info('动作熔断：状态[%s] 动作[%s] 在 %.0fs 内连续 %d 次画面无实质变化，短时抑制 %.0fs 并顺延下一顺位', target.state_id, target.action_type, self.window_s, len(trailing), self.suppression_ttl_s)
            for record in trailing: record.consumed = True
        return trips + self._detect_pingpong(now)
    def _detect_pingpong(self, now: float) -> int:
        candidates = [r for r in self._history if r.action_type in self.pingpong_actions]
        recent = _recent_records(candidates, now, self.pingpong_window_s, skip_consumed=True)
        if len(recent) < self.pingpong_min_triggers: return 0
        run: List[ActionRecord] = [recent[-1]]
        for record in reversed(recent[:-1]):
            if record.target_sig == run[-1].target_sig: break
            run.append(record)
        if len(run) < self.pingpong_min_triggers or len({r.target_sig for r in run}) < 2: return 0
        trips = 0
        for record in run:
            if self._suppress(record.action_type, now, reason='pingpong_loop', state_key=record.state_id): trips += 1
            record.consumed = True
        if trips: logger.info('动作熔断：A<->B 乒乓循环 %s 在 %.0fs 内来回 %d 次，已抑制相关动作 %.0fs 以打破死循环', [r.action_type for r in run], self.pingpong_window_s, len(run), self.suppression_ttl_s)
        return trips
    def idle_streak(self, ts: Optional[float] = None) -> int:
        now = self._now(ts)
        return max((len(_trailing_ineffective(_recent_records(records, now, self.window_s))) for records in self._group_history().values()), default=0)
    def has_repeated_ineffective_actions(self, ts: Optional[float] = None) -> bool: return self.idle_streak(ts) >= self.min_repeats
    def reset(self) -> None:
        self._history.clear()
        self.reset_book()
        self._last_counts = self._last_resource_sig = ()
@dataclass
class UnstuckPlan:
    level: int
    action: str
    reason: str
    target: Dict[str, Any] = field(default_factory=dict)
    cooldown_s: float = 0.0
    def to_dict(self) -> Dict[str, Any]: return {'level': self.level, 'action': self.action, 'reason': self.reason, 'target': dict(self.target), 'cooldown_s': self.cooldown_s}
def _keyword_tuple(values: Optional[Iterable[str]]) -> Tuple[str, ...]: return tuple(dict.fromkeys(clean for clean in (_norm_text(v) for v in values or ()) if clean))
def find_safe_advance_target(detections: Optional[Sequence[Mapping[str, Any]]], ocr_tokens: Optional[Sequence[Mapping[str, Any]]], resolution: Sequence[int], safe_keywords: Sequence[str], forbidden_keywords: Sequence[str], active_battle_keywords: Sequence[str] = ()) -> Optional[Dict[str, Any]]:
    safe = _keyword_tuple(safe_keywords)
    if not safe: return None
    forbidden = _keyword_tuple(list(forbidden_keywords) + list(active_battle_keywords))
    def _allowed(text: str) -> bool:
        clean = _norm_text(text)
        if not clean or any(word in clean for word in forbidden): return False
        return any(word in clean for word in safe)
    for det in detections or ():
        if not isinstance(det, Mapping) or str(det.get('class_name') or '') not in CONFIRM_CLASSES: continue
        text = _detection_text(det)
        if not _allowed(text): continue
        return {'kind': 'detection', 'class_name': str(det.get('class_name') or ''), 'box': list(det.get('box') or []), 'center': det.get('center'), 'text': text}
    width, height = (float(resolution[0]) if resolution and float(resolution[0]) > 0 else 1920.0), (float(resolution[1]) if len(resolution) > 1 and float(resolution[1]) > 0 else 1080.0)
    for token in ocr_tokens or ():
        if not isinstance(token, Mapping): continue
        center = _token_center(token)
        if center is None: continue
        cx, cy = center
        if not (ADVANCE_BAND_X[0] * width <= cx <= ADVANCE_BAND_X[1] * width): continue
        if not (ADVANCE_BAND_Y[0] * height <= cy <= ADVANCE_BAND_Y[1] * height): continue
        text = _token_text(token)
        if not _allowed(text): continue
        return {'kind': 'ocr_token', 'box': list(token.get('box') or []), 'center': (cx, cy), 'text': text}
    return None
def _apply_state_switch(planner: 'ProgressiveUnstuckPlanner', state_id: Any) -> None:
    sid = _resolve_state(state_id)
    if sid is None or sid == planner._last_state_id: return
    if sid != StateID.UNKNOWN: planner.reset_ladder()
    planner._last_state_id = sid
class ProgressiveUnstuckPlanner:
    def __init__(self) -> None:
        self._static_since_ts: Optional[float] = None
        self._last_frame_static: bool = False
        self._level_fired: Dict[int, float] = {}
        self._cooldown_until: float = 0.0
        self._last_state_id, self.last_level = None, 0
        self._frame_window: 'deque[bool]' = deque(maxlen=STAGNATION_WINDOW_FRAMES)
        self._last_active_battle: bool = False
    def notify_frame(self, ts: float, frame_mad: float, is_active_battle: bool, state_id: Any = None) -> None:
        self._last_active_battle = bool(is_active_battle)
        if is_active_battle or frame_mad >= SIGNIFICANT_CHANGE_MAD_THRESHOLD: return self.reset_ladder()
        self._frame_window.append(bool(frame_mad < STATIC_MAD_THRESHOLD))
        static_samples = sum(1 for flag in self._frame_window if flag)
        window = len(self._frame_window)
        stagnant = bool(static_samples >= STAGNATION_MIN_STATIC_SAMPLES) and (window < 3 or static_samples * 2 >= window)
        if stagnant:
            if self._static_since_ts is None: self._static_since_ts = float(ts)
            self._last_frame_static = True
        else:
            self._static_since_ts = None
            self._last_frame_static = False
        _apply_state_switch(self, state_id)
    def notify_state(self, state_id: Any) -> None: _apply_state_switch(self, state_id)
    def static_duration_s(self, ts: Optional[float] = None) -> float:
        if self._static_since_ts is None: return 0.0
        return max(0.0, float(ts if ts is not None else time.monotonic()) - self._static_since_ts)
    def reset_ladder(self) -> None:
        self._static_since_ts = None
        self._last_frame_static = False
        self._frame_window.clear()
        self._level_fired.clear()
        self.last_level = 0
    def reset(self) -> None:
        self.reset_ladder()
        self._last_state_id, self._cooldown_until = None, 0.0
    def _fire(self, level: int, now: float, action: str, reason: str, target: Dict[str, Any], cooldown_s: float = 0.0) -> UnstuckPlan:
        self._level_fired[level] = now
        self.last_level = level
        return UnstuckPlan(level=level, action=action, reason=reason, target=target, cooldown_s=cooldown_s)
    def plan(self, ts: Optional[float] = None, *, state_id: Any = None, detections: Optional[Sequence[Mapping[str, Any]]] = None, ocr_tokens: Optional[Sequence[Mapping[str, Any]]] = None, resolution: Sequence[int] = (1920, 1080), breakdowns: Optional[Mapping[str, Any]] = None, available_states: Optional[Iterable[Any]] = None, safe_keywords: Sequence[str] = (), forbidden_keywords: Sequence[str] = (), active_battle_keywords: Sequence[str] = (), allow_soft_fallback: bool = True, allow_non_unknown: bool = False, enable_esc_fallback: bool = True) -> Optional[UnstuckPlan]:
        now = float(ts if ts is not None else time.monotonic())
        if now < self._cooldown_until: return None
        if not self._last_frame_static: return None
        sid = _resolve_state(state_id) or StateID.UNKNOWN
        if sid in (StateID.LOBBY, StateID.SETTLEMENT): return None
        if sid != StateID.UNKNOWN and not allow_non_unknown: return None
        duration = self.static_duration_s(now)
        if duration < UNSTUCK_L1_DELAY_S: return None
        if 1 not in self._level_fired:
            target = find_safe_advance_target(detections, ocr_tokens, resolution, safe_keywords, forbidden_keywords, active_battle_keywords)
            if target is not None:
                text = str(target.get('text') or '')
                return self._fire(1, now, 'scan_safe_button', '[unstuck_L1] 静止 %.1fs 且检出安全推进按钮[%s]，执行一次安全点击收拢遮罩' % (duration, text), {'kind': 'safe_button', 'target': target, 'text': text})
        if 2 not in self._level_fired and duration >= UNSTUCK_L2_DELAY_S and allow_soft_fallback:
            picked = self._pick_soft_state(breakdowns, available_states, allow_combat=not self._last_active_battle)
            if picked is not None:
                soft_sid, conf = picked
                return self._fire(2, now, 'soft_state_fallback', '[unstuck_L2] 静止 %.1fs，软阈值状态[%s]置信度 %.2f 落入 [0.32, 0.50)，宽容放行执行一次' % (duration, soft_sid.value, conf), {'kind': 'soft_state', 'state': soft_sid.value, 'confidence': conf})
        if 3 not in self._level_fired and duration >= UNSTUCK_L3_DELAY_S:
            return self._fire(3, now, 'click_safe_blank', '[unstuck_L3] 静止 %.1fs，点击安全空白点 (0.08W,0.88H) 收起未知遮罩' % duration, {'kind': 'safe_blank', 'ratio': SAFE_BLANK_PRIMARY, 'fallback_ratio': SAFE_BLANK_SECONDARY, 'priority': 'bottom_left'})
        if 4 not in self._level_fired and duration >= UNSTUCK_L4_DELAY_S:
            allow_blank_click = bool(enable_esc_fallback and 3 not in self._level_fired)
            self._cooldown_until = now + UNSTUCK_COOLDOWN_S
            return self._fire(4, now, 'save_diagnostic_and_cooldown', '[unstuck_L4] 已连续静止 %.1fs，记录诊断并冷却 %.0fs（非大厅/非结算，最多一次安全空白点）' % (duration, UNSTUCK_COOLDOWN_S), {'kind': 'diagnostic', 'allow_blank_click': allow_blank_click, 'ratio': SAFE_BLANK_SECONDARY}, cooldown_s=UNSTUCK_COOLDOWN_S)
        return None
    @staticmethod
    def _pick_soft_state(breakdowns: Optional[Mapping[str, Any]], available_states: Optional[Iterable[Any]] = None, *, allow_combat: bool = True) -> Optional[Tuple[StateID, float]]:
        if not breakdowns: return None
        available: Optional[Set[StateID]] = None
        if available_states is not None:
            available = _resolve_states(available_states)
            if not available: return None
        best: Optional[Tuple[StateID, float]] = None
        for key, info in breakdowns.items():
            sid = _resolve_state(key)
            if sid is None or sid in _SOFT_STATE_DENYLIST: continue
            if sid == StateID.COMBAT and not allow_combat: continue
            if available is not None and sid not in available: continue
            try: conf = float(info.get('confidence', 0.0) or 0.0) if isinstance(info, Mapping) else float(info)
            except (TypeError, ValueError): continue
            if SOFT_CONFIDENCE_MIN <= conf < SOFT_CONFIDENCE_MAX and (best is None or conf > best[1]): best = (sid, conf)
        return best
class ActionProgressWatchdog:
    def __init__(self, *, ui_keywords: Optional[Mapping[str, Any]] = None, clock: Any = None, breaker: Optional[ActionCircuitBreaker] = None, planner: Optional[ProgressiveUnstuckPlanner] = None, enable_esc_fallback: bool = True) -> None:
        self._explicit_keywords = dict(ui_keywords) if isinstance(ui_keywords, Mapping) else None
        self._loaded_keywords: Optional[Dict[str, Tuple[str, ...]]] = None
        self.clock = clock or time.monotonic
        self.breaker = breaker or ActionCircuitBreaker()
        self.planner = planner or ProgressiveUnstuckPlanner()
        self.enable_esc_fallback = bool(enable_esc_fallback)
        self.last_signature: Optional[FrameSignature] = None
        self.last_observation: Optional[FrameObservation] = None
        self.last_mad, self.last_breakdowns = 0.0, {}
        self.available_states: Set[StateID] = set()
        self.last_detections, self.last_ocr_tokens, self.last_resolution = [], [], (1920, 1080)
        self.last_state_id, self.last_plan = StateID.UNKNOWN, None
    @property
    def keywords(self) -> Dict[str, Tuple[str, ...]]:
        if self._explicit_keywords is None:
            if self._loaded_keywords is None: self._loaded_keywords = load_unstuck_recovery_keywords()
            source = self._loaded_keywords
        else: source = self._explicit_keywords
        return {key: _keyword_tuple(source.get(key) or ()) for key in UNSTUCK_KEYWORD_KEYS}
    def _now(self, ts: Optional[float] = None) -> float: return float(ts if ts is not None else self.clock())
    def record_frame(self, frame: Any, detections: Optional[Sequence[Mapping[str, Any]]] = None, ts: Optional[float] = None, *, state_id: Any = None, round_num: Any = None, ocr_tokens: Optional[Sequence[Mapping[str, Any]]] = None, resolution: Optional[Sequence[int]] = None, arbiter_breakdowns: Optional[Mapping[str, Any]] = None, available_states: Optional[Iterable[Any]] = None, active_battle_keywords: Optional[Sequence[str]] = None, ocr_text: str = '', resource_state: Optional[Mapping[str, Any]] = None) -> FrameObservation:
        now, kws = self._now(ts), self.keywords
        active_kws = tuple(active_battle_keywords) if active_battle_keywords is not None else kws['active_battle_keywords']
        signature = compute_frame_signature(frame, detections, active_battle_keywords=active_kws, ocr_text=ocr_text, ocr_tokens=ocr_tokens, resource_state=resource_state)
        mad = compute_frame_mad(self.last_signature, signature)
        active_battle = bool(signature.active_battle_hud or mad >= ACTIVE_BATTLE_MAD_THRESHOLD)
        is_static = (not active_battle) and mad < STATIC_MAD_THRESHOLD
        if mad >= SIGNIFICANT_CHANGE_MAD_THRESHOLD: self.breaker.notify_visual_change('frame_change')
        self.breaker.update_frame(signature, now)
        if state_id is not None:
            self.breaker.notify_state_change(state_id, now)
            self.last_state_id = _resolve_state(state_id) or self.last_state_id
        if round_num is not None: self.breaker.notify_round_change(round_num)
        self.planner.notify_frame(now, mad, active_battle, state_id)
        self.last_signature, self.last_mad = signature, mad
        if detections is not None: self.last_detections = list(detections)
        if ocr_tokens is not None: self.last_ocr_tokens = list(ocr_tokens)
        if resolution is not None and len(resolution) >= 2: self.last_resolution = _resolve_resolution(resolution)
        if isinstance(arbiter_breakdowns, Mapping): self.last_breakdowns = dict(arbiter_breakdowns)
        if available_states is not None: self.available_states = _resolve_states(available_states)
        observation = FrameObservation(ts=now, signature=signature, frame_mad=mad, is_active_battle=active_battle, is_static=is_static, static_duration_s=self.planner.static_duration_s(now))
        self.last_observation = observation
        return observation
    def observe(self, ctx: Any, action_result: Any = None, *, ts: Optional[float] = None, state_id: Any = None, round_num: Any = None, arbiter_breakdowns: Optional[Mapping[str, Any]] = None, available_states: Optional[Iterable[Any]] = None) -> FrameObservation:
        observation = self.record_frame(getattr(ctx, 'frame', None), getattr(ctx, 'detections', None) or [], ts=ts, state_id=state_id, round_num=round_num, ocr_tokens=getattr(ctx, 'ocr_tokens', None) or [], resolution=getattr(ctx, 'resolution', None), arbiter_breakdowns=arbiter_breakdowns, available_states=available_states, ocr_text=str(getattr(ctx, 'all_ocr_text', '') or ''))
        action_type = self._action_type(action_result)
        if action_type and action_type not in ('idle', 'none'): self.record_action(state_id, action_type, target_sig=self._target_signature(action_result, action_type), ts=ts)
        return observation
    @staticmethod
    def _action_type(action_result: Any) -> str:
        if isinstance(action_result, Mapping): return str(action_result.get('action_type') or action_result.get('type') or '')
        if action_result is None: return ''
        return str(getattr(action_result, 'action_type', '') or '')
    @staticmethod
    def _target_signature(action_result: Any, action_type: str) -> str:
        is_map = isinstance(action_result, Mapping)
        for key in ('target_key', 'role_name', 'item_name', 'slot_id'):
            val = action_result.get(key) if is_map else getattr(action_result, key, None)
            if val is not None and str(val).strip(): return str(val).strip()
        if is_map: return str(action_result.get('message') or action_result.get('reason') or action_type)
        return str(getattr(action_result, 'message', '') or action_type)
    def record_action(self, state_id: Any, action_type: str, target_sig: Any = None, ts: Optional[float] = None, pre_thumb: Optional[np.ndarray] = None, pre_counts: Optional[Tuple[Tuple[str, int], ...]] = None, pre_resource_sig: Optional[Tuple[Tuple[str, str], ...]] = None) -> ActionRecord:
        last = self.last_signature
        if last is not None:
            pre_thumb = last.thumb if pre_thumb is None else pre_thumb
            pre_counts = last.counts if pre_counts is None else pre_counts
            pre_resource_sig = last.resource_sig if pre_resource_sig is None else pre_resource_sig
        return self.breaker.record_action(state_id, action_type, target_sig=target_sig, ts=self._now(ts), pre_thumb=pre_thumb, pre_counts=pre_counts, pre_resource_sig=pre_resource_sig)
    def notify_state(self, state_id: Any) -> None:
        self.breaker.notify_state_change(state_id)
        self._track_state(state_id)
    def notify_state_change(self, state_id: Any, ts: Optional[float] = None, *, stable: bool = False) -> None:
        self.breaker.notify_state_change(state_id, self._now(ts), stable=stable)
        self._track_state(state_id)
    def _track_state(self, state_id: Any) -> None:
        sid = _resolve_state(state_id)
        if sid is None: return
        self.last_state_id = sid
        self.planner.notify_state(sid)
    def notify_round(self, round_num: Any) -> None: self.breaker.notify_round_change(round_num)
    def notify_round_change(self, round_num: Any) -> None: self.breaker.notify_round_change(round_num)
    def notify_visual_change(self, reason: str = 'frame_change') -> None: self.breaker.notify_visual_change(reason)
    def clear_suppressions(self, reason: str = '', *, clear_quarantine: bool = True) -> None: self.breaker.clear_suppressions(reason, clear_quarantine=clear_quarantine)
    def is_suppressed(self, action_type: Any, ts: Optional[float] = None, *, state_key: Any = None) -> bool: return self.breaker.is_suppressed(str(action_type or ''), self._now(ts), state_key=state_key)
    def is_blocked(self, action_type: Any, ts: Optional[float] = None, *, state_key: Any = None) -> bool: return self.breaker.is_blocked(str(action_type or ''), self._now(ts), state_key=state_key)
    def is_action_blocked(self, action_type: Any, ts: Optional[float] = None, *, state_key: Any = None) -> bool: return self.breaker.is_action_blocked(str(action_type or ''), self._now(ts), state_key=state_key)
    def get_suppressed_actions(self, ts: Optional[float] = None, *, state_key: Any = None) -> Set[str]: return self.breaker.get_suppressed_actions(self._now(ts), state_key=state_key)
    def get_quarantined_actions(self, ts: Optional[float] = None, *, state_key: Any = None) -> Set[str]: return self.breaker.get_quarantined_actions(self._now(ts), state_key=state_key)
    def get_blocked_actions(self, ts: Optional[float] = None, *, state_key: Any = None) -> Set[str]: return self.breaker.get_blocked_actions(self._now(ts), state_key=state_key)
    def plan_unstuck(self, ts: Optional[float] = None, *, state_id: Any = None, detections: Optional[Sequence[Mapping[str, Any]]] = None, ocr_tokens: Optional[Sequence[Mapping[str, Any]]] = None, resolution: Optional[Sequence[int]] = None, breakdowns: Optional[Mapping[str, Any]] = None, available_states: Optional[Iterable[Any]] = None, enable_esc_fallback: Optional[bool] = None) -> Optional[UnstuckPlan]:
        now, observation, signature = self._now(ts), self.last_observation, self.last_signature
        if observation is not None and observation.is_active_battle: return None
        if signature is not None and signature.active_battle_hud: return None
        sid, kws = ((_resolve_state(state_id) if state_id is not None else None) or self.last_state_id), self.keywords
        plan = self.planner.plan(now, state_id=sid, detections=_first_non_none(detections, self.last_detections), ocr_tokens=_first_non_none(ocr_tokens, self.last_ocr_tokens), resolution=_first_non_none(resolution, self.last_resolution), breakdowns=_first_non_none(breakdowns, self.last_breakdowns), available_states=_first_non_none(available_states, self.available_states), safe_keywords=kws['safe_advance_keywords'], forbidden_keywords=kws['forbidden_click_keywords'], active_battle_keywords=kws['active_battle_keywords'], allow_soft_fallback=True, allow_non_unknown=self.breaker.has_repeated_ineffective_actions(now), enable_esc_fallback=self.enable_esc_fallback if enable_esc_fallback is None else bool(enable_esc_fallback))
        if plan is not None: self.last_plan = plan
        return plan
    def reset(self) -> None:
        self.breaker.reset()
        self.planner.reset()
        self.last_signature = self.last_observation = None
        self.last_mad, self.last_breakdowns = 0.0, {}
        self.available_states, self.last_detections, self.last_ocr_tokens = set(), [], []
        self.last_resolution, self.last_state_id, self.last_plan = (1920, 1080), StateID.UNKNOWN, None
__all__ = [
    'THUMB_WIDTH', 'THUMB_HEIGHT', 'ACTIVE_BATTLE_MAD_THRESHOLD', 'STATIC_MAD_THRESHOLD', 'POST_ACTION_MAD_THRESHOLD',
    'SIGNIFICANT_CHANGE_MAD_THRESHOLD', 'ACTION_BREAKER_WINDOW_S', 'ACTION_BREAKER_MIN_REPEATS', 'PINGPONG_WINDOW_S',
    'SUPPRESSION_TTL_S', 'QUARANTINE_TTL_S', 'UNSTUCK_L1_DELAY_S', 'UNSTUCK_L2_DELAY_S', 'UNSTUCK_L3_DELAY_S',
    'UNSTUCK_L4_DELAY_S', 'SOFT_CONFIDENCE_MIN', 'SOFT_CONFIDENCE_MAX', 'FrameSignature', 'FrameObservation', 'ActionRecord',
    'ActionCircuitBreaker', 'UnstuckPlan', 'ProgressiveUnstuckPlanner', 'ActionProgressWatchdog',
    'load_unstuck_recovery_keywords', 'compute_frame_signature', 'compute_frame_mad', 'find_safe_advance_target',
    'ACTION_ALIAS_GROUPS', 'ACTION_ALIAS_MAP', 'action_alias_names', 'actions_equivalent', 'extract_suppressed_actions',
    'is_action_suppressed', 'filter_suppressed_action_names',
]