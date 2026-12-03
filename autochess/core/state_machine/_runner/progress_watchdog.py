# -*- coding: utf-8 -*-
'''
core/state_machine/_runner/progress_watchdog.py - 折中弹性调度核心：动作熔断跳过 + 帧进度指纹 +
渐进式安全脱困规划 + 软一致性放行查询支撑。

设计约束：
1. 纯可测：不直接依赖真实键鼠；时间戳、帧与检测框全部可注入，便于单测；
2. 零业务文案硬编码：安全推进词 / 禁止点击词 / 战斗活跃词全部从 data/ui_keywords.yaml 的
   unstuck_recovery 节点只读加载；
3. 安全优先：只有真静止（frame_mad < 3.5）且非战斗活跃动画时才允许推进脱困阶梯；
4. 绝不疯狂乱点：每一级至多触发一次，Level 4 只做诊断 + 15s 冷却；
5. 归一化比例坐标：Level 3 安全空白点使用 (0.08W, 0.88H) / (0.50W, 0.86H)，兼容 1080p/2K/4K。
'''
from __future__ import annotations

import logging
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from core.state_machine.base import StateID

try:  # cv2 仅用于 16x9 极低开销灰度缩略，缺失时自动回退 numpy 抽样
    import cv2 as _cv2
except Exception:  # pragma: no cover - 环境缺 cv2 时仍可运行
    _cv2 = None


logger = logging.getLogger('CurrencyWarRunner.ProgressWatchdog')

# 帧进度指纹与阈值
THUMB_WIDTH = 16
THUMB_HEIGHT = 9
ACTIVE_BATTLE_MAD_THRESHOLD = 6.0
STATIC_MAD_THRESHOLD = 3.5
POST_ACTION_MAD_THRESHOLD = 4.5
SIGNIFICANT_CHANGE_MAD_THRESHOLD = 6.5

# 动作级熔断器
ACTION_BREAKER_WINDOW_S = 15.0
ACTION_BREAKER_MIN_REPEATS = 3
PINGPONG_WINDOW_S = 18.0
PINGPONG_MIN_TRIGGERS = 3
SUPPRESSION_TTL_S = 15.0
# 动作隔离期（quarantine）：动作级熔断判定的「强信号」置信窗口。
# 与短时抑制不同，隔离期内即使画面出现刷新/动画造成的显著变化也不解除（只由状态切换/回合切换/新对局清除），
# 从而避免「刷新 -> 画面变化 -> 抑制被清 -> 再刷新」的 22 连刷死循环。
QUARANTINE_TTL_S = 15.0

# 渐进式脱困阶梯
UNSTUCK_L1_DELAY_S = 6.0
UNSTUCK_L2_DELAY_S = 10.0
UNSTUCK_L3_DELAY_S = 14.0
UNSTUCK_L4_DELAY_S = 20.0
UNSTUCK_COOLDOWN_S = 15.0

# 软一致性放行区间（低于硬阈值 0.50，高于噪声 0.32）
SOFT_CONFIDENCE_MIN = 0.32
SOFT_CONFIDENCE_MAX = 0.50

# 归一化区域（全部为 16:9 比例，天然兼容 1080p / 2K / 4K）
ADVANCE_BAND_X = (0.35, 0.65)
ADVANCE_BAND_Y = (0.78, 0.95)
SAFE_BLANK_PRIMARY = (0.08, 0.88)
SAFE_BLANK_SECONDARY = (0.50, 0.86)

CONFIRM_CLASSES = ('btn_battle', 'btn_confirm')
BATTLE_HUD_CLASSES = ('btn_auto_battle', 'battle_progress', 'combat_progress', 'total_damage', 'damage_panel')
DEFAULT_PINGPONG_ACTIONS = ('unit_row_adjust', 'unit_row_swap', 'unit_replacement')

# ----------------------------------------------------------------------
# 动作名统一映射（SSOT）
#
# 看门狗记录的是「执行器真实动作名」（如 shop_refreshed / shop_buy / settlement_confirmed），
# 而商店/结算等节点的计划动作名是「规则层计划名」（如 refresh_shop / buy / settlement_confirm）。
# 二者必须在同一处统一映射，否则抑制集合永远无法被节点消费（实测曾连刷 22 次店）。
# 每个元组是同一语义动作的全部别名，首项为规范名。
# ----------------------------------------------------------------------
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
    alias_map: Dict[str, Tuple[str, ...]] = {}
    for group in ACTION_ALIAS_GROUPS:
        cleaned = tuple(str(name).strip() for name in group if str(name).strip())
        if not cleaned:
            continue
        for name in cleaned:
            alias_map[name] = cleaned
    return alias_map


ACTION_ALIAS_MAP: Dict[str, Tuple[str, ...]] = _build_action_alias_map()


def action_alias_names(action_type: Any) -> Tuple[str, ...]:
    """返回某动作的全部等价动作名（含自身）；未知动作仅返回自身。"""
    action = str(action_type or '').strip()
    if not action:
        return ()
    return ACTION_ALIAS_MAP.get(action, (action,))


def actions_equivalent(action_a: Any, action_b: Any) -> bool:
    """判断计划名与执行器动作名是否属于同一语义动作。"""
    names_a = set(action_alias_names(action_a))
    if not names_a:
        return False
    return bool(names_a & set(action_alias_names(action_b)))


def extract_suppressed_actions(source: Any) -> Set[str]:
    """从 PerceptionContext / ctx.extra_info / 快照字典 / 集合中统一提取熔断抑制动作集合。"""
    raw: Any = None
    if source is None:
        return set()
    if isinstance(source, (set, frozenset, list, tuple)):
        raw = source
    else:
        extra = None
        if isinstance(source, Mapping):
            extra = source.get('extra_info') if 'extra_info' in source else source
        else:
            extra = getattr(source, 'extra_info', None)
        if not isinstance(extra, Mapping):
            return set()
        raw = extra.get('suppressed_actions')
        if raw is None:
            watchdog_snapshot = extra.get('progress_watchdog')
            if isinstance(watchdog_snapshot, Mapping):
                raw = watchdog_snapshot.get('suppressed_actions')
    if not isinstance(raw, (set, frozenset, list, tuple)):
        return set()
    return {str(action).strip() for action in raw if str(action).strip()}


def is_action_suppressed(suppressed: Any, action_type: Any) -> bool:
    """判断计划动作是否被看门狗熔断（自动兼容规则计划名与执行器动作名）。"""
    suppressed_set: Set[str]
    if isinstance(suppressed, (set, frozenset)):
        suppressed_set = {str(a).strip() for a in suppressed if str(a).strip()}
    else:
        suppressed_set = extract_suppressed_actions(suppressed)
    if not suppressed_set:
        return False
    target = str(action_type or '').strip()
    if not target:
        return False
    for name in action_alias_names(target):
        if name in suppressed_set:
            return True
    return False


def filter_suppressed_action_names(
    actions: Iterable[Any],
    suppressed: Any,
) -> Tuple[List[str], List[str]]:
    """拆分动作名为 (可执行, 被熔断跳过) 两组，供节点计划过滤使用。"""
    allowed: List[str] = []
    skipped: List[str] = []
    for action in actions or ():
        name = str(action or '').strip()
        if not name:
            continue
        if is_action_suppressed(suppressed, name):
            skipped.append(name)
        else:
            allowed.append(name)
    return allowed, skipped

UNSTUCK_KEYWORD_KEYS = ('safe_advance_keywords', 'forbidden_click_keywords', 'active_battle_keywords')


def _norm_text(value: Any) -> str:
    '''去除所有空白，便于中文 OCR 文案的稳定包含匹配。'''
    return ''.join(str(value or '').split())


def _state_key(state_id: Any) -> str:
    if isinstance(state_id, StateID):
        return state_id.value
    return str(state_id or '').strip().lower()


def _resolve_state(state_value: Any) -> Optional[StateID]:
    if isinstance(state_value, StateID):
        return state_value
    raw = str(state_value or '').strip()
    if not raw:
        return None
    try:
        return StateID(raw)
    except ValueError:
        return None


def load_unstuck_recovery_keywords() -> Dict[str, Tuple[str, ...]]:
    '''从 data/ui_keywords.yaml 的 unstuck_recovery 节点只读加载 SSOT 词典。'''
    raw: Any = None
    try:
        from core.season.repository import get_data_repository

        raw = get_data_repository().get_ui_keywords('unstuck_recovery')
    except Exception as exc:  # pragma: no cover - 数据仓储不可用时安全降级
        logger.debug('读取 unstuck_recovery 词典失败: %s', exc)
        raw = None
    out: Dict[str, Tuple[str, ...]] = {}
    if isinstance(raw, dict):
        for key in UNSTUCK_KEYWORD_KEYS:
            vals = raw.get(key)
            if isinstance(vals, (list, tuple)):
                out[key] = tuple(str(v).strip() for v in vals if str(v).strip())
    return out


def _detection_text(det: Mapping[str, Any]) -> str:
    '''只读取检测结果中已缓存的 OCR 文案，绝不在本模块触发真实 OCR 引擎。'''
    if not isinstance(det, Mapping):
        return ''
    for key in ('ocr_text', 'text', 'raw_text'):
        val = det.get(key)
        if val and str(val).strip():
            return str(val).strip()
    ocr_val = det.get('ocr')
    if isinstance(ocr_val, Mapping):
        raw = ocr_val.get('raw_text') or ocr_val.get('text')
        if raw and str(raw).strip():
            return str(raw).strip()
        tokens = ocr_val.get('tokens')
        if isinstance(tokens, (list, tuple)):
            parts = [str(t.get('text', '')).strip() for t in tokens if isinstance(t, Mapping)]
            joined = ' '.join(p for p in parts if p)
            if joined.strip():
                return joined.strip()
    elif isinstance(ocr_val, str) and ocr_val.strip():
        return ocr_val.strip()
    return ''


def _token_text(token: Mapping[str, Any]) -> str:
    if not isinstance(token, Mapping):
        return ''
    for key in ('text', 'raw_text', 'ocr_text'):
        val = token.get(key)
        if val and str(val).strip():
            return str(val).strip()
    return ''


def _token_center(token: Mapping[str, Any]) -> Optional[Tuple[float, float]]:
    if not isinstance(token, Mapping):
        return None
    center = token.get('center')
    if isinstance(center, (list, tuple)) and len(center) >= 2:
        try:
            return float(center[0]), float(center[1])
        except (TypeError, ValueError):
            return None
    box = token.get('box')
    if isinstance(box, (list, tuple)) and len(box) >= 4:
        try:
            return (float(box[0]) + float(box[2])) / 2.0, (float(box[1]) + float(box[3])) / 2.0
        except (TypeError, ValueError):
            return None
    return None


def _extract_thumbnail(frame: Any) -> Optional[np.ndarray]:
    '''提取 16x9 灰度缩略图（单帧约 0.05ms），用于跨帧 MAD 进度指纹。'''
    if frame is None:
        return None
    try:
        arr = np.asarray(frame)
    except Exception:
        return None
    if arr.size == 0 or arr.ndim < 2:
        return None
    if arr.ndim == 3:
        if arr.shape[2] >= 3:
            if _cv2 is not None:
                try:
                    code = _cv2.COLOR_BGRA2GRAY if arr.shape[2] >= 4 else _cv2.COLOR_BGR2GRAY
                    gray = _cv2.cvtColor(arr, code)
                except Exception:
                    gray = arr[..., :3].astype(np.float32).mean(axis=2)
            else:
                gray = arr[..., :3].astype(np.float32).mean(axis=2)
        else:
            gray = arr[..., 0]
    else:
        gray = arr
    gray = np.asarray(gray, dtype=np.float32)
    try:
        if _cv2 is not None:
            return np.asarray(
                _cv2.resize(gray, (THUMB_WIDTH, THUMB_HEIGHT), interpolation=_cv2.INTER_AREA),
                dtype=np.float32,
            )
    except Exception:
        pass
    h, w = gray.shape[:2]
    if h <= 0 or w <= 0:
        return None
    ys = np.linspace(0, h - 1, THUMB_HEIGHT).astype(np.int32)
    xs = np.linspace(0, w - 1, THUMB_WIDTH).astype(np.int32)
    return gray[np.ix_(ys, xs)].astype(np.float32)


@dataclass
class FrameSignature:
    '''单帧进度指纹：16x9 灰度缩略图 + 检测框类别计数分布 + 战斗活跃特征。'''

    thumb: Optional[np.ndarray] = None
    counts: Tuple[Tuple[str, int], ...] = ()
    has_auto_battle: bool = False
    has_battle_progress: bool = False
    ocr_text: str = ''

    @property
    def active_battle_hud(self) -> bool:
        return bool(self.has_auto_battle or self.has_battle_progress)

    def count_map(self) -> Dict[str, int]:
        return dict(self.counts)

    def same_detection_layout(self, other: Optional['FrameSignature']) -> bool:
        if other is None:
            return False
        return tuple(self.counts) == tuple(other.counts)


def compute_frame_signature(
    frame: Any,
    detections: Optional[Sequence[Mapping[str, Any]]] = None,
    *,
    active_battle_keywords: Sequence[str] = (),
    ocr_text: str = '',
    ocr_tokens: Optional[Sequence[Mapping[str, Any]]] = None,
) -> FrameSignature:
    '''构造帧进度指纹；战斗活跃特征同时读取检测框类别与 OCR 特征词。'''
    counts: Counter = Counter()
    texts: List[str] = []
    has_auto = False
    for det in detections or ():
        if not isinstance(det, Mapping):
            continue
        cn = str(det.get('class_name') or '').strip()
        if cn:
            counts[cn] += 1
            if cn == 'btn_auto_battle':
                has_auto = True
        txt = _detection_text(det)
        if txt:
            texts.append(txt)
    if ocr_text:
        texts.append(str(ocr_text))
    for token in ocr_tokens or ():
        txt = _token_text(token)
        if txt:
            texts.append(txt)
    blob = _norm_text(' '.join(texts))
    kws = tuple(_norm_text(k) for k in (active_battle_keywords or ()) if _norm_text(k))
    has_progress = bool(blob) and any(k in blob for k in kws)
    if not has_progress:
        has_progress = any(cn in BATTLE_HUD_CLASSES for cn in counts if cn != 'btn_auto_battle')
    return FrameSignature(
        thumb=_extract_thumbnail(frame),
        counts=tuple(sorted(counts.items())),
        has_auto_battle=has_auto,
        has_battle_progress=bool(has_progress),
        ocr_text=blob,
    )


def compute_frame_mad(previous: Optional[FrameSignature], current: Optional[FrameSignature]) -> float:
    '''相邻帧 16x9 灰度平均绝对差 (MAD)；任一帧缺失时返回 0.0。'''
    if previous is None or current is None:
        return 0.0
    if previous.thumb is None or current.thumb is None:
        return 0.0
    try:
        return float(np.mean(np.abs(np.asarray(current.thumb) - np.asarray(previous.thumb))))
    except Exception:
        return 0.0


@dataclass
class FrameObservation:
    '''一帧观测结果，供 Runner 状态展示与 Planner 查询。'''

    ts: float
    signature: FrameSignature
    frame_mad: float
    is_active_battle: bool
    is_static: bool
    static_duration_s: float = 0.0


@dataclass
class ActionRecord:
    '''单次动作执行记录，用于执行后画面指纹对比。'''

    state_id: str
    action_type: str
    target_sig: Any
    ts: float
    pre_thumb: Optional[np.ndarray] = None
    pre_counts: Tuple[Tuple[str, int], ...] = ()
    post_mad: Optional[float] = None
    counts_changed: Optional[bool] = None
    consumed: bool = False

    @property
    def evaluated(self) -> bool:
        return self.post_mad is not None or self.counts_changed is not None

    @property
    def effective(self) -> bool:
        if self.post_mad is not None and self.post_mad >= POST_ACTION_MAD_THRESHOLD:
            return True
        if self.counts_changed:
            return True
        return False


class ActionCircuitBreaker:
    '''动作级熔断器：识别同动作连续空转与 A<->B 乒乓循环，短时抑制卡死动作。'''

    def __init__(
        self,
        *,
        window_s: float = ACTION_BREAKER_WINDOW_S,
        min_repeats: int = ACTION_BREAKER_MIN_REPEATS,
        pingpong_window_s: float = PINGPONG_WINDOW_S,
        pingpong_min_triggers: int = PINGPONG_MIN_TRIGGERS,
        suppression_ttl_s: float = SUPPRESSION_TTL_S,
        quarantine_ttl_s: float = QUARANTINE_TTL_S,
        pingpong_actions: Optional[Sequence[str]] = None,
        max_history: int = 96,
    ) -> None:
        self.window_s = float(window_s)
        self.min_repeats = max(2, int(min_repeats))
        self.pingpong_window_s = float(pingpong_window_s)
        self.pingpong_min_triggers = max(2, int(pingpong_min_triggers))
        self.suppression_ttl_s = float(suppression_ttl_s)
        self.quarantine_ttl_s = float(quarantine_ttl_s)
        self.pingpong_actions = tuple(pingpong_actions or DEFAULT_PINGPONG_ACTIONS)
        self.max_history = max(8, int(max_history))

        self._history: List[ActionRecord] = []
        self._suppressed: Dict[str, float] = {}
        # 动作隔离：熔断判定的强信号，画面变化不清除，仅状态/回合切换或 TTL 到期解除
        self._quarantine: Dict[str, float] = {}
        self._last_state_key: Optional[str] = None
        self._last_round: Optional[int] = None
        self._last_counts: Tuple[Tuple[str, int], ...] = ()
        self.trip_count: int = 0

    # ----------------------------------------------------------------
    # 记录与观测
    # ----------------------------------------------------------------
    def record_action(
        self,
        state_id: Any,
        action_type: str,
        target_sig: Any = None,
        ts: Optional[float] = None,
        pre_thumb: Optional[np.ndarray] = None,
        pre_counts: Optional[Tuple[Tuple[str, int], ...]] = None,
    ) -> ActionRecord:
        record = ActionRecord(
            state_id=_state_key(state_id),
            action_type=str(action_type or '').strip(),
            target_sig=target_sig,
            ts=float(ts if ts is not None else time.monotonic()),
            pre_thumb=pre_thumb,
            pre_counts=tuple(pre_counts) if pre_counts is not None else tuple(self._last_counts),
        )
        self._history.append(record)
        self._trim_history()
        return record

    def update_frame(self, signature: FrameSignature, ts: Optional[float] = None) -> int:
        '''用新帧评估尚未结算的动作，并检测两类空转；返回本轮新触发的熔断数。'''
        now = float(ts if ts is not None else time.monotonic())
        frame_ts = now
        for record in self._history:
            if record.post_mad is not None or record.consumed:
                continue
            if record.ts >= frame_ts - 1e-9:
                continue
            if record.pre_thumb is not None and signature.thumb is not None:
                try:
                    record.post_mad = float(
                        np.mean(np.abs(np.asarray(signature.thumb) - np.asarray(record.pre_thumb)))
                    )
                except Exception:
                    record.post_mad = 0.0
            record.counts_changed = tuple(record.pre_counts) != tuple(signature.counts)
        self._last_counts = tuple(signature.counts)
        return self._detect_breakers(now)

    def _trim_history(self) -> None:
        if len(self._history) <= self.max_history:
            return
        keep_from = len(self._history) - self.max_history
        self._history = self._history[keep_from:]

    def _group_history(self) -> Dict[Tuple[str, str], List[ActionRecord]]:
        grouped: Dict[Tuple[str, str], List[ActionRecord]] = defaultdict(list)
        for record in self._history:
            if not record.action_type:
                continue
            grouped[(record.state_id, record.action_type)].append(record)
        return grouped

    def _detect_breakers(self, now: float) -> int:
        trips = 0
        for _key, records in self._group_history().items():
            recent = [
                r for r in records
                if r.evaluated and not r.consumed and (now - r.ts) <= self.window_s
            ]
            recent.sort(key=lambda r: r.ts)
            if len(recent) < self.min_repeats:
                continue
            trailing: List[ActionRecord] = []
            for record in reversed(recent):
                if record.effective:
                    break
                trailing.append(record)
            if len(trailing) < self.min_repeats:
                continue
            target = trailing[0]
            if self._suppress(target.action_type, now, reason='repeated_ineffective'):
                trips += 1
                logger.info(
                    '动作熔断：状态[%s] 动作[%s] 在 %.0fs 内连续 %d 次画面无实质变化，短时抑制 %.0fs 并顺延下一顺位',
                    target.state_id,
                    target.action_type,
                    self.window_s,
                    len(trailing),
                    self.suppression_ttl_s,
                )
            for record in trailing:
                record.consumed = True

        trips += self._detect_pingpong(now)
        return trips

    def _detect_pingpong(self, now: float) -> int:
        recent = [
            r for r in self._history
            if r.action_type in self.pingpong_actions
            and r.evaluated
            and not r.consumed
            and (now - r.ts) <= self.pingpong_window_s
        ]
        recent.sort(key=lambda r: r.ts)
        if len(recent) < self.pingpong_min_triggers:
            return 0
        run: List[ActionRecord] = [recent[-1]]
        for record in reversed(recent[:-1]):
            if record.target_sig != run[-1].target_sig:
                run.append(record)
            else:
                break
        if len(run) < self.pingpong_min_triggers:
            return 0
        if len({r.target_sig for r in run}) < 2:
            return 0
        trips = 0
        for record in run:
            if self._suppress(record.action_type, now, reason='pingpong_loop'):
                trips += 1
            record.consumed = True
        if trips:
            logger.info(
                '动作熔断：A<->B 乒乓循环 %s 在 %.0fs 内来回 %d 次，已抑制相关动作 %.0fs 以打破死循环',
                [r.action_type for r in run],
                self.pingpong_window_s,
                len(run),
                self.suppression_ttl_s,
            )
        return trips

    # ----------------------------------------------------------------
    # 抑制集合
    # ----------------------------------------------------------------
    def _suppress(self, action_type: str, now: float, *, reason: str = '') -> bool:
        action = str(action_type or '').strip()
        if not action:
            return False
        # 动作隔离与短时抑制解耦：只要被判为死循环，就刷新隔离 TTL（即使是重复触发）
        self._quarantine[action] = now + self.quarantine_ttl_s
        until = self._suppressed.get(action, 0.0)
        if until > now + 0.05:
            return False
        self._suppressed[action] = now + self.suppression_ttl_s
        self.trip_count += 1
        logger.debug('动作[%s] 进入熔断抑制 (TTL=%.1fs, reason=%s)', action, self.suppression_ttl_s, reason)
        return True

    def is_suppressed(self, action_type: str, ts: Optional[float] = None) -> bool:
        now = float(ts if ts is not None else time.monotonic())
        until = self._suppressed.get(str(action_type or '').strip())
        if until is None:
            return False
        if until <= now:
            self._suppressed.pop(str(action_type), None)
            return False
        return True

    def _expire_quarantine(self, now: float) -> None:
        expired = [action for action, until in self._quarantine.items() if until <= now]
        for action in expired:
            self._quarantine.pop(action, None)

    def get_suppressed_actions(self, ts: Optional[float] = None) -> Set[str]:
        now = float(ts if ts is not None else time.monotonic())
        expired = [action for action, until in self._suppressed.items() if until <= now]
        for action in expired:
            self._suppressed.pop(action, None)
        return set(self._suppressed)

    def get_quarantined_actions(self, ts: Optional[float] = None) -> Set[str]:
        '''返回仍在动作隔离期内的动作名（画面变化不解除，仅状态/回合切换或 TTL 到期）。'''
        now = float(ts if ts is not None else time.monotonic())
        self._expire_quarantine(now)
        return set(self._quarantine)

    def get_blocked_actions(self, ts: Optional[float] = None) -> Set[str]:
        '''返回统一「禁止重复执行」动作集合：短时抑制 ∪ 动作隔离，并展开全部等价别名。

        关键：执行器真实动作名（shop_refreshed / settlement_confirmed）与规则层计划名
        （refresh_shop / settlement_confirm）必须在此一次性展开，节点才能正确消费熔断结果。
        '''
        blocked_raw = self.get_suppressed_actions(ts) | self.get_quarantined_actions(ts)
        expanded: Set[str] = set()
        for action in blocked_raw:
            expanded.update(action_alias_names(action))
        return expanded

    def is_blocked(self, action_type: str, ts: Optional[float] = None) -> bool:
        return is_action_suppressed(self.get_blocked_actions(ts), action_type)

    def clear_suppressions(self, reason: str = '') -> None:
        if self._suppressed or self._quarantine:
            logger.debug(
                '清空动作熔断抑制/隔离集合 (reason=%s, suppressed=%d, quarantine=%d)',
                reason,
                len(self._suppressed),
                len(self._quarantine),
            )
        self._suppressed.clear()
        self._quarantine.clear()

    def notify_visual_change(self, reason: str = 'frame_change') -> None:
        '''画面显著变化只解除「短时抑制」，绝不解除熔断判定的强信号动作隔离。'''
        if self._suppressed:
            logger.debug('画面变化解除短时抑制集合 (reason=%s)', reason)
        self._suppressed.clear()

    def notify_state_change(self, state_id: Any, ts: Optional[float] = None) -> None:
        key = _state_key(state_id)
        if self._last_state_key is not None and key != self._last_state_key:
            self.clear_suppressions('state_change')
        self._last_state_key = key
        _ = ts

    def notify_round_change(self, round_num: Any) -> None:
        try:
            value = int(round_num)
        except (TypeError, ValueError):
            value = None
        if value is None:
            return
        if self._last_round is not None and value != self._last_round:
            self.clear_suppressions('new_round')
        self._last_round = value

    def idle_streak(self, ts: Optional[float] = None) -> int:
        '''返回当前最大的连续无效动作数（用于判定连续无进展静止态）。'''
        now = float(ts if ts is not None else time.monotonic())
        best = 0
        for _key, records in self._group_history().items():
            # 注意：已被熔断消费的历史记录仍然代表“无进展”，必须计入连续静止判定
            recent = [
                r for r in records
                if r.evaluated and (now - r.ts) <= self.window_s
            ]
            recent.sort(key=lambda r: r.ts)
            streak = 0
            for record in reversed(recent):
                if record.effective:
                    break
                streak += 1
            best = max(best, streak)
        return best

    def has_repeated_ineffective_actions(self, ts: Optional[float] = None) -> bool:
        return self.idle_streak(ts) >= self.min_repeats

    def reset(self) -> None:
        self._history.clear()
        self._suppressed.clear()
        self._quarantine.clear()
        self._last_state_key = None
        self._last_round = None
        self._last_counts = ()
        self.trip_count = 0


@dataclass
class UnstuckPlan:
    '''一级渐进式安全脱困计划。'''

    level: int
    action: str
    reason: str
    target: Dict[str, Any] = field(default_factory=dict)
    cooldown_s: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            'level': self.level,
            'action': self.action,
            'reason': self.reason,
            'target': dict(self.target),
            'cooldown_s': self.cooldown_s,
        }


def _keyword_tuple(values: Optional[Iterable[str]]) -> Tuple[str, ...]:
    out: List[str] = []
    for value in values or ():
        clean = _norm_text(value)
        if clean and clean not in out:
            out.append(clean)
    return tuple(out)


def find_safe_advance_target(
    detections: Optional[Sequence[Mapping[str, Any]]],
    ocr_tokens: Optional[Sequence[Mapping[str, Any]]],
    resolution: Sequence[int],
    safe_keywords: Sequence[str],
    forbidden_keywords: Sequence[str],
    active_battle_keywords: Sequence[str] = (),
) -> Optional[Dict[str, Any]]:
    '''扫描已检出的确认按钮与底部居中推进带 OCR，返回安全可点击目标。'''
    safe = _keyword_tuple(safe_keywords)
    if not safe:
        return None
    forbidden = _keyword_tuple(list(forbidden_keywords) + list(active_battle_keywords))

    def _allowed(text: str) -> bool:
        clean = _norm_text(text)
        if not clean:
            return False
        if any(word in clean for word in forbidden):
            return False
        return any(word in clean for word in safe)

    for det in detections or ():
        if not isinstance(det, Mapping):
            continue
        if str(det.get('class_name') or '') not in CONFIRM_CLASSES:
            continue
        text = _detection_text(det)
        if not _allowed(text):
            continue
        return {
            'kind': 'detection',
            'class_name': str(det.get('class_name') or ''),
            'box': list(det.get('box') or []),
            'center': det.get('center'),
            'text': text,
        }

    width = float(resolution[0]) if resolution and float(resolution[0]) > 0 else 1920.0
    height = float(resolution[1]) if len(resolution) > 1 and float(resolution[1]) > 0 else 1080.0
    for token in ocr_tokens or ():
        if not isinstance(token, Mapping):
            continue
        center = _token_center(token)
        if center is None:
            continue
        cx, cy = center
        if not (ADVANCE_BAND_X[0] * width <= cx <= ADVANCE_BAND_X[1] * width):
            continue
        if not (ADVANCE_BAND_Y[0] * height <= cy <= ADVANCE_BAND_Y[1] * height):
            continue
        text = _token_text(token)
        if not _allowed(text):
            continue
        return {
            'kind': 'ocr_token',
            'box': list(token.get('box') or []),
            'center': (cx, cy),
            'text': text,
        }
    return None


class ProgressiveUnstuckPlanner:
    '''渐进式安全脱困规划器：L1 安全推进按钮 -> L2 软阈值状态放行 -> L3 安全空白 -> L4 诊断冷却。'''

    def __init__(self) -> None:
        self._static_since_ts: Optional[float] = None
        self._last_frame_static: bool = False
        self._level_fired: Dict[int, float] = {}
        self._cooldown_until: float = 0.0
        self._last_state_id: Optional[StateID] = None
        self.last_level: int = 0

    # ----------------------------------------------------------------
    # 帧/状态观测
    # ----------------------------------------------------------------
    def notify_frame(
        self,
        ts: float,
        frame_mad: float,
        is_active_battle: bool,
        state_id: Any = None,
    ) -> None:
        if is_active_battle or frame_mad >= SIGNIFICANT_CHANGE_MAD_THRESHOLD:
            self.reset_ladder()
            return
        if frame_mad < STATIC_MAD_THRESHOLD:
            if self._static_since_ts is None:
                self._static_since_ts = float(ts)
            self._last_frame_static = True
        else:
            # 非静止也非显著切换：中断连续静止计时，避免半动画态误判
            self._static_since_ts = None
            self._last_frame_static = False
        sid = _resolve_state(state_id)
        if sid is not None and sid != self._last_state_id:
            # 状态真正发生切换（UNKNOWN -> 合法状态 或 合法状态互切）时清零阶梯
            if sid != StateID.UNKNOWN:
                self.reset_ladder()
            self._last_state_id = sid

    def notify_state(self, state_id: Any) -> None:
        sid = _resolve_state(state_id)
        if sid is not None and sid != self._last_state_id:
            if sid != StateID.UNKNOWN:
                self.reset_ladder()
            self._last_state_id = sid

    def static_duration_s(self, ts: Optional[float] = None) -> float:
        if self._static_since_ts is None:
            return 0.0
        now = float(ts if ts is not None else time.monotonic())
        return max(0.0, now - self._static_since_ts)

    def reset_ladder(self) -> None:
        self._static_since_ts = None
        self._last_frame_static = False
        self._level_fired.clear()
        self.last_level = 0

    def reset(self) -> None:
        self.reset_ladder()
        self._last_state_id = None
        self._cooldown_until = 0.0

    # ----------------------------------------------------------------
    # 规划
    # ----------------------------------------------------------------
    def plan(
        self,
        ts: Optional[float] = None,
        *,
        state_id: Any = None,
        detections: Optional[Sequence[Mapping[str, Any]]] = None,
        ocr_tokens: Optional[Sequence[Mapping[str, Any]]] = None,
        resolution: Sequence[int] = (1920, 1080),
        breakdowns: Optional[Mapping[str, Any]] = None,
        available_states: Optional[Iterable[Any]] = None,
        safe_keywords: Sequence[str] = (),
        forbidden_keywords: Sequence[str] = (),
        active_battle_keywords: Sequence[str] = (),
        allow_soft_fallback: bool = True,
        allow_non_unknown: bool = False,
        enable_esc_fallback: bool = True,
    ) -> Optional[UnstuckPlan]:
        now = float(ts if ts is not None else time.monotonic())
        if now < self._cooldown_until:
            return None
        if not self._last_frame_static:
            return None
        sid = _resolve_state(state_id) or StateID.UNKNOWN
        if sid in (StateID.LOBBY, StateID.SETTLEMENT):
            return None
        if sid != StateID.UNKNOWN and not allow_non_unknown:
            return None
        duration = self.static_duration_s(now)
        if duration < UNSTUCK_L1_DELAY_S:
            return None

        # Level 1: 扫描安全推进按钮 / 底部居中推进带 OCR
        if 1 not in self._level_fired:
            target = find_safe_advance_target(
                detections,
                ocr_tokens,
                resolution,
                safe_keywords,
                forbidden_keywords,
                active_battle_keywords,
            )
            if target is not None:
                self._level_fired[1] = now
                self.last_level = 1
                text = str(target.get('text') or '')
                return UnstuckPlan(
                    level=1,
                    action='scan_safe_button',
                    reason='[unstuck_L1] 静止 %.1fs 且检出安全推进按钮[%s]，执行一次安全点击收拢遮罩' % (duration, text),
                    target={'kind': 'safe_button', 'target': target, 'text': text},
                )

        # Level 2: 软一致性阈值区间内的合法状态宽容放行
        if 2 not in self._level_fired and duration >= UNSTUCK_L2_DELAY_S and allow_soft_fallback:
            picked = self._pick_soft_state(breakdowns, available_states)
            if picked is not None:
                soft_sid, conf = picked
                self._level_fired[2] = now
                self.last_level = 2
                return UnstuckPlan(
                    level=2,
                    action='soft_state_fallback',
                    reason='[unstuck_L2] 静止 %.1fs，软阈值状态[%s]置信度 %.2f 落入 [0.32, 0.50)，宽容放行执行一次'
                    % (duration, soft_sid.value, conf),
                    target={'kind': 'soft_state', 'state': soft_sid.value, 'confidence': conf},
                )

        # Level 3: 安全无害空白点（左下角优先，底部中央兜底）
        if 3 not in self._level_fired and duration >= UNSTUCK_L3_DELAY_S:
            self._level_fired[3] = now
            self.last_level = 3
            return UnstuckPlan(
                level=3,
                action='click_safe_blank',
                reason='[unstuck_L3] 静止 %.1fs，点击安全空白点 (0.08W,0.88H) 收起未知遮罩' % duration,
                target={
                    'kind': 'safe_blank',
                    'ratio': SAFE_BLANK_PRIMARY,
                    'fallback_ratio': SAFE_BLANK_SECONDARY,
                    'priority': 'bottom_left',
                },
            )

        # Level 4: 诊断快照 + 15s 冷却，绝不疯狂乱点
        if 4 not in self._level_fired and duration >= UNSTUCK_L4_DELAY_S:
            self._level_fired[4] = now
            self.last_level = 4
            allow_blank_click = bool(enable_esc_fallback and 3 not in self._level_fired)
            self._cooldown_until = now + UNSTUCK_COOLDOWN_S
            return UnstuckPlan(
                level=4,
                action='save_diagnostic_and_cooldown',
                reason='[unstuck_L4] 已连续静止 %.1fs，记录诊断并冷却 %.0fs（非大厅/非结算，最多一次安全空白点）'
                % (duration, UNSTUCK_COOLDOWN_S),
                target={
                    'kind': 'diagnostic',
                    'allow_blank_click': allow_blank_click,
                    'ratio': SAFE_BLANK_SECONDARY,
                },
                cooldown_s=UNSTUCK_COOLDOWN_S,
            )
        return None

    @staticmethod
    def _pick_soft_state(
        breakdowns: Optional[Mapping[str, Any]],
        available_states: Optional[Iterable[Any]],
    ) -> Optional[Tuple[StateID, float]]:
        if not breakdowns:
            return None
        available: Optional[Set[StateID]] = None
        if available_states is not None:
            available = set()
            for value in available_states:
                sid = _resolve_state(value)
                if sid is not None:
                    available.add(sid)
            if not available:
                return None
        best: Optional[Tuple[StateID, float]] = None
        for key, info in breakdowns.items():
            sid = _resolve_state(key)
            if sid is None or sid in (StateID.LOBBY, StateID.UNKNOWN):
                continue
            if available is not None and sid not in available:
                continue
            if isinstance(info, Mapping):
                try:
                    conf = float(info.get('confidence', 0.0) or 0.0)
                except (TypeError, ValueError):
                    continue
            else:
                try:
                    conf = float(info)
                except (TypeError, ValueError):
                    continue
            if not (SOFT_CONFIDENCE_MIN <= conf < SOFT_CONFIDENCE_MAX):
                continue
            if best is None or conf > best[1]:
                best = (sid, conf)
        return best


class ActionProgressWatchdog:
    '''动作熔断 + 进度看门狗 + 渐进式安全脱困的统一门面。'''

    def __init__(
        self,
        *,
        ui_keywords: Optional[Mapping[str, Any]] = None,
        clock: Any = None,
        breaker: Optional[ActionCircuitBreaker] = None,
        planner: Optional[ProgressiveUnstuckPlanner] = None,
        enable_esc_fallback: bool = True,
    ) -> None:
        self._explicit_keywords = dict(ui_keywords) if isinstance(ui_keywords, Mapping) else None
        self._loaded_keywords: Optional[Dict[str, Tuple[str, ...]]] = None
        self.clock = clock or time.monotonic
        self.breaker = breaker or ActionCircuitBreaker()
        self.planner = planner or ProgressiveUnstuckPlanner()
        self.enable_esc_fallback = bool(enable_esc_fallback)

        self.last_signature: Optional[FrameSignature] = None
        self.last_observation: Optional[FrameObservation] = None
        self.last_mad: float = 0.0
        self.last_breakdowns: Dict[str, Any] = {}
        self.available_states: Set[StateID] = set()
        self.last_detections: List[Mapping[str, Any]] = []
        self.last_ocr_tokens: List[Mapping[str, Any]] = []
        self.last_resolution: Tuple[int, int] = (1920, 1080)
        self.last_state_id: StateID = StateID.UNKNOWN
        self.last_plan: Optional[UnstuckPlan] = None

    # ----------------------------------------------------------------
    # 词典
    # ----------------------------------------------------------------
    @property
    def keywords(self) -> Dict[str, Tuple[str, ...]]:
        if self._explicit_keywords is not None:
            return {
                key: _keyword_tuple(self._explicit_keywords.get(key) or ())
                for key in UNSTUCK_KEYWORD_KEYS
            }
        if self._loaded_keywords is None:
            self._loaded_keywords = load_unstuck_recovery_keywords()
        return {
            key: _keyword_tuple(self._loaded_keywords.get(key) or ())
            for key in UNSTUCK_KEYWORD_KEYS
        }

    def _now(self, ts: Optional[float] = None) -> float:
        return float(ts if ts is not None else self.clock())

    # ----------------------------------------------------------------
    # 帧与动作观测
    # ----------------------------------------------------------------
    def record_frame(
        self,
        frame: Any,
        detections: Optional[Sequence[Mapping[str, Any]]] = None,
        ts: Optional[float] = None,
        *,
        state_id: Any = None,
        round_num: Any = None,
        ocr_tokens: Optional[Sequence[Mapping[str, Any]]] = None,
        resolution: Optional[Sequence[int]] = None,
        arbiter_breakdowns: Optional[Mapping[str, Any]] = None,
        available_states: Optional[Iterable[Any]] = None,
        active_battle_keywords: Optional[Sequence[str]] = None,
        ocr_text: str = '',
    ) -> FrameObservation:
        now = self._now(ts)
        kws = self.keywords
        active_kws = tuple(active_battle_keywords) if active_battle_keywords is not None else kws['active_battle_keywords']
        signature = compute_frame_signature(
            frame,
            detections,
            active_battle_keywords=active_kws,
            ocr_text=ocr_text,
            ocr_tokens=ocr_tokens,
        )
        mad = compute_frame_mad(self.last_signature, signature)
        active_battle = bool(signature.active_battle_hud or mad >= ACTIVE_BATTLE_MAD_THRESHOLD)
        is_static = (not active_battle) and mad < STATIC_MAD_THRESHOLD

        if mad >= SIGNIFICANT_CHANGE_MAD_THRESHOLD:
            self.breaker.notify_visual_change('frame_change')
        self.breaker.update_frame(signature, now)
        if state_id is not None:
            self.breaker.notify_state_change(state_id, now)
            sid = _resolve_state(state_id)
            if sid is not None:
                self.last_state_id = sid
        if round_num is not None:
            self.breaker.notify_round_change(round_num)

        self.planner.notify_frame(now, mad, active_battle, state_id)

        self.last_signature = signature
        self.last_mad = mad
        if detections is not None:
            self.last_detections = list(detections)
        if ocr_tokens is not None:
            self.last_ocr_tokens = list(ocr_tokens)
        if resolution is not None and len(resolution) >= 2:
            try:
                self.last_resolution = (int(resolution[0]), int(resolution[1]))
            except (TypeError, ValueError):
                self.last_resolution = (1920, 1080)
        if isinstance(arbiter_breakdowns, Mapping):
            self.last_breakdowns = dict(arbiter_breakdowns)
        if available_states is not None:
            resolved: Set[StateID] = set()
            for value in available_states:
                sid = _resolve_state(value)
                if sid is not None:
                    resolved.add(sid)
            self.available_states = resolved

        observation = FrameObservation(
            ts=now,
            signature=signature,
            frame_mad=mad,
            is_active_battle=active_battle,
            is_static=is_static,
            static_duration_s=self.planner.static_duration_s(now),
        )
        self.last_observation = observation
        return observation

    def observe(
        self,
        ctx: Any,
        action_result: Any = None,
        *,
        ts: Optional[float] = None,
        state_id: Any = None,
        round_num: Any = None,
        arbiter_breakdowns: Optional[Mapping[str, Any]] = None,
        available_states: Optional[Iterable[Any]] = None,
    ) -> FrameObservation:
        '''Runner 便捷入口：喂入一帧感知上下文与刚刚执行完的动作结果。'''
        frame = getattr(ctx, 'frame', None)
        detections = getattr(ctx, 'detections', None) or []
        ocr_tokens = getattr(ctx, 'ocr_tokens', None) or []
        resolution = getattr(ctx, 'resolution', None)
        observation = self.record_frame(
            frame,
            detections,
            ts=ts,
            state_id=state_id,
            round_num=round_num,
            ocr_tokens=ocr_tokens,
            resolution=resolution,
            arbiter_breakdowns=arbiter_breakdowns,
            available_states=available_states,
            ocr_text=str(getattr(ctx, 'all_ocr_text', '') or ''),
        )
        action_type = ''
        if isinstance(action_result, Mapping):
            action_type = str(action_result.get('action_type') or action_result.get('type') or '')
        elif action_result is not None:
            action_type = str(getattr(action_result, 'action_type', '') or '')
        if action_type and action_type not in ('idle', 'none'):
            target_sig = self._target_signature(action_result, action_type)
            self.record_action(state_id, action_type, target_sig=target_sig, ts=ts)
        return observation

    @staticmethod
    def _target_signature(action_result: Any, action_type: str) -> str:
        if isinstance(action_result, Mapping):
            for key in ('target_key', 'role_name', 'item_name', 'slot_id'):
                val = action_result.get(key)
                if val is not None and str(val).strip():
                    return str(val).strip()
            return str(action_result.get('message') or action_result.get('reason') or action_type)
        for key in ('target_key', 'role_name', 'item_name', 'slot_id'):
            val = getattr(action_result, key, None)
            if val is not None and str(val).strip():
                return str(val).strip()
        return str(getattr(action_result, 'message', '') or action_type)

    def record_action(
        self,
        state_id: Any,
        action_type: str,
        target_sig: Any = None,
        ts: Optional[float] = None,
        pre_thumb: Optional[np.ndarray] = None,
        pre_counts: Optional[Tuple[Tuple[str, int], ...]] = None,
    ) -> ActionRecord:
        thumb = pre_thumb
        counts = pre_counts
        if self.last_signature is not None:
            if thumb is None:
                thumb = self.last_signature.thumb
            if counts is None:
                counts = self.last_signature.counts
        return self.breaker.record_action(
            state_id,
            action_type,
            target_sig=target_sig,
            ts=self._now(ts),
            pre_thumb=thumb,
            pre_counts=counts,
        )

    def notify_state(self, state_id: Any) -> None:
        self.breaker.notify_state_change(state_id)
        sid = _resolve_state(state_id)
        if sid is not None:
            self.last_state_id = sid
            self.planner.notify_state(sid)

    def notify_round(self, round_num: Any) -> None:
        self.breaker.notify_round_change(round_num)

    def get_suppressed_actions(self, ts: Optional[float] = None) -> Set[str]:
        return self.breaker.get_suppressed_actions(self._now(ts))

    def get_quarantined_actions(self, ts: Optional[float] = None) -> Set[str]:
        return self.breaker.get_quarantined_actions(self._now(ts))

    def get_blocked_actions(self, ts: Optional[float] = None) -> Set[str]:
        '''统一对外出口：短时抑制 + 动作隔离 + 等价别名展开，供 Runner 写入 ctx 供节点消费。'''
        return self.breaker.get_blocked_actions(self._now(ts))

    def is_action_blocked(self, action_type: Any, ts: Optional[float] = None) -> bool:
        return self.breaker.is_blocked(str(action_type or ''), self._now(ts))

    # ----------------------------------------------------------------
    # 脱困规划
    # ----------------------------------------------------------------
    def plan_unstuck(
        self,
        ts: Optional[float] = None,
        *,
        state_id: Any = None,
        detections: Optional[Sequence[Mapping[str, Any]]] = None,
        ocr_tokens: Optional[Sequence[Mapping[str, Any]]] = None,
        resolution: Optional[Sequence[int]] = None,
        breakdowns: Optional[Mapping[str, Any]] = None,
        available_states: Optional[Iterable[Any]] = None,
        enable_esc_fallback: Optional[bool] = None,
    ) -> Optional[UnstuckPlan]:
        now = self._now(ts)
        observation = self.last_observation
        if observation is not None and observation.is_active_battle:
            return None
        if self.last_signature is not None and self.last_signature.active_battle_hud:
            return None
        if self.last_mad >= ACTIVE_BATTLE_MAD_THRESHOLD:
            return None
        sid = _resolve_state(state_id) if state_id is not None else self.last_state_id
        if sid is None:
            sid = self.last_state_id
        allow_non_unknown = self.breaker.has_repeated_ineffective_actions(now)
        kws = self.keywords
        plan = self.planner.plan(
            now,
            state_id=sid,
            detections=detections if detections is not None else self.last_detections,
            ocr_tokens=ocr_tokens if ocr_tokens is not None else self.last_ocr_tokens,
            resolution=resolution if resolution is not None else self.last_resolution,
            breakdowns=breakdowns if breakdowns is not None else self.last_breakdowns,
            available_states=available_states if available_states is not None else self.available_states,
            safe_keywords=kws['safe_advance_keywords'],
            forbidden_keywords=kws['forbidden_click_keywords'],
            active_battle_keywords=kws['active_battle_keywords'],
            allow_soft_fallback=True,
            allow_non_unknown=allow_non_unknown,
            enable_esc_fallback=(
                self.enable_esc_fallback if enable_esc_fallback is None else bool(enable_esc_fallback)
            ),
        )
        if plan is not None:
            self.last_plan = plan
        return plan

    def reset(self) -> None:
        self.breaker.reset()
        self.planner.reset()
        self.last_signature = None
        self.last_observation = None
        self.last_mad = 0.0
        self.last_breakdowns = {}
        self.available_states = set()
        self.last_detections = []
        self.last_ocr_tokens = []
        self.last_resolution = (1920, 1080)
        self.last_state_id = StateID.UNKNOWN
        self.last_plan = None


__all__ = [
    'THUMB_WIDTH',
    'THUMB_HEIGHT',
    'ACTIVE_BATTLE_MAD_THRESHOLD',
    'STATIC_MAD_THRESHOLD',
    'POST_ACTION_MAD_THRESHOLD',
    'SIGNIFICANT_CHANGE_MAD_THRESHOLD',
    'ACTION_BREAKER_WINDOW_S',
    'ACTION_BREAKER_MIN_REPEATS',
    'PINGPONG_WINDOW_S',
    'SUPPRESSION_TTL_S',
    'QUARANTINE_TTL_S',
    'UNSTUCK_L1_DELAY_S',
    'UNSTUCK_L2_DELAY_S',
    'UNSTUCK_L3_DELAY_S',
    'UNSTUCK_L4_DELAY_S',
    'SOFT_CONFIDENCE_MIN',
    'SOFT_CONFIDENCE_MAX',
    'FrameSignature',
    'FrameObservation',
    'ActionRecord',
    'ActionCircuitBreaker',
    'UnstuckPlan',
    'ProgressiveUnstuckPlanner',
    'ActionProgressWatchdog',
    'load_unstuck_recovery_keywords',
    'compute_frame_signature',
    'compute_frame_mad',
    'find_safe_advance_target',
    'ACTION_ALIAS_GROUPS',
    'ACTION_ALIAS_MAP',
    'action_alias_names',
    'actions_equivalent',
    'extract_suppressed_actions',
    'is_action_suppressed',
    'filter_suppressed_action_names',
]
