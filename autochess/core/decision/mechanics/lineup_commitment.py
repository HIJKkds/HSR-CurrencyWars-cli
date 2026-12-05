# -*- coding: utf-8 -*-
"""
core/decision/mechanics/lineup_commitment.py - 单主 C + 攻略阵容强锁定机制（Layer 2 纯机制）

本模块只做纯数据推演：不读取任何赛季数据文件，不含任何中文角色名/羁绊名/策略名硬编码，
所有角色、羁绊、站位与职责判定均由调用方以入参或回调注入（Layer 3 负责把配置翻译成入参）。

职责：
1. 开局定向：首次形成有效评估时锁定唯一主攻略、唯一主 C、目标终局核心成员与最多 3 套相近过渡兄弟攻略；
2. 强滞后锁定（Hysteresis）：为锁定攻略与兄弟攻略提供随位面递增的惯性加分（位面1 +0.25 / 位面2 +0.45 / 位面3 +0.65）；
   仅当位面 1 出现压倒性改阵契机（新攻略领先 >= 0.40 且连续 2 次评估一致、主羁绊被标为陷阱、
   或开局首次拿到 critical/high 级环境/星徽）时才允许换阵；进入位面 2 后默认锁死唯一主 C 与主攻略不再摇摆；
3. 统一查询契约（SSOT）：商店买卡、装备分配、站位与主角光环共用同一份锁定状态。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

# 位面 1 / 2 / 3 对应的锁定惯性加分（按位面递增，进入后期不再摇摆）
INERTIA_BONUS_BY_PLANE: Tuple[float, float, float] = (0.25, 0.45, 0.65)
# 同主 C / 同主羁绊的相近过渡攻略最多保留套数
MAX_SIBLING_GUIDES: int = 3
# 位面 1 换阵所需的最小领先分差
PIVOT_SCORE_MARGIN: float = 0.40
# 位面 1 换阵所需的连续一致评估次数
PIVOT_CONSECUTIVE_ROUNDS: int = 2
# 允许开局立刻定向的高信号等级（阵营环境 / 星徽）
HIGH_SIGNAL_TIERS: frozenset = frozenset({"critical", "high"})

_ROW_FRONT = "前排"
_ROW_BACK = "后排"
_ROW_FLEX = "前后排"
_KNOWN_ROWS = frozenset({_ROW_FRONT, _ROW_BACK, _ROW_FLEX})

_NAME_SEP_RE = re.compile(r"[·•・&\s]+")


def normalize_role_key(name: Any) -> str:
    """归一化角色 / 羁绊比较键：剔除间隔点、空白与大小写差异。"""
    if name is None:
        return ""
    return _NAME_SEP_RE.sub("", str(name)).strip().lower()


def _clean_names(values: Optional[Iterable[Any]]) -> Tuple[str, ...]:
    """去空、去重并保持声明顺序的字符串元组。"""
    out: List[str] = []
    seen: Set[str] = set()
    for item in values or ():
        s = str(item or "").strip()
        key = normalize_role_key(s)
        if not s or not key or key in seen:
            continue
        seen.add(key)
        out.append(s)
    return tuple(out)


@dataclass(frozen=True)
class GuideCandidate:
    """单次评估中一套官方攻略的可比较视图（纯数据，不含赛季/角色硬编码）。"""

    guide_id: str
    title: str = ""
    main_bond: str = ""
    score: float = 0.0
    carry_roles: Tuple[str, ...] = ()
    final_roles: Tuple[str, ...] = ()
    stage_roles: Tuple[str, ...] = ()

    @classmethod
    def from_any(cls, payload: Any) -> "GuideCandidate":
        """从字典 / 对象 / 本类实例兼容构造（供 Layer 3 与离线训练复用）。"""
        if isinstance(payload, GuideCandidate):
            return payload
        if isinstance(payload, dict):
            getter: Callable[[str], Any] = lambda key: payload.get(key)
        else:
            getter = lambda key: getattr(payload, key, None)
        return cls(
            guide_id=str(getter("guide_id") or "").strip(),
            title=str(getter("title") or "").strip(),
            main_bond=str(getter("main_bond") or "").strip(),
            score=float(getter("score") or 0.0),
            carry_roles=_clean_names(getter("carry_roles")),
            final_roles=_clean_names(getter("final_roles")),
            stage_roles=_clean_names(getter("stage_roles")),
        )


@dataclass
class LineupCommitmentState:
    """本局锁定状态快照（跨节点 / 跨面板只读共享）。"""

    locked_guide_id: str = ""
    locked_guide_title: str = ""
    locked_main_bond: str = ""
    locked_primary_carry: str = ""
    sibling_guide_ids: List[str] = field(default_factory=list)
    target_core_roles: Set[str] = field(default_factory=set)
    stage_roles: Set[str] = field(default_factory=set)
    lock_plane: int = 0
    lock_score: float = 0.0
    pivot_candidate_id: str = ""
    pivot_streak: int = 0
    # 最近一次计入 pivot_streak 的「回合/阶段」观测键：同一回合内重复观测不得重复累计领先次数
    pivot_last_key: str = ""
    # 附加可观测字段（不参与锁定判定，仅供面板与回归诊断）
    switch_count: int = 0
    last_pivot_reason: str = ""
    opening_signal_consumed: bool = False

    @property
    def is_locked(self) -> bool:
        return bool(self.locked_guide_id)

    def to_dict(self) -> Dict[str, Any]:
        """导出可 JSON 序列化的只读快照。"""
        return {
            "locked_guide_id": self.locked_guide_id,
            "locked_guide_title": self.locked_guide_title,
            "locked_main_bond": self.locked_main_bond,
            "locked_primary_carry": self.locked_primary_carry,
            "sibling_guide_ids": list(self.sibling_guide_ids),
            "target_core_roles": sorted(self.target_core_roles),
            "stage_roles": sorted(self.stage_roles),
            "lock_plane": int(self.lock_plane),
            "lock_score": round(float(self.lock_score), 4),
            "pivot_candidate_id": self.pivot_candidate_id,
            "pivot_streak": int(self.pivot_streak),
            "pivot_last_key": self.pivot_last_key,
            "switch_count": int(self.switch_count),
            "last_pivot_reason": self.last_pivot_reason,
            "opening_signal_consumed": bool(self.opening_signal_consumed),
        }


class LineupCommitmentManager:
    """单主 C + 攻略阵容强锁定管理器（纯 Layer 2，零中文业务硬编码）。"""

    def __init__(self) -> None:
        self.state: LineupCommitmentState = LineupCommitmentState()
        self._guide_titles: Dict[str, str] = {}
        self._guide_main_bonds: Dict[str, str] = {}
        self._guide_carries: Dict[str, Tuple[str, ...]] = {}
        self._guide_final_roles: Dict[str, Tuple[str, ...]] = {}
        self._guide_stage_roles: Dict[str, Dict[int, Tuple[str, ...]]] = {}
        self._high_signal_seen: bool = False

    # ------------------------------------------------------------------
    # 0. 生命周期 + 只读查询契约（SSOT）
    # ------------------------------------------------------------------
    def reset(self) -> None:
        """跨局清零：清空锁定攻略 / 唯一主 C / 兄弟攻略 / 换阵计数与缓存。"""
        self.state = LineupCommitmentState()
        self._guide_titles.clear()
        self._guide_main_bonds.clear()
        self._guide_carries.clear()
        self._guide_final_roles.clear()
        self._guide_stage_roles.clear()
        self._high_signal_seen = False

    def get_locked_primary_carry(self) -> str:
        """返回本局唯一指定主 C 角色名（未锁定时为空串）。"""
        return str(self.state.locked_primary_carry or "").strip()

    def get_locked_guide_id(self) -> str:
        """返回本局锁定的攻略 ID（未锁定时为空串）。"""
        return str(self.state.locked_guide_id or "").strip()

    def get_locked_main_bond(self) -> str:
        """返回本局锁定的主羁绊名（未锁定时为空串）。"""
        return str(self.state.locked_main_bond or "").strip()

    def get_core_lineup_roles(
        self,
        main_bond_roles: Iterable[Any] = (),
        wishlist_roles: Iterable[Any] = (),
    ) -> Set[str]:
        """返回目标核心阵容角色集合（终局核心 + 当前位面阶段 + 唯一主 C + 主羁绊角色 + 心愿单）。"""
        out: Set[str] = set()
        for group in (self.state.target_core_roles, self.state.stage_roles):
            for role in group or ():
                name = str(role or "").strip()
                if name:
                    out.add(name)
        primary = self.get_locked_primary_carry()
        if primary:
            out.add(primary)
        for group in (main_bond_roles, wishlist_roles):
            for role in group or ():
                name = str(role or "").strip()
                if name:
                    out.add(name)
        return out

    def is_sibling_guide(self, guide_id: Any) -> bool:
        """判断给定攻略是否属于锁定攻略的相近过渡兄弟攻略。"""
        gid = str(guide_id or "").strip()
        if not gid:
            return False
        return gid in self.state.sibling_guide_ids

    def inertia_bonus(self, guide_id: Any, stage_plane: int = 1) -> float:
        """返回锁定攻略 / 兄弟攻略在指定位面的惯性加分（其余攻略恒为 0.0）。"""
        gid = str(guide_id or "").strip()
        if not gid or not self.state.locked_guide_id:
            return 0.0
        if gid != self.state.locked_guide_id and gid not in self.state.sibling_guide_ids:
            return 0.0
        plane = max(1, min(3, int(stage_plane or 1)))
        return float(INERTIA_BONUS_BY_PLANE[plane - 1])

    def get_inertia_bonus(self, guide_id: Any, stage_plane: int = 1) -> float:
        """`inertia_bonus` 的别名，便于其他模块以统一 get_* 命名调用。"""
        return self.inertia_bonus(guide_id, stage_plane)

    def as_summary(
        self,
        main_bond_roles: Iterable[Any] = (),
        wishlist_roles: Iterable[Any] = (),
    ) -> Dict[str, Any]:
        """轻量摘要（供 `active_guide_summary` / Web 面板只读展示）。"""
        state = self.state
        return {
            "locked_guide_id": state.locked_guide_id,
            "locked_guide_title": state.locked_guide_title,
            "locked_main_bond": state.locked_main_bond,
            "locked_primary_carry": state.locked_primary_carry,
            "sibling_guide_ids": list(state.sibling_guide_ids),
            "core_lineup_roles": sorted(self.get_core_lineup_roles(main_bond_roles, wishlist_roles)),
            "lock_plane": int(state.lock_plane),
            "lock_score": round(float(state.lock_score), 4),
            "pivot_candidate_id": state.pivot_candidate_id,
            "pivot_streak": int(state.pivot_streak),
        }

    def snapshot(self) -> Dict[str, Any]:
        """完整状态快照（含阶段/终局角色），供 Web 面板与回归诊断使用。"""
        payload = self.state.to_dict()
        payload["inertia_bonus"] = {
            str(plane): round(float(INERTIA_BONUS_BY_PLANE[plane - 1]), 4) for plane in (1, 2, 3)
        }
        return payload

    # ------------------------------------------------------------------
    # 1. 唯一主 C 选择
    # ------------------------------------------------------------------
    @staticmethod
    def select_primary_carry(
        carry_roles: Iterable[Any] = (),
        final_roles: Iterable[Any] = (),
        *,
        is_carry_role: Optional[Callable[[str], bool]] = None,
        role_position: Optional[Callable[[str], str]] = None,
    ) -> str:
        """从攻略 carry_roles / 终局核心角色中选出唯一主 C。

        规则（保持攻略声明优先级）：
        1. 仅保留「主 C 定位」角色；注入定位回调时若全为非主 C（纯辅助/生存），
           宁可返回空串（不设主 C）也不把辅助误选为唯一主 C；未注入回调时回退完整候选池；
        2. 优先前排 / 前后排主 C，过滤纯后排非主 C 辅助（仅在存在前排/前后排主 C 时过滤）。
        """
        pool = list(_clean_names(list(carry_roles or ()) + list(final_roles or ())))
        if not pool:
            return ""

        def _is_carry(name: str) -> bool:
            if not callable(is_carry_role):
                return False
            try:
                return bool(is_carry_role(name))
            except Exception:
                return False

        def _row(name: str) -> str:
            if not callable(role_position):
                return ""
            try:
                raw = str(role_position(name) or "").strip()
            except Exception:
                return ""
            return raw if raw in _KNOWN_ROWS else ""

        carry_pool = [name for name in pool if _is_carry(name)]
        if not carry_pool and not callable(is_carry_role):
            # 未注入定位回调时无法甄别主 C，保持向后兼容回退到完整候选池
            carry_pool = pool
        front_pool = [name for name in carry_pool if _row(name) != _ROW_BACK]
        if not front_pool:
            front_pool = carry_pool
        preferred = [name for name in front_pool if _row(name) in (_ROW_FRONT, _ROW_FLEX)]
        ordered = preferred + [name for name in front_pool if name not in preferred]
        return ordered[0] if ordered else ""

    # ------------------------------------------------------------------
    # 2. 无关外部主 C 判定（核心业务口径）
    # ------------------------------------------------------------------
    def is_unrelated_external_carry(
        self,
        role_name: Any,
        *,
        is_carry_role: bool,
        role_bonds: Sequence[Any] = (),
        primary_carry_bonds: Sequence[Any] = (),
        main_bond: str = "",
        core_roles: Optional[Iterable[Any]] = None,
        primary_carry: Optional[str] = None,
    ) -> bool:
        """判定某角色是否为「与唯一主 C 毫无羁绊关联的外部纯主 C」。

        口径（用户强调）：唯一指定主 C 不代表其他带主 C 定位的角色不能上。
        只要该角色在目标核心阵容中，或与唯一主 C / 主羁绊存在任意羁绊交集，就绝不判为无关主 C；
        仅当「定位为主 C 且既不在目标阵容、又与主 C/主羁绊毫无羁绊交集」时返回 True。
        """
        name = str(role_name or "").strip()
        if not name or not is_carry_role:
            return False
        primary = primary_carry if primary_carry is not None else self.get_locked_primary_carry()
        primary = str(primary or "").strip()
        core_keys = {
            normalize_role_key(role)
            for role in ((
                self.get_core_lineup_roles() if core_roles is None else core_roles
            ) or ())
        }
        if not primary and not core_keys:
            return False
        role_key = normalize_role_key(name)
        if primary and role_key == normalize_role_key(primary):
            return False
        if role_key in core_keys:
            return False
        role_bond_set = {str(b).strip() for b in (role_bonds or ()) if str(b).strip()}
        effective_main = str(main_bond or self.get_locked_main_bond() or "").strip()
        if effective_main and effective_main in role_bond_set:
            return False
        primary_bond_set = {str(b).strip() for b in (primary_carry_bonds or ()) if str(b).strip()}
        if primary_bond_set and (primary_bond_set & role_bond_set):
            return False
        return True

    # ------------------------------------------------------------------
    # 3. 开局定向 / 强滞后锁定
    # ------------------------------------------------------------------
    def observe(
        self,
        ranked_guides: Sequence[Any],
        *,
        stage_plane: int = 1,
        is_carry_role: Optional[Callable[[str], bool]] = None,
        role_position: Optional[Callable[[str], str]] = None,
        is_trap_bond: Optional[Callable[[str], bool]] = None,
        has_roster_evidence: bool = True,
        opening_signals: Sequence[Any] = (),
        stage_key: str = "",
        round_num: int = 0,
    ) -> LineupCommitmentState:
        """输入按契合度降序排列的攻略候选，更新锁定状态并返回最新状态。

        说明：`ranked_guides` 的 score 必须是**未叠加惯性加分的原始分**（由调用方保证），
        锁定与换阵判定均基于原始分分差，惯性加分只用于对外排序与投票。

        `stage_key` / `round_num`：当前对局的阶段码与回合号。二者任一非空时启用「同回合去重」：
        同一回合/阶段内被反复观测（例如商店/装备/站位等只读查询各触发一次评估）只累计 1 次换阵领先，
        绝不因同一帧的多次查询把 `pivot_streak` 刷满而误换阵。不传时保持原有「每次观测各计 1 次」语义。
        """
        plane = max(1, min(3, int(stage_plane or 1)))
        observe_key = self._observe_key(stage_key=stage_key, round_num=round_num)
        ranked = [
            cand
            for cand in (GuideCandidate.from_any(item) for item in (ranked_guides or ()))
            if cand.guide_id
        ]
        if not ranked:
            return self.state
        for cand in ranked:
            self._register(cand)
            self._register_stage_roles(cand, plane)
        self._register_opening_signals(opening_signals)

        state = self.state
        if not state.locked_guide_id:
            if not has_roster_evidence and not self._high_signal_seen:
                return state
            best = ranked[0]
            if best.score <= 0.0:
                return state
            self._commit(
                best,
                plane,
                ranked=ranked,
                is_carry_role=is_carry_role,
                role_position=role_position,
                reason="opening_lock",
            )
            state = self.state
            state.switch_count = 0
            if self._high_signal_seen:
                state.opening_signal_consumed = True
            return state

        locked = self._find(ranked, state.locked_guide_id)
        if locked is not None:
            state.lock_score = float(locked.score)
            cached_stage = self._guide_stage_roles.get(locked.guide_id, {}).get(plane)
            if cached_stage:
                state.stage_roles = set(cached_stage)
            elif locked.stage_roles:
                state.stage_roles = set(_clean_names(locked.stage_roles))
            if not state.sibling_guide_ids:
                state.sibling_guide_ids = list(self._pick_siblings(ranked, locked))

        # 无棋盘证据的评估（如仅投资环境/策略打分）不参与换阵判定，避免误累计领先次数；
        # 唯一的例外是开局首次拿到 critical/high 级信号的定向换阵。
        if not has_roster_evidence and not (
            self._high_signal_seen and not state.opening_signal_consumed
        ):
            return state

        # 进入位面 2 之后默认锁死，不再摇摆
        if plane > 1:
            return state

        top = ranked[0]
        if top.guide_id == state.locked_guide_id:
            state.pivot_candidate_id = ""
            state.pivot_streak = 0
            return state

        reason = self._pivot_reason(top, is_trap_bond=is_trap_bond, observe_key=observe_key)
        if not reason:
            return state
        self._commit(
            top,
            plane,
            ranked=ranked,
            is_carry_role=is_carry_role,
            role_position=role_position,
            reason=reason,
        )
        self.state.switch_count = int(state.switch_count) + 1
        return self.state

    def commit_guide(
        self,
        guide_id: str,
        *,
        title: str = "",
        main_bond: str = "",
        carry_roles: Iterable[Any] = (),
        final_roles: Iterable[Any] = (),
        stage_roles: Iterable[Any] = (),
        score: float = 0.0,
        stage_plane: int = 1,
        is_carry_role: Optional[Callable[[str], bool]] = None,
        role_position: Optional[Callable[[str], str]] = None,
        sibling_guide_ids: Optional[Sequence[Any]] = None,
    ) -> LineupCommitmentState:
        """外部显式锁定一套攻略（供人工指定阵容 / 单测 / 回放复现使用）。"""
        cand = GuideCandidate(
            guide_id=str(guide_id or "").strip(),
            title=str(title or "").strip(),
            main_bond=str(main_bond or "").strip(),
            score=float(score or 0.0),
            carry_roles=_clean_names(carry_roles),
            final_roles=_clean_names(final_roles),
            stage_roles=_clean_names(stage_roles),
        )
        if not cand.guide_id:
            return self.state
        self._register(cand)
        siblings = None
        if sibling_guide_ids is not None:
            siblings = [
                str(gid).strip()
                for gid in sibling_guide_ids
                if str(gid or "").strip() and str(gid).strip() != cand.guide_id
            ][:MAX_SIBLING_GUIDES]
        self._commit(
            cand,
            max(1, min(3, int(stage_plane or 1))),
            ranked=[cand],
            is_carry_role=is_carry_role,
            role_position=role_position,
            reason="manual_commit",
            siblings=siblings,
        )
        return self.state

    # ------------------------------------------------------------------
    # 4. 内部实现
    # ------------------------------------------------------------------
    def _register(self, cand: GuideCandidate) -> None:
        gid = cand.guide_id
        if not gid:
            return
        if cand.title:
            self._guide_titles[gid] = cand.title
        if cand.main_bond:
            self._guide_main_bonds[gid] = cand.main_bond
        if cand.carry_roles:
            self._guide_carries[gid] = _clean_names(cand.carry_roles)
        if cand.final_roles:
            self._guide_final_roles[gid] = _clean_names(cand.final_roles)

    def _register_stage_roles(self, cand: GuideCandidate, plane: int) -> None:
        if not cand.guide_id or not cand.stage_roles:
            return
        bucket = self._guide_stage_roles.setdefault(cand.guide_id, {})
        bucket[int(plane)] = _clean_names(cand.stage_roles)

    def _register_opening_signals(self, opening_signals: Sequence[Any]) -> None:
        if self._high_signal_seen:
            return
        for signal in opening_signals or ():
            token = str(signal or "").strip().lower()
            if token and token in HIGH_SIGNAL_TIERS:
                self._high_signal_seen = True
                return

    @staticmethod
    def _find(ranked: Sequence[GuideCandidate], guide_id: str) -> Optional[GuideCandidate]:
        for cand in ranked:
            if cand.guide_id == guide_id:
                return cand
        return None

    @staticmethod
    def _observe_key(*, stage_key: str = "", round_num: int = 0) -> str:
        """构造「同回合/同阶段」观测去重键；两者皆空时返回空串（关闭去重，保持向后兼容）。"""
        stage = str(stage_key or "").strip()
        try:
            rn = int(round_num or 0)
        except (TypeError, ValueError):
            rn = 0
        if not stage and rn <= 0:
            return ""
        return f"{stage}|{rn}"

    def _pivot_reason(
        self,
        challenger: GuideCandidate,
        *,
        is_trap_bond: Optional[Callable[[str], bool]] = None,
        observe_key: str = "",
    ) -> str:
        state = self.state
        locked_bond = str(state.locked_main_bond or "").strip()
        if locked_bond and callable(is_trap_bond):
            try:
                if bool(is_trap_bond(locked_bond)):
                    state.pivot_candidate_id = challenger.guide_id
                    state.pivot_streak = max(1, int(state.pivot_streak))
                    return "trap_main_bond"
            except Exception:
                pass
        if self._high_signal_seen and not state.opening_signal_consumed:
            state.opening_signal_consumed = True
            state.pivot_candidate_id = challenger.guide_id
            state.pivot_streak = PIVOT_CONSECUTIVE_ROUNDS
            return "opening_high_signal"
        lead = float(challenger.score) - float(state.lock_score)
        if lead < PIVOT_SCORE_MARGIN:
            state.pivot_candidate_id = ""
            state.pivot_streak = 0
            state.pivot_last_key = ""
            return ""
        # 同回合/同阶段去重：同一观测键下的重复评估不得重复累计领先次数，
        # 避免商店/装备/站位等多个只读查询在同一帧把 pivot_streak 刷满而误换阵。
        same_observation = bool(
            observe_key
            and observe_key == state.pivot_last_key
            and challenger.guide_id == state.pivot_candidate_id
        )
        if challenger.guide_id == state.pivot_candidate_id:
            if not same_observation:
                state.pivot_streak = int(state.pivot_streak) + 1
                if observe_key:
                    state.pivot_last_key = observe_key
        else:
            state.pivot_candidate_id = challenger.guide_id
            state.pivot_streak = 1
            state.pivot_last_key = observe_key
        if lead >= PIVOT_SCORE_MARGIN and state.pivot_streak >= PIVOT_CONSECUTIVE_ROUNDS:
            return "dominant_lead"
        return ""

    def _pick_siblings(
        self,
        ranked: Sequence[GuideCandidate],
        locked: GuideCandidate,
    ) -> Tuple[str, ...]:
        # 以「已锁定的唯一主 C」为准（可能已按前排优先规则从 carry_roles 中筛选过）
        primary_key = normalize_role_key(self.state.locked_primary_carry)
        if not primary_key and locked.carry_roles:
            primary_key = normalize_role_key(locked.carry_roles[0])
        main_bond = str(locked.main_bond or "").strip()
        out: List[str] = []
        for cand in ranked:
            if cand.guide_id == locked.guide_id:
                continue
            same_primary = bool(
                primary_key and any(normalize_role_key(r) == primary_key for r in cand.carry_roles)
            )
            same_bond = bool(main_bond and cand.main_bond == main_bond)
            if not (same_primary or same_bond):
                continue
            out.append(cand.guide_id)
            if len(out) >= MAX_SIBLING_GUIDES:
                break
        return tuple(out)

    def _commit(
        self,
        cand: GuideCandidate,
        plane: int,
        *,
        ranked: Sequence[GuideCandidate],
        is_carry_role: Optional[Callable[[str], bool]] = None,
        role_position: Optional[Callable[[str], str]] = None,
        reason: str = "",
        siblings: Optional[Sequence[str]] = None,
    ) -> None:
        state = self.state
        self._register(cand)
        self._register_stage_roles(cand, plane)
        carry_roles = cand.carry_roles or self._guide_carries.get(cand.guide_id, ())
        final_roles = cand.final_roles or self._guide_final_roles.get(cand.guide_id, ())
        stage_roles = cand.stage_roles or self._guide_stage_roles.get(cand.guide_id, {}).get(plane, ())
        primary = self.select_primary_carry(
            carry_roles,
            final_roles,
            is_carry_role=is_carry_role,
            role_position=role_position,
        )
        state.locked_guide_id = cand.guide_id
        state.locked_guide_title = cand.title or self._guide_titles.get(cand.guide_id, "")
        state.locked_main_bond = cand.main_bond or self._guide_main_bonds.get(cand.guide_id, "")
        # P2-2：严禁用空串覆盖已锁定的唯一主 C（攻略缺 carry_roles 或定位回调判空时保持原锁定）
        if primary:
            state.locked_primary_carry = primary
        state.lock_plane = int(plane)
        state.lock_score = float(cand.score)
        core_roles: Set[str] = set(_clean_names(final_roles))
        core_roles |= set(_clean_names(carry_roles))
        if primary:
            core_roles.add(primary)
        state.target_core_roles = core_roles
        state.stage_roles = set(_clean_names(stage_roles)) or set(core_roles)
        state.pivot_candidate_id = ""
        state.pivot_streak = 0
        state.pivot_last_key = ""
        state.last_pivot_reason = reason
        if siblings is None:
            state.sibling_guide_ids = list(self._pick_siblings(ranked, cand))
        else:
            state.sibling_guide_ids = [str(gid) for gid in siblings][:MAX_SIBLING_GUIDES]


__all__ = [
    "HIGH_SIGNAL_TIERS",
    "INERTIA_BONUS_BY_PLANE",
    "MAX_SIBLING_GUIDES",
    "PIVOT_CONSECUTIVE_ROUNDS",
    "PIVOT_SCORE_MARGIN",
    "GuideCandidate",
    "LineupCommitmentManager",
    "LineupCommitmentState",
    "normalize_role_key",
]
