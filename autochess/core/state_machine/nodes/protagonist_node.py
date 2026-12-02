# -*- coding: utf-8 -*-
"""
core/state_machine/nodes/protagonist_node.py - 主角光环选择独立状态节点 (StateID.PROTAGONIST_SELECT)

实机交互与决策规范（详见 docs/new_states_design_plan.md）：
1. 界面特征：2 个 slot_shop（左右光环卡）+ 2 个 btn_refresh（左右独立刷新，消耗金币）+
   多个 slot_front（最上方 y 最小为固定主角位，确认前不锁定可替换）+ num_gold + btn_battle，无 slot_bench；
2. 刷新决策：
   - 2 个 btn_refresh 按水平 x 坐标一一配对左右 2 张光环卡；
   - 空库或两张光环均未命中知识库时，禁止花金币盲刷，直接进入兜底选角确认；
   - 停止刷新条件（逻辑或 OR）：任一光环「命中当前场上/目标阵容适配角色」或「自身打分权重 >= 满意阈值」；
   - 未满足停止条件时，读取 num_gold 并调用全局 check_gold_intention(intent="protagonist_roll",
     extra_weight=+0.20)（走主角光环独立通道，遵守保底金币门槛与单节点刷新上限），
     通过则保留高分卡、点击分数较低那张卡对应的 btn_refresh；
3. 主角拖拽与光环确认：
   - 命中「当前场上 slot_front 已拥有适配角色」严格优先于纯高权重光环（多名命中时拖 score 最高者）；
   - 若靠光环权重高胜出（或仅命中未上场的目标阵容角色），按 SSOT（锁定主 C / 职责 主c·辅助·生存 /
     前后排站位）做确定性 Top-1 选人：前台/输出/默认光环优先唯一锁定主 C 与核心主 C，后台纯生存位
     （如符玄）绝不抢占前台输出光环；同一目标拖拽后进入等待感知，避免 2-cycle 互拖死循环；
   - 先完成光环刷新 -> 若最上方主角位 slot_front 还不是目标角色则拖拽就位 -> 点选目标光环 slot_shop 再点 btn_battle 确认。
4. 核心阵容守卫（绝不把主角光环浪费给无关凑数角色）：
   - 收集本局核心阵容角色集（锁定主 C + 官方攻略目标角色 + 主羁绊成员 + 心愿单角色）；
   - 光环适配命中只认核心阵容角色，仅命中凑数角色时显著降权且不触发满意止刷；
   - 光环授予人选严格限定在场上核心阵容候选内，仅当场上 0 名核心角色时才回退全场。
"""
from __future__ import annotations

import logging
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from core.decision.board_ledger import BoardLedger
from core.decision.currency_war_policy import CurrencyWarPolicyEngine
from core.decision.economy_willingness import check_gold_intention
from core.decision.mechanics.traits import get_trait_registry
from core.infra.action import ActionExecutor
from core.season.fuzzy_matcher import ProtagonistHaloMatcher
from core.season.repository import get_data_repository
from core.settings import extract_slot_center, extract_slot_role_name
from core.state_machine.base import ActionResult, BaseStateNode, StateID
from core.state_machine.context import PerceptionContext
from core.state_machine.nodes.shared_helpers import (
    _drag_safe,
    _extract_slot_ocr_if_needed,
    _get_card_ocr_text,
)
from core.state_machine.subtasks import (
    _click_card_and_confirm,
    click_target,
    extract_detection_ocr_text,
    find_confirm_target,
    get_ctx_resolution,
)

logger = logging.getLogger("StateNodes.Protagonist")

_RE_INT = re.compile(r"\d+")
_DEFAULT_SATISFACTORY_WEIGHT = 80.0
_DEFAULT_GOLD_WILLINGNESS_EXTRA_WEIGHT = 0.20
_MAX_PROTAGONIST_REFRESHES = 4  # 单次主角光环选择安全刷新上限：防刷空
_DRAG_REPEAT_GUARD_S = 1.2  # 单目标重复拖拽保护窗口（秒）
# 主角光环确定性 Top-1 选人分层（仅用于分层排序，不改变角色原始评分）
_PICK_TIER_BACKROW_SURVIVAL_BLOCKED = -1.0e6  # 后台纯生存位（如符玄）绝不可抢前台/输出光环
_PICK_TIER_LOCKED_PRIMARY_CARRY = 1.0e5  # 未持有光环的唯一锁定主 C
_PICK_TIER_MAIN_CARRY = 1.0e3  # SSOT 职责为「主c」
_PICK_TIER_FRONT_ROW = 1.0e2  # 非主 c 但站前排的输出位
_PICK_TIER_SURVIVAL_ONLY = 1.0e3  # 防御/生存向光环：优先生存位
_PICK_TIER_SUPPORT = 5.0e2  # 防御/生存向光环：其次辅助位


def _det_center(det: Dict[str, Any]) -> Tuple[int, int]:
    c = extract_slot_center(det)
    if c and c != (0, 0):
        return int(c[0]), int(c[1])
    b = det.get("box")
    if isinstance(b, (list, tuple)) and len(b) >= 4 and float(b[2]) > float(b[0]):
        return int(round((float(b[0]) + float(b[2])) * 0.5)), int(round((float(b[1]) + float(b[3])) * 0.5))
    return (0, 0)


def _get_empty_placeholders() -> Tuple[str, ...]:
    try:
        kw = get_data_repository().get_ui_keywords("protagonist")
        vals = kw.get("empty_placeholders") if isinstance(kw, dict) else None
        if isinstance(vals, (list, tuple)) and vals:
            return tuple(str(v).strip().lower() for v in vals if str(v).strip())
    except Exception:
        pass
    return ("empty", "空", "unknown")


def _is_special_protagonist_excluded(role_name: str, det: Optional[Dict[str, Any]] = None) -> bool:
    clean = (role_name or "").strip()
    if not clean or clean.lower() in _get_empty_placeholders():
        return True
    try:
        if get_trait_registry().is_special_entity(clean):
            return True
    except Exception:
        pass
    return False


class ProtagonistSelectStateNode(BaseStateNode):
    """主角光环选择独立状态节点 (StateID.PROTAGONIST_SELECT)"""

    state_id = getattr(StateID, "PROTAGONIST_SELECT", StateID.UNKNOWN)

    def __init__(
        self,
        policy_engine: Optional[CurrencyWarPolicyEngine] = None,
        board_ledger: Optional[BoardLedger] = None,
        session_store: Optional[Any] = None,
        refresh_tracker: Optional[Any] = None,
        halo_matcher: Optional[ProtagonistHaloMatcher] = None,
        satisfactory_weight: Optional[float] = None,
        gold_willingness_extra_weight: float = _DEFAULT_GOLD_WILLINGNESS_EXTRA_WEIGHT,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.policy_engine = policy_engine or CurrencyWarPolicyEngine()
        self.board_ledger = board_ledger
        self.session_store = session_store
        self.refresh_tracker = refresh_tracker
        self.halo_matcher = halo_matcher or ProtagonistHaloMatcher()
        self.satisfactory_weight: float = (
            float(satisfactory_weight)
            if satisfactory_weight is not None
            else float(getattr(self.halo_matcher, "default_satisfactory_weight", _DEFAULT_SATISFACTORY_WEIGHT))
        )
        self.gold_willingness_extra_weight = float(gold_willingness_extra_weight)
        # 单次选择会话的刷新计数与单目标防重复拖拽状态
        self._protagonist_refresh_count: int = 0
        self._last_drag_target_role: Optional[str] = None
        self._last_drag_target_ts: float = 0.0

    def reset_runtime_state(self) -> None:
        """重置单次主角光环选择的刷新计数与防重复拖拽状态（新局或新一轮选择前调用）。"""
        self._protagonist_refresh_count = 0
        self._last_drag_target_role = None
        self._last_drag_target_ts = 0.0

    def _resolve_role_name(self, raw_name: str) -> str:
        clean = str(raw_name or "").strip()
        if not clean or clean.lower() in _get_empty_placeholders():
            return ""
        if self.policy_engine is not None and hasattr(self.policy_engine, "resolve_role_name"):
            try:
                resolved = self.policy_engine.resolve_role_name(clean)
                if resolved:
                    return str(resolved).strip()
            except Exception:
                pass
        return clean

    def _score_role(self, role_name: str) -> float:
        if not role_name:
            return 0.0
        if self.policy_engine is not None:
            if hasattr(self.policy_engine, "_score_role_effective"):
                try:
                    return float(self.policy_engine._score_role_effective(role_name))
                except Exception:
                    pass
            if hasattr(self.policy_engine, "calculate_role_score"):
                try:
                    return float(self.policy_engine.calculate_role_score(role_name))
                except Exception:
                    pass
        return 100.0

    def _read_current_gold(self, ctx: PerceptionContext) -> int:
        dets = getattr(ctx, "detections", []) or []
        for d in dets:
            if d.get("class_name") == "num_gold":
                txt = extract_detection_ocr_text(d, ctx)
                m = _RE_INT.search(str(txt or ""))
                if m:
                    try:
                        return int(m.group(0))
                    except ValueError:
                        pass
                val = d.get("gold")
                if val is None:
                    val = d.get("extracted_value")
                if val is not None:
                    try:
                        return int(val)
                    except (TypeError, ValueError):
                        pass
        extra = getattr(ctx, "extra_info", None) or {}
        if extra.get("current_gold") is not None:
            try:
                return int(extra["current_gold"])
            except (TypeError, ValueError):
                pass
        if self.board_ledger is not None:
            return int(getattr(self.board_ledger, "current_gold", 0) or 0)
        return 0

    def _get_target_lineup_roles(self) -> Set[str]:
        """收集当前目标阵容 / 主羁绊期望角色集合"""
        roles: Set[str] = set()
        pe = self.policy_engine
        if pe is None:
            return roles
        try:
            main_bond = getattr(pe, "main_bond", None)
            if main_bond and hasattr(pe, "get_bond_characters"):
                for r in pe.get_bond_characters(main_bond) or []:
                    rn = self._resolve_role_name(r)
                    if rn:
                        roles.add(rn)
            for attr in ("wishlist_roles", "target_roles", "core_carry_roles"):
                for r in getattr(pe, attr, None) or []:
                    rn = self._resolve_role_name(r)
                    if rn:
                        roles.add(rn)
            # 融合推理模型当前激活官方攻略的目标角色与核心主 C
            active_guide = getattr(pe, "active_guide_summary", None)
            if isinstance(active_guide, dict):
                for key in ("stage_roles", "final_roles", "carry_roles"):
                    for r in active_guide.get(key) or ():
                        rn = self._resolve_role_name(r)
                        if rn:
                            roles.add(rn)
        except Exception:
            pass
        return roles

    def _get_bond_member_roles(self, bond_name: str) -> Set[str]:
        """收集指定羁绊的全部成员角色（引擎 API 优先，回退角色-羁绊反查表）。"""
        members: Set[str] = set()
        bond = str(bond_name or "").strip()
        pe = self.policy_engine
        if not bond or pe is None:
            return members
        getter = getattr(pe, "get_bond_characters", None)
        if callable(getter):
            try:
                for r in getter(bond) or ():
                    rn = self._resolve_role_name(r)
                    if rn:
                        members.add(rn)
            except Exception:
                pass
        if members:
            return members
        char_bonds = getattr(pe, "_char_bonds", None)
        if isinstance(char_bonds, dict):
            for role, bonds in char_bonds.items():
                try:
                    if bond in (bonds or ()):
                        rn = self._resolve_role_name(role)
                        if rn:
                            members.add(rn)
                except Exception:
                    continue
        return members

    def _get_core_lineup_roles(self) -> Set[str]:
        """收集「本局核心阵容」角色集，供主角光环授予守卫使用。

        数据来源并集（鸭子类型协同：优先消费引擎侧新 API，缺失时平滑回退）：
        1. engine.get_core_lineup_roles()（Worker 3 新增）；
        2. 唯一锁定主 C：engine.get_locked_primary_carry() / active_guide_summary 锁定主 C；
        3. 主羁绊 main_bond 全部成员；
        4. active_guide_summary 的 final_roles / stage_roles / carry_roles；
        5. wishlist_roles / target_roles / core_carry_roles。

        仅当「主羁绊 + 官方攻略 + 引擎核心阵容 + 锁定主 C」全部为空时返回空集，
        表示本局尚未确立阵容，不做过度限制。
        """
        empty: Set[str] = set()
        pe = self.policy_engine
        if pe is None:
            return empty
        guide = getattr(pe, "active_guide_summary", None)
        guide_dict: Dict[str, Any] = guide if isinstance(guide, dict) else {}

        locked_carry = self._resolve_locked_primary_carry()
        main_bond = str(getattr(pe, "main_bond", "") or "").strip()
        bond_members = self._get_bond_member_roles(main_bond) if main_bond else set()
        wish_roles: Set[str] = set()
        for attr in ("wishlist_roles", "target_roles", "core_carry_roles"):
            for r in getattr(pe, attr, None) or ():
                rn = self._resolve_role_name(r)
                if rn:
                    wish_roles.add(rn)
        guide_roles: Set[str] = set()
        for key in ("final_roles", "stage_roles", "carry_roles"):
            for r in guide_dict.get(key) or ():
                rn = self._resolve_role_name(r)
                if rn:
                    guide_roles.add(rn)

        # 引擎侧权威核心阵容（Worker 3 新增 API，兼容 lineup_commitment 提供的同一语义）
        engine_roles: Set[str] = set()
        core_getter = getattr(pe, "get_core_lineup_roles", None)
        if callable(core_getter):
            try:
                for r in core_getter() or ():
                    rn = self._resolve_role_name(r)
                    if rn:
                        engine_roles.add(rn)
            except Exception:
                pass
        commitment = getattr(pe, "lineup_commitment", None)
        if commitment is not None and hasattr(commitment, "get_core_lineup_roles"):
            try:
                core_roles_raw = commitment.get_core_lineup_roles(bond_members, wish_roles)
            except TypeError:
                try:
                    core_roles_raw = commitment.get_core_lineup_roles()
                except Exception:
                    core_roles_raw = ()
            except Exception:
                core_roles_raw = ()
            for r in core_roles_raw or ():
                rn = self._resolve_role_name(r)
                if rn:
                    engine_roles.add(rn)

        has_lineup_basis = bool(
            locked_carry or main_bond or guide_roles or wish_roles or engine_roles
        )
        if not has_lineup_basis:
            # 主羁绊与官方攻略均未确定时不做过度限制，保持既有兜底语义
            return empty
        roles: Set[str] = set(engine_roles) | bond_members | wish_roles | guide_roles
        if locked_carry:
            roles.add(locked_carry)
        return roles

    def _resolve_locked_primary_carry(self) -> str:
        """解析本局唯一锁定主 C（引擎 API -> lineup_commitment -> active_guide_summary）。"""
        pe = self.policy_engine
        if pe is None:
            return ""
        candidates = [""]
        carry_getter = getattr(pe, "get_locked_primary_carry", None)
        if callable(carry_getter):
            try:
                candidates.append(str(carry_getter() or ""))
            except Exception:
                pass
        commitment = getattr(pe, "lineup_commitment", None)
        if commitment is not None and hasattr(commitment, "get_locked_primary_carry"):
            try:
                candidates.append(str(commitment.get_locked_primary_carry() or ""))
            except Exception:
                pass
        guide = getattr(pe, "active_guide_summary", None)
        if isinstance(guide, dict):
            for key in ("locked_primary_carry", "primary_carry", "main_carry"):
                raw = guide.get(key)
                if isinstance(raw, str):
                    candidates.append(raw)
        for raw in candidates:
            clean = str(raw or "").strip()
            if not clean:
                continue
            rn = self._resolve_role_name(clean)
            if rn:
                return rn
        return ""

    def _pair_refresh_buttons(
        self,
        shop_cards: List[Dict[str, Any]],
        refresh_btns: List[Dict[str, Any]],
    ) -> Dict[int, Optional[Dict[str, Any]]]:
        """按水平中心 x 坐标将左右 2 个 btn_refresh 分别配对到 2 张 slot_shop 光环卡"""
        mapping: Dict[int, Optional[Dict[str, Any]]] = {i: None for i in range(len(shop_cards))}
        if not shop_cards or not refresh_btns:
            return mapping
        card_order = sorted(range(len(shop_cards)), key=lambda i: _det_center(shop_cards[i])[0])
        btn_order = sorted(refresh_btns, key=lambda b: _det_center(b)[0])
        if len(card_order) == len(btn_order):
            for idx, btn in zip(card_order, btn_order):
                mapping[idx] = btn
            return mapping
        # 数量不等时按最近水平距离配对
        for idx in card_order:
            cx = _det_center(shop_cards[idx])[0]
            best_btn = min(btn_order, key=lambda b: abs(_det_center(b)[0] - cx))
            mapping[idx] = best_btn
        return mapping

    def _get_role_cost(self, role_name: str) -> Optional[int]:
        pe = self.policy_engine
        if pe is None or not role_name:
            return None
        try:
            char_costs = getattr(pe, "_char_costs", None)
            if isinstance(char_costs, dict):
                std = self._resolve_role_name(role_name) or role_name
                if std in char_costs:
                    return int(char_costs[std])
                if role_name in char_costs:
                    return int(char_costs[role_name])
        except Exception:
            pass
        return None

    def _get_role_bonds(self, role_name: str) -> List[str]:
        pe = self.policy_engine
        if pe is None or not role_name:
            return []
        try:
            if hasattr(pe, "get_character_bonds"):
                return list(pe.get_character_bonds(role_name) or [])
        except Exception:
            pass
        return []

    def _read_current_hp(self, ctx: PerceptionContext) -> Optional[int]:
        ctx_extra = getattr(ctx, "extra_info", None)
        if isinstance(ctx_extra, dict) and ctx_extra.get("hp") is not None:
            try:
                return int(ctx_extra["hp"])
            except (TypeError, ValueError):
                pass
        ctx_hp = getattr(ctx, "hp", None)
        if ctx_hp is not None:
            try:
                return int(ctx_hp)
            except (TypeError, ValueError):
                pass
        try:
            from core.state_machine.match_state import GLOBAL_MATCH_STATE

            ms_hp = getattr(GLOBAL_MATCH_STATE, "hp", None)
            if ms_hp is not None:
                return int(ms_hp)
        except Exception:
            pass
        return None

    def _get_existing_halo_roles(self) -> Set[str]:
        """收集本局已持有主角光环的角色集合（主角光环会互相覆盖，已选角色不可再次作为可选对象）。"""
        haloed: Set[str] = set()
        try:
            from core.state_machine.match_state import GLOBAL_MATCH_STATE

            if hasattr(GLOBAL_MATCH_STATE, "get_roles_with_protagonist_halo"):
                for raw_r in GLOBAL_MATCH_STATE.get_roles_with_protagonist_halo():
                    rn = self._resolve_role_name(raw_r) or str(raw_r or "").strip()
                    if rn:
                        haloed.add(rn)
        except Exception:
            pass

        if self.session_store is not None:
            try:
                events = getattr(self.session_store, "events", None)
                if events is None and hasattr(self.session_store, "get_events"):
                    events = self.session_store.get_events()
                for ev in events or ():
                    if isinstance(ev, dict) and ev.get("event_type") == "protagonist_selected":
                        payload = ev.get("payload") or {}
                        raw_r = payload.get("selected_role") or payload.get("selected") or ""
                        rn = self._resolve_role_name(raw_r) or str(raw_r or "").strip()
                        if rn:
                            haloed.add(rn)
            except Exception:
                pass
        return haloed

    def _evaluate_halo_card(
        self,
        card: Dict[str, Any],
        ctx: PerceptionContext,
        field_roles_set: Set[str],
        target_roles_set: Set[str],
        *,
        field_units: Optional[List[Dict[str, Any]]] = None,
        already_haloed_roles: Optional[Set[str]] = None,
        main_carry_role: str = "",
        locked_carry_role: str = "",
        current_gold: Optional[int] = None,
        current_hp: Optional[int] = None,
        core_lineup_roles: Optional[Set[str]] = None,
    ) -> Dict[str, Any]:
        """识别单张光环卡 OCR，查库并接入 MatchRuleBus 评估角色适配命中、约束防呆与光环权重。

        核心阵容守卫（需求：主角光环绝不授予与本局主要阵容无关的凑数角色）：
        - 适配命中只认「场上合规 ∩ core_lineup_roles」；
        - 仅命中凑数角色时显著降权且不触发 satisfactory（绝不因此停止刷新）。
        """
        raw_text = _get_card_ocr_text(card, ctx)
        matched_entry: Optional[Dict[str, Any]] = None
        match_score = 0.0
        if raw_text and self.halo_matcher is not None and getattr(self.halo_matcher, "entries", None):
            matched_entry, match_score = self.halo_matcher.match(raw_text)

        title = ""
        halo_id = ""
        base_weight = 0.0
        suitable_roles: List[str] = []
        suitable_bonds: List[str] = []
        if matched_entry:
            title = str(matched_entry.get("title") or "").strip()
            halo_id = str(matched_entry.get("halo_id") or matched_entry.get("content_id") or title).strip()
            try:
                base_weight = float(matched_entry.get("weight", 0.0) or 0.0)
            except (TypeError, ValueError):
                base_weight = 0.0
            for r in matched_entry.get("suitable_roles") or []:
                rn = self._resolve_role_name(r)
                if rn and rn not in suitable_roles:
                    suitable_roles.append(rn)
            suitable_bonds = [str(b).strip() for b in (matched_entry.get("suitable_bonds") or []) if str(b).strip()]

        # 接入 MatchRuleBus ⑥ 号光环选人防呆槽（零硬编码中文光环名）
        rule_blocked = False
        avoid_main_carry = False
        prefer_main_carry = False
        prefer_low_weight_role = False
        rule_score_delta = 0.0
        haloed_set: Set[str] = set(already_haloed_roles or ())
        legal_field_roles: Set[str] = {r for r in field_roles_set if r not in haloed_set}
        role_eval_deltas: Dict[str, float] = {}
        halo_lookup_token = title or halo_id
        if halo_lookup_token:
            try:
                from core.decision.match_rule_bus import get_match_rule_bus

                bus = get_match_rule_bus()
                global_ev = bus.evaluate_halo_for_role(
                    halo_lookup_token,
                    "",
                    gold=current_gold,
                    hp=current_hp,
                )
                avoid_main_carry = bool(global_ev.avoid_main_carry)
                prefer_main_carry = bool(global_ev.prefer_main_carry)
                prefer_low_weight_role = bool(global_ev.prefer_low_weight_role)
                if not global_ev.allowed:
                    rule_blocked = True
                    rule_score_delta += global_ev.score_delta

                units_for_eval = field_units or []
                if units_for_eval:
                    unit_costs = [self._get_role_cost(u["role_name"]) for u in units_for_eval]
                    valid_costs = [int(c) for c in unit_costs if c is not None]
                    board_max_cost = max(valid_costs) if valid_costs else None
                    suitable_set = set(suitable_roles)
                    allowed_roles: Set[str] = set()
                    best_unit_delta: Optional[float] = None
                    for u, u_cost in zip(units_for_eval, unit_costs):
                        rn = u["role_name"]
                        u_ev = bus.evaluate_halo_for_role(
                            halo_lookup_token,
                            rn,
                            role_cost=u_cost,
                            role_bonds=self._get_role_bonds(rn),
                            is_main_carry=(bool(main_carry_role) and rn == main_carry_role),
                            is_special_entity=_is_special_protagonist_excluded(rn, u.get("det")),
                            has_existing_halo=(rn in haloed_set),
                            gold=current_gold,
                            hp=current_hp,
                            board_max_cost=board_max_cost,
                            is_recommended_role=(rn in suitable_set) if suitable_set else False,
                        )
                        role_eval_deltas[rn] = float(u_ev.score_delta)
                        if u_ev.avoid_main_carry:
                            avoid_main_carry = True
                        if u_ev.prefer_main_carry:
                            prefer_main_carry = True
                        if u_ev.prefer_low_weight_role:
                            prefer_low_weight_role = True
                        if u_ev.allowed:
                            allowed_roles.add(rn)
                            if best_unit_delta is None or u_ev.score_delta > best_unit_delta:
                                best_unit_delta = float(u_ev.score_delta)
                    legal_field_roles = allowed_roles
                    if not allowed_roles:
                        rule_blocked = True
                        rule_score_delta -= 150.0
                    elif best_unit_delta is not None and best_unit_delta > 0.0:
                        rule_score_delta += best_unit_delta
            except Exception as exc:
                logger.debug("MatchRuleBus 光环防呆评估失败: %s", exc)

        # 命中当前场上已拥有且合规的适配角色（仅限当前画面 slot_front）
        matched_field_roles = [r for r in suitable_roles if r in field_roles_set and r in legal_field_roles]
        matched_target_roles = [r for r in suitable_roles if r in target_roles_set]

        # 核心阵容守卫：适配命中严格限定在本局核心阵容内，命中的无关凑数角色单独记档
        core_roles: Set[str] = {str(r).strip() for r in (core_lineup_roles or ()) if str(r).strip()}
        matched_filler_roles: List[str] = []
        if core_roles:
            matched_filler_roles = [r for r in matched_field_roles if r not in core_roles]
            matched_field_roles = [r for r in matched_field_roles if r in core_roles]
        filler_only = bool(matched_filler_roles) and not matched_field_roles

        # 羁绊辅助加分（用于区分同梯度非角色命中光环）
        bond_bonus = 0.0
        main_bond = getattr(self.policy_engine, "main_bond", None) if self.policy_engine else None
        if main_bond and main_bond in suitable_bonds:
            bond_bonus = 10.0

        # 接入阵容推理模型（结合当前棋盘与 Top-K 官方攻略共识，介入主角光环选卡权重与满意判定）
        model_halo_bonus = 0.0
        model_halo_tags: List[str] = []
        scorer = getattr(self.policy_engine, "lineup_model_scorer", None) if self.policy_engine else None
        if scorer is not None and getattr(scorer, "has_guides", False) and hasattr(scorer, "score_protagonist_halo"):
            try:
                from core.decision.lineup_model_scorer import collect_live_match_context

                mctx = collect_live_match_context(self.policy_engine)
                model_halo_bonus, model_halo_tags = scorer.score_protagonist_halo(
                    title or halo_id,
                    raw_text,
                    owned_roles=list(field_roles_set),
                    stage_plane=max(2, int(mctx.get("stage_plane", 2))),
                    environment=mctx.get("environment", ""),
                    strategies=mctx.get("strategies", ()),
                    items=mctx.get("items", ()),
                    main_bond=str(main_bond or ""),
                )
            except Exception:
                model_halo_bonus = 0.0

        # 仅命中无关凑数角色时明显降权（-30），鼓励经济允许时刷出适配本局主阵容/主 C 的光环
        filler_only_penalty = -30.0 if filler_only else 0.0
        eff_weight = base_weight + bond_bonus + rule_score_delta + model_halo_bonus + filler_only_penalty

        # 满意止刷判定：唯一锁定主 C 尚无光环时收紧——仅「命中主 C 适配」或「高阶 T0 输出光环」才止刷，
        # 其他光环继续积极刷新，避免早早止损错失主 C 专属光环。
        locked_carry_pending = bool(
            locked_carry_role
            and locked_carry_role not in haloed_set
            and any(u["role_name"] == locked_carry_role for u in (field_units or ()))
        )
        if locked_carry_pending:
            carry_hit = locked_carry_role in matched_field_roles
            high_tier_output = bool(
                not filler_only
                and not avoid_main_carry
                and not prefer_low_weight_role
                and base_weight >= max(90.0, self.satisfactory_weight * 1.15)
            )
            satisfactory = bool(not rule_blocked and (carry_hit or high_tier_output))
        else:
            satisfactory = (
                not rule_blocked
                and (
                    bool(matched_field_roles)
                    or (not filler_only and base_weight >= self.satisfactory_weight)
                    or (not filler_only and model_halo_bonus >= 22.0 and eff_weight >= self.satisfactory_weight * 0.85)
                )
            )

        # 若命中多名场上适配角色，按 calculate_role_score 选权重最高者
        best_matched_field_role: Optional[str] = None
        best_matched_field_role_score = 0.0
        if matched_field_roles:
            best_matched_field_role = max(matched_field_roles, key=self._score_role)
            best_matched_field_role_score = self._score_role(best_matched_field_role)

        return {
            "card": card,
            "raw_text": raw_text,
            "matched": matched_entry is not None,
            "match_score": match_score,
            "title": title or (raw_text[:16] if raw_text else "未知光环"),
            "halo_id": halo_id or title or (raw_text[:16] if raw_text else "未知光环"),
            "base_weight": base_weight,
            "effective_weight": eff_weight,
            "matched_field_roles": matched_field_roles,
            "matched_filler_roles": matched_filler_roles,
            "matched_target_roles": matched_target_roles,
            "core_lineup_roles": sorted(core_roles),
            "filler_only_penalty": filler_only_penalty,
            "best_matched_field_role": best_matched_field_role,
            "best_matched_field_role_score": best_matched_field_role_score,
            "satisfactory": satisfactory,
            "rule_blocked": rule_blocked,
            "avoid_main_carry": avoid_main_carry,
            "prefer_main_carry": prefer_main_carry,
            "prefer_low_weight_role": prefer_low_weight_role,
            "legal_field_roles": legal_field_roles,
            "role_eval_deltas": role_eval_deltas,
            "center": _det_center(card),
        }

    def _choose_highest_field_role(
        self,
        field_units: List[Dict[str, Any]],
        *,
        locked_carry: str = "",
        offensive: bool = True,
    ) -> Optional[Dict[str, Any]]:
        """确定性 Top-1 选人（替代旧「取第 2 名」，从数学上杜绝互拖乒乓）。

        消费已有 SSOT（get_character_role_types / is_front_row_role / 锁定主 C）：
        - 默认/输出/前台类光环（offensive=True）：优先未持有光环的唯一锁定主 C，其次是核心
          主c / 前排输出；后台纯生存位（非主c，如符玄）不得抢占前台/输出光环。
        - 仅当光环规则显式属于 avoid_main_carry / prefer_low_weight_role / 生存防御向时
          （offensive=False），才按职责优先匹配生存/辅助位。
        """
        unique_by_role: Dict[str, Dict[str, Any]] = {}
        for u in field_units:
            rn = u["role_name"]
            if rn not in unique_by_role:
                unique_by_role[rn] = u
        if not unique_by_role:
            return None

        pe = self.policy_engine

        def _role_types(rn: str) -> Set[str]:
            try:
                return set(pe.get_character_role_types(rn) or ()) if pe is not None else set()
            except Exception:
                return set()

        def _is_front(rn: str) -> bool:
            try:
                return bool(pe.is_front_row_role(rn)) if pe is not None else True
            except Exception:
                return True

        def _rank_key(u: Dict[str, Any]) -> Tuple[float, float, float]:
            rn = u["role_name"]
            types = _role_types(rn)
            is_main_c = "主c" in types
            is_survival_only = ("生存" in types) and not is_main_c
            is_back = not _is_front(rn)
            locked = 1.0 if (locked_carry and rn == locked_carry) else 0.0
            cx = -float(u["center"][0])
            if offensive:
                if is_back and is_survival_only:
                    # 后台纯生存位（如符玄）不得抢占前台/输出光环：压至最末
                    return (_PICK_TIER_BACKROW_SURVIVAL_BLOCKED, float(u["score"]), cx)
                base = float(u["score"])
                if locked:
                    base += _PICK_TIER_LOCKED_PRIMARY_CARRY
                elif is_main_c:
                    base += _PICK_TIER_MAIN_CARRY
                elif not is_back:
                    base += _PICK_TIER_FRONT_ROW
                return (base, 0.0 if is_back else 1.0, cx)
            # 防御/生存向：优先生存/辅助位，避免把防御光环浪费给主 C
            base = float(u["score"])
            if is_survival_only:
                base += _PICK_TIER_SURVIVAL_ONLY
            elif "辅助" in types:
                base += _PICK_TIER_SUPPORT
            return (base, 0.0 if is_back else 1.0, cx)

        ranked = sorted(unique_by_role.values(), key=_rank_key, reverse=True)
        return ranked[0] if ranked else None

    def _record_session_event(self, event_type: str, payload: Dict[str, Any], ctx: PerceptionContext) -> None:
        if self.session_store is None or not hasattr(self.session_store, "record_event"):
            return
        rnd = getattr(ctx, "round_num", None)
        if rnd is None and self.board_ledger is not None:
            rnd = getattr(self.board_ledger, "round_num", 1)
        try:
            self.session_store.record_event(event_type, payload, round_num=int(rnd or 1))
        except Exception as exc:
            logger.debug("记录 %s 事件失败: %s", event_type, exc)

    def step(self, ctx: PerceptionContext, executor: ActionExecutor) -> ActionResult:
        dets = getattr(ctx, "detections", []) or []
        shop_cards = [d for d in dets if d.get("class_name") == "slot_shop"]
        refresh_btns = [d for d in dets if d.get("class_name") == "btn_refresh"]
        front_slots = [d for d in dets if d.get("class_name") == "slot_front"]
        confirm_btn = find_confirm_target(ctx)

        if not shop_cards:
            return ActionResult(success=False, action_type="protagonist_no_cards", message="主角光环选择界面未检出 slot_shop")

        # 先按需对 2 张光环卡提取 OCR 文本
        _extract_slot_ocr_if_needed(shop_cards, ctx)

        # 1. 定位最上方固定主角位 slot_front（y 坐标最小），并解析当前场上全部已拥有 slot_front 角色
        protagonist_slot: Optional[Dict[str, Any]] = None
        protagonist_slot_role = ""
        field_units: List[Dict[str, Any]] = []
        if front_slots:
            protagonist_slot = min(front_slots, key=lambda d: _det_center(d)[1])
            for fs in front_slots:
                is_protag = fs is protagonist_slot
                raw_rn = extract_slot_role_name(fs)
                rn = self._resolve_role_name(raw_rn)
                if _is_special_protagonist_excluded(rn, fs):
                    continue
                if is_protag:
                    protagonist_slot_role = rn
                field_units.append({
                    "det": fs,
                    "role_name": rn,
                    "score": self._score_role(rn),
                    "center": _det_center(fs),
                    "is_protagonist_slot": is_protag,
                })

        # 同步推导主羁绊（基于当前场上全部有效槽位）
        if self.policy_engine is not None and field_units:
            try:
                self.policy_engine.derive_main_bond([u["role_name"] for u in field_units], [])
            except Exception:
                pass

        # 硬规则：主角光环会互相覆盖，已持有主角光环的角色不能再作为可选对象
        already_haloed_roles = self._get_existing_halo_roles()
        eligible_field_units = [u for u in field_units if u["role_name"] not in already_haloed_roles]
        all_roles_already_haloed = bool(field_units) and not eligible_field_units
        if already_haloed_roles and eligible_field_units:
            logger.info(
                "主角光环防覆盖过滤：排除已持有光环角色 %s，剩余可选角色 %s",
                sorted(already_haloed_roles),
                [u["role_name"] for u in eligible_field_units],
            )
        elif all_roles_already_haloed:
            logger.warning(
                "场上全部候选角色均已持有主角光环 %s，兜底将避开高分主C选择最低权重角色覆盖",
                sorted(already_haloed_roles),
            )

        candidate_units = eligible_field_units if eligible_field_units else field_units
        field_roles_set = {u["role_name"] for u in candidate_units}
        target_roles_set = {r for r in self._get_target_lineup_roles() if r not in already_haloed_roles}

        # 核心阵容守卫：光环授予人选严格限定在本局核心阵容角色内（0 名核心角色时回退全场）
        core_lineup_roles = self._get_core_lineup_roles()
        eligible_core_units = [u for u in candidate_units if u["role_name"] in core_lineup_roles]
        core_missing_on_field = bool(core_lineup_roles) and not eligible_core_units
        selection_pool = eligible_core_units if eligible_core_units else candidate_units
        core_restricted = bool(eligible_core_units) and bool(core_lineup_roles)
        if core_lineup_roles:
            logger.info(
                "主角光环核心阵容守卫：核心阵容=%s，合规核心候选=%s，候选池=%s",
                sorted(core_lineup_roles),
                [u["role_name"] for u in eligible_core_units],
                [u["role_name"] for u in selection_pool],
            )
        # 消费 SSOT：优先使用唯一锁定主 C（get_locked_primary_carry）；未锁定时回退场上最高分角色
        locked_carry_role = self._resolve_locked_primary_carry()
        main_carry_role = locked_carry_role
        if not main_carry_role and field_units:
            main_carry_role = max(field_units, key=lambda u: (u["score"], -u["center"][0]))["role_name"]
        current_gold_for_eval = self._read_current_gold(ctx)
        current_hp_for_eval = self._read_current_hp(ctx)

        # 2. 评估 2 张光环卡（含 MatchRuleBus ⑥ 号光环选人防呆槽与已选光环互斥过滤）
        evals = [
            self._evaluate_halo_card(
                card,
                ctx,
                field_roles_set,
                target_roles_set,
                field_units=candidate_units,
                already_haloed_roles=set() if all_roles_already_haloed else already_haloed_roles,
                main_carry_role=main_carry_role,
                locked_carry_role=locked_carry_role,
                current_gold=current_gold_for_eval,
                current_hp=current_hp_for_eval,
                core_lineup_roles=core_lineup_roles,
            )
            for card in shop_cards
        ]
        refresh_map = self._pair_refresh_buttons(shop_cards, refresh_btns)

        # 3. 刷新决策（空库或两张均未匹配到数据时禁止花金币盲刷）
        halo_db_nonempty = bool(self.halo_matcher is not None and getattr(self.halo_matcher, "entries", None))
        any_matched_in_db = any(e["matched"] for e in evals)
        any_satisfactory = any(e["satisfactory"] for e in evals)

        can_refresh_more = self._protagonist_refresh_count < _MAX_PROTAGONIST_REFRESHES
        if halo_db_nonempty and any_matched_in_db and not any_satisfactory and refresh_btns and can_refresh_more:
            current_gold = self._read_current_gold(ctx)
            pe = self.policy_engine
            min_gold_ov = (
                pe.get_effective_gold_floor()
                if (pe is not None and hasattr(pe, "get_effective_gold_floor"))
                else None
            )
            int_cap_ov = (
                pe.get_effective_interest_cap()
                if (
                    pe is not None
                    and hasattr(pe, "get_effective_interest_cap")
                    and (
                        getattr(pe, "runtime_modifiers", None) is not None
                        or getattr(getattr(pe, "special_overrides", None), "interest_cap_override", None) is not None
                    )
                )
                else None
            )
            live_hp = None
            live_stage = None
            live_max_pop = None
            ctx_extra = getattr(ctx, "extra_info", None)
            if isinstance(ctx_extra, dict):
                live_hp = ctx_extra.get("hp")
                live_stage = ctx_extra.get("stage_code") or ctx_extra.get("stage") or ctx_extra.get("_cached_stage_code")
            try:
                from core.state_machine.match_state import GLOBAL_MATCH_STATE

                if live_hp is None:
                    live_hp = getattr(GLOBAL_MATCH_STATE, "hp", None)
                if not live_stage:
                    live_stage = getattr(GLOBAL_MATCH_STATE, "stage", None)
                live_max_pop = getattr(GLOBAL_MATCH_STATE, "max_pop", None)
            except Exception:
                pass
            if live_max_pop is None and self.board_ledger is not None:
                live_max_pop = getattr(self.board_ledger, "max_capacity", None)

            wants_refresh = check_gold_intention(
                current_gold,
                field_units=[u["role_name"] for u in field_units],
                main_bond=getattr(pe, "main_bond", None),
                get_character_bonds=getattr(pe, "get_character_bonds", None),
                extra_weight=self.gold_willingness_extra_weight,
                min_gold_override=min_gold_ov,
                interest_cap_override=int_cap_ov,
                hp=live_hp,
                stage=live_stage,
                max_pop=live_max_pop,
                intent="protagonist_roll",
            )
            if wants_refresh:
                # 保留更高分那张兜底，只刷当前分数较低那张光环卡对应的 btn_refresh
                weak_idx = min(
                    range(len(evals)),
                    key=lambda i: (
                        1 if evals[i]["matched_field_roles"] else 0,
                        evals[i]["effective_weight"],
                        evals[i]["base_weight"],
                    ),
                )
                target_refresh_btn = refresh_map.get(weak_idx) or refresh_btns[0]
                if click_target(executor, target_refresh_btn, ctx=ctx):
                    self._protagonist_refresh_count += 1
                    self._record_session_event(
                        "protagonist_rerolled",
                        {
                            "refreshed_card_idx": weak_idx,
                            "refreshed_title": evals[weak_idx]["title"],
                            "gold": current_gold,
                        },
                        ctx,
                    )
                    return ActionResult(
                        success=True,
                        action_type="protagonist_rerolled",
                        message=(
                            f"未出现满意主角光环(当前金币={current_gold}, 意愿通过)，"
                            f"刷新弱卡[{weak_idx}]【{evals[weak_idx]['title']}】"
                        ),
                    )
                return ActionResult(
                    success=False,
                    action_type="protagonist_refresh_failed",
                    message="主角光环刷新按钮坐标无效或点击失败",
                )

        # 核心阵容守卫加固：核心阵容已确立但场上无核心角色，宁可跳过也不把光环授予凑数挂件
        if core_missing_on_field:
            logger.info(
                "主角光环核心阵容守卫：核心阵容=%s 但场上无核心角色，跳过授予（优先刷新/等待核心上阵）",
                sorted(core_lineup_roles),
            )
            return ActionResult(
                success=False,
                action_type="protagonist_skip_no_core",
                message="本局核心阵容已确立但场上无核心角色，跳过主角光环授予以避免光环落到凑数挂件",
            )

        # 4. 确定胜出光环与目标主角角色
        # 规则 1：命中「当前场上 slot_front 已拥有且合规适配角色」严格优先于纯高权重光环
        role_hit_evals = [e for e in evals if e["matched_field_roles"] and not e.get("rule_blocked", False)]
        selection_mode = "weight"
        target_role_entry: Optional[Dict[str, Any]] = None

        if role_hit_evals:
            selection_mode = "role_match"
            winner_eval = max(
                role_hit_evals,
                key=lambda e: (e["best_matched_field_role_score"], e["effective_weight"], -e["center"][0]),
            )
            desired_role_name = winner_eval["best_matched_field_role"]
            # 若目标角色已在主角位优先绑定主角位条目，否则取非主角位条目执行拖拽
            same_role_units = [u for u in selection_pool if u["role_name"] == desired_role_name]
            target_role_entry = next((u for u in same_role_units if u["is_protagonist_slot"]), None) or (
                same_role_units[0] if same_role_units else None
            )
        else:
            # 规则 2：以光环权重高判定（严守规则防呆，优先非 rule_blocked 卡）
            winner_eval = max(
                evals,
                key=lambda e: (
                    0 if e.get("rule_blocked", False) else 1,
                    1 if e["matched_target_roles"] else 0,
                    e["effective_weight"],
                    e["base_weight"],
                    -e["center"][0],
                ),
            )
            if all_roles_already_haloed:
                # 极端兜底：场上全部角色均已持有光环，选择最低权重角色避免覆盖主 C 光环
                unique_all: Dict[str, Dict[str, Any]] = {}
                for u in selection_pool:
                    rn = u["role_name"]
                    if rn not in unique_all or u["is_protagonist_slot"]:
                        unique_all[rn] = u
                target_role_entry = min(
                    unique_all.values(),
                    key=lambda u: (u["score"], 0 if u["is_protagonist_slot"] else 1, u["center"][0]),
                )
            else:
                legal_roles: Set[str] = set(winner_eval.get("legal_field_roles") or ())
                role_deltas: Dict[str, float] = dict(winner_eval.get("role_eval_deltas") or {})
                legal_units = [u for u in candidate_units if u["role_name"] in legal_roles] if legal_roles else []
                has_rule_constraint = bool(
                    winner_eval.get("avoid_main_carry", False)
                    or winner_eval.get("prefer_main_carry", False)
                    or winner_eval.get("prefer_low_weight_role", False)
                    or (legal_units and len(legal_units) < len(candidate_units))
                    or any(d > 0.0 for d in role_deltas.values())
                )
                # 核心阵容守卫优先：规则约束只在核心候选池内生效，绝不把光环让给无关凑数角色；
                # 仅当核心候选全部被规则禁止（如避开主 C / 费用限制）时，才回退到规则允许的普通角色池，
                # 绝不为了凑核心阵容而违反规则总线。
                pool_names = {u["role_name"] for u in selection_pool}
                legal_pool_units = [u for u in legal_units if u["role_name"] in pool_names]
                constraint_units = legal_pool_units or legal_units
                if has_rule_constraint and constraint_units:
                    # 存在规则约束（避开主 C / 优先低权重 / 优先主 C / 限定角色或费用）：在候选池合法角色中择优选择
                    unique_legal: Dict[str, Dict[str, Any]] = {}
                    for u in constraint_units:
                        rn = u["role_name"]
                        if rn not in unique_legal or u["is_protagonist_slot"]:
                            unique_legal[rn] = u
                    if winner_eval.get("prefer_low_weight_role", False):
                        target_role_entry = min(
                            unique_legal.values(),
                            key=lambda u: (
                                -role_deltas.get(u["role_name"], 0.0),
                                u["score"],
                                0 if u["is_protagonist_slot"] else 1,
                                u["center"][0],
                            ),
                        )
                    else:
                        target_role_entry = max(
                            unique_legal.values(),
                            key=lambda u: (
                                role_deltas.get(u["role_name"], 0.0),
                                u["score"],
                                1 if u["is_protagonist_slot"] else 0,
                                -u["center"][0],
                            ),
                        )
                else:
                    # 确定性 Top-1 选人：优先唯一锁定主 C / 核心主c / 前排输出，后台纯生存不抢前台输出光环
                    offensive = not (
                        winner_eval.get("avoid_main_carry", False)
                        or winner_eval.get("prefer_low_weight_role", False)
                    )
                    target_role_entry = self._choose_highest_field_role(
                        selection_pool,
                        locked_carry=locked_carry_role,
                        offensive=offensive,
                    )

        # 5. 若最上方主角位 slot_front 还不是目标主角角色，则先拖拽目标角色至主角位，下帧确认就位
        if (
            protagonist_slot is not None
            and target_role_entry is not None
            and not target_role_entry["is_protagonist_slot"]
            and target_role_entry["role_name"] != protagonist_slot_role
        ):
            target_role_name = target_role_entry["role_name"]
            now_ts = time.time()
            # 单节点单目标防重复拖拽：同一目标在保护窗口内再次命中时，不再重复拖拽，等待感知刷新
            if (
                self._last_drag_target_role == target_role_name
                and (now_ts - self._last_drag_target_ts) < _DRAG_REPEAT_GUARD_S
            ):
                return ActionResult(
                    success=False,
                    action_type="protagonist_awaiting_placement",
                    message=(
                        f"目标主角【{target_role_name}】已拖拽待就位，等待感知刷新后确认，避免重复拖拽"
                    ),
                )
            from_pt = target_role_entry["center"]
            to_pt = _det_center(protagonist_slot)
            cap_w, cap_h = get_ctx_resolution(ctx)
            if _drag_safe(executor, from_pt, to_pt, cap_w, cap_h):
                self._last_drag_target_role = target_role_name
                self._last_drag_target_ts = now_ts
                return ActionResult(
                    success=True,
                    action_type="protagonist_role_placed",
                    message=(
                        f"已将目标主角【{target_role_name}】({selection_mode}) "
                        f"拖至最上方主角位，等待下帧确认选定光环【{winner_eval['title']}】"
                    ),
                )
            return ActionResult(
                success=False,
                action_type="protagonist_drag_failed",
                message=f"拖拽角色【{target_role_name}】至主角位坐标非法",
            )

        # 6. 主角已就位 -> 点选胜出光环 slot_shop 并点击确认按钮 btn_battle
        if not _click_card_and_confirm(executor, winner_eval["card"], confirm_btn, ctx=ctx):
            return ActionResult(
                success=False,
                action_type="protagonist_click_failed",
                message=f"主角光环【{winner_eval['title']}】或确认按钮点击失败",
            )

        chosen_role = target_role_entry["role_name"] if target_role_entry else protagonist_slot_role
        chosen_halo_id = str(winner_eval.get("halo_id") or winner_eval["title"])
        if chosen_role:
            try:
                from core.state_machine.match_state import GLOBAL_MATCH_STATE
                GLOBAL_MATCH_STATE.assign_protagonist_halo(chosen_role, chosen_halo_id)
            except Exception:
                pass
        self._record_session_event(
            "protagonist_selected",
            {
                "selected_halo": winner_eval["title"],
                "halo_id": chosen_halo_id,
                "selected_role": chosen_role,
                "mode": selection_mode,
                "weight": winner_eval["base_weight"],
                "core_restricted": core_restricted,
                "core_lineup_roles": sorted(core_lineup_roles),
                "matched_filler_roles": list(winner_eval.get("matched_filler_roles") or ()),
            },
            ctx,
        )
        # 重置单节点刷新计数与拖拽保护，为下一次主角光环选择做准备
        self._protagonist_refresh_count = 0
        self._last_drag_target_role = None
        self._last_drag_target_ts = 0.0
        return ActionResult(
            success=True,
            action_type="protagonist_selected",
            message=(
                f"已选定主角光环【{winner_eval['title']}】"
                f"(模式={selection_mode}, 主角={chosen_role or '当前主角位'}, 核心阵容限定={core_restricted}) 并确认"
            ),
        )


__all__ = ["ProtagonistSelectStateNode"]
