# -*- coding: utf-8 -*-
"""
core/state_machine/nodes/modals/danheng_bond_select.py - 丹恒双生 4 选 1 羁绊弹窗插件

细节修复落实：
1. 读取 self.policy_engine.main_bond（修正原先误写 target_main_bond 导致主羁绊 +100 加权永远失灵的 Bug）；
2. 从 TraitRegistry.get_twin_unit_groups() 与场/备战席槽位动态识别当前在场孪生角色，
   将临时赋能羁绊精准写入在场变体（均未识别到时回退该双体组首个默认角色）；
3. 实机 4 选 1 羁绊（召唤/连击/守护/反击）已全量录入，仅保留 TODO_ 占位前缀过滤作为兜底。
"""
from __future__ import annotations

import random
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from core.decision.mechanics.traits import get_trait_registry
from core.infra.action import ActionExecutor
from core.settings import extract_slot_role_name
from core.state_machine.base import ActionResult
from core.state_machine.context import PerceptionContext
from core.state_machine.flows import PickTopKAndConfirmFlow
from core.state_machine.nodes.modals.base import (
    SpecialModalContext,
    det_center,
    resolve_role_name,
)

_DEFAULT_TODO_PREFIX = "TODO_"
_DEFAULT_DANHENG_BONDS: Tuple[str, ...] = ("召唤", "连击", "守护", "反击")
_EXCLUDED_RANDOM_BONDS: Set[str] = {"反击"}


def match_danheng_bond_cards(
    cards_with_ocr: List[Tuple[Dict[str, Any], str]],
    dh_cfg: Dict[str, Any],
    *,
    todo_prefix: str = _DEFAULT_TODO_PREFIX,
) -> List[Tuple[Dict[str, Any], str]]:
    """匹配丹恒双生 4 选 1 羁绊弹窗卡片（自动跳过 TODO_ 占位，缺省回退真实 4 选 1：召唤/连击/守护/反击）。"""
    raw_candidates = list(dh_cfg.get("candidate_bonds") or [])
    by_bond = dh_cfg.get("by_bond") if isinstance(dh_cfg.get("by_bond"), dict) else {}
    for bk in by_bond.keys():
        if bk not in raw_candidates:
            raw_candidates.append(bk)

    prefix = str(todo_prefix or _DEFAULT_TODO_PREFIX)
    valid_bonds = [
        str(b).strip()
        for b in raw_candidates
        if str(b).strip() and not str(b).strip().startswith(prefix)
    ]
    if len(valid_bonds) < 2:
        valid_bonds = list(_DEFAULT_DANHENG_BONDS)

    valid_bonds.sort(key=len, reverse=True)
    matched: List[Tuple[Dict[str, Any], str]] = []
    seen_bonds: Set[str] = set()
    for card, txt in cards_with_ocr:
        clean_txt = "".join(str(txt or "").split())
        if not clean_txt:
            continue
        for bname in valid_bonds:
            if bname in clean_txt and bname not in seen_bonds:
                matched.append((card, bname))
                seen_bonds.add(bname)
                break
    return matched


def resolve_present_twin_targets(
    board_ledger: Any,
    ctx: PerceptionContext,
    policy_engine: Any = None,
    ui_keywords: Optional[Dict[str, Any]] = None,
) -> List[str]:
    """从 TraitRegistry.get_twin_unit_groups() + field/bench 动态查找当前在场孪生目标角色。"""
    dh_kw = (ui_keywords or {}).get("danheng_bond_select") or {}
    hint_roles = [str(r).strip() for r in (dh_kw.get("target_roles") or ()) if str(r).strip()]

    twin_groups: Tuple[Tuple[str, ...], ...] = ()
    try:
        twin_groups = get_trait_registry().get_twin_unit_groups()
    except Exception:
        twin_groups = ()

    target_group: Tuple[str, ...] = ()
    if twin_groups:
        if hint_roles:
            hint_set = set(hint_roles)
            for grp in twin_groups:
                if any(m in hint_set for m in grp):
                    target_group = grp
                    break
        if not target_group:
            target_group = twin_groups[0]
    elif hint_roles:
        target_group = tuple(hint_roles)

    if not target_group:
        return []

    target_set = set(target_group)
    present_field: List[str] = []
    present_bench: List[str] = []

    def _canonicalize_twin(raw: str) -> str:
        clean = str(raw or "").strip()
        if not clean:
            return ""
        if clean in target_set:
            return clean
        resolved = resolve_role_name(policy_engine, clean)
        if resolved in target_set:
            return resolved
        return ""

    if board_ledger is not None:
        for slot in getattr(board_ledger, "field_slots", ()) or ():
            if not getattr(slot, "is_occupied", False):
                continue
            cand = _canonicalize_twin(getattr(slot, "role_name", ""))
            if cand and cand not in present_field:
                present_field.append(cand)
        for slot in getattr(board_ledger, "bench_slots", ()) or ():
            if not getattr(slot, "is_occupied", False):
                continue
            cand = _canonicalize_twin(getattr(slot, "role_name", ""))
            if cand and cand not in present_bench:
                present_bench.append(cand)

    if not present_field and not present_bench and ctx is not None:
        for det in getattr(ctx, "detections", ()) or ():
            cls_name = det.get("class_name", "")
            if cls_name not in ("slot_front", "slot_bench"):
                continue
            cand = _canonicalize_twin(extract_slot_role_name(det))
            if not cand:
                continue
            if cls_name == "slot_front" and cand not in present_field:
                present_field.append(cand)
            elif cls_name == "slot_bench" and cand not in present_bench:
                present_bench.append(cand)

    if present_field:
        return present_field
    if present_bench:
        return present_bench
    return [target_group[0]]


class DanhengBondSelectHandler:
    """丹恒 4 选 1 羁绊弹窗插件。"""

    name = "danheng_bond_select"
    priority = 40

    def match(self, modal_ctx: SpecialModalContext) -> Optional[List[Tuple[Dict[str, Any], str]]]:
        dh_cfg = modal_ctx.special_cfg.get("danheng_bond_select") or {}
        dh_kw = modal_ctx.ui_keywords.get("danheng_bond_select") or {}
        todo_prefix = str(dh_kw.get("todo_prefix") or _DEFAULT_TODO_PREFIX)
        matched = match_danheng_bond_cards(
            modal_ctx.cards_with_ocr,
            dh_cfg,
            todo_prefix=todo_prefix,
        )
        return matched if len(matched) >= 2 else None

    def execute(
        self,
        modal_ctx: SpecialModalContext,
        matched: List[Tuple[Dict[str, Any], str]],
        executor: ActionExecutor,
    ) -> ActionResult:
        ctx = modal_ctx.ctx
        pe = modal_ctx.policy_engine
        bl = modal_ctx.board_ledger
        dh_cfg = modal_ctx.special_cfg.get("danheng_bond_select") or {}
        by_bond = dh_cfg.get("by_bond") if isinstance(dh_cfg.get("by_bond"), dict) else {}
        ov_bond_weights = (
            modal_ctx.special_prefs.get("danheng_bond_weights")
            if isinstance(modal_ctx.special_prefs.get("danheng_bond_weights"), dict)
            else {}
        )

        # 统计场上当前在场角色对应各候选羁绊的去重人数
        field_bond_counts: Dict[str, int] = {}
        seen_field_roles: Set[str] = set()
        if pe is not None:
            field_raw_roles: List[str] = []
            if bl is not None:
                for slot in getattr(bl, "field_slots", ()) or ():
                    if getattr(slot, "is_occupied", False):
                        rn = str(getattr(slot, "role_name", "") or "").strip()
                        if rn and rn.lower() != "empty":
                            field_raw_roles.append(rn)
            if not field_raw_roles and ctx is not None:
                for det in getattr(ctx, "detections", ()) or ():
                    if det.get("class_name") == "slot_front":
                        rn = extract_slot_role_name(det)
                        if rn and rn.lower() != "empty":
                            field_raw_roles.append(rn)
            for rn in field_raw_roles:
                std_r = resolve_role_name(pe, rn) or rn
                if not std_r or std_r in seen_field_roles:
                    continue
                seen_field_roles.add(std_r)
                bonds = (
                    pe._get_effective_role_bonds(std_r, raw_input=rn)
                    if hasattr(pe, "_get_effective_role_bonds")
                    else (pe.get_character_bonds(std_r) if hasattr(pe, "get_character_bonds") else [])
                )
                for b in bonds or ():
                    field_bond_counts[b] = field_bond_counts.get(b, 0) + 1

        max_field_cnt = max((field_bond_counts.get(bname, 0) for _, bname in matched), default=0)
        # 无任何对应羁绊且无显式覆写权重时：排除【反击】后在剩余选项中随机选定
        random_tiebreak_winner = ""
        if max_field_cnt == 0 and not ov_bond_weights:
            non_counter = [bname for _, bname in matched if bname not in _EXCLUDED_RANDOM_BONDS]
            pool = non_counter if non_counter else [bname for _, bname in matched]
            if pool:
                random_tiebreak_winner = random.choice(pool)

        # 修复细节①：读取 policy_engine.main_bond（仅当未设 main_bond 时兼容历史模拟对象）
        target_bond = ""
        if pe is not None:
            target_bond = str(
                getattr(pe, "main_bond", "") or getattr(pe, "target_main_bond", "") or ""
            ).strip()

        def _score_bond(bname: str) -> float:
            if bname in ov_bond_weights:
                try:
                    base = float(ov_bond_weights[bname])
                except (TypeError, ValueError):
                    base = 80.0
                if target_bond and bname == target_bond:
                    base += 100.0
                return base
            if max_field_cnt > 0:
                cnt = field_bond_counts.get(bname, 0)
                score = 100.0 * float(cnt)
                if target_bond and bname == target_bond:
                    score += 25.0
                return score
            # 场上无对应羁绊：若显式主羁绊命中则优先，否则按“排除反击后随机选”结果打分
            if target_bond and bname == target_bond and bname not in _EXCLUDED_RANDOM_BONDS:
                return 200.0
            if random_tiebreak_winner:
                if bname == random_tiebreak_winner:
                    return 150.0
                if bname in _EXCLUDED_RANDOM_BONDS:
                    return 10.0
                return 80.0
            entry = by_bond.get(bname)
            if isinstance(entry, dict):
                base = float(entry.get("weight", 75.0) or 75.0)
            elif isinstance(entry, (int, float)):
                base = float(entry)
            else:
                base = 75.0
            if target_bond and bname == target_bond:
                base += 100.0
            return base

        bond_by_id = {id(card): bname for card, bname in matched}
        recorded_targets: List[str] = []

        def _scorer(card: Dict[str, Any], _c: PerceptionContext) -> float:
            bname = bond_by_id.get(id(card), "")
            return _score_bond(bname)

        def _on_complete(
            selected: Sequence[Dict[str, Any]],
            cur_ctx: PerceptionContext,
            _exe: ActionExecutor,
        ) -> None:
            if not selected or bl is None or not hasattr(bl, "record_temporary_bond"):
                return
            winner_bond = bond_by_id.get(id(selected[0]), "")
            if not winner_bond:
                return
            targets = resolve_present_twin_targets(
                bl, cur_ctx, policy_engine=pe, ui_keywords=modal_ctx.ui_keywords
            )
            for target_role in targets:
                bl.record_temporary_bond(target_role, winner_bond)
                recorded_targets.append(target_role)

        flow = PickTopKAndConfirmFlow(
            scanner=lambda _c: [card for card, _ in matched],
            scorer=_scorer,
            top_k=1,
            confirm_locator=lambda _c: modal_ctx.modal_confirm_btn,
            on_complete=_on_complete,
            click_delay_s=0.15,
            dedup_same_button=False,
            picked_action_type="special_danheng_bond_picked",
            failed_action_type="special_danheng_bond_click_failed",
        )
        res = flow.run_detailed(ctx, executor)
        if not res.success or not res.selected_candidates:
            ranked = sorted(
                matched,
                key=lambda pair: (_score_bond(pair[1]), -det_center(pair[0])[0]),
                reverse=True,
            )
            fallback_bond = ranked[0][1] if ranked else ""
            return ActionResult(
                success=False,
                action_type="special_danheng_bond_click_failed",
                message=f"丹恒双生羁绊选择点击【{fallback_bond}】失败",
            )

        winner_bond = bond_by_id.get(id(res.selected_candidates[0]), "")
        winner_score = _score_bond(winner_bond)
        target_desc = ",".join(recorded_targets) if recorded_targets else "双生目标"
        return ActionResult(
            success=True,
            action_type="special_danheng_bond_picked",
            message=(
                f"丹恒双生羁绊已选定【{winner_bond}】(评分={winner_score:.1f}) "
                f"并记录至【{target_desc}】为本局生效羁绊"
            ),
        )


__all__ = [
    "DanhengBondSelectHandler",
    "match_danheng_bond_cards",
    "resolve_present_twin_targets",
]
