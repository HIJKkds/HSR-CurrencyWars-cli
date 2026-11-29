# -*- coding: utf-8 -*-
"""
core/state_machine/_runner/lifecycle.py - 单局生命周期重置与伙伴/状态协调器
"""
from __future__ import annotations

from typing import Any, Optional

from core.state_machine.base import StateID
from core.state_machine.context import PerceptionContext
from core.state_machine.match_state import GLOBAL_MATCH_STATE


class MatchLifecycleCoordinator:
    """负责单局生命周期重置、全局 HP 解析以及 GLOBAL_MATCH_STATE 与 SessionStore 协同。"""

    @staticmethod
    def resolve_current_hp(ctx: Optional[PerceptionContext], ledger: Optional[Any]) -> Optional[int]:
        hp_val = getattr(GLOBAL_MATCH_STATE, "hp", None)
        if hp_val is not None:
            return int(hp_val)
        extra = getattr(ctx, "extra_info", None) if ctx is not None else None
        if isinstance(extra, dict) and extra.get("hp") is not None:
            try:
                return int(extra["hp"])
            except (TypeError, ValueError):
                pass
        if ledger is not None:
            cur_hp = getattr(ledger, "current_hp", None)
            if cur_hp is not None:
                return int(cur_hp)
            pl_hp = getattr(ledger, "player_hp", None)
            if pl_hp is not None:
                return int(pl_hp)
        return None

    @staticmethod
    def reset_runtime_for_new_match(runner: Any) -> None:
        """新对局开启时同步重置台账、策略赋能状态、状态机历史与会话存储。"""
        runner._last_recorded_round = -1
        runner._last_partner_key = None
        if hasattr(runner.state_machine, "reset_history"):
            try:
                runner.state_machine.reset_history()
            except Exception:
                pass
        ledger = runner.board_ledger
        if ledger is not None:
            try:
                if hasattr(ledger, "reset_for_new_match"):
                    ledger.reset_for_new_match()
                else:
                    if hasattr(ledger, "clear"):
                        ledger.clear()
                    ledger.round_num = 1
                    if hasattr(ledger, "blocked_deploy_roles"):
                        ledger.blocked_deploy_roles.clear()
                    if hasattr(ledger, "empowered_synergy_roles"):
                        ledger.empowered_synergy_roles.clear()
                    if hasattr(ledger, "_combat_dispatched_in_round"):
                        ledger._combat_dispatched_in_round = False
                    if hasattr(ledger, "_settlement_advanced_in_round"):
                        ledger._settlement_advanced_in_round = False
            except Exception:
                pass
        pe = getattr(runner, "policy_engine", None)
        if pe is not None:
            try:
                if hasattr(pe, "reset_for_new_match"):
                    pe.reset_for_new_match()
                elif hasattr(pe, "sync_empowered_synergy_roles"):
                    pe.sync_empowered_synergy_roles({})
            except Exception:
                pass
        # 跨局「中途重进」补漏：清空上一局装备穿戴记忆与规则锁（不可脱改件/装备锁/权重加成）
        sm_em = getattr(getattr(runner, "state_machine", None), "equipment_mgr", None)
        bl_em = getattr(getattr(runner, "board_ledger", None), "equipment_mgr", None)
        equipment_mgr = sm_em or bl_em
        if equipment_mgr is not None and hasattr(equipment_mgr, "reset_for_new_match"):
            try:
                equipment_mgr.reset_for_new_match()
            except Exception:
                pass
        synergy_eng = getattr(runner.state_machine, "synergy_engine", None)
        if synergy_eng is not None and hasattr(synergy_eng, "set_empowered_synergy_roles"):
            try:
                synergy_eng.set_empowered_synergy_roles({})
            except Exception:
                pass
        if runner.session_store is not None and hasattr(runner.session_store, "start_new_match"):
            try:
                runner.session_store.start_new_match()
            except Exception:
                pass
        nodes_map = getattr(runner.state_machine, "nodes", None) or {}
        supply_node = nodes_map.get(StateID.SUPPLY)
        if supply_node is not None and hasattr(supply_node, "reset_for_new_match"):
            try:
                supply_node.reset_for_new_match()
            except Exception:
                pass

    @classmethod
    def sync_match_lifecycle_and_partner(
        cls,
        runner: Any,
        ctx: PerceptionContext,
        *,
        skip_perception_update: bool = False,
    ) -> None:
        """同步全局单局生命周期重置（防跨局污染）与开局 slot_partner 识别入库。"""
        if not skip_perception_update:
            extra = getattr(ctx, "extra_info", None)
            already_updated = isinstance(extra, dict) and extra.get("_ms_updated_frame_id") == id(ctx)
            if not already_updated:
                try:
                    GLOBAL_MATCH_STATE.update_from_perception(ctx)
                    if isinstance(extra, dict):
                        extra["_ms_updated_frame_id"] = id(ctx)
                except Exception:
                    pass

        cur_mid = str(getattr(GLOBAL_MATCH_STATE, "match_id", "") or "")
        if cur_mid and cur_mid != runner._last_match_id:
            runner._last_match_id = cur_mid
            cls.reset_runtime_for_new_match(runner)

        rec = getattr(GLOBAL_MATCH_STATE, "partner", None)
        if rec is not None:
            p_key = str(
                getattr(rec, "variant_id", None)
                or getattr(rec, "display_label", None)
                or getattr(rec, "name", None)
                or ""
            ).strip()
            if p_key and p_key != runner._last_partner_key:
                runner._last_partner_key = p_key
                if runner.session_store is not None:
                    try:
                        runner.session_store.record_event(
                            "partner_assigned",
                            {
                                "partner": getattr(rec, "display_label", p_key) or p_key,
                                "partner_name": getattr(rec, "name", p_key) or p_key,
                                "variant_id": getattr(rec, "variant_id", p_key) or p_key,
                            },
                            round_num=int(getattr(runner.board_ledger, "round_num", 1) or 1),
                        )
                        if hasattr(runner.session_store, "sync_from_match_state"):
                            runner.session_store.sync_from_match_state(GLOBAL_MATCH_STATE)
                    except Exception:
                        pass


__all__ = ["MatchLifecycleCoordinator"]
