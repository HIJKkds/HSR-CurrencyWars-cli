from __future__ import annotations
import logging
from typing import Any, Optional
from core.state_machine.base import StateID
from core.state_machine.context import PerceptionContext
from core.state_machine.match_state import GLOBAL_MATCH_STATE
logger = logging.getLogger("CurrencyWarRunner.Lifecycle")
def _call_if_available(target: Any, method: str, *args: Any) -> bool:
    """Best-effort `target.method(*args)`; returns True when the method exists and was invoked."""
    fn = getattr(target, method, None)
    if not callable(fn): return False
    try: fn(*args)
    except Exception: pass
    return True
def _reset_if_available(target: Any) -> bool: return _call_if_available(target, "reset_for_new_match")
class MatchLifecycleCoordinator:
    @staticmethod
    def resolve_current_hp(ctx: Optional[PerceptionContext], ledger: Optional[Any]) -> Optional[int]:
        hp_val = getattr(GLOBAL_MATCH_STATE, "hp", None)
        if hp_val is not None: return int(hp_val)
        extra = getattr(ctx, "extra_info", None) if ctx is not None else None
        if isinstance(extra, dict) and extra.get("hp") is not None:
            try: return int(extra["hp"])
            except (TypeError, ValueError): pass
        if ledger is None: return None
        for attr in ("current_hp", "player_hp"):
            value = getattr(ledger, attr, None)
            if value is not None: return int(value)
        return None
    @staticmethod
    def reset_runtime_for_new_match(runner: Any) -> None:
        runner._last_recorded_round, runner._last_partner_key = - 1, None
        match_id = str(getattr(GLOBAL_MATCH_STATE, "match_id", "") or getattr(runner, "_last_match_id", "") or "")
        telemetry = getattr(runner, "telemetry", None) or getattr(getattr(runner, "state_machine", None), "telemetry_collector", None)
        if telemetry is not None and hasattr(telemetry, "reset_for_new_match"):
            try: telemetry.reset_for_new_match(match_id)
            except Exception as exc: logger.warning("reset telemetry for new match failed: %s", exc)
        state_machine = runner.state_machine
        _call_if_available(state_machine, "reset_history")
        try:
            from core.state_machine.nodes.three_card_selector import _reset_three_card_refresh_state
            refresh_tracker = getattr(state_machine, "refresh_tracker", None)
            _reset_three_card_refresh_state(refresh_tracker, preserve_confirm_cooldown = False)
            if refresh_tracker is not None: _reset_three_card_refresh_state(None, preserve_confirm_cooldown = False)
        except Exception: pass
        lifecycle_ledger = runner.board_ledger
        if lifecycle_ledger is not None:
            try:
                if not _reset_if_available(lifecycle_ledger):
                    if hasattr(lifecycle_ledger, "clear"): lifecycle_ledger.clear()
                    lifecycle_ledger.round_num = 1
                    if hasattr(lifecycle_ledger, "blocked_deploy_roles"): lifecycle_ledger.blocked_deploy_roles.clear()
                    if hasattr(lifecycle_ledger, "empowered_synergy_roles"): lifecycle_ledger.empowered_synergy_roles.clear()
                    if hasattr(lifecycle_ledger, "_combat_dispatched_in_round"): lifecycle_ledger._combat_dispatched_in_round = False
                    if hasattr(lifecycle_ledger, "_settlement_advanced_in_round"): lifecycle_ledger._settlement_advanced_in_round = False
            except Exception: pass
        policy_engine = getattr(runner, "policy_engine", None)
        if policy_engine is not None:
            if not _reset_if_available(policy_engine): _call_if_available(policy_engine, "sync_empowered_synergy_roles", {})
        equipment_mgr = getattr(getattr(runner, "state_machine", None), "equipment_mgr", None) or getattr(getattr(runner, "board_ledger", None), "equipment_mgr", None)
        _reset_if_available(equipment_mgr)
        _call_if_available(getattr(state_machine, "synergy_engine", None), "set_empowered_synergy_roles", {})
        _call_if_available(runner.session_store, "start_new_match")
        _reset_if_available((getattr(state_machine, "nodes", None) or {}).get(StateID.SUPPLY))
    @classmethod
    def sync_match_lifecycle_and_partner(cls, runner: Any, ctx: PerceptionContext, *, skip_perception_update: bool = False) -> None:
        if not skip_perception_update:
            extra = getattr(ctx, "extra_info", None)
            already_updated = isinstance(extra, dict) and extra.get("_ms_updated_frame_id") == id(ctx)
            if not already_updated:
                try:
                    GLOBAL_MATCH_STATE.update_from_perception(ctx)
                    if isinstance(extra, dict): extra["_ms_updated_frame_id"] = id(ctx)
                except Exception: pass
        cur_mid = str(getattr(GLOBAL_MATCH_STATE, "match_id", "") or "")
        if cur_mid and cur_mid != runner._last_match_id:
            runner._last_match_id = cur_mid
            cls.reset_runtime_for_new_match(runner)
        partner = getattr(GLOBAL_MATCH_STATE, "partner", None)
        if partner is None: return
        p_key = str(getattr(partner, "variant_id", None) or getattr(partner, "display_label", None) or getattr(partner, "name", None) or "").strip()
        if not p_key or p_key == runner._last_partner_key: return
        runner._last_partner_key = p_key
        if runner.session_store is None: return
        try:
            runner.session_store.record_event("partner_assigned", {"partner": getattr(partner, "display_label", p_key) or p_key, "partner_name": getattr(partner, "name", p_key) or p_key, "variant_id": getattr(partner, "variant_id", p_key) or p_key}, round_num = int(getattr(runner.board_ledger, "round_num", 1) or 1))
            if hasattr(runner.session_store, "sync_from_match_state"): runner.session_store.sync_from_match_state(GLOBAL_MATCH_STATE)
        except Exception: pass
__all__ = ["MatchLifecycleCoordinator"]