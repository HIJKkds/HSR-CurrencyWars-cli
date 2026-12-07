from __future__ import annotations
import logging
from typing import Any, Dict, Optional
from core.state_machine.match_state import GLOBAL_MATCH_STATE
logger = logging.getLogger("CurrencyWarRunner.Telemetry"); _PERSISTED_ACTION_TYPES = frozenset({"env_selected", "strategy_selected", "dialogue_confirmed", "dialogue_option_selected", "protagonist_rerolled", "protagonist_selected", "protagonist_role_placed", "combat_started", "settlement_confirmed", "shop_buy", "buy_exp", "unit_deployment", "unit_replacement", "equip_item", "armament_box_picked",})
class RunnerTelemetryHook:
    @staticmethod
    def persist_action_if_needed(runner: Any, current_state_val: str, act_type: str, act_msg: str,) -> None:
        if runner.session_store is None or act_type not in _PERSISTED_ACTION_TYPES: return
        try:
            ev_payload: Dict[str, Any] = {"state": current_state_val, "message": act_msg}
            if act_type == "env_selected" and getattr(GLOBAL_MATCH_STATE, "investment_environment", None): ev_payload["environment"] = GLOBAL_MATCH_STATE.investment_environment
            elif act_type == "strategy_selected" and getattr(GLOBAL_MATCH_STATE, "investment_strategies", None): ev_payload["strategy"] = GLOBAL_MATCH_STATE.investment_strategies[- 1]
            combat_node = getattr(getattr(runner, "state_machine", None), "nodes", {}).get(getattr(__import__("core.state_machine.base", fromlist=["StateID"]).StateID, "COMBAT", None)) if getattr(runner, "state_machine", None) else None
            eq_mgr = getattr(combat_node, "equipment_mgr", None) if combat_node is not None else None
            runner.session_store.record_event(act_type, payload = ev_payload, round_num = int(getattr(runner.board_ledger, "round_num", 1) or 1),); runner.session_store.sync_from_runtime(board_ledger = runner.board_ledger, policy_engine = runner.policy_engine, production_ledger = getattr(runner.state_machine, "production_ledger", None), synergy_engine = getattr(runner.state_machine, "synergy_engine", None), equipment_mgr = eq_mgr, current_state = current_state_val,)
        except Exception as sex: logger.debug("对局会话持久化钩子异常: %s", sex)
    @staticmethod
    def record_combat_round_if_needed(runner: Any, ledger: Optional[Any], act_type: str, cur_gold: Optional[int], cur_pop: Optional[int], cur_hp: Optional[int],) -> None:
        if ledger is None: return
        rnd = int(getattr(ledger, "round_num", 0) or 0)
        if act_type == "combat_started" and rnd > runner._last_recorded_round:
            runner._last_recorded_round = rnd
            try: runner.telemetry.record_round_snapshot(round_num = rnd, gold = int(cur_gold or 0), pop = int(cur_pop or 0), player_hp = int(cur_hp if cur_hp is not None else 100), won = None,)
            except Exception as tex: logger.debug("战报回合快照记录异常: %s", tex)
    @staticmethod
    def complete_match_on_exit(runner: Any) -> None:
        if runner.telemetry and runner.telemetry.end_time is None and runner.telemetry.round_snapshots:
            try: runner.telemetry.complete_match()
            except Exception: pass
__all__ = ["RunnerTelemetryHook"]
