from __future__ import annotations
import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
from core.infra.action import ActionExecutor
from core.decision.board_ledger import BoardLedger
from core.decision.currency_war_policy import CurrencyWarPolicyEngine
from core.decision.dynamic_synergy_engine import DynamicSynergyEngine
from core.decision.equipment_engine import EquipmentManager
from core.decision.mechanics import DiscrepancyArbiter, SpecialEntityTrait, StarLevel
from core.season.manager import get_season_manager
from core.season.repository import get_data_repository
from core.state_machine.base import ActionResult, BaseStateNode, StateID
from core.state_machine.context import PerceptionContext
from core.state_machine.match_state import GLOBAL_MATCH_STATE
from core.state_machine.nodes.shared_helpers import ThreeCardRefreshTracker
from core.state_machine.scorer import _count_detection_classes
from core.state_machine.session_store import (MatchSessionStore, expand_environment_identifiers, expand_strategy_identifiers,)
from core.telemetry.combat_analytics import CombatTelemetryCollector
logger = logging.getLogger("StarStateMachine"); _STATE_PREEMPTION_TIER: Dict[StateID, int] = {StateID.SETTLEMENT: 3, StateID.TEA_BREAK: 3, StateID.BOSS_PREVIEW: 3, StateID.PROTAGONIST_SELECT: 3, StateID.SPECIAL_MULTI_SELECT: 3, StateID.ENV_SELECT: 2, StateID.STRATEGY_SELECT: 2, StateID.ENCOUNTER: 2, StateID.SUPPLY: 2, StateID.ARMAMENT_BOX: 2, StateID.SHOP_DECISION: 1, StateID.COMBAT: 1, StateID.LOBBY: 1,}
_INSTANT_MODAL_STATES = frozenset({StateID.SETTLEMENT, StateID.TEA_BREAK, StateID.BOSS_PREVIEW, StateID.PROTAGONIST_SELECT, StateID.SPECIAL_MULTI_SELECT, StateID.ENV_SELECT, StateID.STRATEGY_SELECT, StateID.ENCOUNTER, StateID.SUPPLY,}); _CORE_LAYOUT_CLASSES = ("btn_battle", "btn_refresh", "btn_buy_exp", "slot_shop")
def _resolve_metric(ctx: Optional[PerceptionContext], ctx_extra: Any, bl: Any, attr: str, bl_attr: str, default: int) -> int:
    val = getattr(ctx, attr, None) if ctx is not None else None
    if val is None and isinstance(ctx_extra, dict): val = ctx_extra.get(attr)
    if val is not None: return int(val)
    if bl is not None and getattr(bl, bl_attr, None) is not None: return int(getattr(bl, bl_attr))
    return default
def _pick_best(cand_tier: int, score_f: float, best_tier: int, best_score: float, best_node: Optional[BaseStateNode], node: BaseStateNode, threshold: float,) -> Tuple[float, Optional[BaseStateNode], int]:
    if best_node is None: return (score_f, node, cand_tier) if score_f > best_score else (best_score, None, best_tier)
    if score_f >= threshold and best_score >= threshold:
        if cand_tier > best_tier and score_f >= best_score - 0.05: return score_f, node, cand_tier
        if cand_tier == best_tier and score_f > best_score: return score_f, node, cand_tier
        if cand_tier < best_tier and score_f > best_score + 0.05: return score_f, node, cand_tier
    elif score_f > best_score: return score_f, node, cand_tier
    return best_score, best_node, best_tier
class StarStateMachine:
    def __init__(self, confidence_threshold: float = 0.50, max_l1_diff_threshold: int = 1, min_stable_consecutive_frames: int = 1, dry_run: bool = False, * args: Any, ** kwargs: Any,) -> None:
        self.confidence_threshold = float(confidence_threshold); self.max_l1_diff_threshold = int(max_l1_diff_threshold)
        self.min_stable_consecutive_frames = int(min_stable_consecutive_frames); self.dry_run: bool = bool(dry_run)
        self.nodes: Dict[StateID, BaseStateNode] = {}; self.current_state: StateID = StateID.UNKNOWN
        self.preemption_bus = None; self.refresh_tracker: ThreeCardRefreshTracker = ThreeCardRefreshTracker()
        self.policy_engine: Optional[CurrencyWarPolicyEngine] = None; self.board_ledger: Optional[BoardLedger] = None
        self.equipment_mgr: Optional[EquipmentManager] = None; self.synergy_engine: Optional[DynamicSynergyEngine] = None
        self.production_ledger: Optional[Any] = None; self.telemetry_collector: Optional[CombatTelemetryCollector] = None
        self.session_store: Optional[MatchSessionStore] = None; self.active_match_rules: Optional[Any] = None
        self._last_ms_sync_sig: Optional[Tuple[Any, ...]] = None; self._last_override_sig: Optional[Tuple[Any, ...]] = None
        self._last_synced_pe_bonds: Optional[Tuple[str, Tuple[str, ...]]] = None; self._last_synced_pe_match_id: str = ""
        self._last_vector: Optional[Dict[str, int]] = None; self._stable_frames: int = 0
        self._last_frame_thumb: Optional[Any] = None
        self._inconsistent_streak: int = 0; self.last_best_score: float = 0.0
        self.last_breakdowns: Dict[str, Any] = {}; self._last_candidate_state: StateID = StateID.UNKNOWN
        self._same_candidate_streak: int = 0
        self.enable_router_shadow: bool = bool(kwargs.get("enable_router_shadow", True))
        self.last_router_shadow: Optional[Dict[str, Any]] = None
        self.unified_v3_bridge: Optional[Any] = None
        self.last_unified_v3_shadow: Optional[Dict[str, Any]] = None
    def register_node(self, node: BaseStateNode) -> None: self.nodes[node.state_id] = node
    def get_state(self, state_id: StateID) -> Optional[BaseStateNode]: return self.nodes.get(state_id)
    def reset_history(self) -> None:
        self._last_vector = None; self._stable_frames = 0
        self._last_frame_thumb = None
        self._inconsistent_streak = 0; self.last_breakdowns = {}
        self._last_candidate_state = StateID.UNKNOWN; self._same_candidate_streak = 0
    def reset_for_new_match(self, reason: str = "lobby_start") -> None:
        from core.state_machine.nodes.combat_node import reset_match_pipeline
        if self.unified_v3_bridge is not None and hasattr(self.unified_v3_bridge, "reset_history"):
            self.unified_v3_bridge.reset_history()
        self.last_unified_v3_shadow = None
        reset_match_pipeline(reason, state_machine = self)
    def _get_unified_v3_bridge(self) -> Any:
        if self.unified_v3_bridge is None:
            from core.state_machine.unified_v3_bridge import UnifiedPolicyV3LiveBridge
            self.unified_v3_bridge = UnifiedPolicyV3LiveBridge()
        return self.unified_v3_bridge
    @staticmethod
    def compute_frame_vector(ctx: PerceptionContext) -> Dict[str, int]: return _count_detection_classes(ctx.detections) if ctx and ctx.detections else {}
    @staticmethod
    def _extract_frame_thumb(frame: Any) -> Optional[Any]:
        if frame is None or not hasattr(frame, "shape") or getattr(frame, "size", 0) <= 0:
            return None
        try:
            import numpy as np
            arr = frame[::16, ::16, 1] if getattr(frame, "ndim", 0) == 3 and frame.shape[2] > 1 else frame[::16, ::16]
            return np.asarray(arr, dtype=np.int16)
        except Exception:
            return None
    def check_interframe_consistency(self, ctx: PerceptionContext) -> bool:
        current_vec = self.compute_frame_vector(ctx); ctx.extra_info["frame_vector"] = current_vec
        curr_thumb = self._extract_frame_thumb(getattr(ctx, "frame", None))
        motion_mad = 0.0
        if curr_thumb is not None and self._last_frame_thumb is not None and curr_thumb.shape == self._last_frame_thumb.shape:
            try:
                import numpy as np
                motion_mad = float(np.mean(np.abs(curr_thumb - self._last_frame_thumb)))
            except Exception:
                motion_mad = 0.0
        if curr_thumb is not None:
            self._last_frame_thumb = curr_thumb
        ctx.extra_info["frame_motion_mad"] = round(motion_mad, 3)
        pixel_moving = motion_mad > 4.5
        if self._last_vector is None:
            self._last_vector = current_vec; self._stable_frames = 1
            ctx.is_stable = not pixel_moving; ctx.extra_info["is_layout_stable"] = not pixel_moving
            ctx.extra_info["frame_l1_diff"] = 0; return not pixel_moving
        all_classes = set(current_vec.keys()) | set(self._last_vector.keys()); l1_diff = 0
        for c in all_classes:
            diff_c = abs(current_vec.get(c, 0) - self._last_vector.get(c, 0))
            if c in ("slot_item", "slot_front") and diff_c > 0: diff_c = max(0, diff_c - 1)
            l1_diff += diff_c
        ctx.extra_info["frame_l1_diff"] = l1_diff; core_diff = 0
        for core_cls in _CORE_LAYOUT_CLASSES: core_diff += abs(current_vec.get(core_cls, 0) - self._last_vector.get(core_cls, 0))
        ctx.extra_info["frame_core_layout_diff"] = core_diff; self._last_vector = current_vec
        if l1_diff <= self.max_l1_diff_threshold and not pixel_moving:
            self._stable_frames += 1; self._inconsistent_streak = 0
        else:
            self._stable_frames = 0; self._inconsistent_streak += 1
        is_converged = (self._stable_frames >= self.min_stable_consecutive_frames)
        if not is_converged and self._inconsistent_streak >= 6:
            logger.info("前后帧连续 %d 帧未通过一致性门禁，触发自动放行保护并重置计数", self._inconsistent_streak); self._inconsistent_streak = 0
            self._stable_frames = self.min_stable_consecutive_frames; is_converged = True
        ctx.is_stable = is_converged; ctx.extra_info["is_layout_stable"] = is_converged
        return is_converged
    def evaluate_all(self, ctx: PerceptionContext) -> Tuple[Optional[BaseStateNode], float, Dict[str, Any]]:
        extra = getattr(ctx, "extra_info", None)
        if isinstance(extra, dict):
            if self.board_ledger is not None and "board_ledger" not in extra: extra["board_ledger"] = self.board_ledger
            if self.policy_engine is not None and "policy_engine" not in extra: extra["policy_engine"] = self.policy_engine
        best_node: Optional[BaseStateNode] = None; best_score = 0.0; best_tier = 0
        breakdowns: Dict[str, Any] = {}; self.last_breakdowns = breakdowns
        modal_node: Optional[BaseStateNode] = None; modal_score = 0.0; modal_tier = 0
        for sid, node in self.nodes.items():
            if hasattr(node, "evaluate_confidence"): score, details = node.evaluate_confidence(ctx)
            else: raw = node.evaluate(ctx); score, details = (float(raw[0]), dict(raw[1])) if isinstance(raw, (tuple, list)) else (float(raw), {})
            score_f = float(score); cand_tier = _STATE_PREEMPTION_TIER.get(sid, 0)
            breakdowns[sid.value] = {"confidence": score_f, "yolo_score": float(details.get("yolo_score", score_f)), "ocr_score": float(details.get("ocr_score", 0.0)), "layout_score": float(details.get("layout_score", score_f)), "penalty": float(details.get("penalty", 0.0)), "eff_ocr_w": float(details.get("eff_ocr_w", 0.0)), "best_keyword": str(details.get("best_keyword", "")), "preemption_tier": cand_tier, "instant_modal": sid in _INSTANT_MODAL_STATES,}
            if sid in _INSTANT_MODAL_STATES and score_f >= self.confidence_threshold:
                if modal_node is None or (score_f, cand_tier) > (modal_score, modal_tier): modal_node = node; modal_score = score_f; modal_tier = cand_tier
                continue
            best_score, best_node, best_tier = _pick_best(cand_tier, score_f, best_tier, best_score, best_node, node, self.confidence_threshold)
        self.last_breakdowns = breakdowns
        if modal_node is not None: return modal_node, modal_score, breakdowns
        return best_node, best_score, breakdowns
    def decide(self, ctx: PerceptionContext, enforce_consistency: bool = True) -> Tuple[StateID, Optional[BaseStateNode], float, Dict[str, Any]]:
        is_first_frame = self._last_vector is None
        best_node, best_score, breakdowns = self.evaluate_all(ctx); self.last_best_score = float(best_score)
        cand_state = best_node.state_id if (best_node and best_score >= self.confidence_threshold) else StateID.UNKNOWN
        if cand_state != StateID.UNKNOWN and cand_state == self._last_candidate_state: self._same_candidate_streak += 1
        else: self._last_candidate_state = cand_state; self._same_candidate_streak = 1 if cand_state != StateID.UNKNOWN else 0
        is_consistent = self.check_interframe_consistency(ctx) if enforce_consistency else True; l1_diff = ctx.extra_info.get("frame_l1_diff", 0)
        motion_mad = float(ctx.extra_info.get("frame_motion_mad", 0.0) or 0.0)
        if not is_consistent and self._same_candidate_streak >= 2 and motion_mad <= 4.5:
            is_fast_modal = cand_state in _INSTANT_MODAL_STATES and best_score >= 0.90; core_layout_stable = (self._same_candidate_streak >= 2 and best_score >= 0.85 and int(ctx.extra_info.get("frame_core_layout_diff", 999) or 0) <= 1)
            if l1_diff <= 6 or is_fast_modal or core_layout_stable:
                is_consistent = True; self._inconsistent_streak = 0
                ctx.is_stable = True; ctx.extra_info["is_layout_stable"] = True
        if enforce_consistency and not is_first_frame and cand_state != StateID.UNKNOWN and cand_state != self.current_state and self._same_candidate_streak < 2:
            ctx.is_stable = False; ctx.extra_info["is_layout_stable"] = False
            logger.info("State switch %s -> %s awaiting 2nd confirmation frame (L1=%s, motion_mad=%.2f)", self.current_state.value, cand_state.value, l1_diff, motion_mad)
            return StateID.UNKNOWN, None, 0.0, breakdowns
        if enforce_consistency and not is_consistent:
            diff = ctx.extra_info.get("frame_l1_diff", 0); logger.info("前后帧目标分布差距过大 (L1 diff=%s, motion_mad=%.2f)，画面处于动画过渡期，拦截状态流转。", diff, motion_mad)
            return StateID.UNKNOWN, None, 0.0, breakdowns
        if best_node and best_score >= self.confidence_threshold:
            self._run_router_shadow(ctx, best_node.state_id, float(best_score))
            return best_node.state_id, best_node, best_score, breakdowns
        self._run_router_shadow(ctx, StateID.UNKNOWN, float(best_score))
        return StateID.UNKNOWN, None, best_score, breakdowns
    def _run_router_shadow(self, ctx: PerceptionContext, rule_state: StateID, rule_score: float) -> None:
        if not self.enable_router_shadow or ctx is None:
            return
        try:
            from core.state_machine.distill_recorder import get_screen_distill_recorder
            from core.state_machine.scene_features import extract_scene_features
            from core.state_machine.screen_router import get_screen_state_router

            router = get_screen_state_router()
            if not router.is_available:
                return
            feats = extract_scene_features(ctx, include_visual=(getattr(ctx, "frame", None) is not None))
            pred = router.predict_features(feats)
            if pred is None:
                return
            pred_dict = pred.to_dict()
            self.last_router_shadow = pred_dict
            extra = getattr(ctx, "extra_info", None)
            if isinstance(extra, dict):
                extra["router_shadow"] = pred_dict
            counts = extra.get("_cached_counts") if isinstance(extra, dict) else None
            if counts is None:
                counts = _count_detection_classes(getattr(ctx, "detections", None) or [])
            get_screen_distill_recorder().record_shadow_event(
                features=feats,
                rule_state=rule_state.value,
                rule_score=rule_score,
                router_pred=pred_dict,
                yolo_counts=counts,
                source="local_shadow",
            )
        except Exception as exc:
            logger.debug("ScreenStateRouter shadow skipped: %s", exc)
    def _sync_policy_bonds_to_match_state(self) -> None:
        pe = getattr(self, "policy_engine", None)
        if pe is None: return
        ms = GLOBAL_MATCH_STATE; cur_mid = str(getattr(ms, "match_id", "") or "")
        if cur_mid != self._last_synced_pe_match_id: self._last_synced_pe_match_id = cur_mid; self._last_synced_pe_bonds = None
        pe_mb = str(getattr(pe, "main_bond", "") or "").strip(); pe_sb = tuple(str(b).strip() for b in (getattr(pe, "secondary_bonds", ()) or ()) if str(b).strip())
        cur_sig = (pe_mb, pe_sb); prev = self._last_synced_pe_bonds
        if pe_mb or pe_sb:
            if cur_sig == prev: return
            if pe_mb: ms.set_main_bond(pe_mb)
            elif prev is not None and prev[0]: ms.set_main_bond("")
            if pe_sb or (prev is not None and prev[1]): ms.set_secondary_bonds(pe_sb)
            self._last_synced_pe_bonds = cur_sig
        elif prev is not None and prev != ("", ()):
            ms.set_main_bond(""); ms.set_secondary_bonds(())
            self._last_synced_pe_bonds = ("", ())
    def _sync_runtime_modifiers_and_overrides(self, ctx: Optional[PerceptionContext] = None) -> None:
        self._sync_policy_bonds_to_match_state(); pe = getattr(self, "policy_engine", None); ms = GLOBAL_MATCH_STATE
        if pe is None:
            if self.session_store is not None and hasattr(self.session_store, "sync_from_match_state"):
                try: self.session_store.sync_from_match_state(ms)
                except Exception: pass
            return
        ms_sig = (ms.match_id, ms.version, getattr(pe, "tempo_mode", "auto"))
        if ms_sig != self._last_ms_sync_sig:
            self._last_ms_sync_sig = ms_sig; store = self.session_store
            if store is not None:
                try:
                    if hasattr(store, "sync_from_match_state"): store.sync_from_match_state(ms)
                    if hasattr(store, "compute_runtime_modifiers"):
                        try: mods = store.compute_runtime_modifiers(tempo_mode = getattr(pe, "tempo_mode", None), match_state = ms,)
                        except TypeError: mods = store.compute_runtime_modifiers(tempo_mode = getattr(pe, "tempo_mode", None),)
                        if hasattr(pe, "apply_runtime_modifiers"): pe.apply_runtime_modifiers(mods)
                except Exception as exc: logger.debug("同步 RuntimePolicyModifiers 失败: %s", exc)
        bl = getattr(self, "board_ledger", None); ctx_extra = (getattr(ctx, "extra_info", None) or {}) if ctx is not None else {}
        gold_val = _resolve_metric(ctx, ctx_extra, bl, "gold", "current_gold", 0); level_val = _resolve_metric(ctx, ctx_extra, bl, "max_pop", "max_capacity", 1)
        board_roles = tuple(sorted({str(getattr(s, "role_name", "") or "").strip() for s in (getattr(bl, "field_slots", None) or ()) if getattr(s, "is_occupied", False) and not getattr(s, "is_placeholder", False) and getattr(s, "role_name", "")})) if bl is not None else ()
        hp_val = ms.hp
        if hp_val is None: hp_val = _resolve_metric(ctx, ctx_extra, None, "hp", "", 100)
        override_sig = (ms.match_id, ms.version, int(gold_val), int(hp_val), int(level_val), board_roles, getattr(pe, "main_bond", "") or "",)
        try:
            from core.decision.match_rule_bus import get_match_rule_bus
            bus = get_match_rule_bus(); bus_version = bus.rules_version
            sig_with_ver = override_sig + (bus_version,); has_dynamic_hooks = bus._has_dynamic_override_hooks()
            if sig_with_ver != self._last_override_sig or has_dynamic_hooks:
                self._last_override_sig = sig_with_ver; syn_names = tuple(sorted(ms.active_synergy_names))
                active_rules = bus.compile(ms, gold = int(gold_val), hp = int(hp_val), level = max(1, int(level_val)), stage = str(ms.stage or ""), board_roles = board_roles, main_bond = str(getattr(pe, "main_bond", "") or ""), active_synergies = syn_names,)
                from core.decision.unified_v3_guard import sanitize_active_rules
                active_rules = sanitize_active_rules(active_rules); self.active_match_rules = active_rules
                if hasattr(pe, "apply_active_match_rules"): pe.apply_active_match_rules(active_rules)
                elif hasattr(pe, "apply_special_overrides"): pe.apply_special_overrides(active_rules.override_patch)
                syn_eng = getattr(self, "synergy_engine", None)
                if syn_eng is not None and hasattr(syn_eng, "set_rule_overrides"): syn_eng.set_rule_overrides(clear_roles = active_rules.synergy_clear_roles, double_emblemable_roles = active_rules.synergy_double_emblemable_roles,)
                em = getattr(self, "equipment_mgr", None)
                if em is not None and hasattr(em, "set_rule_overrides"): em.set_rule_overrides(locked_equip_roles = active_rules.locked_equip_roles, undroppable_items = active_rules.undroppable_items, item_weight_bonuses = active_rules.item_weight_bonuses,)
                if bl is not None and hasattr(bl, "set_rule_overrides"): bl.set_rule_overrides(unit_pop_costs = active_rules.unit_pop_costs, locked_bench_roles = active_rules.locked_bench_roles, blocked_deploy_roles = active_rules.blocked_deploy_roles,)
        except Exception as exc: logger.debug("编译/同步 MatchRuleBus 失败: %s", exc)
    def step(self, ctx: PerceptionContext, executor: ActionExecutor) -> ActionResult:
        extra = getattr(ctx, "extra_info", None); already_updated = isinstance(extra, dict) and extra.get("_ms_updated_frame_id") == id(ctx)
        if not already_updated:
            try:
                GLOBAL_MATCH_STATE.update_from_perception(ctx)
                if isinstance(extra, dict): extra["_ms_updated_frame_id"] = id(ctx)
            except Exception: pass
        self._sync_runtime_modifiers_and_overrides(ctx); state_id, node, _, _ = self.decide(ctx, enforce_consistency = True)
        if state_id == StateID.UNKNOWN or node is None:
            # 未命中/过渡期：状态机明确回落到 UNKNOWN（decide() 本身不再提交状态）
            self.current_state = StateID.UNKNOWN
            if not ctx.is_stable: diff = ctx.extra_info.get("frame_l1_diff", 0); return ActionResult(success = False, next_state = StateID.UNKNOWN, message = f"界面元素正在动态加载/切换中 (前后帧差距 L1={diff})，暂缓执行以防抢跑",)
            return ActionResult(success = False, message = "未匹配到高置信度对局状态")
        # Phase 6: Unified Policy V3 grayscale live execution / shadow telemetry (default OFF -> zero legacy impact)
        result = None
        try:
            from core.settings import GLOBAL_SETTINGS as _GS
            _up = getattr(_GS, "unified_policy", None)
            if _up is not None and bool(getattr(_up, "enabled", False)):
                _ovp = getattr(self.active_match_rules, "override_patch", None) if self.active_match_rules is not None else None
                _forb = getattr(self.active_match_rules, "forbidden_roles", None) or (getattr(_ovp, "forbidden_roles", ()) if _ovp is not None else ())
                _bridge = self._get_unified_v3_bridge()
                result = _bridge.try_execute_live(
                    ctx, state_id, executor,
                    board_ledger = self.board_ledger, match_state = GLOBAL_MATCH_STATE,
                    active_rules = self.active_match_rules, forbidden_roles = _forb,
                    equipment_mgr = self.equipment_mgr, policy_engine = self.policy_engine,
                )
                self.last_unified_v3_shadow = _bridge.last_shadow
            elif _up is not None and bool(getattr(_up, "shadow_mode", False)):
                _bridge = self._get_unified_v3_bridge()
                self.last_unified_v3_shadow = _bridge.evaluate_shadow(
                    ctx, state_id,
                    board_ledger = self.board_ledger, match_state = GLOBAL_MATCH_STATE,
                    active_rules = self.active_match_rules,
                    equipment_mgr = self.equipment_mgr, policy_engine = self.policy_engine,
                )
        except Exception as exc:
            logger.debug("UnifiedPolicyV3 hook skipped (falling back to legacy node): %s", exc)
            result = None
        # 先执行节点动作，成功返回后再提交 current_state，避免动作抛错时状态机谎报已切换
        if result is None:
            result = node.step(ctx, executor)
        self.current_state = state_id; self._sync_policy_bonds_to_match_state()
        if self.session_store is not None and hasattr(self.session_store, "sync_from_match_state"):
            try: self.session_store.sync_from_match_state(GLOBAL_MATCH_STATE)
            except Exception: pass
        return result
def build_currency_war_state_machine(weights_path: Optional[str] = None, dry_run: bool = False, policy_engine: Optional[CurrencyWarPolicyEngine] = None, board_ledger: Optional[BoardLedger] = None, equipment_mgr: Optional[EquipmentManager] = None, confidence_threshold: float = 0.50, max_l1_diff_threshold: int = 1, min_stable_consecutive_frames: int = 1, * args: Any, ** kwargs: Any,) -> StarStateMachine:
    from core.state_machine.nodes import (BossPreviewStateNode, CombatStateNode, DecisionMakeNode, EncounterStateNode, EnvSelectStateNode, LobbyStateNode, ProtagonistSelectStateNode, SettlementStateNode, SpecialMultiSelectStateNode, StrategySelectStateNode, SupplyStateNode, TeaBreakStateNode,)
    pe = policy_engine or CurrencyWarPolicyEngine()
    if getattr(pe, "account_profile", None) is None:
        try:
            from core.season.lineup_codec import UserAccountProfile
            if hasattr(pe, "set_account_profile"): pe.set_account_profile(UserAccountProfile.load())
        except Exception: pass
    bl = board_ledger or BoardLedger(); em = equipment_mgr or EquipmentManager()
    if getattr(bl, "policy_engine", None) is None: bl.policy_engine = pe
    if getattr(bl, "equipment_mgr", None) is None: bl.equipment_mgr = em
    synergy_eng = kwargs.get("synergy_engine")
    if synergy_eng is None: static_bonds, static_champions = get_season_manager().get_static_synergy_dataset(); synergy_eng = DynamicSynergyEngine(static_bonds = static_bonds, static_champions = static_champions)
    prod_ledger = kwargs.get("production_ledger"); telemetry = kwargs.get("telemetry_collector") or CombatTelemetryCollector()
    sess_store = kwargs.get("session_store") or MatchSessionStore(); sm = StarStateMachine(confidence_threshold = confidence_threshold, max_l1_diff_threshold = max_l1_diff_threshold, min_stable_consecutive_frames = min_stable_consecutive_frames, dry_run = dry_run,)
    sm.policy_engine = pe; sm.board_ledger = bl
    sm.equipment_mgr = em; sm.synergy_engine = synergy_eng
    sm.production_ledger = prod_ledger; sm.telemetry_collector = telemetry
    sm.session_store = sess_store
    def _on_ledger_sync(slots_or_ledger: Any) -> None:
        try:
            slots = (slots_or_ledger if isinstance(slots_or_ledger, list) else list(getattr(slots_or_ledger, "field_slots", getattr(bl, "field_slots", [])) or [])); empowered = (bl.get_empowered_synergy_roles() if hasattr(bl, "get_empowered_synergy_roles") else getattr(bl, "empowered_synergy_roles", None))
            try: active_synergies = synergy_eng.evaluate_board(slots, empowered_synergy_roles = empowered)
            except TypeError: active_synergies = synergy_eng.evaluate_board(slots)
            if hasattr(pe, "sync_empowered_synergy_roles"): pe.sync_empowered_synergy_roles(empowered)
            if hasattr(pe, "sync_active_synergies"): pe.sync_active_synergies(active_synergies)
            bl_fields = list(getattr(bl, "field_slots", ()) or ())
            if slots_or_ledger is bl or slots == bl_fields: GLOBAL_MATCH_STATE.sync_from_ledger(bl, equipment_mgr = em)
            else: GLOBAL_MATCH_STATE.sync_field_characters(slots, equipment_mgr = em)
            GLOBAL_MATCH_STATE.sync_active_synergies(active_synergies); sm._sync_policy_bonds_to_match_state()
            if sess_store is not None and hasattr(sess_store, "sync_from_match_state"): sess_store.sync_from_match_state(GLOBAL_MATCH_STATE)
        except Exception as exc: logger.debug("动态羁绊监听器更新异常: %s", exc)
    if hasattr(bl, "register_listener"): bl.register_listener(_on_ledger_sync)
    tracker = sm.refresh_tracker; base_kw = {"policy_engine": pe, "board_ledger": bl}
    equip_kw = dict(base_kw, equipment_mgr = em); track_kw = dict(equip_kw, refresh_tracker = tracker)
    supply_node = SupplyStateNode(**equip_kw); decision_node = DecisionMakeNode(**track_kw)
    decision_node.state_id = StateID.SHOP_DECISION
    builders = (
        lambda: EnvSelectStateNode(**base_kw, refresh_tracker = tracker), lambda: StrategySelectStateNode(**base_kw, refresh_tracker = tracker), lambda: supply_node,
        lambda: EncounterStateNode(**equip_kw), lambda: ProtagonistSelectStateNode(**base_kw, session_store = sess_store, refresh_tracker = tracker),
        lambda: CombatStateNode(**track_kw), lambda: LobbyStateNode(**track_kw, supply_node = supply_node, state_machine = sm),
        lambda: BossPreviewStateNode(**track_kw, supply_node = supply_node, state_machine = sm),
        lambda: SettlementStateNode(board_ledger = bl, refresh_tracker = tracker, telemetry_collector = telemetry, equipment_mgr = em,),
        lambda: TeaBreakStateNode(**base_kw), lambda: decision_node, lambda: SpecialMultiSelectStateNode(**equip_kw),
    )
    for build_node in builders: sm.register_node(build_node())
    if weights_path:
        wp = Path(weights_path)
        if wp.exists():
            try:
                raw_weights = get_data_repository(wp.parent).get_json(wp.name, default = {})
                if isinstance(raw_weights, dict):
                    global_cfg = raw_weights.get("global", raw_weights) if "w_yolo" in raw_weights or "global" in raw_weights else {}; per_state = raw_weights.get("per_state", raw_weights)
                    for sid, node in sm.nodes.items():
                        node_cfg = per_state.get(sid.value) if isinstance(per_state, dict) else None; src = node_cfg if isinstance(node_cfg, dict) else global_cfg
                        if not (isinstance(src, dict) and any(k in src for k in ("w_yolo", "w_ocr", "w_layout", "w_exclusion", "enable_ocr"))): continue
                        cur = getattr(node, "weight_config", None); node.update_weights(w_yolo = float(src.get("w_yolo", getattr(cur, "w_yolo", 0.5))), w_ocr = float(src.get("w_ocr", getattr(cur, "w_ocr", 0.0))), w_layout = float(src.get("w_layout", getattr(cur, "w_layout", 0.5))), w_exclusion = float(src.get("w_exclusion", getattr(cur, "w_exclusion", 1.0))),)
                        if "enable_ocr" in src and hasattr(node, "weight_config"): node.weight_config.enable_ocr = bool(src["enable_ocr"])
            except Exception as exc: logger.warning("加载状态机权重文件失败 (%s)，继续使用默认权重: %s", wp, exc)
    return sm
__all__ = ["StarStateMachine", "build_currency_war_state_machine",]
