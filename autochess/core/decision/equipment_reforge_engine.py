# -*- coding: utf-8 -*-; """core/decision/equipment_reforge_engine.py - 装备重铸、拆卸与动态规划分配引擎。"""
from __future__ import annotations
import logging; from collections import Counter; from dataclasses import dataclass, field; from enum import Enum; from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Set, Tuple; import numpy as np
from core.decision.mechanics.equip_transfer_reservation import ( EquipTransferLedger, get_default_equip_transfer_ledger)
from core.decision.mechanics.equipment_catalog import ( EquipmentCatalog, is_clickable_special_item, is_consumable_item); from core.settings import GLOBAL_SETTINGS
logger = logging.getLogger("EquipmentReforgeEngine")
SUPPORT_ONLY_NON_CARRY_ITEMS: FrozenSet[str] = frozenset({ "信心注入器", "痛觉阻断芯片", "掩体生成枪", "光能盾牌", "绝对热量", "很硬的甲", "生命之环", "胜利之旗", "闪光手榴弹", "流星飞翼"})

def _strip_priv_suffix(item_name: str) -> str:
    s = str(item_name or "").strip(); return s[:-3] if s.endswith("·特权") else s

def is_support_only_non_carry_item(item_name: str, desired_items: Optional[List[str]] = None) -> bool:
    """判断装备是否属于主 C 不适配的纯辅助/生存装（若显式在主 C 推荐清单内则视为适配）。"""; base = _strip_priv_suffix(item_name)
    if not base or base not in SUPPORT_ONLY_NON_CARRY_ITEMS: return False
    return base not in {_strip_priv_suffix(x) for x in (desired_items or ()) if x}

class ReforgeActionType(str, Enum):
    NONE = "none"; USE_WRENCH_DETACH = "use_wrench_detach"; USE_FURNACE_REFORGE = "use_furnace_reforge"; SYNTHESIZE_COMBO = "synthesize_combo"

@dataclass
class ReforgeReservationIntent:
    """重铸/拆卸计划里尚未提交的神装转移预留意图（纯数据，不触碰台账）。"""

    item_name: str
    target_role: str
    source_role: str
    reason: str = ""

    def to_dict(self) -> Dict[str, str]:
        return {"item_name": self.item_name, "target_role": self.target_role,
                "source_role": self.source_role, "reason": self.reason}

    @classmethod
    def from_dict(cls, raw: Any) -> Optional["ReforgeReservationIntent"]:
        if isinstance(raw, cls): return raw
        if not isinstance(raw, dict): return None
        item = str(raw.get("item_name") or "").strip()
        target = str(raw.get("target_role") or "").strip()
        source = str(raw.get("source_role") or "").strip()
        if not item or not target or not source: return None
        return cls(item_name=item, target_role=target, source_role=source, reason=str(raw.get("reason") or ""))


@dataclass

class ReforgeDecision:
    action_type: ReforgeActionType = ReforgeActionType.NONE; tool_name: str = ""; tool_slot_index: int = -1; target_slot_index: int = -1; target_role_name: str = ""; reason: str = ""
    detached_item_name: str = ""; target_carry_name: str = ""
    #: 仅在竞价真正胜出提交时才由 commit_reservations() 写入预留台账
    pending_reservations: List[ReforgeReservationIntent] = field(default_factory=list)

    def reservation_payload(self) -> List[Dict[str, str]]:
        return [intent.to_dict() for intent in self.pending_reservations]

class SynthesisMatrixCompiler:
    """Precompiles an O(1) symmetric 2D integer lookup matrix for equipment synthesis."""
    def __init__(self, item_recipes: Optional[Dict[str, Tuple[str, str]]] = None) -> None:
        recipes = dict(item_recipes or {}); basic_set: Set[str] = set()
        for comps in recipes.values():
            if len(comps) == 2:
                basic_set.add(str(comps[0]).strip()); basic_set.add(str(comps[1]).strip())
        self.basic_items: List[str] = sorted(x for x in basic_set if x); self.advanced_items: List[str] = sorted(str(k).strip() for k in recipes.keys() if str(k).strip())
        self.n_basic, self.n_advanced = len(self.basic_items), len(self.advanced_items); self.basic_to_id: Dict[str, int] = {name: idx for idx, name in enumerate(self.basic_items)}
        self.adv_to_id: Dict[str, int] = {n: self.n_basic + i for i, n in enumerate(self.advanced_items)}
        self.id_to_name: Dict[int, str] = {**{idx: n for n, idx in self.basic_to_id.items()}, **{idx: n for n, idx in self.adv_to_id.items()}}
        self.name_to_id: Dict[str, int] = {**self.basic_to_id, **self.adv_to_id}; self.matrix: np.ndarray = np.full((self.n_basic, self.n_basic), -1, dtype=np.int32)
        self.decomp: Dict[int, Tuple[int, int]] = {}
        for adv_raw, comps in recipes.items():
            adv_name = str(adv_raw).strip()
            if not adv_name or len(comps) != 2: continue
            c1, c2 = str(comps[0]).strip(), str(comps[1]).strip()
            if c1 not in self.basic_to_id or c2 not in self.basic_to_id or adv_name not in self.adv_to_id: continue
            i, j = self.basic_to_id[c1], self.basic_to_id[c2]; adv_id = self.adv_to_id[adv_name]; self.matrix[i, j] = self.matrix[j, i] = adv_id; self.decomp[adv_id] = (i, j)
    def lookup_recipe(self, comp_a: str, comp_b: str) -> Optional[str]:
        if not comp_a or not comp_b: return None
        i = self.basic_to_id.get(comp_a) or self.basic_to_id.get(str(comp_a).strip()); j = self.basic_to_id.get(comp_b) or self.basic_to_id.get(str(comp_b).strip())
        if i is None or j is None: return None
        adv_id = int(self.matrix[i, j]); return None if adv_id < 0 else self.id_to_name.get(adv_id)
    def get_components(self, adv_name: str) -> Optional[Tuple[str, str]]:
        if not adv_name: return None
        adv_id = self.adv_to_id.get(adv_name) or self.adv_to_id.get(str(adv_name).strip())
        if adv_id is None: return None
        pair = self.decomp.get(adv_id); return None if pair is None else (self.id_to_name[pair[0]], self.id_to_name[pair[1]])
    def is_basic(self, name: str) -> bool: return bool(name) and str(name).strip() in self.basic_to_id
    def is_advanced(self, name: str) -> bool: return bool(name) and str(name).strip() in self.adv_to_id
    def encode_bag_vector(self, basic_names: List[str]) -> np.ndarray:
        vec = np.zeros(self.n_basic, dtype=np.int32)
        for name in basic_names:
            idx = self.basic_to_id.get(str(name).strip())
            if idx is not None: vec[idx] += 1
        return vec

class EquipmentReforgeEngine:
    """高级装备重铸与自动化调度引擎"""; WRENCH_IDENTIFIERS = {"czbs", "拆装扳手", "wrench"}; FURNACE_IDENTIFIERS = {"yjl", "冶金炉", "furnace"}
    @staticmethod
    def _load_real_recipes() -> Dict[str, Tuple[str, str]]:
        """通过 EquipmentCatalog + DataRepository 加载真实合成树配方（零硬编码目录）"""
        try:
            return EquipmentCatalog().load_recipe_map()
        except Exception as exc:
            logger.warning("加载 equipment_synthesis_tree.json 配方失败: %s", exc); return {}
    def __init__(self, item_recipes: Optional[Dict[str, Tuple[str, str]]] = None, max_bag_slots: int = 10, transfer_ledger: Optional[EquipTransferLedger] = None) -> None:
        self.item_recipes: Dict[str, Tuple[str, str]] = ( dict(item_recipes) if item_recipes is not None else self._load_real_recipes()); self.max_bag_slots = max_bag_slots
        self.matrix_compiler = SynthesisMatrixCompiler(self.item_recipes); self.locked_equip_roles: Set[str] = set(); self.undroppable_items: Set[str] = set()
        self.transfer_ledger: EquipTransferLedger = transfer_ledger or get_default_equip_transfer_ledger()
    def set_rule_overrides(self, *, locked_equip_roles: Optional[Any] = None, undroppable_items: Optional[Any] = None) -> None:
        """同步统一规则总线的装备锁与不可拆卸改件集合（零中文规则名硬编码）。"""; self.locked_equip_roles = {str(r).strip() for r in (locked_equip_roles or ()) if str(r).strip()}
        self.undroppable_items = {str(it).strip() for it in (undroppable_items or ()) if str(it).strip()}
    @staticmethod
    def _max_items_per_hero() -> int:
        """Per-hero non-basic equipment cap from settings (never a hardcoded 3)."""; return int(getattr(GLOBAL_SETTINGS.equipment, "max_non_basic_per_hero", 3) or 3)
    def plan_reforge_and_detachment(self, bag_items: List[Dict[str, Any]], field_units: List[Dict[str, Any]], main_carry_name: str, desired_completed_items: List[str], *, round_num: Optional[int]
                                    = None, ts: Optional[float] = None) -> ReforgeDecision:
        """纯计算的装备重铸/拆卸规划：只返回 ReforgeDecision（含 pending_reservations 预留意图），
        绝不在此处写入 transfer_ledger —— 预留只在竞价真正胜出提交时由 commit_reservations() 落账。"""
        season_cfg = getattr(GLOBAL_SETTINGS, "season", None); allow_czbs = bool(getattr(season_cfg, "czbs", True)); allow_yjl = bool(getattr(season_cfg, "yjl", True))
        self.transfer_ledger.on_round_change(round_num, ts=ts); wrench_slot = self._find_tool_slot(bag_items, self.WRENCH_IDENTIFIERS)
        furnace_slot = self._find_tool_slot(bag_items, self.FURNACE_IDENTIFIERS); occupied_bag_count = len([it for it in bag_items if it.get("item_name")])
        free_bag_slots = max(0, self.max_bag_slots - occupied_bag_count); main_carry = next((u for u in field_units if u.get("role_name") == main_carry_name), None)
        carry_equipped = list(main_carry.get("equipped_items", [])) if main_carry else []; missing_items = [item for item in desired_completed_items if item not in carry_equipped]
        carry_equip_locked = bool(main_carry_name and main_carry_name in self.locked_equip_roles); max_items_per_hero = self._max_items_per_hero()
        def _carry_idx() -> int: return next((i for i, u in enumerate(field_units) if u is main_carry), 0)
        if (allow_czbs and wrench_slot is not None and main_carry is not None and not carry_equip_locked and len(carry_equipped) < max_items_per_hero and missing_items):
            if free_bag_slots < 2: logger.warning(f"【拆装扳手守卫】背包剩余空槽 ({free_bag_slots}) < 2，拒绝执行拆解以防溢出掉地！")
            else:
                for u_idx, u in enumerate(field_units):
                    u_name = str(u.get("role_name", "") or "").strip()
                    if not u_name or u_name == main_carry_name or u_name in self.locked_equip_roles: continue
                    if bool(u.get("is_placeholder") or u.get("low_confidence") or u.get("is_special_entity")): continue
                    try:
                        from core.decision.mechanics.traits import get_trait_registry
                        if get_trait_registry().is_equipment_locked(u_name):
                            continue
                    except Exception:
                        pass
                    try:
                        from core.season.manager import get_season_manager
                        smgr = get_season_manager()
                        if smgr is not None:
                            resolved_u = smgr.resolve_character_name(u_name)
                            if smgr.get_character(u_name) is None and (not resolved_u or smgr.get_character(resolved_u) is None):
                                continue
                    except Exception:
                        pass
                    if bool(u.get("planned_for_sell") or u.get("will_sell") or u.get("sell_to_reclaim") or u.get("is_disposable")):
                        logger.info("[Wrench Skip] Unit %s is planned for sale; sell directly to reclaim gear without consuming wrench.", u_name)
                        continue
                    for it in list(u.get("equipped_items", [])):
                        if it in self.undroppable_items or it not in missing_items: continue
                        if self.transfer_ledger.is_reserved(it, ts=ts, round_num=round_num):
                            logger.info("【拆装扳手跳过】神装【%s】已处于定向转移预留中（目标主 C【%s】），本次不再重复剥离【%s】", it, main_carry_name, u_name); continue
                        logger.info(f"【拆装扳手触发】从过渡角色【{u_name}】剥离核心神装【{it}】转移至主 C【{main_carry_name}】")
                        return ReforgeDecision( action_type=ReforgeActionType.USE_WRENCH_DETACH, tool_name="czbs", tool_slot_index=wrench_slot, target_slot_index=int(u.get("slot_id", u_idx)),
                            target_role_name=u_name, reason=f"剥离神装 {it} 赋能主 C", detached_item_name=str(it), target_carry_name=str(main_carry_name or ""),
                            pending_reservations=[ReforgeReservationIntent( item_name=str(it), target_role=str(main_carry_name or ""), source_role=str(u_name or ""),
                                                                            reason=f"拆装扳手剥离 {it} 转移至主 C")])
        non_tool_bag_names = [str(it.get("item_name", "")).strip() for it in bag_items if it.get("item_name") and not self._is_tool_item(str(it.get("item_name", "")))]
        components_in_bag = [(idx, it) for idx, it in enumerate(bag_items) if self._is_reforgeable_basic_component(str(it.get("item_name", "")))]
        bag_comp_names = [str(it.get("item_name", "")).strip() for _idx, it in components_in_bag]; craftable = self.optimal_item_assignment_dp(bag_comp_names, missing_items)
        has_pending_for_carry = any( self.transfer_ledger.is_target(r.item_name, main_carry_name, ts=ts, round_num=round_num) for r in self.transfer_ledger.active_reservations(ts=ts, round_num=round_num))
        if (allow_czbs and wrench_slot is not None and main_carry is not None and not carry_equip_locked and not has_pending_for_carry and carry_equipped):
            desired_bases = {_strip_priv_suffix(x) for x in (desired_completed_items or ()) if x}; missing_bases = {_strip_priv_suffix(x) for x in missing_items if x}
            bag_has_upgrade = bool(craftable) or any( _strip_priv_suffix(n) in missing_bases and not self.matrix_compiler.is_basic(n) for n in non_tool_bag_names); hard_mismatches: List[str] = []
            soft_non_desired: List[str] = []
            for eq in carry_equipped:
                eq_s = str(eq or "").strip()
                if not eq_s or self.matrix_compiler.is_basic(eq_s) or eq_s in self.undroppable_items or "星徽" in eq_s: continue
                if self.transfer_ledger.is_reserved(eq_s, ts=ts, round_num=round_num): continue
                base_eq = _strip_priv_suffix(eq_s)
                if is_support_only_non_carry_item(eq_s, desired_completed_items): hard_mismatches.append(eq_s)
                elif desired_bases and base_eq not in desired_bases: soft_non_desired.append(eq_s)
            non_carry_allies = [u for u in field_units if u.get("role_name") and u.get("role_name") != main_carry_name and u.get("role_name") not in self.locked_equip_roles]
            open_ally = next((u for u in non_carry_allies if len(u.get("equipped_items") or []) < max_items_per_hero), None); items_to_evict: List[str] = []
            if hard_mismatches: items_to_evict = list(hard_mismatches)
            elif len(carry_equipped) >= max_items_per_hero and soft_non_desired and bag_has_upgrade: items_to_evict = list(soft_non_desired)
            if items_to_evict:
                need_free = max(2, len(carry_equipped))
                if free_bag_slots < need_free: logger.warning( f"【主C错装拆解守卫】背包剩余空槽 ({free_bag_slots}) < 主 C 已穿件数 ({need_free})，暂缓拆解防溢出！")
                else:
                    target_ally_name = str((open_ally or (non_carry_allies[0] if non_carry_allies else {})) .get("role_name") or "__non_carry__")
                    evict_intents = [ReforgeReservationIntent( item_name=str(bad_it), target_role=target_ally_name, source_role=str(main_carry_name or ""),
                                                              reason=f"拆装扳手清理主 C【{main_carry_name}】不适配装备 {bad_it}，禁止回穿") for bad_it in items_to_evict]
                    logger.info( f"【主C错装拆解触发】对主 C【{main_carry_name}】使用拆装扳手，剥离不适配装备 {items_to_evict}" f"（禁止回穿并分流至【{target_ally_name}】）")
                    return ReforgeDecision( action_type=ReforgeActionType.USE_WRENCH_DETACH, tool_name="czbs", tool_slot_index=wrench_slot, target_slot_index=int(main_carry.get("slot_id",
                        _carry_idx())), target_role_name=main_carry_name, reason=f"清理主 C 不适配装备 {','.join(items_to_evict)} 腾位换装", detached_item_name=items_to_evict[0], target_carry_name=str(main_carry_name or ""),
                        pending_reservations=evict_intents)
        if craftable and main_carry is not None and not carry_equip_locked and len(carry_equipped) < max_items_per_hero:
            target_adv, c1, _c2 = craftable[0]; first_pair = next(((idx, it) for idx, it in components_in_bag if it.get("item_name") == c1), None)
            if first_pair is not None:
                f_idx, first_comp = first_pair
                return ReforgeDecision( action_type=ReforgeActionType.SYNTHESIZE_COMBO, tool_name=c1, tool_slot_index=int(first_comp.get("slot_id", f_idx)),
                    target_slot_index=int(main_carry.get("slot_id", _carry_idx())), target_role_name=main_carry_name, reason=f"直接合成心愿成装 {target_adv}")
        if allow_yjl and furnace_slot is not None and len(components_in_bag) >= 3:
            needed_counts: Counter = Counter()
            for comp_item in (missing_items or desired_completed_items):
                if comp_item in self.item_recipes:
                    c1, c2 = self.item_recipes[comp_item]; needed_counts[c1] += 1; needed_counts[c2] += 1
            bag_counts = Counter(bag_comp_names); redundant_pair = next(((idx, it) for idx, it in components_in_bag if it.get("item_name") not in needed_counts), None)
            if redundant_pair is None:
                redundant_pair = next( ((idx, it) for idx, it in components_in_bag if bag_counts[str(it.get("item_name", ""))] >= 3 and bag_counts[str(it.get("item_name", ""))] >
                    needed_counts.get(str(it.get("item_name", "")), 0)), None)
            if redundant_pair is not None:
                r_idx, redundant_comp = redundant_pair; r_name = redundant_comp.get("item_name", ""); logger.info(f"【冶金炉触发】背包冗余散件【{r_name}】阻塞心愿合成，执行重铸刷新")
                return ReforgeDecision( action_type=ReforgeActionType.USE_FURNACE_REFORGE, tool_name="yjl", tool_slot_index=furnace_slot, target_slot_index=int(redundant_comp.get("slot_id",
                    r_idx)), target_role_name="", reason=f"重铸冗余散件 {r_name}")
        return ReforgeDecision(action_type=ReforgeActionType.NONE)
    def commit_reservations(self, intents: Optional[Iterable[Any]], *, round_num: Optional[int] = None,
                            ts: Optional[float] = None) -> List[str]:
        """竞价胜出后提交预留意图到 transfer_ledger；返回真正写入台账的装备名列表。"""
        committed: List[str] = []
        for raw in intents or ():
            intent = ReforgeReservationIntent.from_dict(raw)
            if intent is None: continue
            try:
                reserved = self.transfer_ledger.reserve(intent.item_name, intent.target_role, intent.source_role,
                                                        round_num=round_num, ts=ts, reason=intent.reason)
            except Exception as exc:
                logger.warning("提交装备转移预留失败 [%s -> %s]: %s", intent.item_name, intent.target_role, exc); continue
            if reserved is not None: committed.append(intent.item_name)
        return committed
    def optimal_item_assignment_dp(self, available_components: List[str], desired_items: List[str]) -> List[Tuple[str, str, str]]:
        recipes = self.item_recipes; candidates = [t for t in desired_items if t in recipes]
        if not candidates or not available_components: return []
        init_counts = Counter(available_components); relevant_comps = sorted({c for t in candidates for c in recipes[t]}); comp_to_idx = {c: i for i, c in enumerate(relevant_comps)}
        n_cands = len(candidates)
        cand_specs = [(t, recipes[t][0], recipes[t][1], comp_to_idx[recipes[t][0]], comp_to_idx[recipes[t][1]], 100.0 + (n_cands - idx) * 0.01) for idx, t in enumerate(candidates)]
        memo: Dict[Tuple[int, Tuple[int, ...]], Tuple[float, List[Tuple[str, str, str]]]] = {}
        def _dfs(idx: int, counts_t: Tuple[int, ...]) -> Tuple[float, List[Tuple[str, str, str]]]:
            if idx >= n_cands: return 0.0, []
            state = (idx, counts_t); cached = memo.get(state)
            if cached is not None: return cached
            best_score, best_plan = _dfs(idx + 1, counts_t); target, req1, req2, i1, i2, item_gain = cand_specs[idx]
            can_craft = (counts_t[i1] >= 2) if i1 == i2 else (counts_t[i1] >= 1 and counts_t[i2] >= 1)
            if can_craft:
                next_list = list(counts_t); next_list[i1] -= 1; next_list[i2] -= 1; sub_score, sub_plan = _dfs(idx + 1, tuple(next_list)); cand_score = sub_score + item_gain
                if cand_score > best_score: best_score, best_plan = cand_score, [(target, req1, req2)] + sub_plan
            memo[state] = (best_score, best_plan); return best_score, best_plan
        return _dfs(0, tuple(init_counts.get(c, 0) for c in relevant_comps))[1]
    def _find_tool_slot(self, bag_items: List[Dict[str, Any]], match_set: Set[str]) -> Optional[int]:
        for idx, it in enumerate(bag_items):
            name = str(it.get("item_name", it.get("name", ""))).strip().lower()
            if any(k in name for k in match_set): return int(it.get("slot_id", idx))
        return None
    def _is_tool_item(self, name: str) -> bool:
        low = name.lower(); return any(k in low for k in (self.WRENCH_IDENTIFIERS | self.FURNACE_IDENTIFIERS))
    def _is_reforgeable_basic_component(self, item_name: str) -> bool:
        """严格判定是否为允许参与合成/冶金炉重铸的基础散件（严禁进阶成装、特权装、星徽、消耗品或不可脱装备被融）。"""; name = str(item_name or "").strip()
        if not name or name.lower() == "empty" or self._is_tool_item(name) or name in self.undroppable_items: return False
        if name.endswith("·特权") or "星徽" in name: return False
        if self.matrix_compiler.is_advanced(name) or name in self.item_recipes: return False
        if is_consumable_item(name) or is_clickable_special_item(name): return False
        return self.matrix_compiler.is_basic(name)
__all__ = [ "ReforgeActionType", "ReforgeReservationIntent", "ReforgeDecision", "SynthesisMatrixCompiler", "EquipmentReforgeEngine", ]
