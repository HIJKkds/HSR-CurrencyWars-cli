# -*- coding: utf-8 -*-
"""core/decision/mechanics/ledger_sync.py - perception-to-ledger synchronization engine."""
from __future__ import annotations

import math; import re; import time; from typing import Any, List, Optional, Sequence, Set, Tuple

from core.decision.mechanics.ledger_models import ( BenchSlotState, FieldSlotState, ItemSlotState, StarLevel, count_effective_population, extract_name_and_center, is_special_role, new_instance_id, )
from core.decision.mechanics.traits import TraitRegistry, get_trait_registry; from core.settings import GLOBAL_SETTINGS

_INT_TEXT_RE = re.compile(r"[-+]?\d+")
_FULLWIDTH_DIGITS = str.maketrans("０１２３４５６７８９", "0123456789")

def _safe_ocr_int(raw: Any, default: Optional[int] = None) -> Optional[int]:
    """OCR 整数容错解析：容忍千分位/空格/全角数字与常见误识字符，无法解析时返回 default。"""
    if raw is None: return default
    if isinstance(raw, bool): return int(raw)
    if isinstance(raw, int): return raw
    if isinstance(raw, float):
        if math.isnan(raw) or math.isinf(raw): return default
        return int(round(raw))
    text = str(raw).strip().translate(_FULLWIDTH_DIGITS)
    text = text.replace(",", "").replace("，", "").replace(" ", "")
    if not text: return default
    match = _INT_TEXT_RE.search(text)
    if match is None: return default
    try: return int(match.group(0))
    except (TypeError, ValueError): return default

def _slot_center_sort_key(slot: Any) -> Tuple[int, int]:
    """槽位排序键（先 Y 后 X）：坐标缺省/非法时回退 0，避免脏检测框打断整轮账本同步。"""
    center = slot.get("center", (0, 0)) if isinstance(slot, dict) else getattr(slot, "center", (0, 0))
    if not isinstance(center, (tuple, list)) or len(center) < 2:
        return (0, 0)
    return (_safe_ocr_int(center[1], 0) or 0, _safe_ocr_int(center[0], 0) or 0)

def _canonical_role_name(ledger: Any, name: Any) -> str:
    """统一角色标准名：拼音码/别名与中文名归并为同一实体，避免同一张卡被当成两张。"""; raw = str(name or "").strip()
    if not raw: return raw
    pe = getattr(ledger, "policy_engine", None)
    if pe is None: return raw
    try:
        is_known = getattr(pe, "is_known_character", None)
        if callable(is_known) and not bool(is_known(raw)): return raw
        resolver = getattr(pe, "resolve_role_name", None)
        if callable(resolver):
            resolved = str(resolver(raw) or "").strip()
            if resolved: return resolved
    except Exception:
        pass
    return raw

def _item_det_coord_key(item_det: Any, center: Tuple[int, int]) -> Tuple[int, ...]:
    box = item_det.get("box") if isinstance(item_det, dict) else getattr(item_det, "box", None)
    if isinstance(box, (list, tuple)) and len(box) >= 4:
        try:
            return (int(box[0]), int(box[1]), int(box[2]), int(box[3]))
        except (TypeError, ValueError):
            pass
    try:
        return (int(center[0]), int(center[1]))
    except (TypeError, ValueError, IndexError):
        return (0, 0)

def _coord_overlaps_seen(coord_key: Tuple[int, ...], seen_coords: Set[Tuple[int, ...]]) -> bool:
    if coord_key in seen_coords:
        return True
    if len(coord_key) == 4:
        cx, cy = 0.5 * (coord_key[0] + coord_key[2]), 0.5 * (coord_key[1] + coord_key[3])
        area_a = max(1.0, float((coord_key[2] - coord_key[0]) * (coord_key[3] - coord_key[1])))
        for prev in seen_coords:
            if len(prev) != 4:
                continue
            ix1, iy1 = max(coord_key[0], prev[0]), max(coord_key[1], prev[1])
            ix2, iy2 = min(coord_key[2], prev[2]), min(coord_key[3], prev[3])
            if ix2 > ix1 and iy2 > iy1:
                inter = float((ix2 - ix1) * (iy2 - iy1))
                area_b = max(1.0, float((prev[2] - prev[0]) * (prev[3] - prev[1])))
                if inter / max(1.0, area_a + area_b - inter) >= 0.45:
                    return True
            if math.hypot(cx - 0.5 * (prev[0] + prev[2]), cy - 0.5 * (prev[1] + prev[3])) <= 18.0:
                return True
    return False


def _attach_item_to_owner(owner: Any, item_det: Any, max_items: int, seen_coords: Optional[Set[Tuple[int, ...]]] = None) -> None:
    """Attach slot_item to owner.equipped_items, deduplicated by detection box coordinates and capped by max_items."""
    name, center = extract_name_and_center(item_det); items = getattr(owner, "equipped_items", None)
    if not name or items is None: return
    if len(items) >= max(1, int(max_items)): return
    if seen_coords is None:
        seen_coords = getattr(owner, "_attached_item_coords", None)
        if seen_coords is None:
            seen_coords = set()
            try: setattr(owner, "_attached_item_coords", seen_coords)
            except Exception: pass
    coord_key = _item_det_coord_key(item_det, center)
    if coord_key not in ((0, 0), (0, 0, 0, 0)):
        if _coord_overlaps_seen(coord_key, seen_coords): return
        seen_coords.add(coord_key)
    try:
        items.append(name)
    except Exception:
        pass

def _nearest_prev(prev_slots: Sequence[Any], center: Tuple[int, int], role_name: str, tol: float, used_ids: Set[str]) -> Optional[Any]:
    """同一角色、未被其它槽位认领、且在 tol 半径内的最近历史槽位。"""
    cands = [
        pf for pf in prev_slots
        if pf.is_occupied and pf.role_name == role_name
        and (not pf.instance_id or pf.instance_id not in used_ids)
        and math.hypot(center[0] - pf.center[0], center[1] - pf.center[1]) <= tol
    ]
    if not cands: return None
    return min(cands, key=lambda pf: math.hypot(center[0] - pf.center[0], center[1] - pf.center[1]))

def _has_protagonist_halo(role_name: str) -> bool:
    if not role_name:
        return False
    try:
        from core.state_machine.match_state import GLOBAL_MATCH_STATE
        getter = getattr(GLOBAL_MATCH_STATE, "get_roles_with_protagonist_halo", None)
        if callable(getter):
            roles = getter()
            if isinstance(roles, (set, list, tuple, dict)) and role_name in roles:
                return True
        halos = getattr(GLOBAL_MATCH_STATE, "protagonist_halos", None)
        if isinstance(halos, (dict, list, tuple, set)) and role_name in halos:
            return True
    except Exception:
        pass
    return False


def _sync_star(ledger: Any, reg: TraitRegistry, det: Any, name: str, is_occ: bool, matched_prev: Optional[Any], arb_key: str) -> Tuple[int, bool]:
    """Return (star, is_special): special entities stay 0-star; debounce halo-badge 2->3 spikes and crown 3->1 flickers."""
    if is_occ and (is_special_role(name, reg) or det.get("is_special_entity", False)): return int(StarLevel.NON_STAR), True
    prev_star = _safe_ocr_int(getattr(matched_prev, "star", None), None) if matched_prev is not None else None
    star_probs = det.get("star_probs") if isinstance(det.get("star_probs"), dict) else None
    is_neutral_star = False
    max_star_prob = 0.0
    if star_probs:
        vals = [float(v) for v in star_probs.values() if isinstance(v, (int, float))]
        if len(vals) >= 2:
            max_star_prob = max(vals)
            if (max_star_prob - min(vals)) < 0.08:
                is_neutral_star = True
    if is_occ and is_neutral_star and prev_star is not None and prev_star >= 1:
        return int(prev_star), False
    star = _safe_ocr_int(det.get("star"), None)
    if star is None or star <= 0: star = _safe_ocr_int(det.get("star_level"), None)
    if star is None or star <= 0: star = prev_star
    if star is None or star <= 0: star = 1
    if is_occ and star_probs: star = ledger.arbiter.arbitrate(arb_key, star, star_probs, det.get("ocr_match", {star: 1.0}))
    streaks = getattr(ledger, "_star_transition_streaks", None)
    if not isinstance(streaks, dict):
        streaks = {}
        try:
            setattr(ledger, "_star_transition_streaks", streaks)
        except Exception:
            pass
    # Upward jump guard: protagonist halo corner badges can flicker a 2-star unit as 3-star for 1 frame;
    # require strong probability or 2 consecutive frames before locking into 3-star+.
    if is_occ and prev_star is not None and prev_star in (1, 2) and star >= 3:
        prob_cur = float(star_probs.get(star, star_probs.get(str(star), 0.0)) or 0.0) if star_probs else 0.0
        has_halo = bool(det.get("has_protagonist_halo", False) or _has_protagonist_halo(name))
        tr_key = (arb_key, "up", int(star))
        cnt = int(streaks.get(tr_key, 0)) + 1
        streaks[tr_key] = cnt
        if has_halo:
            allow_up = (prob_cur >= 0.92 and cnt >= 2) or cnt >= 3
        else:
            allow_up = (prob_cur >= 0.90) or (cnt >= 2)
        if not allow_up:
            return int(prev_star), False
        streaks.pop(tr_key, None)
    elif is_occ and prev_star is not None and prev_star >= 2 and star < prev_star:
        # Downward monotonic guard: 3-star crowned carries cannot flicker down to 1-star,
        # but allow recovering 3->2 if two consecutive high-confidence 2-star frames contradict a false 3-star lock.
        prob_down = float(star_probs.get(star, star_probs.get(str(star), 0.0)) or 0.0) if star_probs else 0.0
        if prev_star == 3 and star == 2 and prob_down >= 0.85:
            tr_key = (arb_key, "down", 2)
            cnt = int(streaks.get(tr_key, 0)) + 1
            streaks[tr_key] = cnt
            if cnt >= 2:
                streaks.pop(tr_key, None)
                return 2, False
            return 3, False
        if prev_star >= 3 or max_star_prob < 0.90:
            star = int(prev_star)
    else:
        for k_stale in [k for k in list(streaks.keys()) if isinstance(k, tuple) and k[0] == arb_key]:
            streaks.pop(k_stale, None)
    return star, False

def _sync_items(det: Any, matched_prev: Optional[Any], shop_open_now: bool) -> Tuple[List[str], bool]:
    """商店遮挡期间保留上一帧装备（vis_synced=False），否则直接覆盖为当前识别结果。"""
    if not shop_open_now: return list(det.get("equipped_items") or []), True
    return list(det.get("equipped_items") or (getattr(matched_prev, "equipped_items", []) if matched_prev else [])), False

class _DefaultSlotClassifier:
    """Stateless geometric slot classifier replacing legacy PlacementManager."""

    @staticmethod
    def _build_slot_dict(det: Dict[str, Any], *, row: str) -> Dict[str, Any]:
        slot = dict(det)
        box = det.get("box") or [0, 0, 0, 0]
        cx = int((box[0] + box[2]) / 2) if len(box) >= 4 else 0
        cy = int((box[1] + box[3]) / 2) if len(box) >= 4 else 0
        center = tuple(det.get("center") or (cx, cy))
        m = det.get("match") if isinstance(det.get("match"), dict) else {}
        name = str(
            det.get("role_name")
            or det.get("name")
            or m.get("name")
            or det.get("ocr_text")
            or ""
        ).strip()
        is_empty = bool(det.get("is_empty", False)) or name.lower() == "empty"
        is_occ = bool(det.get("is_occupied", False)) or (bool(name) and not is_empty)
        slot["box"] = list(box)
        slot["center"] = center
        slot["row"] = row
        slot["role_name"] = "" if is_empty else name
        slot["star"] = int(det.get("star", 1) or 1)
        slot["is_occupied"] = is_occ
        slot["is_placeholder"] = bool(det.get("is_placeholder", False))
        slot["equipped_items"] = list(det.get("equipped_items") or [])
        slot["low_confidence"] = bool(det.get("low_confidence", False))
        slot["class_name"] = det.get("class_name", "")
        return slot

    @classmethod
    def classify_field_slots(
        cls,
        ctx: Any,
        *,
        screen_w: int = 1920,
        screen_h: int = 1080,
        policy_engine: Any = None,
    ) -> Dict[str, Any]:
        dets = getattr(ctx, "detections", None) or ()
        front: List[Dict[str, Any]] = []
        back: List[Dict[str, Any]] = []
        for d in dets:
            cn = d.get("class_name")
            if cn == "slot_front":
                front.append(cls._build_slot_dict(d, row="front"))
            elif cn == "slot_back":
                back.append(cls._build_slot_dict(d, row="back"))
        all_slots = front + back
        return {"front": front, "back": back, "all_slots": all_slots}

    @classmethod
    def classify_bench_slots(
        cls,
        ctx: Any,
        *,
        screen_w: int = 1920,
        screen_h: int = 1080,
        policy_engine: Any = None,
        field_slots: Any = None,
    ) -> List[Dict[str, Any]]:
        dets = getattr(ctx, "detections", None) or ()
        benches = [cls._build_slot_dict(d, row="bench") for d in dets if d.get("class_name") == "slot_bench"]
        return benches


class LedgerPerceptionSyncer:
    """Thread-safe synchronizer translating PerceptionContext detections into BoardLedger state."""
    def __init__(self, trait_registry: Optional[TraitRegistry] = None) -> None: self._trait_registry = trait_registry
    def sync_from_perception(self, ledger: Any, ctx: Any, placement_mgr: Optional[Any] = None, trait_registry: Optional[TraitRegistry] = None) -> None:
        if not ctx or not hasattr(ctx, "detections"): return
        reg = trait_registry or self._trait_registry or get_trait_registry(); lock = getattr(ledger, "_lock", None)
        if lock is not None:
            with lock:
                self._sync_locked(ledger, ctx, placement_mgr, reg)
        else: self._sync_locked(ledger, ctx, placement_mgr, reg)
    def _sync_locked(self, ledger: Any, ctx: Any, placement_mgr: Optional[Any], reg: TraitRegistry) -> None:
        res = getattr(ctx, "resolution", (1920, 1080)); screen_w = int(res[0]) if isinstance(res, (tuple, list)) and len(res) >= 2 and res[0] > 0 else 1920
        screen_h = int(res[1]) if isinstance(res, (tuple, list)) and len(res) >= 2 and res[1] > 0 else 1080
        gold_ocr = _safe_ocr_int(getattr(ctx, "gold", None), None)
        if gold_ocr is not None: ledger.current_gold = gold_ocr
        extra_info_ctx = getattr(ctx, "extra_info", None)
        if isinstance(extra_info_ctx, dict) and isinstance(extra_info_ctx.get("exp_progress"), dict):
            ledger.exp_progress = dict(extra_info_ctx["exp_progress"])
        slot_shop_cnt = sum(1 for d in ctx.detections if d.get("class_name") == "slot_shop")
        has_refresh_btn = any(d.get("class_name") == "btn_refresh" for d in ctx.detections)
        has_exp_btn = any(d.get("class_name") == "btn_buy_exp" for d in ctx.detections)
        shop_open_now = (
            slot_shop_cnt >= GLOBAL_SETTINGS.shop.shop_open_min_cards
            or (slot_shop_cnt >= 1 and (has_refresh_btn or has_exp_btn))
            or (has_refresh_btn and has_exp_btn)
        )
        if shop_open_now: ledger._combat_dispatched_in_round = False
        if placement_mgr is not None: pm_cls = placement_mgr
        else: pm_cls = _DefaultSlotClassifier
        policy_engine = getattr(ledger, "policy_engine", None); pm_result = pm_cls.classify_field_slots(ctx, screen_w=screen_w, screen_h=screen_h, policy_engine=policy_engine)
        pm_slots = pm_result.get("all_slots", []); prev_all_fields = list(ledger.field_slots); prev_all_benches = list(ledger.bench_slots); used_instance_ids: Set[str] = set()

        # 1. 战场同步（商店遮挡保护 + UUID 跨帧继承 + 占位回填）
        has_known_field = any(f.is_occupied and f.role_name and not f.is_placeholder for f in ledger.field_slots)
        can_update_field = bool(pm_slots) and (not shop_open_now or len(ledger.field_slots) == 0 or not has_known_field)
        if can_update_field:
            cluster_tol = float(GLOBAL_SETTINGS.placement.cluster_tolerance)
            prev_known_fields = [f for f in prev_all_fields if f.is_occupied and f.role_name and not f.is_placeholder and f.center != (0, 0)]; ledger.field_slots.clear()
            ordered_slots = sorted(pm_slots, key=_slot_center_sort_key)
            recognized_names = {str(s.get("role_name", "")).strip() for s in ordered_slots if s.get("is_occupied") and not s.get("is_placeholder") and s.get("role_name")}
            for idx, p_slot in enumerate(ordered_slots):
                c_pt = tuple(p_slot.get("center", (0, 0))); r_name = _canonical_role_name(ledger, p_slot.get("role_name", "")); is_occ = bool(p_slot.get("is_occupied", False))
                is_ph = bool(p_slot.get("is_placeholder", False)); matched_prev = _nearest_prev(prev_all_fields, c_pt, r_name, cluster_tol, used_instance_ids) if c_pt != (0, 0) else None
                if is_occ and is_ph and c_pt != (0, 0) and prev_known_fields:
                    prev_match = next((pf for pf in prev_known_fields
                                       if (not pf.instance_id or pf.instance_id not in used_instance_ids)
                                       and math.hypot(c_pt[0] - pf.center[0], c_pt[1] - pf.center[1]) <= cluster_tol
                                       and pf.role_name not in recognized_names), None)
                    if prev_match is not None: r_name, is_ph, matched_prev = prev_match.role_name, False, prev_match; recognized_names.add(r_name)
                inst_id = ""
                if is_occ and r_name:
                    if matched_prev is not None and getattr(matched_prev, "instance_id", ""): inst_id = matched_prev.instance_id; used_instance_ids.add(inst_id)
                    else: inst_id = new_instance_id(r_name)
                cur_star, is_spec = _sync_star(ledger, reg, p_slot, r_name, is_occ, matched_prev, inst_id or f"field_{idx}_{r_name}")
                eq_items, vis_synced = _sync_items(p_slot, matched_prev, shop_open_now)
                f_slot = FieldSlotState(
                    slot_id=idx, box=p_slot.get("box", [0, 0, 0, 0]), center=c_pt,
                    row=p_slot.get("row", "前排"), role_name=r_name, star=cur_star, is_occupied=is_occ,
                    is_placeholder=is_ph, equipped_items=eq_items, instance_id=inst_id,
                    is_special_entity=is_spec, special_tier=ledger.aha_tier if is_spec else 1,
                    visual_items_synced=vis_synced, low_confidence=bool(p_slot.get("low_confidence", False)),
                )
                if vis_synced and p_slot.get("_attached_item_coords"):
                    try:
                        setattr(f_slot, "_attached_item_coords", {tuple(c) for c in p_slot["_attached_item_coords"]})
                    except Exception:
                        pass
                ledger.field_slots.append(f_slot)

        # 2. 人口 / 容量同步（OCR 优先，缺失时回退视觉统计与历史 max_pop）
        extra_info = getattr(ctx, "extra_info", None); ocr_cur_pop = getattr(ctx, "current_pop", None); ocr_max_pop = getattr(ctx, "max_pop", None)
        if isinstance(extra_info, dict):
            if ocr_cur_pop is None: ocr_cur_pop = extra_info.get("current_pop")
            if ocr_max_pop is None: ocr_max_pop = extra_info.get("max_pop")
        ocr_max_pop = _safe_ocr_int(ocr_max_pop, None); ocr_cur_pop = _safe_ocr_int(ocr_cur_pop, None)
        if ocr_max_pop is not None and 1 <= ocr_max_pop <= 12: ledger.max_capacity = ocr_max_pop; ledger._max_capacity_observed = True
        else:
            try:
                from core.state_machine.match_state import GLOBAL_MATCH_STATE

                ms_max_pop = _safe_ocr_int(getattr(GLOBAL_MATCH_STATE, "max_pop", None), None)
                if ms_max_pop is not None and 1 <= ms_max_pop <= 12:
                    if not getattr(ledger, "_max_capacity_observed", False) or ms_max_pop > int(ledger.max_capacity): ledger.max_capacity = ms_max_pop; ledger._max_capacity_observed = True
            except Exception:
                pass
        prev_cur_pop = int(getattr(ledger, "current_pop", 0) or 0)
        known_field_pop = (
            count_effective_population(ledger.field_slots, trait_registry=reg, unit_pop_costs=getattr(ledger, "rule_unit_pop_costs", None))
            if has_known_field else 0
        )
        visual_pop = (count_effective_population(ledger.field_slots, trait_registry=reg, unit_pop_costs=getattr(ledger, "rule_unit_pop_costs", None)) if can_update_field else None)
        if ocr_cur_pop is not None and 0 <= ocr_cur_pop <= ledger.max_capacity:
            if shop_open_now and has_known_field and ocr_cur_pop < known_field_pop <= ledger.max_capacity:
                ledger.current_pop = max(prev_cur_pop, known_field_pop)
            else:
                ledger.current_pop = ocr_cur_pop
        elif visual_pop is not None:
            if shop_open_now and prev_cur_pop > visual_pop and prev_cur_pop <= ledger.max_capacity:
                ledger.current_pop = prev_cur_pop
            else:
                ledger.current_pop = visual_pop

        # 3. 备战席同步（X 轴排序、几何 slot_item 匹配、UUID/星级继承、商店遮挡冻结）
        if hasattr(pm_cls, "classify_bench_slots"): bench_dets = pm_cls.classify_bench_slots(ctx, screen_w=screen_w, screen_h=screen_h, policy_engine=policy_engine, field_slots=pm_slots)
        else:
            bench_dets = _DefaultSlotClassifier.classify_bench_slots(ctx, screen_w=screen_w, screen_h=screen_h, policy_engine=policy_engine, field_slots=pm_slots)
        bench_limit = min(int(GLOBAL_SETTINGS.bench.capacity_limit), int(GLOBAL_SETTINGS.bench.max_capacity))
        if bench_dets:
            ledger._bench_miss_frames = 0
            if len(bench_dets) == 8: ledger.max_bench_capacity = 8
            elif len(bench_dets) >= 9: ledger.max_bench_capacity = 9
            bench_dets.sort(key=lambda d: d.get("center", (0, 0))[0]); old_occupied = [b for b in prev_all_benches if b.is_occupied and b.role_name and b.role_name != "empty"]
            bench_tol = float(GLOBAL_SETTINGS.placement.cluster_tolerance); new_slots: List[BenchSlotState] = []
            for idx, bd in enumerate(bench_dets[:bench_limit]):
                name, center = extract_name_and_center(bd); is_occ = bool(bd.get("is_occupied", False)) or (bool(name) and name != "empty" and not bd.get("is_empty", False))
                if is_occ and not name: name = "未知角色"
                elif not is_occ: name = ""
                elif name: name = _canonical_role_name(ledger, name)
                matched_prev_b = _nearest_prev(prev_all_benches, center, name, bench_tol, used_instance_ids) if (is_occ and name and center != (0, 0)) else None; b_inst_id = ""
                if is_occ and name:
                    if matched_prev_b is not None and getattr(matched_prev_b, "instance_id", ""): b_inst_id = matched_prev_b.instance_id; used_instance_ids.add(b_inst_id)
                    else: b_inst_id = new_instance_id(name)
                b_star, b_is_spec = _sync_star(ledger, reg, bd, name, is_occ, matched_prev_b, b_inst_id or f"bench_{idx + 1}_{name}")
                b_items, b_vis_synced = _sync_items(bd, matched_prev_b, shop_open_now)
                b_slot = BenchSlotState(
                    slot_id=idx + 1, box=bd.get("box", [0, 0, 0, 0]), center=center, role_name=name,
                    star=b_star, is_occupied=bool(is_occ), equipped_items=b_items,
                    is_placeholder=bool(bd.get("is_placeholder", False)), instance_id=b_inst_id,
                    is_special_entity=b_is_spec, special_tier=ledger.aha_tier if b_is_spec else 1,
                    visual_items_synced=b_vis_synced,
                    optimistic_buy_until=float(getattr(matched_prev_b, "optimistic_buy_until", 0.0) or 0.0) if matched_prev_b else 0.0,
                    low_confidence=bool(bd.get("low_confidence", False)),
                )
                if b_vis_synced and bd.get("_attached_item_coords"):
                    try:
                        setattr(b_slot, "_attached_item_coords", {tuple(c) for c in bd["_attached_item_coords"]})
                    except Exception:
                        pass
                new_slots.append(b_slot)
            new_occ_count = sum(1 for s in new_slots if s.is_occupied and s.role_name and s.role_name != "empty"); now_ts = time.time()
            if shop_open_now and now_ts < ledger._optimistic_buy_until and len(old_occupied) > new_occ_count:
                diff = len(old_occupied) - new_occ_count; unmatched_old = [ob for ob in old_occupied if not ob.instance_id or ob.instance_id not in used_instance_ids]
                unmatched_old.sort(key=lambda ob: (float(getattr(ob, "optimistic_buy_until", 0.0) or 0.0), int(getattr(ob, "slot_id", 0) or 0)), reverse=True)
                for s in new_slots:
                    if diff <= 0: break
                    if not s.is_occupied or not s.role_name or s.role_name == "empty":
                        picked_old = None
                        for u_idx, ob in enumerate(unmatched_old):
                            if getattr(ob, "slot_id", None) == s.slot_id: picked_old = unmatched_old.pop(u_idx); break
                        if picked_old is None and unmatched_old: picked_old = unmatched_old.pop(0)
                        s.is_occupied = True
                        if picked_old is not None and picked_old.role_name:
                            s.role_name = picked_old.role_name; s.star = int(getattr(picked_old, "star", 1) or 1); s.instance_id = picked_old.instance_id or new_instance_id(picked_old.role_name)
                            s.is_special_entity = bool(getattr(picked_old, "is_special_entity", False)); s.special_tier = int(getattr(picked_old, "special_tier", 1) or 1)
                            s.optimistic_buy_until = max(float(getattr(picked_old, "optimistic_buy_until", 0.0) or 0.0), float(ledger._optimistic_buy_until))
                        else: s.role_name = "新购角色"; s.instance_id = new_instance_id("新购角色"); s.optimistic_buy_until = float(ledger._optimistic_buy_until)
                        diff -= 1
            ledger.bench_slots.clear(); ledger.bench_slots.extend(new_slots)
        elif not shop_open_now:
            ledger._bench_miss_frames += 1
            if ledger._bench_miss_frames > 3 and ledger.bench_slots: ledger.bench_slots.clear()

        # 上阵弹回检测：角色仍在起点且未落到目标点 -> 记入禁上阵名单
        if not shop_open_now and can_update_field and bench_dets and ledger._last_deploy_attempt is not None:
            att_role, att_from, att_to = ledger._last_deploy_attempt[0], ledger._last_deploy_attempt[1], ledger._last_deploy_attempt[2]
            att_is_replace = bool(ledger._last_deploy_attempt[4]) if len(ledger._last_deploy_attempt) > 4 else True; ledger._last_deploy_attempt = None
            tol = float(GLOBAL_SETTINGS.placement.cluster_tolerance)
            bounced_on_bench = any(b.is_occupied and b.role_name == att_role and math.hypot(b.center[0] - att_from[0], b.center[1] - att_from[1]) <= tol for b in ledger.bench_slots)
            landed_on_field = any(f.is_occupied and f.role_name == att_role and math.hypot(f.center[0] - att_to[0], f.center[1] - att_to[1]) <= tol for f in ledger.field_slots)
            if bounced_on_bench and not landed_on_field:
                if att_is_replace or any(f.is_occupied and f.is_placeholder for f in ledger.field_slots): ledger.blocked_deploy_roles.add(att_role)
                # 仅在 max_capacity 从未被 OCR 确认时，才用弹回推断上限，避免误伤真实容量
                if (not att_is_replace and ocr_max_pop is None and not getattr(ledger, "_max_capacity_observed", False) and ledger.current_pop > 0): ledger.max_capacity = ledger.current_pop

        # 4. 右区装备背包同步：slot_item 若几何归属于任意槽位，必须计入该角色 equipped_items
        from core.state_machine.ui_helpers import resolve_item_owner_slot

        right_zone_x = int(screen_w * GLOBAL_SETTINGS.equipment.right_zone_x_ratio); max_items_per_hero = int(GLOBAL_SETTINGS.equipment.max_non_basic_per_hero)
        owner_slots = list(ledger.bench_slots) + list(ledger.field_slots); item_dets = []
        attached_coords: Dict[int, Set[Tuple[int, ...]]] = {}
        for owner_s in owner_slots:
            pre_coords = getattr(owner_s, "_attached_item_coords", None)
            if isinstance(pre_coords, set) and pre_coords:
                attached_coords[id(owner_s)] = set(pre_coords)
        for d in ctx.detections:
            if not isinstance(d, dict) or d.get("class_name") != "slot_item": continue
            owner = resolve_item_owner_slot(d, owner_slots, screen_w=screen_w, screen_h=screen_h)
            if owner is not None:
                if shop_open_now and not bool(getattr(owner, "visual_items_synced", True)):
                    continue
                _attach_item_to_owner(owner, d, max_items_per_hero, seen_coords=attached_coords.setdefault(id(owner), set()))
            elif d.get("center", (0, 0))[0] >= right_zone_x: item_dets.append(d)
        item_dets.sort(key=lambda d: (d.get("center", (0, 0))[1], d.get("center", (0, 0))[0])); ledger.item_slots.clear(); ledger.unassigned_items.clear()
        for idx, idet in enumerate(item_dets):
            name, center = extract_name_and_center(idet); istate = ItemSlotState(slot_id=idx, item_name=name, box=idet.get("box", [0, 0, 0, 0]), center=center); ledger.item_slots.append(istate)
            if name: ledger.unassigned_items.append(istate)
        ledger._refresh_aha_state(); ledger._notify_board_changed()

__all__ = ["LedgerPerceptionSyncer"]
