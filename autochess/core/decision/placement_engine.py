# -*- coding: utf-8 -*-
"""
core/decision/placement_engine.py - 棋盘槽位 60px 容差聚类与前后排几何切分引擎
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

from core.decision.currency_war_policy import CurrencyWarPolicyEngine
from core.decision.equipment_engine import is_non_basic_equipment
from core.settings import GLOBAL_SETTINGS, extract_slot_center, extract_slot_role_name


def _extract_center(det: Any, box: List[int]) -> Tuple[int, int]:
    """统一解析检出对象的几何中心 (传入整个 det，避免把 center 元组误当槽位对象)"""
    return extract_slot_center(det, box)


def _extract_item_name(item_det: Dict[str, Any]) -> str:
    """从 slot_item 检出字典提取规范装备/星徽名称。"""
    m = item_det.get("match")
    raw = (
        (m.get("canonical_name") or m.get("friendly_name") or m.get("name", ""))
        if isinstance(m, dict)
        else ""
    ) or item_det.get("name") or item_det.get("item_name", "")
    clean = str(raw or "").strip()
    if not clean or clean.lower() in ("empty", "none", "null", "空"):
        return ""
    return clean


def _resolve_screen_size(ctx: Any, screen_w: int, screen_h: int) -> Tuple[int, int]:
    res_tuple = getattr(ctx, "resolution", None)
    if isinstance(res_tuple, (tuple, list)) and len(res_tuple) >= 2:
        try:
            res_w, res_h = int(res_tuple[0]), int(res_tuple[1])
        except (TypeError, ValueError):
            res_w, res_h = 0, 0
        if res_w > 0 and res_h > 0:
            return res_w, res_h
    return screen_w, screen_h


def _best_slot_distance_sq(
    slots: List[Dict[str, Any]],
    ix: int,
    iy: int,
    equip_y_min: float,
    equip_y_max: float,
    half_width_min: float,
    half_width_margin: float,
) -> Tuple[Optional[Dict[str, Any]], float]:
    best_cl: Optional[Dict[str, Any]] = None
    best_dist_sq = float("inf")
    for cl in slots:
        if not cl.get("is_occupied"):
            continue
        c_x, c_y = cl["center"]
        cl_box = cl.get("box") or []
        w_half = (
            max(half_width_min, (cl_box[2] - cl_box[0]) / 2.0 + half_width_margin)
            if len(cl_box) >= 4
            else half_width_min
        )
        dx = ix - c_x
        if -w_half <= dx <= w_half and (c_y + equip_y_min <= iy <= c_y + equip_y_max):
            dy = iy - c_y
            dist_sq = dx * dx + dy * dy
            if dist_sq < best_dist_sq:
                best_dist_sq = dist_sq
                best_cl = cl
    return best_cl, best_dist_sq


def _obj_attr(obj: Any, name: str, default: Any = None) -> Any:
    """兼容 dict 检出框与槽位对象的统一字段读取。"""
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _obj_center(obj: Any) -> Optional[Tuple[float, float]]:
    c = _obj_attr(obj, "center")
    if isinstance(c, (list, tuple)) and len(c) >= 2:
        try:
            return float(c[0]), float(c[1])
        except (TypeError, ValueError):
            return None
    return None


def _obj_box(obj: Any) -> Optional[Tuple[float, float, float, float]]:
    b = _obj_attr(obj, "box")
    if isinstance(b, (list, tuple)) and len(b) >= 4:
        try:
            x1, y1, x2, y2 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
        except (TypeError, ValueError):
            return None
        if x2 > x1 and y2 > y1:
            return x1, y1, x2, y2
    return None


def _equip_zone_scale(screen_h: int) -> float:
    return max(0.5, float(screen_h) / 1080.0)


def slot_equip_zone_hit_sq(
    slot: Any,
    ix: float,
    iy: float,
    *,
    equip_y_min: float,
    equip_y_max: float,
    half_width_min: float,
    half_width_margin: float,
    box_pad: float = 0.0,
) -> Optional[float]:
    """判定 (ix, iy) 是否落在某角色槽位的「装备挂点」几何带内。

    归属带 = 槽位框内（含少量外扩） ∪ 槽位中心正下方/边缘的装备挂点矩形
    （横向 half_width_min/框半宽+margin 容差，纵向 equip_y_min~equip_y_max）。
    命中返回中心距平方（越小越属于该槽位），未命中返回 None。
    """
    center = _obj_center(slot)
    if center is None:
        return None
    cx, cy = center
    if cx == 0.0 and cy == 0.0:
        return None
    box = _obj_box(slot)
    if box is not None:
        half_w = max(half_width_min, (box[2] - box[0]) / 2.0 + half_width_margin)
    else:
        half_w = half_width_min
    dx = float(ix) - cx
    if not (-half_w <= dx <= half_w):
        return None
    inside_box = bool(
        box is not None
        and (box[0] - box_pad) <= ix <= (box[2] + box_pad)
        and (box[1] - box_pad) <= iy <= (box[3] + box_pad)
    )
    in_equip_band = (cy + equip_y_min) <= iy <= (cy + equip_y_max)
    if not (inside_box or in_equip_band):
        return None
    dy = float(iy) - cy
    return dx * dx + dy * dy


def resolve_item_owner_slot(
    item_det: Any,
    slots: Any,
    *,
    screen_w: int = 1920,
    screen_h: int = 1080,
) -> Optional[Any]:
    """判定 slot_item 检出在几何上归属哪个角色槽位（dict 检出框或 SlotState 对象）。

    这是「装备归属」的唯一 SSOT：只认已占用槽位，取距离最近的归属槽；
    备战席（slot_bench）与战场（slot_front）共用同一套挂点几何规则。
    """
    if not isinstance(item_det, dict) or not slots:
        return None
    box = list(item_det.get("box", [0, 0, 0, 0]) or [0, 0, 0, 0])
    center = item_det.get("center")
    if isinstance(center, (list, tuple)) and len(center) >= 2 and (center[0] or center[1]):
        ix, iy = float(center[0]), float(center[1])
    elif len(box) >= 4:
        ix, iy = (float(box[0]) + float(box[2])) * 0.5, (float(box[1]) + float(box[3])) * 0.5
    else:
        return None
    if ix == 0.0 and iy == 0.0:
        return None

    p_cfg = GLOBAL_SETTINGS.placement
    scale = _equip_zone_scale(screen_h)
    equip_y_min = float(p_cfg.equip_association_y_min) * scale
    equip_y_max = float(p_cfg.equip_association_y_max) * scale
    half_width_min = float(p_cfg.equip_half_width_min) * scale
    half_width_margin = float(p_cfg.equip_half_width_margin) * scale

    best_owner: Optional[Any] = None
    best_dist_sq = float("inf")
    for slot in slots:
        if not bool(_obj_attr(slot, "is_occupied", False)):
            continue
        dist_sq = slot_equip_zone_hit_sq(
            slot,
            ix,
            iy,
            equip_y_min=equip_y_min,
            equip_y_max=equip_y_max,
            half_width_min=half_width_min,
            half_width_margin=half_width_margin,
        )
        if dist_sq is not None and dist_sq < best_dist_sq:
            best_dist_sq = dist_sq
            best_owner = slot
    return best_owner


def _item_coord_key(item_det: Dict[str, Any], ix: int, iy: int) -> Tuple[int, ...]:
    box = item_det.get("box")
    if isinstance(box, (list, tuple)) and len(box) >= 4:
        try:
            return (int(box[0]), int(box[1]), int(box[2]), int(box[3]))
        except (TypeError, ValueError):
            pass
    return (int(ix), int(iy))


def _coord_is_duplicate(coord_key: Tuple[int, ...], existing: Sequence[Tuple[int, ...]]) -> bool:
    if coord_key in existing:
        return True
    if len(coord_key) == 4:
        cx = 0.5 * (coord_key[0] + coord_key[2])
        cy = 0.5 * (coord_key[1] + coord_key[3])
        area_a = max(1.0, float((coord_key[2] - coord_key[0]) * (coord_key[3] - coord_key[1])))
        for prev in existing:
            if len(prev) == 4:
                ix1, iy1 = max(coord_key[0], prev[0]), max(coord_key[1], prev[1])
                ix2, iy2 = min(coord_key[2], prev[2]), min(coord_key[3], prev[3])
                if ix2 > ix1 and iy2 > iy1:
                    inter = float((ix2 - ix1) * (iy2 - iy1))
                    area_b = max(1.0, float((prev[2] - prev[0]) * (prev[3] - prev[1])))
                    if inter / max(1.0, area_a + area_b - inter) >= 0.45:
                        return True
                pcx, pcy = 0.5 * (prev[0] + prev[2]), 0.5 * (prev[1] + prev[3])
                if math.hypot(cx - pcx, cy - pcy) <= 18.0:
                    return True
    return False


def _append_item_respecting_cap(
    slot_dict: Dict[str, Any],
    item_name: str,
    max_non_basic: int,
    *,
    coord_key: Optional[Tuple[int, ...]] = None,
) -> None:
    if coord_key is not None and coord_key not in ((0, 0), (0, 0, 0, 0)):
        coords = slot_dict.setdefault("_attached_item_coords", [])
        if _coord_is_duplicate(coord_key, coords):
            return
        coords.append(coord_key)
    eq_list = slot_dict["equipped_items"]
    if not is_non_basic_equipment(item_name):
        eq_list.append(item_name)
    else:
        non_basic_count = sum(1 for x in eq_list if is_non_basic_equipment(x))
        if non_basic_count < max_non_basic:
            eq_list.append(item_name)


class PlacementManager:
    """布阵管理器：60px 容差去重聚类与前后排几何对齐"""

    def __init__(
        self,
        policy_engine: Optional[CurrencyWarPolicyEngine] = None,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        self.policy_engine = policy_engine

    @staticmethod
    def get_role_name_from_det(det: Dict[str, Any]) -> str:
        """从检出字典中提取角色标识（优先读取 canonical_name 拼音代号）"""
        return extract_slot_role_name(det)

    @classmethod
    def is_known_character(cls, name: str, policy_engine: Optional[Any] = None) -> bool:
        if not name or name in ("empty", "unknown", "placeholder"):
            return False
        if policy_engine and hasattr(policy_engine, "is_known_character"):
            return policy_engine.is_known_character(name)
        if not hasattr(cls, "_shared_policy"):
            cls._shared_policy = CurrencyWarPolicyEngine()
        return cls._shared_policy.is_known_character(name)

    @classmethod
    def classify_field_slots(
        cls, ctx: Any, screen_w: int = 1920, screen_h: int = 1080,
        policy_engine: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """
        按 Y 轴几何与 60px 空间距离容差聚类去重切分前后排：
        返回: {"all_slots": [...], "front": [...], "back": [...], "total_empty_count": N}
        """
        res: Dict[str, Any] = {"all_slots": [], "front": [], "back": [], "total_empty_count": 0}
        if not ctx or not hasattr(ctx, "detections"):
            return res

        screen_w, screen_h = _resolve_screen_size(ctx, screen_w, screen_h)

        p_cfg = GLOBAL_SETTINGS.placement
        e_cfg = GLOBAL_SETTINGS.equipment
        right_zone_x = int(screen_w * e_cfg.right_zone_x_ratio)
        bench_top_y = int(screen_h * p_cfg.bench_top_y_ratio)
        res_scale = max(0.5, float(screen_h) / 1080.0)
        cluster_tol = float(p_cfg.cluster_tolerance) * res_scale
        cluster_tol_sq = cluster_tol * cluster_tol
        equip_y_min = float(p_cfg.equip_association_y_min) * res_scale
        equip_y_max = float(p_cfg.equip_association_y_max) * res_scale
        half_width_min = float(p_cfg.equip_half_width_min) * res_scale
        half_width_margin = float(p_cfg.equip_half_width_margin) * res_scale
        max_non_basic = e_cfg.max_non_basic_per_hero

        clusters: List[Dict[str, Any]] = []
        board_items: List[Dict[str, Any]] = []
        extract_center = _extract_center
        get_role = cls.get_role_name_from_det
        is_known = cls.is_known_character

        for d in ctx.detections:
            cname = d.get("class_name")
            if cname == "slot_front":
                box = list(d.get("box", [0, 0, 0, 0]))
                center = extract_center(d, box)
                cx, cy = center
                matched = None
                for cl in clusters:
                    cl_cx, cl_cy = cl["center"]
                    dx = cx - cl_cx
                    if -cluster_tol <= dx <= cluster_tol:
                        dy = cy - cl_cy
                        if -cluster_tol <= dy <= cluster_tol and (dx * dx + dy * dy) <= cluster_tol_sq:
                            matched = cl
                            break

                name = get_role(d)
                is_empty = bool(d.get("is_empty", False))
                low_conf = bool(d.get("low_confidence", False))
                known = (not low_conf) and is_known(name, policy_engine)
                # 非空但名字缺失/低置信度/不在赛季角色表内 => 占位符（策略特殊单位等，不介入操作），
                # 不能当作空位参与布阵拖拽（Tier3/Tier6.5 依赖此标记）。
                is_placeholder = (not is_empty) and (low_conf or not name or not known)
                is_occ = bool(name) or is_placeholder

                star_val = d.get("star") if d.get("star") is not None else d.get("star_level")
                star_probs = dict(d["star_probs"]) if isinstance(d.get("star_probs"), dict) else None
                ocr_match = dict(d["ocr_match"]) if isinstance(d.get("ocr_match"), dict) else None
                if matched is None:
                    cl_entry: Dict[str, Any] = {
                        "box": box, "center": center, "role_name": name,
                        "is_occupied": is_occ,
                        "is_placeholder": is_placeholder,
                        "low_confidence": low_conf,
                        "equipped_items": list(d.get("equipped_items", [])),
                    }
                    if star_val is not None:
                        cl_entry["star"] = int(star_val)
                        cl_entry["star_level"] = int(star_val)
                    if star_probs:
                        cl_entry["star_probs"] = star_probs
                    if ocr_match:
                        cl_entry["ocr_match"] = ocr_match
                    clusters.append(cl_entry)
                elif is_occ and (not matched["is_occupied"] or (matched.get("is_placeholder") and not is_placeholder)):
                    matched.update({
                        "role_name": name, "is_occupied": True,
                        "box": box, "center": center,
                        "is_placeholder": is_placeholder,
                        "low_confidence": low_conf,
                    })
                    if star_val is not None:
                        matched["star"] = int(star_val)
                        matched["star_level"] = int(star_val)
                    if star_probs:
                        matched["star_probs"] = star_probs
                    if ocr_match:
                        matched["ocr_match"] = ocr_match
            elif cname == "slot_item" and not d.get("is_empty", False):
                board_items.append(d)

        # 关联每个 slot_front 角色下方检出的已穿戴装备(x < right_zone_x 且位于战场区 iy < bench_top_y)
        for item_det in board_items:
            i_box = list(item_det.get("box", [0, 0, 0, 0]))
            ix, iy = extract_center(item_det, i_box)
            if ix == 0 and iy == 0:
                continue
            if ix >= right_zone_x or iy >= bench_top_y:
                continue
            i_name = _extract_item_name(item_det)
            if not i_name:
                continue
            best_cl, _ = _best_slot_distance_sq(
                clusters, ix, iy, equip_y_min, equip_y_max, half_width_min, half_width_margin
            )
            if best_cl is not None:
                _append_item_respecting_cap(best_cl, i_name, max_non_basic, coord_key=_item_coord_key(item_det, ix, iy))

        all_y = [cl["center"][1] for cl in clusters]
        min_row_span = max(p_cfg.row_separation_min_span_px, screen_h * p_cfg.row_separation_min_span_ratio)
        threshold_y = (
            (min(all_y) + max(all_y)) / 2.0
            if clusters and (max(all_y) - min(all_y)) > min_row_span
            else screen_h * p_cfg.row_threshold_y_fallback
        )

        for cl in clusters:
            row_str = "前排" if cl["center"][1] <= threshold_y else "后排"
            slot_info: Dict[str, Any] = {
                "box": cl["box"], "center": cl["center"], "row": row_str,
                "role_name": cl["role_name"], "is_occupied": cl["is_occupied"],
                "is_placeholder": cl.get("is_placeholder", False),
                "low_confidence": bool(cl.get("low_confidence", False)),
                "equipped_items": cl["equipped_items"],
                "_attached_item_coords": list(cl.get("_attached_item_coords", ()) or ()),
            }
            if cl.get("star") is not None:
                slot_info["star"] = cl["star"]
            if cl.get("star_level") is not None:
                slot_info["star_level"] = cl["star_level"]
            if cl.get("star_probs"):
                slot_info["star_probs"] = dict(cl["star_probs"])
            if cl.get("ocr_match"):
                slot_info["ocr_match"] = dict(cl["ocr_match"])
            res["all_slots"].append(slot_info)
            res["front" if row_str == "前排" else "back"].append(slot_info)
            if not cl["is_occupied"]:
                res["total_empty_count"] += 1

        return res

    @classmethod
    def classify_bench_slots(
        cls,
        ctx: Any,
        screen_w: int = 1920,
        screen_h: int = 1080,
        policy_engine: Optional[Any] = None,
        field_slots: Optional[List[Dict[str, Any]]] = None,
    ) -> List[Dict[str, Any]]:
        """提取备战席 slot_bench 槽位，并把几何归属于任一备战席角色的 slot_item 计入其装备。

        归属严格走 resolve_item_owner_slot 的挂点几何（框内 ∪ 中心正下方/边缘挂点带），
        不再用 right_zone_x 一刀切：9 格备战席最右角色/三件装备横向铺开时图标中心会越过
        0.75*W，那部分装备仍属于该角色，绝不能漏成右侧背包闲置装备。
        """
        if not ctx or not hasattr(ctx, "detections"):
            return []

        screen_w, screen_h = _resolve_screen_size(ctx, screen_w, screen_h)
        p_cfg = GLOBAL_SETTINGS.placement
        e_cfg = GLOBAL_SETTINGS.equipment
        bench_top_y = int(screen_h * p_cfg.bench_top_y_ratio)
        max_non_basic = e_cfg.max_non_basic_per_hero

        bench_entries: List[Dict[str, Any]] = []
        board_items: List[Dict[str, Any]] = []
        get_role = cls.get_role_name_from_det

        for d in ctx.detections:
            cname = d.get("class_name")
            if cname == "slot_bench":
                box = list(d.get("box", [0, 0, 0, 0]))
                center = _extract_center(d, box)
                name = get_role(d)
                is_empty = bool(d.get("is_empty", False))
                low_conf = bool(d.get("low_confidence", False))
                is_occ = bool(d.get("is_occupied", False)) or (bool(name) and not is_empty)
                known = (not low_conf) and cls.is_known_character(name, policy_engine)
                entry = dict(d)
                entry["box"] = box
                entry["center"] = center
                if not entry.get("role_name") and name:
                    entry["role_name"] = name
                entry["is_occupied"] = is_occ
                entry["low_confidence"] = low_conf
                entry["is_placeholder"] = bool(is_occ and (low_conf or not name or (not known and not d.get("is_clickable_box", False))))
                entry["equipped_items"] = list(d.get("equipped_items", []) or [])
                bench_entries.append(entry)
            elif cname == "slot_item" and not d.get("is_empty", False):
                board_items.append(d)

        if not bench_entries or not board_items:
            return bench_entries

        occupied_fields = [fs for fs in (field_slots or ()) if fs.get("is_occupied")]
        for item_det in board_items:
            i_box = list(item_det.get("box", [0, 0, 0, 0]))
            ix, iy = _extract_center(item_det, i_box)
            if ix == 0 and iy == 0:
                continue
            # 严禁用 right_zone_x 直接裁掉右侧备战席角色的装备图标：
            # 9 格备战席最右角色 / 三件装备横向铺开时其图标中心会越过 0.75*W，
            # 若此处跳过就会被误归入右侧背包闲置装备。归属只由几何挂点决定。
            i_name = _extract_item_name(item_det)
            if not i_name:
                continue

            best_bench = resolve_item_owner_slot(
                item_det, bench_entries, screen_w=screen_w, screen_h=screen_h
            )
            if best_bench is None:
                continue

            if iy < bench_top_y and occupied_fields:
                # 战场区上方且同时归属于某个场上槽位时，交由战场分类器归属，避免重复穿戴
                if resolve_item_owner_slot(
                    item_det, occupied_fields, screen_w=screen_w, screen_h=screen_h
                ) is not None:
                    continue

            _append_item_respecting_cap(best_bench, i_name, max_non_basic, coord_key=_item_coord_key(item_det, ix, iy))

        return bench_entries


__all__ = ["PlacementManager", "resolve_item_owner_slot", "slot_equip_zone_hit_sq"]
