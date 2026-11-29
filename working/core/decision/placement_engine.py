# -*- coding: utf-8 -*-
"""
core/decision/placement_engine.py - 棋盘槽位 60px 容差聚类与前后排几何切分引擎
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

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


def _append_item_respecting_cap(
    slot_dict: Dict[str, Any],
    item_name: str,
    max_non_basic: int,
) -> None:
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
                known = is_known(name, policy_engine)
                # 非空但名字缺失/不在赛季角色表内 => 占位符（真实单位占着格子），
                # 不能当作空位参与布阵拖拽（Tier3/Tier6.5 依赖此标记）。
                is_placeholder = (not is_empty) and (not name or not known)
                is_occ = bool(name) or is_placeholder

                star_val = d.get("star") if d.get("star") is not None else d.get("star_level")
                star_probs = dict(d["star_probs"]) if isinstance(d.get("star_probs"), dict) else None
                ocr_match = dict(d["ocr_match"]) if isinstance(d.get("ocr_match"), dict) else None
                if matched is None:
                    cl_entry: Dict[str, Any] = {
                        "box": box, "center": center, "role_name": name,
                        "is_occupied": is_occ,
                        "is_placeholder": is_placeholder,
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
                _append_item_respecting_cap(best_cl, i_name, max_non_basic)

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
                "equipped_items": cl["equipped_items"],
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
        """提取备战席 slot_bench 槽位，并将 x < right_zone_x 区域内其下方检出的 slot_item 几何归属至对应备战席角色。"""
        if not ctx or not hasattr(ctx, "detections"):
            return []

        screen_w, screen_h = _resolve_screen_size(ctx, screen_w, screen_h)
        p_cfg = GLOBAL_SETTINGS.placement
        e_cfg = GLOBAL_SETTINGS.equipment
        right_zone_x = int(screen_w * e_cfg.right_zone_x_ratio)
        bench_top_y = int(screen_h * p_cfg.bench_top_y_ratio)
        res_scale = max(0.5, float(screen_h) / 1080.0)
        equip_y_min = float(p_cfg.equip_association_y_min) * res_scale
        equip_y_max = float(p_cfg.equip_association_y_max) * res_scale
        half_width_min = float(p_cfg.equip_half_width_min) * res_scale
        half_width_margin = float(p_cfg.equip_half_width_margin) * res_scale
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
                is_occ = bool(d.get("is_occupied", False)) or (bool(name) and not is_empty)
                entry = dict(d)
                entry["box"] = box
                entry["center"] = center
                if not entry.get("role_name") and name:
                    entry["role_name"] = name
                entry["is_occupied"] = is_occ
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
            if ix >= right_zone_x:
                continue
            i_name = _extract_item_name(item_det)
            if not i_name:
                continue

            best_bench, bench_dist_sq = _best_slot_distance_sq(
                bench_entries, ix, iy, equip_y_min, equip_y_max, half_width_min, half_width_margin
            )
            if best_bench is None:
                continue

            if iy < bench_top_y and occupied_fields:
                best_field, field_dist_sq = _best_slot_distance_sq(
                    occupied_fields, ix, iy, equip_y_min, equip_y_max, half_width_min, half_width_margin
                )
                if best_field is not None and field_dist_sq <= bench_dist_sq:
                    continue

            _append_item_respecting_cap(best_bench, i_name, max_non_basic)

        return bench_entries


__all__ = ["PlacementManager"]
