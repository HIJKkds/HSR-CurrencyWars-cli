# -*- coding: utf-8 -*-
"""
core/perception/_recognizer/slot_metric_matcher.py - 槽位与装备向量检索匹配器 & 星标 HSV 估计通道
"""
from __future__ import annotations

from collections import OrderedDict
import hashlib
import logging
from typing import Any, Dict, List, Sequence, Tuple

import cv2
import numpy as np

from core.perception.metric_engine import DeepMetricEngine
from core.perception._recognizer.yolo_runtime import (
    BOARD_UNIT_CLASSES,
    CHARACTER_SLOT_CLASSES,
    ITEM_SLOT_CLASSES,
    SHOP_CARD_CLASSES,
)
from core.settings import GLOBAL_SETTINGS

logger = logging.getLogger("LiveGameRecognizer")

_STAR_GOLD_LOWER = np.array([15, 70, 90], dtype=np.uint8)
_STAR_GOLD_UPPER = np.array([40, 255, 255], dtype=np.uint8)
_STAR_SILVER_LOWER = np.array([0, 0, 150], dtype=np.uint8)
_STAR_SILVER_UPPER = np.array([180, 50, 255], dtype=np.uint8)


class SlotMetricMatcher:
    """线程安全的 DeepMetric 批量特征检索与 B 类星级视觉估计通道"""

    @staticmethod
    def init_metric_engine(owner: Any) -> None:
        if not getattr(owner, "enable_metric", True):
            return
        try:
            dm_cfg = GLOBAL_SETTINGS.deep_metric
            kwargs: Dict[str, Any] = {
                "gallery_dir": str(owner.gallery_dir),
                "device": owner.device,
                "backbone_type": owner.backbone_type,
                "gemm_accel": bool(dm_cfg.gemm_accel),
                "cluster_sim_threshold": float(dm_cfg.cluster_sim_threshold),
                "min_cluster_samples": int(dm_cfg.min_cluster_samples),
                "fuse_color_score": bool(dm_cfg.fuse_color_score),
                "color_score_weight": float(dm_cfg.color_score_weight),
                "cpu_threads": int(getattr(owner, "cpu_threads", 4)),
                "hnsw_m": int(getattr(dm_cfg, "hnsw_m", 32)),
                "hnsw_ef_search": int(getattr(dm_cfg, "hnsw_ef_search", 64)),
            }
            try:
                owner.metric_engine = DeepMetricEngine(**kwargs)
            except TypeError:
                for opt_key in ("hnsw_m", "hnsw_ef_search", "cpu_threads"):
                    kwargs.pop(opt_key, None)
                    try:
                        owner.metric_engine = DeepMetricEngine(**kwargs)
                        break
                    except TypeError:
                        continue
            owner._last_metric_cfg_sig = (
                bool(dm_cfg.gemm_accel),
                float(dm_cfg.cluster_sim_threshold),
                int(dm_cfg.min_cluster_samples),
                bool(dm_cfg.fuse_color_score),
                float(dm_cfg.color_score_weight),
            )
        except Exception as exc:
            logger.warning(f"DeepMetricEngine 初始化失败: {exc}")
            owner.metric_engine = None

    @staticmethod
    def sync_metric_config(owner: Any) -> None:
        if getattr(owner, "metric_engine", None) is None:
            return
        dm_cfg = GLOBAL_SETTINGS.deep_metric
        cfg_sig = (
            bool(dm_cfg.gemm_accel),
            float(dm_cfg.cluster_sim_threshold),
            int(dm_cfg.min_cluster_samples),
            bool(dm_cfg.fuse_color_score),
            float(dm_cfg.color_score_weight),
        )
        lock = owner._get_cache_lock()
        with lock:
            if getattr(owner, "_last_metric_cfg_sig", None) == cfg_sig:
                return
            if hasattr(owner.metric_engine, "configure"):
                owner.metric_engine.configure(
                    gemm_accel=cfg_sig[0],
                    cluster_sim_threshold=cfg_sig[1],
                    min_cluster_samples=cfg_sig[2],
                    fuse_color_score=cfg_sig[3],
                    color_score_weight=cfg_sig[4],
                )
            owner._last_metric_cfg_sig = cfg_sig

    @staticmethod
    def make_match_dict(
        name: str,
        canonical: str,
        friendly: str,
        sim: float,
        cat: str,
        is_empty: bool,
        tmpl: str,
    ) -> Dict[str, Any]:
        return {
            "name": name,
            "canonical_name": canonical,
            "friendly_name": friendly,
            "similarity": round(sim, 4),
            "category": cat,
            "is_empty": is_empty,
            "template_path": tmpl,
        }

    @staticmethod
    def _ensure_metric_memo_locked(owner: Any) -> "OrderedDict[Tuple[Any, ...], List[Dict[str, Any]]]":
        memo = getattr(owner, "_slot_metric_memo", None)
        if not isinstance(memo, OrderedDict):
            memo = OrderedDict()
            owner._slot_metric_memo = memo
        return memo

    @classmethod
    def run_metric_stage(
        cls,
        owner: Any,
        frame: np.ndarray,
        detections: List[Dict[str, Any]],
        run_metric: bool,
        season_mgr: Any,
    ) -> Tuple[bool, Dict[str, Any]]:
        extra_updates: Dict[str, Any] = {}
        slot_indices: List[int] = []
        slot_crops: List[np.ndarray] = []
        slot_categories: List[str] = []

        lock = owner._get_cache_lock()
        gallery_cats = getattr(getattr(owner.metric_engine, "gallery", None), "categories", ()) if owner.metric_engine else ()
        cats_sig = (id(gallery_cats), len(gallery_cats))
        with lock:
            if getattr(owner, "_cached_gallery_cats_sig", None) != cats_sig:
                cats_set = set(gallery_cats)
                owner._cached_gallery_cats_pair = (
                    "characters_high" if "characters_high" in cats_set else "characters",
                    "characters_low" if "characters_low" in cats_set else "characters",
                )
                owner._cached_gallery_cats_sig = cats_sig
            high_cat, low_cat = getattr(owner, "_cached_gallery_cats_pair", ("characters", "characters"))

        for idx, det in enumerate(detections):
            cname = det["class_name"]
            if cname in CHARACTER_SLOT_CLASSES or cname in ITEM_SLOT_CLASSES:
                x1, y1, x2, y2 = det["box"]
                crop = frame[y1:y2, x1:x2]
                if crop.size > 0:
                    slot_indices.append(idx)
                    slot_crops.append(crop)
                    if cname in SHOP_CARD_CLASSES:
                        slot_categories.append(high_cat)
                    elif cname in BOARD_UNIT_CLASSES:
                        slot_categories.append(low_cat)
                    elif cname in ITEM_SLOT_CLASSES:
                        slot_categories.append("items")
                    else:
                        slot_categories.append("characters")

        metric_applied = False
        if run_metric and getattr(owner, "metric_engine", None) is not None and slot_crops:
            cls.sync_metric_config(owner)
            metric_applied = True
            dm_cfg = GLOBAL_SETTINGS.deep_metric
            fuse_color = bool(getattr(dm_cfg, "fuse_color_score", True))
            color_weight = round(float(getattr(dm_cfg, "color_score_weight", 0.25)), 4)

            memo_hits: Dict[int, List[Dict[str, Any]]] = {}
            crops_to_query: List[np.ndarray] = []
            cats_to_query: List[str] = []
            query_slot_map: List[int] = []
            slot_memo_keys: List[Tuple[Any, ...]] = []

            with lock:
                memo = cls._ensure_metric_memo_locked(owner)
                for i, (crop, cat) in enumerate(zip(slot_crops, slot_categories)):
                    ch, cw = crop.shape[:2]
                    dim_key = (ch << 16) | (cw & 0xFFFF)
                    sampled = np.ascontiguousarray(crop[::4, ::4])
                    digest = hashlib.blake2b(memoryview(sampled), digest_size=8).digest()
                    memo_key = (cat, dim_key, fuse_color, color_weight, digest)
                    slot_memo_keys.append(memo_key)
                    if memo_key in memo:
                        memo.move_to_end(memo_key)
                        memo_hits[i] = memo[memo_key]
                    else:
                        query_slot_map.append(i)
                        crops_to_query.append(crop)
                        cats_to_query.append(cat)

            new_metric_results: List[List[Dict[str, Any]]] = []
            if crops_to_query:
                try:
                    new_metric_results = owner.metric_engine.query_batch(
                        crops_to_query,
                        categories=cats_to_query,
                        top_k=3,
                        min_similarity=0.35,
                        multiscale=True,
                        early_exit_thresh=0.78,
                        aggregate_canonical=True,
                        fuse_color_score=fuse_color,
                    )
                except TypeError:
                    new_metric_results = owner.metric_engine.query_batch(
                        crops_to_query,
                        categories=cats_to_query,
                        top_k=3,
                        min_similarity=0.35,
                        multiscale=True,
                        early_exit_thresh=0.78,
                        aggregate_canonical=True,
                        enable_color_verification=fuse_color,
                    )
                with lock:
                    memo = cls._ensure_metric_memo_locked(owner)
                    for q_idx, q_res in enumerate(new_metric_results):
                        orig_slot_i = query_slot_map[q_idx]
                        memo_key = slot_memo_keys[orig_slot_i]
                        memo[memo_key] = q_res
                        memo.move_to_end(memo_key)
                    while len(memo) > 512:
                        memo.popitem(last=False)

            metric_results: List[List[Dict[str, Any]]] = []
            q_res_iter = iter(new_metric_results)
            for i in range(len(slot_crops)):
                if i in memo_hits:
                    metric_results.append(memo_hits[i])
                else:
                    metric_results.append(next(q_res_iter))

            for orig_idx, q_res in zip(slot_indices, metric_results):
                det = detections[orig_idx]
                cname = det.get("class_name", "")
                min_valid_sim = 0.40 if cname in SHOP_CARD_CLASSES else 0.42

                if q_res:
                    top = q_res[0]
                    raw_name = top.get("name", "")
                    canon_name = top.get("canonical_name", raw_name)
                    sim = float(top.get("similarity", 0.0))
                    cat = top.get("category", "")
                    tmpl_path = top.get("template_path", "")

                    det["raw_label"] = raw_name
                    det["similarity"] = round(sim, 4)
                    det["category"] = cat

                    is_empty_slot = (
                        "empty" in raw_name.lower()
                        or "empty" in canon_name.lower()
                        or "空" in raw_name
                        or "空" in canon_name
                        or sim < min_valid_sim
                    )
                    if is_empty_slot:
                        det["is_empty"] = True
                        det["name"] = "empty"
                        det["match"] = cls.make_match_dict("empty", "empty", "empty", sim, cat, True, tmpl_path)
                    else:
                        det["is_empty"] = False
                        resolver = (
                            season_mgr.resolve_equipment_name
                            if (cat == "items" or cname == "slot_item")
                            else season_mgr.resolve_character_name
                        )
                        friendly_name = resolver(canon_name) or canon_name
                        det["name"] = friendly_name
                        det["match"] = cls.make_match_dict(friendly_name, canon_name, friendly_name, sim, cat, False, tmpl_path)
                else:
                    det["is_empty"] = True
                    det["name"] = "empty"
                    det["match"] = cls.make_match_dict("empty", "empty", "empty", 0.0, "", True, "")

        if not metric_applied:
            unprocessed_slot_indices = [
                idx
                for idx, det in enumerate(detections)
                if det.get("class_name") in CHARACTER_SLOT_CLASSES
                or det.get("class_name") in ITEM_SLOT_CLASSES
            ]
            for slot_idx in unprocessed_slot_indices:
                det = detections[slot_idx]
                det["is_empty"] = True
                det["name"] = "empty"
                det["similarity"] = 0.0
                det["match"] = cls.make_match_dict("empty", "empty", "empty", 0.0, "", True, "")
            if getattr(owner, "metric_engine", None) is None or not run_metric or unprocessed_slot_indices:
                extra_updates["metric_unavailable"] = True

        return metric_applied, extra_updates

    @staticmethod
    def estimate_star_from_roi(frame: np.ndarray, box: Sequence[float]) -> Dict[int, float]:
        """
        B 类预留局部星标 ROI 抽取通道：
        裁剪槽位顶部 22% 高度区域，在 HSV 空间分析金色/银色连通域，输出星级后验概率分布 {1: p1, 2: p2, 3: p3}。
        """
        if frame is None or frame.size == 0 or not box or len(box) < 4:
            return {1: 1.0, 2: 0.0, 3: 0.0}
        h, w = frame.shape[:2]
        x1 = max(0, min(w - 1, int(round(float(box[0])))))
        y1 = max(0, min(h - 1, int(round(float(box[1])))))
        x2 = max(x1 + 1, min(w, int(round(float(box[2])))))
        y2 = max(y1 + 1, min(h, int(round(float(box[3])))))

        slot_h = y2 - y1
        top_h = max(6, int(slot_h * 0.22))
        star_roi = frame[y1:y1 + top_h, x1:x2]
        if star_roi.size == 0:
            return {1: 1.0, 2: 0.0, 3: 0.0}

        hsv = cv2.cvtColor(star_roi, cv2.COLOR_BGR2HSV)
        gold_mask = cv2.inRange(hsv, _STAR_GOLD_LOWER, _STAR_GOLD_UPPER)
        silver_mask = cv2.inRange(hsv, _STAR_SILVER_LOWER, _STAR_SILVER_UPPER)

        num_labels_gold, _, _, _ = cv2.connectedComponentsWithStats(gold_mask, connectivity=8)
        num_labels_silver, _, _, _ = cv2.connectedComponentsWithStats(silver_mask, connectivity=8)

        gold_blobs = max(0, num_labels_gold - 1)
        silver_blobs = max(0, num_labels_silver - 1)

        if gold_blobs >= 3:
            return {1: 0.05, 2: 0.15, 3: 0.80}
        elif gold_blobs == 2 or silver_blobs >= 2:
            return {1: 0.10, 2: 0.75, 3: 0.15}
        elif gold_blobs == 1 or silver_blobs == 1:
            return {1: 0.35, 2: 0.50, 3: 0.15}
        else:
            return {1: 0.85, 2: 0.10, 3: 0.05}


__all__ = ["SlotMetricMatcher"]
