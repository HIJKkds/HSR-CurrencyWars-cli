# -*- coding: utf-8 -*-
"""
core/perception/_recognizer/slot_metric_matcher.py - 槽位与装备向量检索匹配器
"""
from __future__ import annotations

from collections import OrderedDict
import hashlib
import logging
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

from core.perception.metric_engine import DeepMetricEngine
from core.perception._recognizer.slot_ocr_pipeline import SlotOcrPipeline
from core.perception._recognizer.yolo_runtime import (
    BOARD_UNIT_CLASSES,
    CHARACTER_SLOT_CLASSES,
    ITEM_SLOT_CLASSES,
    SHOP_CARD_CLASSES,
)
from core.settings import GLOBAL_SETTINGS

logger = logging.getLogger("LiveGameRecognizer")

_RE_NAMEPLATE_CLEAN = re.compile(r"[\s·•・\.\-_:：,，!！\?？\[\]【】()（）「」『』0-9]+")

class SlotMetricMatcher:
    """线程安全的 DeepMetric 批量特征检索通道"""

    @staticmethod
    def _build_active_roster_filter() -> Optional[Set[str]]:
        """构建当前赛季有效角色白名单，自动过滤 gallery/characters 中的非角色面板图与过季角色。"""
        try:
            from core.season.manager import get_season_manager

            mgr = get_season_manager()
            chars = getattr(mgr, "characters", None) or {}
            if not chars:
                return None
            roster: Set[str] = set()
            if isinstance(chars, dict):
                for cname, meta in chars.items():
                    s = str(cname or "").strip()
                    if s:
                        roster.add(s)
                    if isinstance(meta, dict):
                        for k in ("name", "id"):
                            v = str(meta.get(k) or "").strip()
                            if v:
                                roster.add(v)
                        for al in meta.get("aliases") or ():
                            a = str(al or "").strip()
                            if a:
                                roster.add(a)
            elif isinstance(chars, list):
                for meta in chars:
                    if isinstance(meta, dict):
                        for k in ("name", "id"):
                            v = str(meta.get(k) or "").strip()
                            if v:
                                roster.add(v)
            # 保留奇遇伙伴后排常驻召唤单位（如杨叔 ys.png），避免被当季商店角色白名单误裁剪
            roster.update({"ys", "杨叔", "奇遇伙伴·杨叔"})
            return roster if roster else None
        except Exception:
            return None

    @staticmethod
    def init_metric_engine(owner: Any) -> None:
        if not getattr(owner, "enable_metric", True):
            return
        try:
            dm_cfg = GLOBAL_SETTINGS.deep_metric
            roster_filter = (
                SlotMetricMatcher._build_active_roster_filter()
                if bool(getattr(dm_cfg, "prune_inactive_gallery", True))
                else None
            )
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
                "active_roster_filter": roster_filter,
            }
            try:
                owner.metric_engine = DeepMetricEngine(**kwargs)
            except TypeError:
                for opt_key in ("active_roster_filter", "hnsw_m", "hnsw_ef_search", "cpu_threads"):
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

    @staticmethod
    def _ensure_grid_memo_locked(owner: Any) -> "OrderedDict[Tuple[Any, ...], Tuple[np.ndarray, np.ndarray, List[Dict[str, Any]], Tuple[Any, ...]]]":
        gmemo = getattr(owner, "_slot_grid_memo", None)
        if not isinstance(gmemo, OrderedDict):
            gmemo = OrderedDict()
            owner._slot_grid_memo = gmemo
        return gmemo

    @staticmethod
    def _is_fast_empty_board_slot(crop: np.ndarray, cname: str) -> bool:
        """0.02ms 极速空槽预剔除：实测空棋盘/备战席槽 std<=3.8, p90<=48，有角色槽 std>=45.9, p90>=159（10x安全余量）。"""
        if cname not in BOARD_UNIT_CLASSES or crop is None or crop.size == 0:
            return False
        ch, cw = crop.shape[:2]
        if ch < 24 or cw < 24:
            return False
        inner = crop[int(ch * 0.15) : int(ch * 0.80), int(cw * 0.15) : int(cw * 0.85)]
        if inner.size < 36:
            return False
        g = cv2.cvtColor(inner, cv2.COLOR_BGR2GRAY)
        return float(g.std()) < 12.0 and float(np.percentile(g, 90)) < 85.0

    @staticmethod
    def _compute_jitter_thumbs(crop: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """提取 12x12 内框缩略图 + 12x4 底部星标带缩略图，用于抗 YOLO ±3px 抖动缓存命中与合星即时失效。"""
        ch, cw = crop.shape[:2]
        inner = crop[int(ch * 0.12) : max(int(ch * 0.12) + 1, int(ch * 0.88)), int(cw * 0.12) : max(int(cw * 0.12) + 1, int(cw * 0.88))]
        bot = crop[int(ch * 0.68) : max(int(ch * 0.68) + 1, int(ch * 0.96)), :]
        t_in = cv2.resize(inner, (12, 12), interpolation=cv2.INTER_AREA).astype(np.int16)
        t_bot = cv2.resize(bot, (12, 4), interpolation=cv2.INTER_AREA).astype(np.int16)
        return t_in, t_bot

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
            slot_grid_info: Dict[int, Tuple[Tuple[Any, ...], np.ndarray, np.ndarray]] = {}

            with lock:
                memo = cls._ensure_metric_memo_locked(owner)
                gmemo = cls._ensure_grid_memo_locked(owner)
                for i, (orig_idx, crop, cat) in enumerate(zip(slot_indices, slot_crops, slot_categories)):
                    det_i = detections[orig_idx]
                    cname_i = det_i.get("class_name", "")
                    # 1. 0.02ms 空棋盘/备战席槽预剔除，直接跳过神经推理（CPU/GPU 通用减负 30%~65%）
                    if cls._is_fast_empty_board_slot(crop, cname_i):
                        slot_memo_keys.append(("empty_fast", i))
                        memo_hits[i] = []
                        continue

                    ch, cw = crop.shape[:2]
                    dim_key = (ch << 16) | (cw & 0xFFFF)
                    sampled = np.ascontiguousarray(crop[::4, ::4])
                    digest = hashlib.blake2b(memoryview(sampled), digest_size=8).digest()
                    memo_key = (cat, dim_key, fuse_color, color_weight, digest)
                    if memo_key in memo:
                        memo.move_to_end(memo_key)
                        slot_memo_keys.append(memo_key)
                        memo_hits[i] = memo[memo_key]
                        continue

                    # 2. 抗 YOLO ±3px 框抖动的空间格缩略图缓存（内框 + 底部星标带双 MAD < 5.5 即命中）
                    cx_i, cy_i = det_i.get("center", (0, 0))
                    gkey = (cat, int(cx_i) // 44, int(cy_i) // 44, fuse_color, color_weight)
                    t_in, t_bot = cls._compute_jitter_thumbs(crop)
                    prev_g = gmemo.get(gkey)
                    if prev_g is not None:
                        p_in, p_bot, p_res, p_mkey = prev_g
                        if float(np.abs(t_in - p_in).mean()) < 5.5 and float(np.abs(t_bot - p_bot).mean()) < 5.5:
                            gmemo.move_to_end(gkey)
                            slot_memo_keys.append(p_mkey)
                            memo_hits[i] = p_res
                            continue

                    slot_memo_keys.append(memo_key)
                    slot_grid_info[i] = (gkey, t_in, t_bot)
                    query_slot_map.append(i)
                    crops_to_query.append(crop)
                    cats_to_query.append(cat)

            new_metric_results: List[List[Dict[str, Any]]] = []
            if crops_to_query:
                # 自适应两段式特征检索：先全量单尺度 GPU 批量查询 (提速 ~3x)，仅对模糊槽位 (0.38 <= sim < 0.80) 补跑多尺度精查
                try:
                    new_metric_results = owner.metric_engine.query_batch(
                        crops_to_query,
                        categories=cats_to_query,
                        top_k=3,
                        min_similarity=0.35,
                        multiscale=False,
                        early_exit_thresh=0.94,
                        aggregate_canonical=True,
                        fuse_color_score=fuse_color,
                    )
                except TypeError:
                    new_metric_results = owner.metric_engine.query_batch(
                        crops_to_query,
                        categories=cats_to_query,
                        top_k=3,
                        min_similarity=0.35,
                        multiscale=False,
                        early_exit_thresh=0.94,
                        aggregate_canonical=True,
                        enable_color_verification=fuse_color,
                    )
                ambig_idxs: List[int] = []
                for qi, q_res in enumerate(new_metric_results):
                    if q_res:
                        top_s = float(q_res[0].get("similarity", 0.0))
                        if 0.38 <= top_s < 0.80:
                            ambig_idxs.append(qi)
                if ambig_idxs:
                    a_crops = [crops_to_query[qi] for qi in ambig_idxs]
                    a_cats = [cats_to_query[qi] for qi in ambig_idxs]
                    try:
                        refined = owner.metric_engine.query_batch(
                            a_crops,
                            categories=a_cats,
                            top_k=3,
                            min_similarity=0.35,
                            multiscale=True,
                            early_exit_thresh=0.94,
                            aggregate_canonical=True,
                            fuse_color_score=fuse_color,
                        )
                    except TypeError:
                        refined = owner.metric_engine.query_batch(
                            a_crops,
                            categories=a_cats,
                            top_k=3,
                            min_similarity=0.35,
                            multiscale=True,
                            early_exit_thresh=0.94,
                            aggregate_canonical=True,
                            enable_color_verification=fuse_color,
                        )
                    for qi, r_res in zip(ambig_idxs, refined):
                        if r_res and (not new_metric_results[qi] or float(r_res[0].get("similarity", 0.0)) >= float(new_metric_results[qi][0].get("similarity", 0.0))):
                            new_metric_results[qi] = r_res
                with lock:
                    memo = cls._ensure_metric_memo_locked(owner)
                    gmemo = cls._ensure_grid_memo_locked(owner)
                    for q_idx, q_res in enumerate(new_metric_results):
                        orig_slot_i = query_slot_map[q_idx]
                        memo_key = slot_memo_keys[orig_slot_i]
                        memo[memo_key] = q_res
                        memo.move_to_end(memo_key)
                        ginfo = slot_grid_info.get(orig_slot_i)
                        if ginfo is not None:
                            gkey, t_in, t_bot = ginfo
                            gmemo[gkey] = (t_in, t_bot, q_res, memo_key)
                            gmemo.move_to_end(gkey)
                    while len(memo) > 512:
                        memo.popitem(last=False)
                    while len(gmemo) > 256:
                        gmemo.popitem(last=False)

            metric_results: List[List[Dict[str, Any]]] = []
            q_res_iter = iter(new_metric_results)
            for i in range(len(slot_crops)):
                if i in memo_hits:
                    metric_results.append(memo_hits[i])
                else:
                    metric_results.append(next(q_res_iter))

            for slot_i, (orig_idx, q_res) in enumerate(zip(slot_indices, metric_results)):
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
                        if str(raw_name).strip().lower() == "ys" or str(canon_name).strip().lower() == "ys":
                            friendly_name = "杨叔"
                        margin = float(top.get("margin", 1.0))
                        # 商店卡牌底部名牌 OCR 联合校验：当特征匹配置信度一般或 Top1/Top2 差距较窄时，
                        # 读取底部名牌文本与赛季角色表精准核对（仅命中真实角色名时生效，绝不误放行未知弹窗卡）
                        if (
                            cname in SHOP_CARD_CLASSES
                            and getattr(owner, "ocr_engine", None) is not None
                            and (sim < 0.92 or margin < 0.08)
                        ):
                            ocr_char, ocr_conf = cls._verify_shop_nameplate_with_ocr(
                                owner, frame, det.get("box"), season_mgr
                            )
                            if ocr_char:
                                top3_resolved = {
                                    (resolver(str(c.get("canonical_name") or c.get("name") or "")) or str(c.get("name") or ""))
                                    for c in q_res[:3]
                                }
                                if ocr_char == friendly_name:
                                    sim = max(sim, 0.93)
                                    det["ocr_verified"] = True
                                elif ocr_char in top3_resolved or ocr_conf >= 0.78:
                                    friendly_name = ocr_char
                                    canon_name = ocr_char
                                    sim = max(sim, 0.91)
                                    det["ocr_verified"] = True
                                det["similarity"] = round(sim, 4)

                        det["name"] = friendly_name
                        det["match"] = cls.make_match_dict(friendly_name, canon_name, friendly_name, sim, cat, False, tmpl_path)
                        # 对场上/备战席非空角色自动执行去背景 1~4 星透明模板识别（按槽位摘要 LRU 缓存，静止槽位 0ms 零重算）
                        if cname in ("slot_front", "slot_bench") and det.get("box"):
                            try:
                                star_key = slot_memo_keys[slot_i] if slot_i < len(slot_memo_keys) else None
                                est = None
                                with lock:
                                    star_memo = getattr(owner, "_slot_star_memo", None)
                                    if not isinstance(star_memo, OrderedDict):
                                        star_memo = OrderedDict()
                                        owner._slot_star_memo = star_memo
                                    if star_key is not None and star_key in star_memo:
                                        star_memo.move_to_end(star_key)
                                        est = star_memo[star_key]
                                if est is None:
                                    from core.perception._recognizer.star_recognizer import StarTemplateRecognizer

                                    est = StarTemplateRecognizer.get_default().estimate_from_frame(frame, det["box"])
                                    if star_key is not None:
                                        with lock:
                                            star_memo = getattr(owner, "_slot_star_memo", None)
                                            if isinstance(star_memo, OrderedDict):
                                                star_memo[star_key] = est
                                                star_memo.move_to_end(star_key)
                                                while len(star_memo) > 512:
                                                    star_memo.popitem(last=False)
                                det["star_probs"] = dict(est.probs)
                                det["star_conf"] = float(est.confidence)
                                if est.confidence >= 0.55:
                                    det["star"] = int(est.star)
                                    det["star_level"] = int(est.star)
                            except Exception:
                                pass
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
    def _verify_shop_nameplate_with_ocr(
        owner: Any,
        frame: np.ndarray,
        box: Optional[Sequence[float]],
        season_mgr: Any,
    ) -> Tuple[Optional[str], float]:
        """对商店角色卡底部名牌区执行轻量 OCR，严格匹配当季已知角色名。"""
        if frame is None or frame.size == 0 or not box or len(box) < 4:
            return None, 0.0
        x1, y1, x2, y2 = [float(v) for v in box[:4]]
        bw, bh = x2 - x1, y2 - y1
        if bw < 48 or bh < 48:
            return None, 0.0
        name_box = [
            x1 + bw * 0.03,
            y1 + bh * 0.74,
            x2 - bw * 0.03,
            y2,
        ]
        try:
            raw_res = SlotOcrPipeline.ocr_roi_cached(owner, frame, name_box, mode="text")
        except Exception:
            return None, 0.0
        if not isinstance(raw_res, (tuple, list)) or len(raw_res) < 2:
            return None, 0.0
        raw_txt = str(raw_res[0] or "").strip()
        ocr_conf = float(raw_res[1] or 0.0)
        if not raw_txt or ocr_conf < 0.55:
            return None, 0.0

        cleaned = _RE_NAMEPLATE_CLEAN.sub("", raw_txt)
        if len(cleaned) < 2:
            return None, 0.0

        chars_obj = getattr(season_mgr, "characters", None) or {}
        char_names: List[str] = []
        if isinstance(chars_obj, dict):
            char_names = [str(k).strip() for k in chars_obj.keys() if str(k).strip()]
        elif isinstance(chars_obj, list):
            char_names = [str(c.get("name") or "").strip() for c in chars_obj if isinstance(c, dict) and c.get("name")]
        if not char_names:
            return None, 0.0

        # 按角色名长度降序精确包含匹配（优先匹配「丹恒·饮月」「姬子·启行」「星神★阿哈」等长名）
        best_match: Optional[str] = None
        for cname in sorted(char_names, key=len, reverse=True):
            norm_c = _RE_NAMEPLATE_CLEAN.sub("", cname)
            if len(norm_c) >= 2 and norm_c in cleaned:
                best_match = cname
                break
        if best_match is None:
            resolved = season_mgr.resolve_character_name(raw_txt)
            if resolved and resolved in char_names:
                best_match = resolved
        return best_match, ocr_conf

    @staticmethod
    def estimate_star_from_roi(frame: np.ndarray, box: Sequence[float]) -> Dict[int, float]:
        """
        基于去背景 1~4 星透明模板（assets/templates/stars/star_{1,2,3,4}.png）对角色切片底部居中星标区域
        进行多尺度带遮罩模板匹配与轮廓 F1 校验，输出 1~4 星后验概率分布 {1: p1, 2: p2, 3: p3, 4: p4}。
        """
        if frame is None or frame.size == 0 or not box or len(box) < 4:
            return {1: 1.0, 2: 0.0, 3: 0.0, 4: 0.0}
        try:
            from core.perception._recognizer.star_recognizer import StarTemplateRecognizer

            est = StarTemplateRecognizer.get_default().estimate_from_frame(frame, box)
            return dict(est.probs)
        except Exception:
            return {1: 1.0, 2: 0.0, 3: 0.0, 4: 0.0}


__all__ = ["SlotMetricMatcher"]
