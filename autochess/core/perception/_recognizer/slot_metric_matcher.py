# -*- coding: utf-8 -*-
"""
core/perception/_recognizer/slot_metric_matcher.py - 槽位与装备向量检索匹配器
"""
from __future__ import annotations

from collections import OrderedDict
import hashlib
import logging
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

try:
    import xxhash as _xxhash  # type: ignore[import-not-found]
except ImportError:
    _xxhash = None

from core.perception.metric_engine import DeepMetricEngine
from core.perception._recognizer.card_structural_priors import (
    analyze_position_badge,
    detect_cost_tier_bar,
    is_visually_empty_item_crop,
    item_aspect_variants,
    rerank_candidates_with_priors,
)
from core.perception._recognizer.slot_ocr_pipeline import SlotOcrPipeline
from core.perception._recognizer.slot_temporal_tracker import (
    SlotTemporalTracker,
    normalize_bucket_key,
)
from core.perception._recognizer.yolo_runtime import (
    BOARD_UNIT_CLASSES,
    CHARACTER_SLOT_CLASSES,
    ITEM_SLOT_CLASSES,
    SHOP_CARD_CLASSES,
)
from core.settings import GLOBAL_SETTINGS

logger = logging.getLogger("LiveGameRecognizer")

_RE_NAMEPLATE_CLEAN = re.compile(r"[\s·•・\.\-_:：,，!！\?？\[\]【】()（）「」『』0-9]+")

# 场上 / 备战席槽位：唯一启用「结构先验 + 跨帧迟滞锁」的两类槽位
_BOARD_SLOT_CLASSES: Tuple[str, ...] = ("slot_front", "slot_bench")
# ITEM 槽位的相似度「判空保底线」：低于此值且视觉确认为空槽才判 empty，
# 避免补给界面真实装备因长宽比失配（sim 0.35~0.44）被误判成 empty(0.0分)
_ITEM_EMPTY_SIM_FLOOR = 0.28
# ITEM 长宽比变体二次检索的最低相似度（放宽以召回真实装备）
_ITEM_VARIANT_MIN_SIM = 0.22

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
            # 保留奇遇伙伴后排常驻召唤单位（如杨叔 ys.png、三月兔 syt.png）及备战席可点击武装箱/聘用书（jjwzx/jywzx 等），避免被当季商店角色白名单误裁剪
            roster.update({"ys", "杨叔", "奇遇伙伴·杨叔", "syt", "三月兔", "奇遇伙伴·三月兔"})
            roster.update(GLOBAL_SETTINGS.equipment.clickable_special_items)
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
        SlotMetricMatcher._init_arcface_classifier(owner)

    @staticmethod
    def _init_arcface_classifier(owner: Any) -> None:
        """优先加载 L2 闭集高精度 ArcFace ONNX 分类器（10ms CPU / 2.4ms CUDA），缺失时自动静默回退 DeepMetricEngine。"""
        if not getattr(owner, "use_arcface", True):
            owner.arcface_classifier = None
            return
        try:
            from pathlib import Path
            import sys

            gallery_dir = getattr(owner, "gallery_dir", None)
            if not gallery_dir:
                owner.arcface_classifier = None
                return
            dm_root = Path(gallery_dir).resolve().parent
            onnx_p = dm_root / "models" / "arcface_slot_classifier.onnx"
            meta_p = dm_root / "models" / "arcface_slot_classifier_meta.json"
            if not (onnx_p.is_file() and meta_p.is_file()):
                owner.arcface_classifier = None
                return
            if str(dm_root) not in sys.path:
                sys.path.insert(0, str(dm_root))
            from arcface_onnx import ArcFaceSlotClassifier

            providers = ["CPUExecutionProvider"]
            try:
                from core.infra.ort_providers import select_ort_providers

                providers = list(select_ort_providers(str(getattr(owner, "device", "auto") or "auto")))
            except Exception:
                providers = ["CPUExecutionProvider"]

            threads = max(1, int(getattr(owner, "cpu_threads", 4) or 4))
            owner.arcface_classifier = ArcFaceSlotClassifier(
                onnx_path=onnx_p,
                meta_path=meta_p,
                providers=providers,
                cpu_threads=threads,
            )
            logger.info(
                "🚀 L2 高精度闭集 ArcFace ONNX 分类器已启用 [%s, classes=%d, providers=%s]",
                onnx_p.name,
                owner.arcface_classifier.num_classes,
                providers,
            )
        except Exception as exc:
            logger.warning("ArcFace ONNX 分类器初始化失败，回退至 DeepMetricEngine: %s", exc)
            owner.arcface_classifier = None

    @staticmethod
    def _format_arcface_candidates(
        cands: Sequence[Dict[str, Any]],
        cat_default: str,
    ) -> List[Dict[str, Any]]:
        formatted: List[Dict[str, Any]] = []
        for rank, c in enumerate(cands or ()):
            code = str(c.get("code") or "")
            disp = str(c.get("name") or code)
            c_cat = str(c.get("category") or cat_default)
            is_special = bool(c.get("is_clickable_box", False)) or c_cat == "specials"
            is_emp_head = c.get("empty_head_empty")
            is_emp = code.lower() == "empty" or c_cat == "empty" or (rank == 0 and is_emp_head is True)
            cal_prob = c.get("calibrated_prob")
            p_val = float(c.get("softmax_prob", c.get("prob", 0.0)) or 0.0)
            cal_sim = float(cal_prob) if cal_prob is not None else float(c.get("calibrated_sim", p_val) or 0.0)
            margin_val = float(c.get("margin") if c.get("margin") is not None else 0.0)
            cos_val = float(c.get("cos_top1", c.get("cos", 0.0)) or 0.0)
            cos_gap = float(c.get("cos_gap", 0.0) or 0.0)
            eff_cat = "specials" if is_special else (cat_default or c_cat)
            entry: Dict[str, Any] = {
                "name": "empty" if is_emp else code,
                "canonical_name": "empty" if is_emp else disp,
                "similarity": 0.0 if is_emp else round(cal_sim, 4),
                "margin": round(margin_val, 4) if rank == 0 else 0.0,
                "category": eff_cat,
                "template_path": f"arcface:{code}",
                "cos_top1": round(cos_val, 4),
                "cos_gap": round(cos_gap, 4),
                "arcface_prob": round(p_val, 4),
                "softmax_prob": round(p_val, 4),
                "is_clickable_box": is_special,
                "backend": "arcface_onnx",
            }
            if cal_prob is not None:
                entry["calibrated_prob"] = round(float(cal_prob), 4)
            if c.get("decision") is not None:
                entry["decision"] = str(c["decision"])
            if c.get("empty_prob") is not None:
                entry["empty_prob"] = float(c["empty_prob"])
            if is_emp_head is not None:
                entry["empty_head_empty"] = bool(is_emp_head)
            formatted.append(entry)
        return formatted

    @classmethod
    def _query_arcface_batch(
        cls,
        clf: Any,
        crops: Sequence[np.ndarray],
        slot_classes: Sequence[str],
        categories: Sequence[str],
        top_k: int = 3,
    ) -> List[List[Dict[str, Any]]]:
        """全槽位单次 Batch Forward 执行 ArcFace ONNX 推理（缺失批接口时优雅退回分桶）。"""
        results: List[List[Dict[str, Any]]] = [[] for _ in range(len(crops))]
        if not crops or clf is None:
            return results
        eff_slot_classes = [str(sc or "slot_bench") for sc in slot_classes]
        if hasattr(clf, "classify_batch_mixed"):
            raw_all = clf.classify_batch_mixed(crops, eff_slot_classes, top_k=top_k, min_prob=0.0)
            for orig_i, cands in enumerate(raw_all):
                cat_default = categories[orig_i] if orig_i < len(categories) else ""
                results[orig_i] = cls._format_arcface_candidates(cands, cat_default)
            return results

        grouped: Dict[str, List[int]] = {}
        for idx, sc in enumerate(eff_slot_classes):
            grouped.setdefault(sc, []).append(idx)
        for sc, idxs in grouped.items():
            sub_crops = [crops[i] for i in idxs]
            raw_batch = clf.classify(sub_crops, slot_class=sc, top_k=top_k, min_prob=0.0)
            for orig_i, cands in zip(idxs, raw_batch):
                cat_default = categories[orig_i] if orig_i < len(categories) else ""
                results[orig_i] = cls._format_arcface_candidates(cands, cat_default)
        return results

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
    def _build_match_quality(
        q_res: Sequence[Dict[str, Any]],
        top: Dict[str, Any],
        *,
        sim: float,
        is_empty_slot: bool,
        has_metric_engine: bool,
    ) -> Dict[str, Any]:
        """构建商店卡匹配质量诊断对象 (cos_top1, cos_gap, backend, uncertain)。"""
        raw_backend = str(top.get("backend") or "").strip()
        is_arcface = raw_backend == "arcface_onnx" or ("cos_top1" in top and "arcface_prob" in top)
        if is_arcface:
            backend = raw_backend or "arcface_onnx"
            cos_top1 = float(top.get("cos_top1", 0.0) or 0.0)
            cos_gap = float(top.get("cos_gap", 0.0) or 0.0)
            p_top1 = float(top.get("arcface_prob", sim) or 0.0)
            dec = top.get("decision")
            if dec in ("accept", "uncertain", "reject"):
                uncertain = bool((not is_empty_slot) and (dec == "uncertain" or (dec != "reject" and cos_gap < 0.10)))
            else:
                uncertain = bool((not is_empty_slot) and ((cos_gap < 0.10) or (cos_top1 < 0.52) or (p_top1 < 0.85)))
        else:
            backend = raw_backend or ("deep_metric" if has_metric_engine else "unknown")
            cos_top1 = float(top.get("cos_top1", top.get("raw_similarity", sim)) or 0.0)
            if "cos_gap" in top and top.get("cos_gap") is not None:
                cos_gap = float(top.get("cos_gap") or 0.0)
            else:
                top1_canon = str(top.get("canonical_name") or top.get("name") or "")
                cos_top2: Optional[float] = None
                for cand in q_res[1:]:
                    cand_canon = str(cand.get("canonical_name") or cand.get("name") or "")
                    if cand_canon != top1_canon:
                        cos_top2 = float(cand.get("cos_top1", cand.get("raw_similarity", cand.get("similarity", 0.0))) or 0.0)
                        break
                if cos_top2 is not None:
                    cos_gap = max(0.0, cos_top1 - cos_top2)
                else:
                    cos_gap = max(0.0, float(top.get("margin", 0.0) or 0.0))
            uncertain = bool((not is_empty_slot) and ((cos_gap < 0.08) or (cos_top1 < 0.72) or (sim < 0.75)))

        return {
            "cos_top1": round(float(cos_top1), 4),
            "cos_gap": round(float(cos_gap), 4),
            "backend": backend,
            "uncertain": uncertain,
        }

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

    # ------------------------------------------------------------------
    # L1 结构先验 / L3 跨帧迟滞锁 辅助
    # ------------------------------------------------------------------
    @staticmethod
    def ensure_temporal_tracker(owner: Any) -> SlotTemporalTracker:
        """按 owner 惰性创建槽位时序追踪器（同一识别器实例内跨帧共享）。"""
        tracker = getattr(owner, "_slot_temporal_tracker", None)
        if not isinstance(tracker, SlotTemporalTracker):
            tracker = SlotTemporalTracker()
            try:
                owner._slot_temporal_tracker = tracker
            except Exception:
                pass
        return tracker

    @classmethod
    def reset_temporal_tracker(cls, owner: Any) -> None:
        """对局切换 / 界面大幅切变 / 手动重置时清空所有槽位身份锁定。"""
        tracker = getattr(owner, "_slot_temporal_tracker", None)
        if isinstance(tracker, SlotTemporalTracker):
            tracker.reset("external")
        else:
            try:
                owner._slot_temporal_tracker = SlotTemporalTracker()
            except Exception:
                pass

    @staticmethod
    def _slot_prior_memo(owner: Any) -> "OrderedDict[Tuple[Any, ...], Dict[str, Any]]":
        memo = getattr(owner, "_slot_prior_memo", None)
        if not isinstance(memo, OrderedDict):
            memo = OrderedDict()
            try:
                owner._slot_prior_memo = memo
            except Exception:
                pass
        return memo

    @classmethod
    def get_slot_structure_priors(
        cls,
        owner: Any,
        crop: np.ndarray,
        cname: str,
        cache_key: Tuple[Any, ...],
        lock: Any = None,
    ) -> Dict[str, Any]:
        """带 LRU 缓存的槽位结构先验（站位图标 + 费用色带），静止槽位 0ms 复用。"""
        memo = cls._slot_prior_memo(owner)
        if lock is not None:
            with lock:
                hit = memo.get(cache_key)
                if hit is not None:
                    memo.move_to_end(cache_key)
                    return hit
        else:
            hit = memo.get(cache_key)
            if hit is not None:
                memo.move_to_end(cache_key)
                return hit

        info: Dict[str, Any] = {
            "position": None,
            "position_confidence": 0.0,
            "cost": None,
            "cost_confidence": 0.0,
        }
        if crop is not None and getattr(crop, "size", 0) > 0:
            if cname in _BOARD_SLOT_CLASSES:
                try:
                    badge = analyze_position_badge(crop)
                    info["position"] = badge.get("position")
                    info["position_confidence"] = float(badge.get("confidence") or 0.0)
                except Exception:
                    pass
            try:
                cost, cost_conf = detect_cost_tier_bar(crop)
                info["cost"] = int(cost) if cost is not None else None
                info["cost_confidence"] = float(cost_conf)
            except Exception:
                pass

        if lock is not None:
            with lock:
                memo[cache_key] = info
                memo.move_to_end(cache_key)
                while len(memo) > 512:
                    memo.popitem(last=False)
        else:
            memo[cache_key] = info
            memo.move_to_end(cache_key)
            while len(memo) > 512:
                memo.popitem(last=False)
        return info

    @classmethod
    def apply_structural_and_temporal(
        cls,
        owner: Any,
        det: Dict[str, Any],
        q_res: List[Dict[str, Any]],
        crop: np.ndarray,
        cache_key: Tuple[Any, ...],
        frame_w: int,
        frame_h: int,
        lock: Any = None,
    ) -> Dict[str, Any]:
        """对场上/备战席槽位应用 L1 结构先验重排 + L3 跨帧迟滞锁。

        返回 {"index": 重排后 Top1 下标, "top": 采用候选, "priors": 先验,
              "temporal": 迟滞决策}。
        """
        out: Dict[str, Any] = {"index": 0, "top": q_res[0] if q_res else None, "priors": {}, "temporal": None}
        if not q_res:
            return out
        cname = str(det.get("class_name") or "")
        raw_top = q_res[0]
        raw_top_name = str(raw_top.get("name") or "").strip()
        is_already_empty = (
            raw_top_name.lower() == "empty"
            or raw_top.get("empty_head_empty") is True
            or bool(det.get("empty_head_empty") is True)
        )
        if is_already_empty:
            tracker = cls.ensure_temporal_tracker(owner)
            cx, cy = det.get("center", (0, 0))
            try:
                key = normalize_bucket_key(cname, float(cx), float(cy), float(frame_w), float(frame_h))
                out["temporal"] = tracker.observe(
                    key,
                    "empty",
                    similarity=0.0,
                    margin=0.0,
                    cos_gap=raw_top.get("cos_gap"),
                    prob=raw_top.get("arcface_prob", raw_top.get("softmax_prob")),
                    backend=raw_top.get("backend"),
                    empty=True,
                )
            except Exception:
                out["temporal"] = None
            return out

        priors = cls.get_slot_structure_priors(owner, crop, cname, cache_key, lock=lock)
        out["priors"] = priors

        ranked = q_res
        pos = priors.get("position")
        pos_conf = float(priors.get("position_confidence") or 0.0)
        cost = priors.get("cost")
        cost_conf = float(priors.get("cost_confidence") or 0.0)
        if pos or cost:
            try:
                ranked = rerank_candidates_with_priors(
                    q_res,
                    detected_position=pos,
                    position_conf=pos_conf,
                    detected_cost=cost,
                    cost_conf=cost_conf,
                )
            except Exception:
                ranked = q_res
        if not ranked:
            return out
        top = ranked[0]
        top_name = str(top.get("name") or "")

        tracker = cls.ensure_temporal_tracker(owner)
        cx, cy = det.get("center", (0, 0))
        try:
            key = normalize_bucket_key(cname, float(cx), float(cy), float(frame_w), float(frame_h))
            decision = tracker.observe(
                key,
                top_name,
                similarity=float(top.get("similarity", 0.0) or 0.0),
                margin=float(top.get("margin", 0.0) or 0.0),
                cos_gap=top.get("cos_gap"),
                prob=top.get("arcface_prob", top.get("softmax_prob")),
                backend=top.get("backend"),
                empty=False,
            )
        except Exception:
            decision = None
        out["temporal"] = decision
        if not decision:
            out["top"] = top
            return out

        locked_name = str(decision.get("name") or "")
        if locked_name and locked_name != top_name:
            matched_top = None
            for cand in ranked:
                cname_c = str(cand.get("canonical_name") or cand.get("name") or "")
                if cname_c == locked_name:
                    matched_top = cand
                    break
            if matched_top is not None:
                top = matched_top
            else:
                alias = dict(top)
                alias["name"] = locked_name
                alias["canonical_name"] = locked_name
                alias["temporal_only"] = True
                top = alias
        out["top"] = top
        return out

    @staticmethod
    def _compute_jitter_thumbs(crop: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """提取 12x12 内框缩略图 + 12x4 底部星标带缩略图，用于抗 YOLO ±3px 抖动缓存命中与合星即时失效。"""
        ch, cw = crop.shape[:2]
        inner = crop[int(ch * 0.12) : max(int(ch * 0.12) + 1, int(ch * 0.88)), int(cw * 0.12) : max(int(cw * 0.12) + 1, int(cw * 0.88))]
        bot = crop[int(ch * 0.68) : max(int(ch * 0.68) + 1, int(ch * 0.96)), :]
        t_in = cv2.resize(inner, (12, 12), interpolation=cv2.INTER_AREA).astype(np.int16)
        t_bot = cv2.resize(bot, (12, 4), interpolation=cv2.INTER_AREA).astype(np.int16)
        return t_in, t_bot

    @staticmethod
    def _assemble_metric_results(
        n_slots: int,
        memo_hits: Dict[int, List[Dict[str, Any]]],
        new_metric_results: List[List[Dict[str, Any]]],
    ) -> List[Optional[List[Dict[str, Any]]]]:
        """将缓存命中与新一轮查询结果按槽位顺序安全拼接。

        查询结果不足时以 None 降级 (而非抛出 StopIteration)，下游以 `if q_res` 跳过。
        """
        out: List[Optional[List[Dict[str, Any]]]] = []
        q_res_iter = iter(new_metric_results)
        for i in range(n_slots):
            if i in memo_hits:
                out.append(memo_hits[i])
            else:
                out.append(next(q_res_iter, None))
        return out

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

        fh, fw = frame.shape[:2] if (frame is not None and getattr(frame, "size", 0) > 0) else (0, 0)
        if fh > 0 and fw > 0:
            try:
                cls.ensure_temporal_tracker(owner).begin_frame(fw, fh)
            except Exception:
                pass
        for idx, det in enumerate(detections):
            cname = det["class_name"]
            if cname in CHARACTER_SLOT_CLASSES or cname in ITEM_SLOT_CLASSES:
                box = det.get("box")
                if not isinstance(box, (list, tuple)) or len(box) < 4 or fh <= 0 or fw <= 0:
                    continue
                try:
                    fx1, fy1, fx2, fy2 = (
                        float(box[0]),
                        float(box[1]),
                        float(box[2]),
                        float(box[3]),
                    )
                except (TypeError, ValueError):
                    continue
                if not (
                    math.isfinite(fx1)
                    and math.isfinite(fy1)
                    and math.isfinite(fx2)
                    and math.isfinite(fy2)
                ):
                    continue
                ix1 = max(0, min(fw, int(round(fx1))))
                iy1 = max(0, min(fh, int(round(fy1))))
                ix2 = max(0, min(fw, int(round(fx2))))
                iy2 = max(0, min(fh, int(round(fy2))))
                if ix2 <= ix1 or iy2 <= iy1:
                    continue
                crop = frame[iy1:iy2, ix1:ix2]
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
        arcface_clf = getattr(owner, "arcface_classifier", None)
        has_metric_engine = getattr(owner, "metric_engine", None) is not None
        if run_metric and (arcface_clf is not None or has_metric_engine) and slot_crops:
            if has_metric_engine:
                cls.sync_metric_config(owner)
            metric_applied = True
            dm_cfg = GLOBAL_SETTINGS.deep_metric
            fuse_color = bool(getattr(dm_cfg, "fuse_color_score", True))
            color_weight = round(float(getattr(dm_cfg, "color_score_weight", 0.25)), 4)

            memo_hits: Dict[int, List[Dict[str, Any]]] = {}
            crops_to_query: List[np.ndarray] = []
            cats_to_query: List[str] = []
            slot_classes_to_query: List[str] = []
            query_slot_map: List[int] = []
            slot_memo_keys: List[Tuple[Any, ...]] = []
            slot_grid_info: Dict[int, Tuple[Tuple[Any, ...], np.ndarray, np.ndarray]] = {}
            # ITEM 竖长/横长裁切的正方形变体（补给界面真实装备召回，避免长宽比失配被判空）
            extra_var_slots: List[int] = []
            extra_var_crops: List[np.ndarray] = []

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
                    if _xxhash is not None:
                        digest = _xxhash.xxh64(memoryview(sampled)).digest()
                    else:
                        digest = hashlib.blake2b(memoryview(sampled), digest_size=8).digest()
                    memo_key = (cat, dim_key, fuse_color, color_weight, digest)
                    if memo_key in memo:
                        memo.move_to_end(memo_key)
                        slot_memo_keys.append(memo_key)
                        memo_hits[i] = memo[memo_key]
                        continue

                    # 2. 抗 YOLO ±3px 框抖动的空间格缩略图缓存（内框 + 底部星标带双 MAD < 2.5 即命中）
                    cx_i, cy_i = det_i.get("center", (0, 0))
                    gkey = (cat, int(cx_i) // 44, int(cy_i) // 44, fuse_color, color_weight)
                    t_in, t_bot = cls._compute_jitter_thumbs(crop)
                    prev_g = gmemo.get(gkey)
                    if prev_g is not None:
                        p_in, p_bot, p_res, p_mkey = prev_g
                        if float(np.abs(t_in - p_in).mean()) < 2.5 and float(np.abs(t_bot - p_bot).mean()) < 2.5:
                            gmemo.move_to_end(gkey)
                            slot_memo_keys.append(p_mkey)
                            memo_hits[i] = p_res
                            continue

                    slot_memo_keys.append(memo_key)
                    slot_grid_info[i] = (gkey, t_in, t_bot)
                    query_slot_map.append(i)
                    crops_to_query.append(crop)
                    cats_to_query.append(cat)
                    slot_classes_to_query.append(cname_i)
                    if cname_i in ITEM_SLOT_CLASSES:
                        try:
                            for variant in item_aspect_variants(crop):
                                if variant is not None and getattr(variant, "size", 0) > 0:
                                    extra_var_slots.append(i)
                                    extra_var_crops.append(variant)
                        except Exception:
                            pass

            new_metric_results: List[List[Dict[str, Any]]] = []
            prefetched_var_results: Optional[List[List[Dict[str, Any]]]] = None
            if crops_to_query:
                if arcface_clf is not None:
                    # 全槽位单次 Batch Forward (含 ITEM 长宽比变体打包进同一次推理, 消除多轮 ORT 往返)
                    try:
                        if extra_var_crops and hasattr(arcface_clf, "classify_batch_mixed"):
                            packed_crops = list(crops_to_query) + list(extra_var_crops)
                            packed_slots = list(slot_classes_to_query) + ["slot_item"] * len(extra_var_crops)
                            packed_cats = list(cats_to_query) + ["items"] * len(extra_var_crops)
                            packed_res = cls._query_arcface_batch(
                                arcface_clf, packed_crops, packed_slots, packed_cats, top_k=3
                            )
                            n_main = len(crops_to_query)
                            new_metric_results = packed_res[:n_main]
                            prefetched_var_results = packed_res[n_main:]
                        else:
                            new_metric_results = cls._query_arcface_batch(
                                arcface_clf,
                                crops_to_query,
                                slot_classes_to_query,
                                cats_to_query,
                                top_k=3,
                            )
                    except Exception as exc:
                        logger.warning("ArcFace 批量推理异常，自动回退 DeepMetricEngine: %s", exc)
                        new_metric_results = []
                        prefetched_var_results = None

                    # 对 ArcFace 报低置信/OOD 的极少数非闭集槽位（如闭集外稀有装备），自动用 DeepMetricEngine 二次复核
                    if new_metric_results and has_metric_engine:
                        fb_idxs: List[int] = []
                        for qi, q_res in enumerate(new_metric_results):
                            sc_q = slot_classes_to_query[qi] if qi < len(slot_classes_to_query) else ""
                            if not q_res:
                                fb_idxs.append(qi)
                                continue
                            top0 = q_res[0]
                            cos0 = float(top0.get("cos_top1", 0.0) or 0.0)
                            p0 = float(top0.get("arcface_prob", 0.0) or 0.0)
                            # 装备槽可能存在新/稀有图鉴外图标，低 cos 时回退检索兜底；
                            # 非空棋盘/备战席槽（已过 _is_fast_empty_board_slot）若被闭集 ArcFace 判 empty 或低 cos（如新增奇遇伙伴召唤物 syt.png），
                            # 自动回退 DeepMetricEngine 检索新增模板，无需重训闭集模型
                            is_sp0 = bool(top0.get("is_clickable_box", False)) or str(top0.get("category") or "") == "specials"
                            if is_sp0 and cos0 >= 0.46:
                                continue
                            if sc_q in ITEM_SLOT_CLASSES and (cos0 < 0.50 or p0 < 0.85):
                                fb_idxs.append(qi)
                            elif sc_q in _BOARD_SLOT_CLASSES and (top0.get("name") == "empty" or cos0 < 0.50):
                                fb_idxs.append(qi)
                            elif sc_q not in SHOP_CARD_CLASSES and top0.get("name") != "empty" and cos0 < 0.46:
                                fb_idxs.append(qi)
                        if fb_idxs:
                            fb_crops = [crops_to_query[qi] for qi in fb_idxs]
                            fb_cats = [cats_to_query[qi] for qi in fb_idxs]
                            try:
                                fb_res_list = owner.metric_engine.query_batch(
                                    fb_crops,
                                    categories=fb_cats,
                                    top_k=3,
                                    min_similarity=0.35,
                                    multiscale=False,
                                    early_exit_thresh=0.94,
                                    aggregate_canonical=True,
                                    fuse_color_score=fuse_color,
                                )
                            except Exception:
                                fb_res_list = []
                            clickable_set = GLOBAL_SETTINGS.equipment.clickable_special_items
                            for qi, fb_res in zip(fb_idxs, fb_res_list or ()):
                                if fb_res:
                                    cur_top = new_metric_results[qi][0] if new_metric_results[qi] else {}
                                    cur_sim = float(cur_top.get("similarity", 0.0) or 0.0)
                                    cur_cos = float(cur_top.get("cos_top1", 0.0) or 0.0)
                                    fb_top = fb_res[0]
                                    fb_sim = float(fb_top.get("similarity", 0.0) or 0.0)
                                    fb_raw = str(fb_top.get("name") or "").strip()
                                    fb_canon = str(fb_top.get("canonical_name") or fb_raw).strip()
                                    is_fb_clickable = (
                                        fb_raw in clickable_set
                                        or fb_raw.lower() in clickable_set
                                        or fb_canon in clickable_set
                                        or fb_canon.lower() in clickable_set
                                    )
                                    if is_fb_clickable:
                                        if fb_sim >= 0.58 and (cur_cos < 0.45 or fb_sim > cur_sim + 0.08):
                                            new_metric_results[qi] = fb_res
                                    elif fb_sim >= 0.72 and fb_sim > cur_sim + 0.08:
                                        new_metric_results[qi] = fb_res

                if not new_metric_results and has_metric_engine:
                    # 原有自适应两段式特征检索回退通道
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
                            top_margin = float(q_res[0].get("margin", 1.0))
                            if (0.38 <= top_s < 0.80) or (top_s >= 0.35 and top_margin < 0.08):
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

                # ITEM 长宽比归一化二次检索：竖长补给卡直接检索相似度会塌陷到 0.35~0.44，
                # 归一化到正方形窗口后同一装备可达 0.90+，从而杜绝「真装备 -> empty(0.0分)」。
                if extra_var_crops:
                    var_results: List[List[Dict[str, Any]]] = []
                    if prefetched_var_results is not None:
                        var_results = prefetched_var_results
                    elif arcface_clf is not None:
                        try:
                            var_results = cls._query_arcface_batch(
                                arcface_clf,
                                extra_var_crops,
                                ["slot_item"] * len(extra_var_crops),
                                ["items"] * len(extra_var_crops),
                                top_k=2,
                            )
                        except Exception:
                            var_results = []
                    elif has_metric_engine:
                        try:
                            var_results = owner.metric_engine.query_batch(
                                extra_var_crops,
                                categories=["items"] * len(extra_var_crops),
                                top_k=2,
                                min_similarity=_ITEM_VARIANT_MIN_SIM,
                                multiscale=False,
                                early_exit_thresh=0.94,
                                aggregate_canonical=True,
                                fuse_color_score=fuse_color,
                            )
                        except TypeError:
                            try:
                                var_results = owner.metric_engine.query_batch(
                                    extra_var_crops,
                                    categories=["items"] * len(extra_var_crops),
                                    top_k=2,
                                    min_similarity=_ITEM_VARIANT_MIN_SIM,
                                    multiscale=False,
                                    early_exit_thresh=0.94,
                                    aggregate_canonical=True,
                                    enable_color_verification=fuse_color,
                                )
                            except Exception:
                                var_results = []
                        except Exception:
                            var_results = []
                    slot_to_qi = {slot_i: qi for qi, slot_i in enumerate(query_slot_map)}
                    for var_slot, var_res in zip(extra_var_slots, var_results or []):
                        qi = slot_to_qi.get(var_slot)
                        if qi is None or not var_res:
                            continue
                        if str(var_res[0].get("name") or "").lower() == "empty":
                            continue
                        cur = new_metric_results[qi] if qi < len(new_metric_results) else []
                        if (not cur) or str(cur[0].get("name") or "").lower() == "empty" or float(var_res[0].get("similarity", 0.0)) > float(cur[0].get("similarity", 0.0)):
                            new_metric_results[qi] = var_res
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

            metric_results = cls._assemble_metric_results(len(slot_crops), memo_hits, new_metric_results)

            for slot_i, (orig_idx, q_res) in enumerate(zip(slot_indices, metric_results)):
                det = detections[orig_idx]
                cname = det.get("class_name", "")

                if q_res:
                    top = q_res[0]
                    raw_name = top.get("name", "")
                    canon_name = top.get("canonical_name", raw_name)
                    sim = float(top.get("similarity", 0.0))
                    cat = top.get("category", "")
                    tmpl_path = top.get("template_path", "")

                    # L1 结构先验（站位/费用）重排 + L3 跨帧迟滞锁（仅场上/备战席常规角色；specials 闭集或武装箱等可点击特殊物品跳过角色结构重排）
                    clickable_set = GLOBAL_SETTINGS.equipment.clickable_special_items
                    is_clickable_box = (
                        bool(top.get("is_clickable_box", False))
                        or str(cat).strip().lower() == "specials"
                        or str(raw_name).strip() in clickable_set
                        or str(raw_name).strip().lower() in clickable_set
                        or str(canon_name).strip() in clickable_set
                        or str(canon_name).strip().lower() in clickable_set
                    )
                    if is_clickable_box:
                        det["is_clickable_box"] = True
                    if cname in _BOARD_SLOT_CLASSES and not is_clickable_box:
                        try:
                            struct_cache_key = slot_memo_keys[slot_i] if slot_i < len(slot_memo_keys) else None
                            applied = cls.apply_structural_and_temporal(
                                owner,
                                det,
                                q_res,
                                slot_crops[slot_i] if slot_i < len(slot_crops) else None,
                                struct_cache_key,
                                fw,
                                fh,
                                lock=lock,
                            )
                            chos = applied.get("top")
                            if isinstance(chos, dict):
                                top = chos
                                raw_name = top.get("name", raw_name)
                                canon_name = top.get("canonical_name", raw_name)
                                sim = float(top.get("similarity", sim))
                                cat = top.get("category", cat) or cat
                                tmpl_path = top.get("template_path", tmpl_path) or tmpl_path
                            priors = applied.get("priors") or {}
                            if priors.get("position"):
                                det["structural_position"] = priors.get("position")
                                det["structural_position_conf"] = round(float(priors.get("position_confidence") or 0.0), 4)
                            if priors.get("cost"):
                                det["structural_cost"] = int(priors.get("cost"))
                                det["structural_cost_conf"] = round(float(priors.get("cost_confidence") or 0.0), 4)
                            if top.get("structural_score") is not None:
                                det["structural_score"] = top.get("structural_score")
                            temporal = applied.get("temporal") or {}
                            if temporal:
                                det["temporal_stabilized"] = bool(temporal.get("temporal_stabilized", False))
                                det["temporal_switched"] = bool(temporal.get("switched", False))
                                det["temporal_reason"] = str(temporal.get("reason") or "")
                                if temporal.get("raw_name") and temporal.get("raw_name") != raw_name:
                                    det["temporal_raw_name"] = str(temporal.get("raw_name"))
                        except Exception as exc:
                            logger.debug("结构先验/时序锁应用失败: %s", exc)

                    det["raw_label"] = raw_name
                    det["similarity"] = round(sim, 4)
                    det["category"] = cat
                    if top.get("cos_top1") is not None:
                        det["cos_top1"] = float(top["cos_top1"])
                    if top.get("cos_gap") is not None:
                        det["cos_gap"] = float(top["cos_gap"])
                    if top.get("softmax_prob") is not None:
                        det["softmax_prob"] = float(top["softmax_prob"])
                    if top.get("calibrated_prob") is not None:
                        det["calibrated_prob"] = float(top["calibrated_prob"])
                    if top.get("decision") is not None:
                        det["decision"] = str(top["decision"])

                    top_backend = str(top.get("backend") or "").strip().lower()
                    is_arcface_top = top_backend == "arcface_onnx" or ("cos_top1" in top and "arcface_prob" in top)
                    # BUG-METRIC-02: 按 backend 拆分门限 (DeepMetric 独立余弦门限 0.35; ArcFace 走 cos_top1/cos_gap/decision/空槽头)
                    min_valid_sim = (0.40 if cname in SHOP_CARD_CLASSES else 0.42) if is_arcface_top else 0.35
                    name_is_empty = (
                        "empty" in raw_name.lower()
                        or "empty" in canon_name.lower()
                        or "空" in raw_name
                        or "空" in canon_name
                    )
                    empty_head_flag = top.get("empty_head_empty")
                    is_arcface_reject = is_arcface_top and (str(top.get("decision") or "") == "reject")

                    if cname in ITEM_SLOT_CLASSES:
                        # 补给/装备槽位：low-sim 不再等于空槽；只有视觉确认为空槽才判 empty
                        looks_empty = False
                        try:
                            looks_empty = is_visually_empty_item_crop(
                                slot_crops[slot_i] if slot_i < len(slot_crops) else None
                            )
                        except Exception:
                            looks_empty = False
                        if is_arcface_top:
                            is_empty_slot = bool(empty_head_flag is True) or bool(name_is_empty) or looks_empty or sim < _ITEM_EMPTY_SIM_FLOOR
                            if (not is_empty_slot) and (is_arcface_reject or float(top.get("cos_top1", 1.0)) < 0.42):
                                det["low_confidence"] = True
                        else:
                            is_empty_slot = bool(name_is_empty) or looks_empty or sim < _ITEM_EMPTY_SIM_FLOOR
                            if (not is_empty_slot) and sim < 0.42:
                                det["low_confidence"] = True
                    else:
                        if is_arcface_top:
                            if empty_head_flag is not None:
                                is_empty_slot = bool(empty_head_flag) or bool(name_is_empty)
                            elif top.get("decision") is not None:
                                is_empty_slot = bool(name_is_empty)
                            else:
                                is_empty_slot = bool(name_is_empty) or sim < min_valid_sim
                        else:
                            is_empty_slot = bool(name_is_empty) or sim < min_valid_sim
                    match_quality: Optional[Dict[str, Any]] = None
                    if cname in SHOP_CARD_CLASSES:
                        match_quality = cls._build_match_quality(
                            q_res,
                            top,
                            sim=sim,
                            is_empty_slot=bool(is_empty_slot),
                            has_metric_engine=bool(has_metric_engine),
                        )
                        det["match_quality"] = match_quality

                    if is_empty_slot:
                        det["is_empty"] = True
                        det["name"] = "empty"
                        det["match"] = cls.make_match_dict("empty", "empty", "empty", sim, cat, True, tmpl_path)
                        if match_quality is not None:
                            det["match"]["match_quality"] = dict(match_quality)
                    elif is_arcface_reject:
                        det["is_empty"] = False
                        det["name"] = "unknown"
                        det["low_confidence"] = True
                        det["match"] = cls.make_match_dict("unknown", "unknown", "unknown", sim, cat, False, tmpl_path)
                        if match_quality is not None:
                            det["match"]["match_quality"] = dict(match_quality)
                    else:
                        det["is_empty"] = False
                        resolver = (
                            season_mgr.resolve_equipment_name
                            if (cat == "items" or cname == "slot_item" or is_clickable_box)
                            else season_mgr.resolve_character_name
                        )
                        friendly_name = resolver(canon_name) or canon_name
                        if is_clickable_box and friendly_name == canon_name:
                            # 备战席武装箱/聘用书在 character_alias.json 中的友好中文名兜底（如 jjwzx -> 进阶武装箱, jywzx -> 简易武装箱）
                            try:
                                from core.season.repository import get_data_repository

                                alias_map = get_data_repository().get_json("character_alias.json", default={}) or {}
                                mapped = alias_map.get(canon_name) or alias_map.get(str(canon_name).lower())
                                if mapped:
                                    friendly_name = str(mapped).strip()
                            except Exception:
                                pass
                        if str(raw_name).strip().lower() == "ys" or str(canon_name).strip().lower() == "ys":
                            friendly_name = "杨叔"
                        elif str(raw_name).strip().lower() == "syt" or str(canon_name).strip().lower() == "syt":
                            friendly_name = "三月兔"
                        margin = float(top.get("margin", 1.0))
                        # 商店卡牌底部名牌 OCR 联合校验：由 SlotOcrPipeline.should_verify_shop_nameplate
                        # 基于 match_quality (uncertain / cos_gap 偏低区间) 精准门控，避免对高置信卡触发无效 OCR
                        if (
                            cname in SHOP_CARD_CLASSES
                            and getattr(owner, "ocr_engine", None) is not None
                            and SlotOcrPipeline.should_verify_shop_nameplate(match_quality, sim=sim, margin=margin)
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
                                elif ocr_char in top3_resolved or ocr_conf >= 0.72:
                                    friendly_name = ocr_char
                                    canon_name = ocr_char
                                    sim = max(sim, 0.91)
                                    det["ocr_verified"] = True
                                det["similarity"] = round(sim, 4)

                        det["name"] = friendly_name
                        det["match"] = cls.make_match_dict(friendly_name, canon_name, friendly_name, sim, cat, False, tmpl_path)
                        if match_quality is not None:
                            det["match"]["match_quality"] = dict(match_quality)
                        # 对场上/备战席非空常规角色自动执行去背景 1~4 星透明模板识别（武装箱等可点击特殊物品跳过）
                        if cname in ("slot_front", "slot_bench") and not is_clickable_box and det.get("box"):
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
                    if cname in SHOP_CARD_CLASSES:
                        mq_empty = {
                            "cos_top1": 0.0,
                            "cos_gap": 0.0,
                            "backend": "arcface_onnx" if arcface_clf is not None else ("deep_metric" if has_metric_engine else "none"),
                            "uncertain": False,
                        }
                        det["match_quality"] = mq_empty
                        det["match"]["match_quality"] = dict(mq_empty)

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
                if det.get("class_name") in SHOP_CARD_CLASSES:
                    mq_unavail = {"cos_top1": 0.0, "cos_gap": 0.0, "backend": "none", "uncertain": False}
                    det["match_quality"] = mq_unavail
                    det["match"]["match_quality"] = dict(mq_unavail)
            if getattr(owner, "metric_engine", None) is None or not run_metric or unprocessed_slot_indices:
                extra_updates["metric_unavailable"] = True

        if fh > 0 and fw > 0:
            try:
                seen_keys: List[Tuple[Any, ...]] = []
                for det in detections:
                    cname_d = str(det.get("class_name") or "")
                    if cname_d not in _BOARD_SLOT_CLASSES:
                        continue
                    if det.get("is_empty", False):
                        continue
                    cx_d, cy_d = det.get("center", (0, 0))
                    seen_keys.append(
                        normalize_bucket_key(cname_d, float(cx_d), float(cy_d), float(fw), float(fh))
                    )
                cls.ensure_temporal_tracker(owner).end_frame(seen_keys)
            except Exception:
                pass

        return metric_applied, extra_updates

    @staticmethod
    def _verify_shop_nameplate_with_ocr(
        owner: Any,
        frame: np.ndarray,
        box: Optional[Sequence[float]],
        season_mgr: Any,
    ) -> Tuple[Optional[str], float]:
        """兼容委托至 SlotOcrPipeline.verify_shop_nameplate_with_ocr。"""
        return SlotOcrPipeline.verify_shop_nameplate_with_ocr(owner, frame, box, season_mgr)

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
