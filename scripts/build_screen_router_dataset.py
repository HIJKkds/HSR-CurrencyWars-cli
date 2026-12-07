#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build the deduplicated seed dataset for ScreenStateRouter v1 from on-disk assets.

Sources (deduplicated by image MD5):
  1. autochess/captures/coach_milestones/  (ground-truth milestone state_id from index.json)
  2. autochess/captures/bad_cases/         (verified hard-case regressions)
  3. autochess/data/ml/live_match_logs/    (real modal & settlement frames)
  4. YOLO/my_dataset_v16_retrain/          (unique annotated screenshots with GT YOLO boxes)

Output:
  - autochess/data/ml/screen_state_seed.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
AUTOCHESS_DIR = REPO_ROOT / "autochess"
if str(AUTOCHESS_DIR) not in sys.path:
    sys.path.insert(0, str(AUTOCHESS_DIR))

from core.perception.recognizer import LiveGameRecognizer  # noqa: E402
from core.state_machine._scorer.types import ALL_TARGET_CLASSES  # noqa: E402
from core.state_machine.base import StateID  # noqa: E402
from core.state_machine.context import PerceptionContext  # noqa: E402
from core.state_machine.scene_features import (  # noqa: E402
    OCR_BLOCK_SLICE,
    SCENE_FEATURE_DIM,
    SCENE_FEATURE_SCHEMA_VERSION,
    STATE_TO_INDEX,
    extract_scene_features,
    state_to_affordance,
)
from core.state_machine.scorer import MultiModalScorer  # noqa: E402

# Canonical YOLO v16 class index -> class name (from YOLO/my_dataset_v16_retrain/data.yaml)
YOLO_V16_CLASS_NAMES: Tuple[str, ...] = (
    "btn_battle",
    "btn_refresh",
    "btn_buy_exp",
    "num_gold",
    "num_pop",
    "slot_front",
    "slot_bench",
    "slot_shop",
    "slot_item",
    "drop_mineral",
    "num_hp",
    "num_stage",
    "slot_partner",
    "btn_auto_battle",
    "slot_special_shop",
)

_EVAL_STATES: Tuple[StateID, ...] = (
    StateID.SETTLEMENT,
    StateID.TEA_BREAK,
    StateID.LOBBY,
    StateID.BOSS_PREVIEW,
    StateID.ENV_SELECT,
    StateID.STRATEGY_SELECT,
    StateID.SPECIAL_MULTI_SELECT,
    StateID.SHOP_DECISION,
    StateID.SUPPLY,
    StateID.ENCOUNTER,
    StateID.PROTAGONIST_SELECT,
    StateID.COMBAT,
    StateID.ARMAMENT_BOX,
)


def _read_image_unicode(path: Path) -> Optional[np.ndarray]:
    try:
        buf = np.fromfile(str(path), dtype=np.uint8)
        if buf.size == 0:
            return None
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    except Exception:
        return None


def _file_md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()[:16]


def _score_with_rules(ctx: PerceptionContext) -> Tuple[str, float]:
    best_sid = StateID.UNKNOWN
    best_sc = 0.0
    for sid in _EVAL_STATES:
        try:
            res = MultiModalScorer.evaluate_state(sid, ctx)
            sc = float(res) if res is not None else 0.0
        except Exception:
            sc = 0.0
        if sc > best_sc:
            best_sc = sc
            best_sid = sid
    if best_sc < 0.50:
        return StateID.UNKNOWN.value, best_sc
    return best_sid.value, best_sc


def _attach_full_frame_ocr(ctx: PerceptionContext, frame: np.ndarray, rec: LiveGameRecognizer) -> None:
    ocr_eng = getattr(rec, "ocr_engine", None)
    fn = getattr(ocr_eng, "recognize_full_frame", None) if ocr_eng is not None else None
    if not callable(fn):
        return
    try:
        toks = fn(frame, max_width=960, use_cache=False) or ()
    except Exception:
        return
    norm: List[Dict[str, Any]] = []
    for t in toks:
        if not isinstance(t, dict):
            continue
        txt = str(t.get("text") or "").strip()
        if not txt:
            continue
        norm.append(
            {
                "text": txt,
                "box": t.get("box") or [0, 0, 0, 0],
                "center": t.get("center") or [0, 0],
                "score": float(t.get("score") or 0.9),
            }
        )
    if norm:
        ctx.ocr_tokens = norm
        ctx.all_ocr_text = " ".join(x["text"] for x in norm)
        if isinstance(ctx.extra_info, dict):
            ctx.extra_info.pop("_cached_all_texts", None)
            ctx.extra_info.pop("_cached_has_any_ocr", None)


def _infer_in_action(ctx: PerceptionContext, feats: np.ndarray) -> bool:
    # Block C index 4 is kw_battle_in_action
    kw_in_action = float(feats[OCR_BLOCK_SLICE.start + 4]) > 0.0
    counts: Dict[str, int] = {}
    for d in ctx.detections:
        c = str(d.get("class_name") or "")
        counts[c] = counts.get(c, 0) + 1
    auto_only = counts.get("btn_auto_battle", 0) >= 1 and counts.get("btn_battle", 0) == 0 and counts.get("slot_front", 0) == 0
    return bool(kw_in_action or auto_only)


def _parse_yolo_txt_detections(label_path: Path, sw: int, sh: int) -> List[Dict[str, Any]]:
    dets: List[Dict[str, Any]] = []
    if not label_path.exists():
        return dets
    for raw in label_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = raw.strip().split()
        if len(parts) < 5:
            continue
        try:
            cls_id = int(float(parts[0]))
            xc, yc, bw, bh = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
        except ValueError:
            continue
        if cls_id < 0 or cls_id >= len(YOLO_V16_CLASS_NAMES):
            continue
        x1 = max(0.0, (xc - bw * 0.5) * sw)
        y1 = max(0.0, (yc - bh * 0.5) * sh)
        x2 = min(float(sw), (xc + bw * 0.5) * sw)
        y2 = min(float(sh), (yc + bh * 0.5) * sh)
        dets.append(
            {
                "class_name": YOLO_V16_CLASS_NAMES[cls_id],
                "conf": 0.92,
                "box": [x1, y1, x2, y2],
                "center": [(x1 + x2) * 0.5, (y1 + y2) * 0.5],
            }
        )
    return dets


def _make_record(
    *,
    sample_id: str,
    image_hash: str,
    source: str,
    state_id: str,
    ctx: PerceptionContext,
    sample_weight: float,
    rule_score: float = 1.0,
) -> Dict[str, Any]:
    feats = extract_scene_features(ctx, include_visual=True)
    in_act = _infer_in_action(ctx, feats)
    aff = state_to_affordance(state_id, in_action=in_act)
    return {
        "schema": SCENE_FEATURE_SCHEMA_VERSION,
        "id": sample_id,
        "group_id": image_hash,
        "image_hash": image_hash,
        "source": source,
        "state_id": state_id,
        "affordance": aff,
        "in_action": in_act,
        "sample_weight": float(sample_weight),
        "rule_score": round(float(rule_score), 4),
        "det_count": len(ctx.detections),
        "ocr_count": len(ctx.ocr_tokens),
        "features": [round(float(v), 5) for v in feats],
    }


def _needs_full_ocr(dets: List[Dict[str, Any]]) -> bool:
    counts: Dict[str, int] = {}
    for d in dets:
        c = str(d.get("class_name") or "")
        counts[c] = counts.get(c, 0) + 1
    # Dense board screens (prep/shop) already have unambiguous layout; only run full-frame OCR on modal/sparse frames.
    if counts.get("slot_front", 0) >= 3 and counts.get("slot_bench", 0) >= 3:
        return False
    if counts.get("slot_shop", 0) >= 4 and counts.get("btn_refresh", 0) >= 1:
        return False
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Build ScreenStateRouter v1 seed dataset")
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "autochess" / "data" / "ml" / "screen_state_seed.jsonl",
    )
    parser.add_argument("--max-yolo-images", type=int, default=650, help="Max unique YOLO v16 images to include")
    args = parser.parse_args()

    t0 = time.perf_counter()
    print("Initializing LiveGameRecognizer (YOLO + RapidOCR, metric disabled)...")
    rec = LiveGameRecognizer(
        enable_metric=False,
        enable_sub_recognition=False,
        enable_ocr=True,
        save_session=False,
        warmup=False,
    )

    records: List[Dict[str, Any]] = []
    seen_hashes: set[str] = set()

    # 1. Coach Milestones (ground-truth state_id from index.json)
    cm_root = REPO_ROOT / "autochess" / "captures" / "coach_milestones"
    cm_added = 0
    for idx_file in sorted(cm_root.rglob("index.json")):
        try:
            entries = json.loads(idx_file.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(entries, list):
            continue
        for row in entries:
            if not isinstance(row, dict):
                continue
            img_p = Path(str(row.get("path") or ""))
            if not img_p.exists():
                cand = idx_file.parent / img_p.name
                if cand.exists():
                    img_p = cand
                else:
                    continue
            st = str(row.get("state_id") or "").strip().lower()
            if st not in STATE_TO_INDEX:
                continue
            h = _file_md5(img_p)
            if h in seen_hashes:
                continue
            frame = _read_image_unicode(img_p)
            if frame is None:
                continue
            rep = rec.recognize(frame, save_to_history=False)
            ctx = PerceptionContext.from_recognizer_report(frame, rep)
            if len(ctx.ocr_tokens) == 0:
                _attach_full_frame_ocr(ctx, frame, rec)
            seen_hashes.add(h)
            records.append(
                _make_record(
                    sample_id=f"cm_{idx_file.parent.name}_{img_p.stem}",
                    image_hash=h,
                    source="coach_milestone_gt",
                    state_id=st,
                    ctx=ctx,
                    sample_weight=2.5,
                )
            )
            cm_added += 1
    print(f"[1/4] coach_milestones added: {cm_added} ({time.perf_counter() - t0:.1f}s)", flush=True)

    # 2. Bad Cases (verified regression hard cases)
    bc_root = REPO_ROOT / "autochess" / "captures" / "bad_cases"
    bc_added = 0
    for img_p in sorted(bc_root.glob("*.png")):
        h = _file_md5(img_p)
        if h in seen_hashes:
            continue
        frame = _read_image_unicode(img_p)
        if frame is None:
            continue
        rep = rec.recognize(frame, save_to_history=False)
        ctx = PerceptionContext.from_recognizer_report(frame, rep)
        _attach_full_frame_ocr(ctx, frame, rec)

        # Known verified bad cases: 185545/185555/185605 are 1-1 prep screens hijacked before fix
        if img_p.stem.startswith(("special_unknown_20261206_1855", "special_unknown_20261206_1856")):
            st, rsc = StateID.COMBAT.value, 1.0
        else:
            st, rsc = _score_with_rules(ctx)
        seen_hashes.add(h)
        records.append(
            _make_record(
                sample_id=f"bc_{img_p.stem}",
                image_hash=h,
                source="bad_case_verified",
                state_id=st,
                ctx=ctx,
                sample_weight=3.0,
                rule_score=rsc,
            )
        )
        bc_added += 1
    print(f"[2/4] bad_cases added: {bc_added} ({time.perf_counter() - t0:.1f}s)", flush=True)

    # 3. Live Match Logs (settlement + modal captures)
    ml_root = REPO_ROOT / "autochess" / "data" / "ml" / "live_match_logs"
    ml_imgs = sorted(list(ml_root.rglob("*.jpg")) + list(ml_root.rglob("*.png")))
    ml_added = 0
    for img_p in ml_imgs:
        h = _file_md5(img_p)
        if h in seen_hashes:
            continue
        frame = _read_image_unicode(img_p)
        if frame is None:
            continue
        rep = rec.recognize(frame, save_to_history=False)
        ctx = PerceptionContext.from_recognizer_report(frame, rep)
        if img_p.name.startswith("settlement_"):
            st, rsc, wt = StateID.SETTLEMENT.value, 1.0, 2.5
        else:
            st, rsc = _score_with_rules(ctx)
            if st == StateID.UNKNOWN.value:
                _attach_full_frame_ocr(ctx, frame, rec)
                st, rsc = _score_with_rules(ctx)
            wt = 1.6 if st != StateID.UNKNOWN.value else 1.2
        seen_hashes.add(h)
        records.append(
            _make_record(
                sample_id=f"lml_{img_p.parent.name}_{img_p.stem}",
                image_hash=h,
                source="live_match_capture",
                state_id=st,
                ctx=ctx,
                sample_weight=wt,
                rule_score=rsc,
            )
        )
        ml_added += 1
    print(f"[3/4] live_match_logs added: {ml_added} ({time.perf_counter() - t0:.1f}s)", flush=True)

    # 4. YOLO v16 Retrain Dataset (GT YOLO boxes + selective OCR)
    yolo_root = REPO_ROOT / "YOLO" / "my_dataset_v16_retrain"
    yolo_img_dir = yolo_root / "images"
    yolo_lbl_dir = yolo_root / "labels"
    yolo_imgs = sorted(list(yolo_img_dir.rglob("*.jpg")) + list(yolo_img_dir.rglob("*.png")))
    # Prioritize rare/sparse/modal YOLO frames first so a smaller cap captures 100% of rare UI states
    yolo_candidates: List[Tuple[int, Path, Path]] = []
    for img_p in yolo_imgs:
        rel = img_p.relative_to(yolo_img_dir)
        lbl_p = (yolo_lbl_dir / rel).with_suffix(".txt")
        n_lines = 0
        if lbl_p.exists():
            n_lines = sum(1 for ln in lbl_p.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip())
        # Lower line count (modals/lobby/boss/tea_break/settlement) sorted first; cap dense prep boards later
        prio = 0 if n_lines <= 12 else 1
        yolo_candidates.append((prio, img_p, lbl_p))
    yolo_candidates.sort(key=lambda t: (t[0], t[1].name))

    yolo_added = 0
    ocr_runs = 0
    sparse_count = 0
    dense_board_count = 0
    sparse_cap = max(120, args.max_yolo_images - 160)
    for prio, img_p, lbl_p in yolo_candidates:
        if yolo_added >= args.max_yolo_images:
            break
        if prio == 0 and sparse_count >= sparse_cap:
            continue
        if prio == 1 and dense_board_count >= 180:
            continue
        h = _file_md5(img_p)
        if h in seen_hashes:
            continue
        frame = _read_image_unicode(img_p)
        if frame is None:
            continue
        sh, sw = int(frame.shape[0]), int(frame.shape[1])
        dets = _parse_yolo_txt_detections(lbl_p, sw, sh)
        ctx = PerceptionContext(frame=frame, resolution=(sw, sh), detections=dets)
        if prio == 0:
            sparse_count += 1
        else:
            dense_board_count += 1

        if _needs_full_ocr(dets):
            _attach_full_frame_ocr(ctx, frame, rec)
            ocr_runs += 1
        st, rsc = _score_with_rules(ctx)
        # If layout-only scored UNKNOWN on a dense frame, run OCR once to recover real label
        if st == StateID.UNKNOWN.value and not _needs_full_ocr(dets):
            _attach_full_frame_ocr(ctx, frame, rec)
            ocr_runs += 1
            st, rsc = _score_with_rules(ctx)

        seen_hashes.add(h)
        records.append(
            _make_record(
                sample_id=f"yolo_{img_p.stem}",
                image_hash=h,
                source="yolo_v16_silver",
                state_id=st,
                ctx=ctx,
                sample_weight=1.0,
                rule_score=rsc,
            )
        )
        yolo_added += 1
        if yolo_added % 50 == 0:
            print(f"  ... processed {yolo_added} YOLO images (ocr_runs={ocr_runs}, {time.perf_counter() - t0:.1f}s)", flush=True)
    print(f"[4/4] yolo_v16_retrain added: {yolo_added} (ocr_runs={ocr_runs}, {time.perf_counter() - t0:.1f}s)", flush=True)

    # Write JSONL
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")

    print(f"\nWrote {len(records)} unique samples -> {args.out} in {time.perf_counter() - t0:.1f}s")
    print("State distribution:", dict(Counter(r["state_id"] for r in records)))
    print("Affordance dist:   ", dict(Counter(r["affordance"] for r in records)))
    print("Source dist:       ", dict(Counter(r["source"] for r in records)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
