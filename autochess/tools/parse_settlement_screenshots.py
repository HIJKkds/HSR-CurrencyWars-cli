# -*- coding: utf-8 -*-
"""货币战争结算截图批量解析：胜负/评级/模式/词缀/首领头像/阵容星级装备 -> JSONL。"""
from __future__ import annotations
import argparse, json, pathlib, re, sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from tools._common import ensure_paths, get_logger, load_json, save_json
import cv2, numpy as np
from core.perception._recognizer.star_recognizer import StarTemplateRecognizer; from core.season.manager import get_season_manager
PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]; BOSS_AVATAR_DIR = PROJECT_ROOT / "assets" / "templates" / "bosses"; DEFAULT_OUT_JSONL = PROJECT_ROOT / "data" / "ml" / "user_settlement_matches.jsonl"
BOSS_CIRCLE_ROIS: Tuple[Tuple[float, float, float, float], ...] = ((0.070, 0.802, 0.143, 0.942), (0.151, 0.802, 0.224, 0.942), (0.232, 0.802, 0.305, 0.942))
AFFIX_ROIS: Tuple[Tuple[float, float, float, float], ...] = ((0.025, 0.600, 0.184, 0.660), (0.186, 0.600, 0.338, 0.660), (0.025, 0.665, 0.184, 0.725), (0.186, 0.665, 0.338, 0.725))
LINEUP_COL_X0, LINEUP_COL_STEP, LINEUP_CARD_W = 0.3715, 0.0670, 0.0612
LINEUP_ROWS: Tuple[Tuple[float, float, float, float], ...] = ((0.392, 0.522, 0.525, 0.563), (0.583, 0.713, 0.716, 0.754))
def _locate_settlement_panel(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]; tl = img[int(h * 0.08):int(h * 0.14), int(w * 0.02):int(w * 0.10)].reshape(-1, 3).astype(np.float32); tr = img[int(h * 0.08):int(h * 0.14), int(w * 0.90):int(w * 0.98)].reshape(-1, 3).astype(np.float32)
    top = np.concatenate([tl, tr], axis=0); b_minus_r = float((top[:, 0] - top[:, 2]).mean()); r_minus_b = float((top[:, 2] - top[:, 0]).mean())
    is_blue = b_minus_r >= 25.0; is_gold = (r_minus_b >= 22.0) and float(tl.max(axis=1).mean()) >= 85.0 and float(tr.max(axis=1).mean()) >= 85.0
    if not (is_blue or is_gold): return img
    if is_blue: mid = img[int(h * 0.32):int(h * 0.56), :, :].astype(np.int16); is_card_px = (mid[:, :, 0] - mid[:, :, 2]) < 18
    else: mid = img[int(h * 0.58):int(h * 0.78), :, :].astype(np.int16); is_card_px = ((mid[:, :, 2] - mid[:, :, 0]) < 28) | (mid.max(axis=2) < 68)
    x_min, x_max = int(w * 0.05), int(w * 0.95); card_col = is_card_px.mean(axis=0)[x_min:x_max] > 0.55; best_s = best_e = 0; cur_s = -1; gap = 0
    for idx, flag in enumerate(card_col):
        if flag: cur_s = idx if cur_s < 0 else cur_s; gap = 0; best_s, best_e = (cur_s, idx + 1) if (idx - cur_s + 1) > (best_e - best_s) else (best_s, best_e)
        elif cur_s >= 0: gap += 1; cur_s = -1 if gap > max(6, int(w * 0.005)) else cur_s
    if (best_e - best_s) >= int(w * 0.50):
        x1, x2 = x_min + best_s, x_min + best_e; card_w = x2 - x1; band = img[int(h * 0.08):int(h * 0.40), x1 + int(card_w * 0.04):x1 + int(card_w * 0.32), :].astype(np.int16)
        row_card = ((band[:, :, 0] - band[:, :, 2]) < 22).mean(axis=1) if is_blue else (band.max(axis=2) < 75).mean(axis=1); ys = np.where(row_card > 0.50)[0]
        if len(ys) > 0: panel_h = int(round(card_w / 1.9033)); y1 = max(0, int(h * 0.08) + int(ys.min()) - int(round(0.008 * panel_h))); return img[y1:min(h, y1 + panel_h), x1:x2]
    x1, x2 = int(w * 0.1405), int(w * 0.8618); panel_h = int(round((x2 - x1) / 1.9033)); y1 = max(0, int(h * 0.1934)); return img[y1:min(h, y1 + panel_h), x1:x2]
def _crop_norm(img: np.ndarray, box: Tuple[float, float, float, float]) -> np.ndarray:
    h, w = img.shape[:2]; x1 = max(0, min(w - 1, int(round(box[0] * w)))); y1 = max(0, min(h - 1, int(round(box[1] * h)))); x2 = max(x1 + 1, min(w, int(round(box[2] * w)))); y2 = max(y1 + 1, min(h, int(round(box[3] * h)))); return img[y1:y2, x1:x2]
def _is_non_empty_card(card_bgr: np.ndarray) -> bool:
    if card_bgr is None or card_bgr.size == 0: return False
    h, w = card_bgr.shape[:2]; center = card_bgr[int(h * 0.12):int(h * 0.85), int(w * 0.12):int(w * 0.88)]
    return bool(center.size) and float(cv2.cvtColor(center, cv2.COLOR_BGR2GRAY).mean()) > 42.0 and float(cv2.cvtColor(center, cv2.COLOR_BGR2GRAY).std()) > 22.0
def _detect_trial_badge(card_bgr: np.ndarray) -> bool:
    h, w = card_bgr.shape[:2]; roi = card_bgr[int(h * 0.20):int(h * 0.50), int(w * 0.48):int(w * 0.98)]
    if roi.size == 0: return False
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV); r1 = cv2.inRange(hsv, np.array([0, 110, 100]), np.array([12, 255, 255])); r2 = cv2.inRange(hsv, np.array([165, 110, 100]), np.array([180, 255, 255]))
    return float(np.count_nonzero(r1 | r2)) / float(max(1, roi.shape[0] * roi.shape[1])) >= 0.12
def _detect_row_badge(card_bgr: np.ndarray) -> str:
    h, w = card_bgr.shape[:2]; top = card_bgr[int(h * 0.04):int(h * 0.14), int(w * 0.80):int(w * 0.94)]; bot = card_bgr[int(h * 0.16):int(h * 0.26), int(w * 0.80):int(w * 0.94)]
    if top.size == 0 or bot.size == 0: return "unknown"
    t_on = float(np.percentile(cv2.cvtColor(top, cv2.COLOR_BGR2GRAY), 80)) > 140.0; b_on = float(np.percentile(cv2.cvtColor(bot, cv2.COLOR_BGR2GRAY), 80)) > 140.0
    return "flex" if (t_on and b_on) else ("front" if t_on else ("back" if b_on else "unknown"))
def _extract_item_crops_under_card(strip_bgr: np.ndarray) -> List[np.ndarray]:
    if strip_bgr is None or strip_bgr.size == 0 or strip_bgr.shape[0] < 8 or strip_bgr.shape[1] < 16: return []
    sh, sw = strip_bgr.shape[:2]; icon_w = max(8, int(round(sw / 3.0)))
    def _slot_energy(x1: int, x2: int) -> float:
        sub = strip_bgr[:, max(0, x1):min(sw, x2)]; g = cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY) if sub.size else None; return 0.0 if g is None else float(g.mean()) * 0.6 + float(g.std()) * 1.0
    s3 = [(0, icon_w), (icon_w, min(sw, 2 * icon_w)), (min(sw, 2 * icon_w), sw)]; e3 = [_slot_energy(a, b) for a, b in s3]; thresh = 52.0
    if all(e >= thresh for e in e3): return [strip_bgr[:, a:b] for a, b in s3]
    mid_x = sw // 2; s2 = [(max(0, mid_x - icon_w), mid_x), (mid_x, min(sw, mid_x + icon_w))]; e2 = [_slot_energy(a, b) for a, b in s2]
    s1 = (max(0, mid_x - icon_w // 2), min(sw, mid_x + icon_w // 2)); e1 = _slot_energy(s1[0], s1[1])
    left_margin = _slot_energy(0, max(1, s2[0][0])) if s2[0][0] >= 3 else 0.0; right_margin = _slot_energy(min(sw - 1, s2[1][1]), sw) if (sw - s2[1][1]) >= 3 else 0.0
    if all(e >= thresh for e in e2) and max(left_margin, right_margin) < thresh:
        if min(_slot_energy(s2[0][0], s2[0][0] + icon_w // 2), _slot_energy(s2[1][1] - icon_w // 2, s2[1][1])) >= thresh * 0.85: return [strip_bgr[:, a:b] for a, b in s2]
    if e1 >= thresh: return [strip_bgr[:, s1[0]:s1[1]]]
    return [strip_bgr[:, a:b] for (a, b), e in zip(s3, e3) if e >= thresh]
class BossAvatarMatcher:
    """用 assets/templates/bosses/ 头像库结合 DeepMetric 向量与结构相似度识别圆形首领头像。"""
    def __init__(self, avatar_dir: Path = BOSS_AVATAR_DIR, metric_engine: Optional[Any] = None) -> None:
        self.avatar_dir = Path(avatar_dir); self.metric_engine = metric_engine; self._entries: List[Tuple[str, np.ndarray, np.ndarray, Optional[np.ndarray]]] = []; self._load_avatars()
    @staticmethod
    def _prep_circular(bgr: np.ndarray, size: int = 96) -> Tuple[np.ndarray, np.ndarray]:
        resized = cv2.resize(bgr[:, :, :3], (size, size), interpolation=cv2.INTER_AREA); yy, xx = np.mgrid[0:size, 0:size]; r = size * 0.44; c = (size - 1) * 0.5
        cmask = (((xx - c) ** 2 + (yy - c) ** 2) <= (r * r)).astype(np.uint8) * 255; masked_bgr = np.where(cmask[:, :, None] > 0, resized, 0)
        hist = cv2.calcHist([cv2.cvtColor(masked_bgr, cv2.COLOR_BGR2HSV)], [0, 1], cmask, [24, 16], [0, 180, 0, 256]).ravel().astype(np.float32); norm = float(np.linalg.norm(hist))
        hist /= norm if norm > 1e-6 else 1.0; return masked_bgr, hist
    def _embed(self, bgr: np.ndarray) -> Optional[np.ndarray]:
        if self.metric_engine is None: return None
        for meth in ("extract_embedding", "encode_image", "embed_crop"):
            fn = getattr(self.metric_engine, meth, None)
            try: vec = fn(bgr) if callable(fn) else None
            except Exception: vec = None
            if vec is not None: v = np.asarray(vec, dtype=np.float32).ravel(); n = float(np.linalg.norm(v)); return (v / n) if n > 1e-6 else None
        return None
    def _load_avatars(self) -> None:
        manifest_p = self.avatar_dir / "manifest.json"
        if not manifest_p.is_file(): return
        for bname, info in load_json(manifest_p).items():
            fp = self.avatar_dir / info["file"]; im = cv2.imdecode(np.fromfile(str(fp), dtype=np.uint8), cv2.IMREAD_UNCHANGED) if fp.is_file() else None
            if im is None: continue
            if im.ndim == 3 and im.shape[2] == 4: a = im[:, :, 3:4].astype(np.float32) / 255.0; bg = np.full_like(im[:, :, :3], 24, dtype=np.float32); bgr = np.clip(im[:, :, :3].astype(np.float32) * a + bg * (1.0 - a), 0, 255).astype(np.uint8)
            else: bgr = im[:, :, :3]
            mbgr, hist = self._prep_circular(bgr); self._entries.append((bname, mbgr, hist, self._embed(mbgr)))
    def match(self, crop_bgr: np.ndarray) -> Tuple[Optional[str], float]:
        if not self._entries or crop_bgr is None or crop_bgr.size == 0: return None, 0.0
        q_bgr, q_hist = self._prep_circular(crop_bgr); q_gray = cv2.cvtColor(q_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32); q_emb = self._embed(q_bgr); best_name: Optional[str] = None; best_score = -1.0
        for bname, t_bgr, t_hist, t_emb in self._entries:
            best_tm = 0.0
            for crop_r in (1.0, 0.88, 0.78):
                sz = int(round(96 * crop_r)); pad = (96 - sz) // 2; sub_t = cv2.resize(t_bgr[pad:pad + sz, pad:pad + sz], (96, 96), interpolation=cv2.INTER_AREA)
                tm_bgr = float(cv2.matchTemplate(q_bgr, sub_t, cv2.TM_CCOEFF_NORMED)[0, 0]); sub_g = cv2.cvtColor(sub_t, cv2.COLOR_BGR2GRAY).astype(np.float32)
                best_tm = max(best_tm, 0.55 * max(0.0, tm_bgr) + 0.45 * max(0.0, float(cv2.matchTemplate(q_gray, sub_g, cv2.TM_CCOEFF_NORMED)[0, 0])))
            hist_sim = float(np.dot(q_hist, t_hist)); score = (0.45 * float(np.dot(q_emb, t_emb)) + 0.35 * best_tm + 0.20 * hist_sim) if (q_emb is not None and t_emb is not None) else (0.65 * best_tm + 0.35 * hist_sim); best_name, best_score = (bname, score) if score > best_score else (best_name, best_score)
        return (None, round(max(0.0, best_score), 4)) if best_score < 0.25 else (best_name, round(best_score, 4))
class SettlementScreenshotParser:
    """结算截图批量解析引擎。"""
    def __init__(self) -> None:
        from core.perception.recognizer import LiveGameRecognizer
        self._rec = LiveGameRecognizer(); self.metric_engine = getattr(self._rec, "metric_engine", None); self.ocr_engine = getattr(self._rec, "ocr_engine", None)
        self.season_mgr = get_season_manager(); self.star_rec = StarTemplateRecognizer.get_default(); self.boss_matcher = BossAvatarMatcher(metric_engine=self.metric_engine)
    def _ocr_text(self, roi: np.ndarray) -> str:
        if self.ocr_engine is None or roi is None or roi.size == 0: return ""
        try:
            h, w = roi.shape[:2]; roi = cv2.resize(roi, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC) if min(h, w) < 120 else roi
            res = self.ocr_engine.ocr(roi); res = res[0] if (isinstance(res, tuple) and len(res) == 2 and isinstance(res[0], (list, tuple))) else res
            if isinstance(res, str): return res.strip()
            parts: List[str] = []
            for item in (res if isinstance(res, (list, tuple)) else ()):
                txt = (str(item["text"]).strip() if (isinstance(item, dict) and item.get("text")) else "") if isinstance(item, dict) else ((item[1].strip() if (len(item) >= 2 and isinstance(item[1], str)) else (item[1][0].strip() if (len(item) >= 2 and isinstance(item[1], (list, tuple)) and item[1] and isinstance(item[1][0], str)) else (item[0].strip() if (len(item) >= 1 and isinstance(item[0], str)) else ""))) if isinstance(item, (list, tuple)) else (item.strip() if isinstance(item, str) else ""))
                if txt: parts.append(txt)
            return " ".join(p for p in parts if p)
        except Exception: return ""
    def parse_image(self, image_path: Path) -> Dict[str, Any]:
        raw_img = cv2.imdecode(np.fromfile(str(image_path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if raw_img is None: raise FileNotFoundError(f"无法读取结算截图: {image_path}")
        img = _locate_settlement_panel(raw_img); left_top_txt = self._ocr_text(_crop_norm(img, (0.04, 0.04, 0.34, 0.56))); grade_roi = _crop_norm(img, (0.04, 0.14, 0.32, 0.44))
        if grade_roi.size > 0 and grade_roi.shape[0] > 140: grade_roi = cv2.resize(grade_roi, (max(32, int(round(grade_roi.shape[1] * (120.0 / float(grade_roi.shape[0]))))), 120), interpolation=cv2.INTER_AREA)
        grade_txt = self._ocr_text(grade_roi); hp_txt = self._ocr_text(_crop_norm(img, (0.78, 0.02, 0.99, 0.11))); partner_txt = self._ocr_text(_crop_norm(img, (0.36, 0.14, 0.52, 0.30)))
        m_hp = re.search(r"(\d{1,3})", hp_txt); final_hp = int(m_hp.group(1)) if m_hp else None
        result = "defeat" if ("失败" in left_top_txt or ("未完成" in left_top_txt and final_hp == 0)) else ("incomplete" if "未完成" in left_top_txt else "victory")
        mode = "超频博弈" if "超频" in left_top_txt else "标准博弈"
        grade_candidates = [m.group(1) for txt in (left_top_txt, grade_txt) for m in re.finditer(r"\b(SSS|SS|S|A|B|C)\b", txt)]
        grade = max(grade_candidates, key=len) if grade_candidates else ""; m_rank = re.search(r"(A[1-9]\s*[\u4e00-\u9fa5]+\d*)", left_top_txt); rank_text = m_rank.group(1).strip() if m_rank else ""
        partner = re.sub(r"本?局奇遇", "", partner_txt).strip()
        enemy_affixes: List[str] = [t for t in (re.sub(r"^[^\u4e00-\u9fa5A-Za-z0-9]+", "", self._ocr_text(_crop_norm(img, abox))).strip() for abox in AFFIX_ROIS) if t]
        bres = [self.boss_matcher.match(_crop_norm(img, b)) for b in BOSS_CIRCLE_ROIS]; match_bosses: List[Optional[str]] = [r[0] for r in bres]; boss_scores: List[float] = [r[1] for r in bres]
        cards = [(r, c, _crop_norm(img, (LINEUP_COL_X0 + c * LINEUP_COL_STEP, cy1, LINEUP_COL_X0 + c * LINEUP_COL_STEP + LINEUP_CARD_W, cy2)), _crop_norm(img, (LINEUP_COL_X0 + c * LINEUP_COL_STEP, iy1, LINEUP_COL_X0 + c * LINEUP_COL_STEP + LINEUP_CARD_W, iy2))) for r, (cy1, cy2, iy1, iy2) in enumerate(LINEUP_ROWS) for c in range(9)]
        kept = [x for x in cards if _is_non_empty_card(x[2])]; card_crops: List[np.ndarray] = [x[2] for x in kept]; card_meta: List[Tuple[int, int, np.ndarray]] = [(x[0], x[1], x[3]) for x in kept]
        role_matches = self.metric_engine.query_batch(card_crops, categories=["characters"] * len(card_crops), top_k=3, min_similarity=0.30, multiscale=True, aggregate_canonical=True) if (card_crops and self.metric_engine is not None) else []; all_item_crops: List[np.ndarray] = []; item_owner_slices: List[Tuple[int, int]] = []
        for _, _, strip in card_meta:
            st_i = len(all_item_crops); all_item_crops.extend(_extract_item_crops_under_card(strip)); item_owner_slices.append((st_i, len(all_item_crops)))
        item_matches = self.metric_engine.query_batch(all_item_crops, categories=["items"] * len(all_item_crops), top_k=2, min_similarity=0.35, multiscale=True, aggregate_canonical=True) if (all_item_crops and self.metric_engine is not None) else []; lineup: List[Dict[str, Any]] = []
        for idx, card in enumerate(card_crops):
            q_res = role_matches[idx] if idx < len(role_matches) else []; role_name = ""; role_sim = 0.0
            if q_res:
                raw_n = str(q_res[0].get("canonical_name") or q_res[0].get("name") or ""); role_sim = round(float(q_res[0].get("similarity", 0.0)), 4); role_name = (self.season_mgr.resolve_character_name(raw_n) or raw_n) if role_sim >= 0.52 else "未知/召唤物"
            st_i, ed_i = item_owner_slices[idx]; star_est = self.star_rec.estimate_from_slot_crop(cv2.resize(card, (138, 166), interpolation=cv2.INTER_CUBIC))
            equips = [n for n in (self.season_mgr.resolve_equipment_name(str(iq[0].get("canonical_name") or iq[0].get("name") or "")) or str(iq[0].get("canonical_name") or iq[0].get("name") or "") for iq in item_matches[st_i:ed_i] if iq) if n and n.lower() != "empty"]
            lineup.append({"role": role_name, "role_sim": role_sim, "star": int(star_est.star), "star_conf": float(star_est.confidence), "is_trial": _detect_trial_badge(card), "row_badge": _detect_row_badge(card), "equipments": equips})
        return {"source_image": image_path.name, "result": result, "grade": grade, "mode": mode, "rank_text": rank_text, "final_hp": final_hp, "partner": partner, "enemy_affixes": enemy_affixes, "match_bosses": match_bosses, "boss_match_scores": boss_scores, "lineup": lineup}
def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="批量解析货币战争对局结算截图为结构化 JSONL")
    p.add_argument("inputs", nargs="+", help="结算截图文件或文件夹路径"); p.add_argument("--out", type=str, default=str(DEFAULT_OUT_JSONL), help="输出 JSONL 路径")
    args = p.parse_args(argv); images: List[Path] = []
    for raw in args.inputs:
        pt = Path(raw); images.extend(sorted(p for ext in ("*.png", "*.jpg", "*.jpeg", "*.webp") for p in pt.glob(ext)) if pt.is_dir() else ([pt] if pt.is_file() else []))
    if not images: print("ERROR: 未找到任何结算截图"); return 1
    parser = SettlementScreenshotParser(); out_p = Path(args.out); out_p.parent.mkdir(parents=True, exist_ok=True); records = []
    for img_p in images: rec = parser.parse_image(img_p); records.append(rec); print(json.dumps(rec, ensure_ascii=False, indent=2))
    with out_p.open("w", encoding="utf-8") as f:
        for rec in records: f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[Done] 已解析 {len(records)} 张结算截图 -> {out_p}")
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
