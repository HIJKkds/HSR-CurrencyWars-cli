# -*- coding: utf-8 -*-
"""装备图鉴右侧详情框被动采集与解析（图标 / 装备名 / 推荐角色）。"""
from __future__ import annotations
import argparse, base64, datetime, html as html_lib, json, pathlib, re, sys, time
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from tools._common import CAPTURES_DIR, DATA_DIR, PROJECT_ROOT, build_headers, ensure_paths, get_logger, http_get_bytes, imread_bgra, imwrite_unicode, load_json, save_json, write_text
ensure_paths()
import cv2, numpy as np
WORKSPACE_ROOT = PROJECT_ROOT.parent; YOLO_DIR = WORKSPACE_ROOT / "YOLO"
DEFAULT_RAW_DIR = CAPTURES_DIR / "codex_equipment_raw"; DEFAULT_GALLERY_DIR = CAPTURES_DIR / "codex_gallery"
DEFAULT_OUT_JSON = DATA_DIR / "equipment_codex_official.json"; DEFAULT_OUT_HTML = CAPTURES_DIR / "codex_equipment_review.html"
RIGHT_PANEL_ROI = (0.715, 0.10, 0.992, 0.965)
logger = get_logger("CodexEquipmentHarvester")
def _safe_filename(name): clean = re.sub(r'[\\/:*?"<>|\s]+', "_", str(name or "").strip()).strip("_"); return clean or "unnamed"
def _imread_unicode(path):
    try: return imread_bgra(path)
    except Exception: return None
def _full_bwiki_url(url): return f"{m.group(1)}/{m.group(2)}" if (m := re.match(r"^(https?://[^/]+/images/sr)/thumb/([^/]+/[^/]+/[^/]+)/[^/]+$", url)) else url
def ensure_character_gallery(gallery_dir=DEFAULT_GALLERY_DIR, force=False):
    chars_dir = gallery_dir / "characters_rgba"; chars_dir.mkdir(parents=True, exist_ok=True); bw_file = DATA_DIR / "bwiki_characters_s2.json"
    if not bw_file.exists(): logger.warning("未找到角色清单文件: %s", bw_file); return chars_dir
    bw_chars = load_json(bw_file, [])
    def _dl_char(entry):
        name = str(entry.get("name") or "").strip(); url = str(entry.get("icon") or "").strip()
        if not name or not url: return (name, False)
        dst = chars_dir / f"{_safe_filename(name)}.png"
        if not force and dst.exists() and dst.stat().st_size > 500: return (name, True)
        for cand in (_full_bwiki_url(url), url):
            try:
                raw = http_get_bytes(cand, timeout=12, retries=1, headers=build_headers(referer="https://wiki.biligame.com/")); arr = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
                if arr is not None and arr.size > 0: dst.write_bytes(raw); return (name, True)
            except Exception: continue
        return (name, False)
    need_chars = [e for e in bw_chars if force or not (chars_dir / f"{_safe_filename(str(e.get('name') or ''))}.png").exists()]
    if need_chars:
        logger.info("正在拉取 %d 位 S2 角色官方透明原画至 %s ...", len(need_chars), chars_dir)
        with ThreadPoolExecutor(max_workers=8) as ex: res = list(ex.map(_dl_char, need_chars))
        logger.info("角色原画拉取完成: %d/%d 成功", sum(1 for _, ok in res if ok), len(need_chars))
    return chars_dir
class AlphaMaskedMatcher:
    def __init__(self, template_size=64, circle_ratio=0.42): self.template_size = int(template_size); self.circle_ratio = float(circle_ratio); self.templates = []; self._comp_imgs = []; self._dino_engine = None; self._dino_names = []; self._dino_feats = None
    def add_template_array(self, name, arr):
        if arr is None or arr.size == 0: return False
        t_sz = self.template_size; resized = cv2.resize(arr, (t_sz, t_sz), interpolation=cv2.INTER_AREA); comp = resized
        if resized.ndim == 3 and resized.shape[2] == 4: bgr = resized[:, :, :3].astype(np.float32); alpha = resized[:, :, 3]; a_f = (alpha.astype(np.float32) / 255.0)[:, :, None]; comp = (bgr * a_f + 56.0 * (1.0 - a_f)).astype(np.uint8)
        else: bgr = (resized[:, :, :3] if resized.ndim == 3 else cv2.cvtColor(resized, cv2.COLOR_GRAY2BGR)).astype(np.float32); alpha = np.full((t_sz, t_sz), 255, dtype=np.uint8); comp = bgr.astype(np.uint8)
        yy, xx = np.ogrid[:t_sz, :t_sz]; base_mask = ((xx - (t_sz - 1) / 2.0) ** 2 + (yy - (t_sz - 1) / 2.0) ** 2) <= (t_sz * self.circle_ratio) ** 2
        fg = (alpha > 170) & base_mask; fg = fg if int(fg.sum()) >= 50 else base_mask
        pix = bgr[fg]; pix_z = pix - pix.mean(axis=0, keepdims=True); norm = float(np.linalg.norm(pix_z))
        if norm < 1e-6: return False
        self.templates = [t for t in self.templates if t[0] != name]; self.templates.append((name, fg, pix_z / norm)); self._comp_imgs = [c for c in self._comp_imgs if c[0] != name]; self._comp_imgs.append((name, comp)); self._dino_feats = None; return True
    def load_directory(self, folder, name_map=None):
        if not folder.exists(): return 0
        return sum(1 for p in sorted(folder.glob("*.png")) if (arr := _imread_unicode(p)) is not None and self.add_template_array((name_map or {}).get(p.stem, p.stem), arr))
    def _ensure_dino(self):
        if self._dino_feats is not None: return True
        if not self._comp_imgs: return False
        try:
            from deep_metric.metric_engine import DeepMetricEngine
            self._dino_engine = self._dino_engine or DeepMetricEngine(); self._dino_names = [n for n, _ in self._comp_imgs]; self._dino_feats = self._dino_engine.extract_features_batch([im for _, im in self._comp_imgs]); return True
        except Exception as exc: logger.warning("DINOv2 语义兜底不可用，仅使用 Alpha-NCC: %s", exc); return False
    def match(self, crop_bgr, trims=(0.03, 0.06, 0.09), shifts=(-2, 0, 2), top_k=3, dino_fallback_thresh=0.74):
        if crop_bgr is None or crop_bgr.size == 0 or not self.templates: return []
        if crop_bgr.ndim == 2: crop_bgr = cv2.cvtColor(crop_bgr, cv2.COLOR_GRAY2BGR)
        elif crop_bgr.shape[2] == 4: crop_bgr = crop_bgr[:, :, :3]
        t_sz = self.template_size; ch, cw = crop_bgr.shape[:2]; best_ncc = {}
        for trim in trims:
            ty, tx = int(round(ch * trim)), int(round(cw * trim)); sub = crop_bgr[ty:ch - ty, tx:cw - tx] if (ch - 2 * ty > 8 and cw - 2 * tx > 8) else crop_bgr
            q = cv2.resize(sub, (t_sz, t_sz), interpolation=cv2.INTER_AREA).astype(np.float32)
            for dy, dx in ((dy, dx) for dy in shifts for dx in shifts):
                shifted = q if (dx == 0 and dy == 0) else cv2.warpAffine(q, np.float32([[1, 0, dx], [0, 1, dy]]), (t_sz, t_sz), borderMode=cv2.BORDER_REPLICATE)
                for name, fg, t_unit in self.templates:
                    qp = shifted[fg]; qp_z = qp - qp.mean(axis=0, keepdims=True); qn = float(np.linalg.norm(qp_z))
                    if qn >= 1e-6: sc = float(np.sum((qp_z / qn) * t_unit)); best_ncc[name] = sc if sc > best_ncc.get(name, -1.0) else best_ncc.get(name, -1.0)
        ranked = sorted(best_ncc.items(), key=lambda x: -x[1])
        if ranked and ranked[0][1] >= dino_fallback_thresh: return [(n, round(s, 4)) for n, s in ranked[:top_k]]
        if self._ensure_dino() and self._dino_engine is not None and self._dino_feats is not None:
            m_y, m_x = int(round(ch * 0.14)), int(round(cw * 0.14)); q_inner = crop_bgr[m_y:ch - m_y, m_x:cw - m_x] if (ch - 2 * m_y > 8 and cw - 2 * m_x > 8) else crop_bgr
            dino_sims = np.dot(self._dino_feats, self._dino_engine.extract_feature(q_inner))
            fused = {name: 0.55 * max(0.0, best_ncc.get(name, 0.0)) + 0.45 * max(0.0, float(dino_sims[idx])) for idx, name in enumerate(self._dino_names)}
            return [(n, round(s, 4)) for n, s in sorted(fused.items(), key=lambda x: -x[1])[:top_k]]
        return [(n, round(s, 4)) for n, s in ranked[:top_k]]
def crop_right_panel(frame, roi=RIGHT_PANEL_ROI):
    return frame[max(0, int(round(frame.shape[0] * roi[1]))):min(frame.shape[0], int(round(frame.shape[0] * roi[3]))), max(0, int(round(frame.shape[1] * roi[0]))):min(frame.shape[1], int(round(frame.shape[1] * roi[2])))].copy()
def _tight_title_crop(panel):
    ph, pw = panel.shape[:2]; band = panel[int(round(ph * 0.036)):int(round(ph * 0.084)), int(round(pw * 0.255)):int(round(pw * 0.95))]
    if band.size == 0: return band
    bright_cols = np.where(cv2.cvtColor(band, cv2.COLOR_BGR2GRAY).max(axis=0) > 150)[0]; pad = max(6, int(round(band.shape[0] * 0.22)))
    return band[:, max(0, int(bright_cols[0]) - pad):min(band.shape[1], int(bright_cols[-1]) + pad)] if bright_cols.size >= 8 else band
def _crop_title_strip(panel):
    ph, pw = panel.shape[:2]; return panel[int(round(ph * 0.02)):int(round(ph * 0.115)), int(round(pw * 0.22)):int(round(pw * 0.96))]
def _normalize_ocr_lines(dets, offset_x=0, offset_y=0):
    lines = []
    for d in dets or ():
        if (txt := str(d.get("text") or "").strip()) and (bx := d.get("box") or d.get("bbox")) and len(bx) >= 4: lines.append({"text": txt, "conf": round(float(d.get("conf", d.get("score", 0.0))), 4), "box": [int(bx[0]) + offset_x, int(bx[1]) + offset_y, int(bx[2]) + offset_x, int(bx[3]) + offset_y]})
    lines.sort(key=lambda r: (r["box"][1], r["box"][0])); return lines
def _detect_avatar_circles_in_band(panel, band_y0, band_y1):
    ph, pw = panel.shape[:2]; y0 = max(0, min(ph - 1, band_y0)); y1 = max(y0, min(ph, band_y1))
    if y1 - y0 < 16: return []
    min_d = max(14, int(round(pw * 0.075))); max_d = max(min_d + 4, int(round(pw * 0.125))); exp_r = pw * 0.047; band = panel[y0:y1, :]; bh = band.shape[0]; strip = max(2, min(6, bh // 6))
    bg_med = np.median(np.vstack([band[:strip, :].reshape(-1, 3), band[-strip:, :].reshape(-1, 3)]), axis=0); diff = np.linalg.norm(band.astype(np.float32) - bg_med.astype(np.float32), axis=2); diff_clean = diff.copy()
    for dr in np.where((diff_clean > 18.0).mean(axis=1) > 0.55)[0]: diff_clean[max(0, int(dr) - 2):min(bh, int(dr) + 3), :] = 0.0
    boxes = []
    for thresh in (30.0, 24.0):
        k = max(3, int(round(pw * 0.007)) | 1); kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)); mask = cv2.morphologyEx(cv2.morphologyEx((diff_clean > thresh).astype(np.uint8) * 255, cv2.MORPH_OPEN, kernel), cv2.MORPH_CLOSE, kernel); cand = []
        for cnt in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            x, y, w, h = cv2.boundingRect(cnt)
            if min_d <= w <= max_d and min_d <= h <= max_d and 0.85 <= (w / max(1, h)) <= 1.18: cand.append((x, y0 + y, x + w, y0 + y + h))
        if len(cand) >= len(boxes): boxes = cand
    circles = cv2.HoughCircles(cv2.GaussianBlur(cv2.cvtColor(band, cv2.COLOR_BGR2GRAY), (5, 5), 1.2), cv2.HOUGH_GRADIENT, dp=1.2, minDist=max(14, int(round(pw * 0.095))), param1=75, param2=24, minRadius=max(7, int(round(exp_r * 0.80))), maxRadius=max(10, int(round(exp_r * 1.18))))
    for cx, cy, cr in (np.round(circles[0]).astype(int) if circles is not None else []):
        bx0, by0, bx1, by1 = max(0, int(cx - cr)), max(0, int(cy - cr)), min(pw, int(cx + cr)), min(bh, int(cy + cr))
        if (bx1 - bx0) < min_d or (by1 - by0) < min_d or float(np.mean(diff[by0:by1, bx0:bx1])) < 22.0: continue
        if not any(abs(cx - 0.5 * (eb[0] + eb[2])) < exp_r * 1.3 and abs((y0 + cy) - 0.5 * (eb[1] + eb[3])) < exp_r * 1.3 for eb in boxes): boxes.append((bx0, y0 + by0, bx1, y0 + by1))
    if boxes:
        avg_h = max(12.0, float(np.median([b[3] - b[1] for b in boxes]))); boxes.sort(key=lambda b: (int(round((b[1] + b[3]) * 0.5 / (avg_h * 0.8))), b[0]))
    return boxes
def _extract_header_icon(panel):
    ph, pw = panel.shape[:2]; x0, x1 = int(round(pw * 0.038)), int(round(pw * 0.245)); side = max(16, x1 - x0); y0 = int(round(ph * 0.034)); y1 = min(ph, y0 + side); return panel[y0:y1, x0:x1].copy() if (y1 > y0 and x1 > x0) else None
def _load_known_equipment_names():
    names = []; seen = set()
    for fname in ("sr_wiki_equipment_8195.json", "equipment.json"):
        if not (p := DATA_DIR / fname).exists(): continue
        raw = load_json(p, None); items = raw.get("equipment", []) if isinstance(raw, dict) else (raw or [])
        for it in items:
            if (n := str(it["name"]).strip() if isinstance(it, dict) and it.get("name") else "") and n not in seen: seen.add(n); names.append(n)
    return names
class CodexEquipmentParser:
    def __init__(self, gallery_dir=DEFAULT_GALLERY_DIR):
        from rapid_ocr.ocr_engine import RapidOCREngine
        self.gallery_dir = gallery_dir; self.ocr = RapidOCREngine(); self.known_equipment_names = _load_known_equipment_names(); chars_dir = ensure_character_gallery(gallery_dir, force=False)
        canon_char_alias = {"开拓者·欢愉": "开拓者", "三月七·巡猎": "三月七"}; char_name_map = {}; bw_file = DATA_DIR / "bwiki_characters_s2.json"
        if bw_file.exists():
            for entry in load_json(bw_file, []):
                if nm := str(entry.get("name") or "").strip(): canon_nm = canon_char_alias.get(nm, nm); char_name_map[_safe_filename(nm)] = canon_nm; char_name_map[_safe_filename(canon_nm)] = canon_nm
        self.char_matcher = AlphaMaskedMatcher(template_size=64, circle_ratio=0.42); logger.info("图鉴解析器就绪: 角色透明模板=%d", self.char_matcher.load_directory(chars_dir, name_map=char_name_map))
    def _fuzzy_fix_equipment_name(self, raw_title):
        clean = re.sub(r"[-•・—]+(?=特权)", "·", re.sub(r"[：:，,。\.!\?\s]+$", "", str(raw_title or "").strip()).rstrip("·•-"))
        if not clean or clean in self.known_equipment_names: return clean
        sub_hits = [c for c in self.known_equipment_names if len(clean) >= 3 and clean in c and abs(len(c) - len(clean)) == 1 and ("·" in c) == ("·" in clean)]
        if len(sub_hits) == 1: return sub_hits[0]
        best_name = clean; best_ratio = 0.0; s1 = set(clean)
        for cand in self.known_equipment_names:
            if ("·" in cand) == ("·" in clean) and abs(len(cand) - len(clean)) <= 1: ratio = (2.0 * len(s1 & set(cand))) / max(1, len(clean) + len(cand)); best_ratio, best_name = (ratio, cand) if ratio > best_ratio else (best_ratio, best_name)
        return best_name if best_ratio >= 0.78 else clean
    def extract_title_fast(self, panel_bgr):
        t0 = time.perf_counter(); raw_fast, conf_fast = self.ocr.recognize_roi(_tight_title_crop(panel_bgr), box=None, skip_detection=True, use_cache=False)
        raw_fast = re.sub(r"[：:，,。\.!\?\s]+$", "", str(raw_fast or "").strip()).rstrip("·•")
        if raw_fast and len(raw_fast) >= 2 and float(conf_fast) >= 0.75: return self._fuzzy_fix_equipment_name(raw_fast), raw_fast, (time.perf_counter() - t0) * 1000.0
        strip = _crop_title_strip(panel_bgr)
        if strip is None or strip.size == 0: return "", "", (time.perf_counter() - t0) * 1000.0
        sh, sw = strip.shape[:2]; strip = cv2.resize(strip, (max(16, int(round(sw * (96.0 / float(sh))))), 96), interpolation=cv2.INTER_AREA) if sh > 96 else strip
        lines = _normalize_ocr_lines(self.ocr.detect_and_recognize(strip)[0])
        if not lines: return "", "", (time.perf_counter() - t0) * 1000.0
        raw_title = lines[1]["text"] if (len(lines[0]["text"]) < 2 and len(lines) > 1) else lines[0]["text"]
        return self._fuzzy_fix_equipment_name(raw_title), raw_title, (time.perf_counter() - t0) * 1000.0
    def parse_panel(self, panel_bgr, source_file="", crop_out_dir=None):
        ph, pw = panel_bgr.shape[:2]; title, raw_title, title_ms = self.extract_title_fast(panel_bgr); icon_rel_path = ""; header_icon = _extract_header_icon(panel_bgr)
        if header_icon is not None and crop_out_dir is not None and title:
            icon_file = crop_out_dir / "icons" / f"{_safe_filename(title)}.png"
            if imwrite_unicode(icon_file, header_icon): icon_rel_path = str(icon_file.relative_to(CAPTURES_DIR)).replace("\\", "/")
        sec_y0, sec_y1 = int(round(ph * 0.45)), int(round(ph * 0.98)); sec_roi = panel_bgr[sec_y0:sec_y1, 0:int(round(pw * 0.45))]; sh, sw = sec_roi.shape[:2]
        sec_scale = 320.0 / float(sh) if sh > 320 else 1.0; sec_small = cv2.resize(sec_roi, (max(16, int(round(sw * sec_scale))), 320), interpolation=cv2.INTER_AREA) if sec_scale < 1.0 else sec_roi
        sec_dets, sec_ms = self.ocr.detect_and_recognize(sec_small); sec_lines = _normalize_ocr_lines(sec_dets); inv = 1.0 / sec_scale if sec_scale < 1.0 else 1.0
        for ln in sec_lines: ln["box"] = [int(round(ln["box"][0] * inv)), int(round(ln["box"][1] * inv)) + sec_y0, int(round(ln["box"][2] * inv)), int(round(ln["box"][3] * inv)) + sec_y0]
        ocr_ms = title_ms + float(sec_ms); char_anchor = None; next_section_y1 = None; rec_chars = []; rec_chars_detail = []
        for ln in sec_lines:
            if "适配角色" in ln["text"] and char_anchor is None: char_anchor = ln
            elif char_anchor is not None and ln["box"][1] > char_anchor["box"][3] + ph * 0.04 and next_section_y1 is None: next_section_y1 = ln["box"][1]
        if char_anchor is not None:
            band_y0 = int(char_anchor["box"][3] + ph * 0.006); band_y1 = int(next_section_y1 - ph * 0.008) if next_section_y1 is not None else int(min(ph, char_anchor["box"][3] + ph * 0.28))
            for idx, bx in enumerate(_detect_avatar_circles_in_band(panel_bgr, band_y0=band_y0, band_y1=band_y1)):
                crop = panel_bgr[bx[1]:bx[3], bx[0]:bx[2]]; matches = self.char_matcher.match(crop, top_k=3); top1_name, top1_score = matches[0] if matches else ("UNKNOWN", 0.0); top2_name, top2_score = matches[1] if len(matches) > 1 else ("", 0.0)
                margin = round(top1_score - top2_score, 4); crop_rel = ""
                if crop_out_dir is not None and title:
                    cf = crop_out_dir / "avatars" / f"{_safe_filename(title)}_{idx:02d}_{_safe_filename(top1_name)}.png"
                    if imwrite_unicode(cf, crop): crop_rel = str(cf.relative_to(CAPTURES_DIR)).replace("\\", "/")
                if top1_name != "UNKNOWN": rec_chars.append(top1_name)
                rec_chars_detail.append({"index": idx, "name": top1_name, "score": top1_score, "margin": margin, "top2": [top2_name, top2_score], "low_confidence": (top1_score < 0.72) or (margin < 0.08), "crop": crop_rel})
        return {"name": title, "raw_title": raw_title, "icon_crop": icon_rel_path, "recommended_characters": rec_chars, "recommended_characters_detail": rec_chars_detail, "source_file": source_file, "ocr_ms": round(float(ocr_ms), 1)}
def build_codex_dataset(raw_dir=DEFAULT_RAW_DIR, gallery_dir=DEFAULT_GALLERY_DIR, out_json=DEFAULT_OUT_JSON, out_html=DEFAULT_OUT_HTML):
    parser = CodexEquipmentParser(gallery_dir=gallery_dir); pngs = sorted(p for p in raw_dir.glob("*.png") if p.is_file())
    if not pngs: logger.warning("目录中暂无待解析的详情框截图: %s", raw_dir); return {"total_count": 0, "items": {}, "by_character": {}}
    logger.info("正在解析 %d 张右侧详情框截图...", len(pngs)); items_by_name = {}
    for p in pngs:
        if (img := _imread_unicode(p)) is None: continue
        bgr = img[:, :, :3] if (img.ndim == 3 and img.shape[2] == 4) else img; rec = parser.parse_panel(bgr, source_file=p.name, crop_out_dir=raw_dir); key = parser._fuzzy_fix_equipment_name(rec["name"] or p.stem); rec["name"] = key
        prev = items_by_name.get(key); items_by_name[key] = rec if prev is None or len(rec["recommended_characters"]) >= len(prev["recommended_characters"]) else prev
    by_character = {}
    for eq_name, rec in sorted(items_by_name.items()):
        for ch in rec.get("recommended_characters", []):
            lst = by_character.setdefault(ch, []); lst.append(eq_name) if eq_name not in lst else None
    low_conf_items = [eq_name for eq_name, rec in items_by_name.items() if any(c.get("low_confidence") for c in rec.get("recommended_characters_detail", []))]
    dataset = {"schema_version": "1.1", "source": "in_game_equipment_codex_visual_capture", "updated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(), "total_count": len(items_by_name), "low_confidence_count": len(low_conf_items), "low_confidence_items": low_conf_items, "items": items_by_name, "by_character": dict(sorted(by_character.items()))}
    save_json(out_json, dataset, indent=2); logger.info("已导出结构化图鉴 JSON: %s (共 %d 件装备, 低置信度 %d 件)", out_json, len(items_by_name), len(low_conf_items))
    _export_review_html(dataset, out_html=out_html); logger.info("已生成可视化校对页: %s", out_html); return dataset
def _img_to_data_uri(path, max_w=128):
    if (img := _imread_unicode(path)) is None: return ""
    img = img[:, :, :3] if (img.ndim == 3 and img.shape[2] == 4) else img; h, w = img.shape[:2]
    if w > max_w: img = cv2.resize(img, (max_w, max(1, int(round(h * (max_w / float(w)))))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".png", img); return f"data:image/png;base64,{base64.b64encode(bytes(buf)).decode('ascii')}" if ok else ""
_REVIEW_CSS = 'body { font-family: "Microsoft YaHei", sans-serif; background: #161829; color: #e8ecf8; margin: 24px; } h1 { margin: 0 0 8px; font-size: 20px; } .summary { color: #9aa6c9; margin-bottom: 16px; font-size: 13px; } table { width: 100%; border-collapse: collapse; background: #1e2138; border-radius: 8px; overflow: hidden; } th, td { border-bottom: 1px solid #2e3354; padding: 10px 14px; text-align: left; vertical-align: middle; font-size: 13px; } th { background: #262b47; color: #c7d2f0; } .eq-icon { width: 52px; height: 52px; border-radius: 6px; object-fit: contain; background: #121423; } .chip { display: inline-flex; align-items: center; gap: 5px; padding: 3px 8px; margin: 2px; border-radius: 16px; font-size: 12px; } .chip img { width: 24px; height: 24px; border-radius: 50%; object-fit: cover; } .chip.ok { background: #25383c; border: 1px solid #3c7d6e; } .chip.warn { background: #4a3520; border: 1px solid #d49635; color: #ffd98a; } .muted { color: #6e7799; }'
def _export_review_html(dataset, out_html):
    rows_html = []
    for eq_name, rec in sorted(dataset.get("items", {}).items()):
        icon_uri = _img_to_data_uri(CAPTURES_DIR / rec["icon_crop"], max_w=72) if rec.get("icon_crop") else ""; av_chips = []
        for av in rec.get("recommended_characters_detail", []):
            uri = _img_to_data_uri(CAPTURES_DIR / av["crop"], max_w=48) if av.get("crop") else ""; tip = html_lib.escape(f"score={av['score']} margin={av['margin']} top2={av['top2']}"); cls = "chip warn" if av.get("low_confidence") else "chip ok"
            av_chips.append(f'<span class="{cls}" title="{tip}">' + (f'<img src="{uri}" />' if uri else "") + f'{html_lib.escape(av["name"])} <small>{av["score"]:.2f}</small></span>')
        rows_html.append('<tr><td>' + (f'<img class="eq-icon" src="{icon_uri}"/>' if icon_uri else '<span class="muted">无</span>') + '</td><td><b>' + html_lib.escape(eq_name) + '</b></td><td>' + ("".join(av_chips) or '<span class="muted">无推荐角色</span>') + '</td></tr>')
    page = ('<!doctype html>\n<html lang="zh-CN">\n<head>\n<meta charset="utf-8"/>\n<title>装备图鉴采集校对报告 (' + str(dataset["total_count"]) + ' 件)</title>\n<style>\n' + _REVIEW_CSS + '\n</style>\n</head>\n<body>\n  <h1>装备图鉴采集校对报告（图标 / 装备名 / 推荐角色）</h1>\n  <div class="summary">已采集装备: <b>' + str(dataset["total_count"]) + '</b> 件 ｜ 需重点复核（低置信度）: <b>' + str(dataset["low_confidence_count"]) + '</b> 件 ｜ 覆盖适配角色: <b>' + str(len(dataset.get("by_character", {}))) + '</b> 位 ｜ 更新时间: ' + html_lib.escape(dataset["updated_at"]) + '</div>\n  <table>\n    <thead><tr><th style="width:72px">装备图标</th><th style="width:180px">装备名</th><th>官方推荐角色</th></tr></thead>\n    <tbody>' + ''.join(rows_html) + '</tbody>\n  </table>\n</body>\n</html>\n')
    write_text(out_html, page)
def _capture_live_frame():
    from core.infra.capture import get_shared_capture; cap = get_shared_capture(); frame = cap.capture_single_frame() if hasattr(cap, "capture_single_frame") else None
    if frame is not None: return frame
    started = not getattr(cap, "is_running", False); cap.start() if started else None
    try: return cap.get_latest_frame(timeout=2.0)
    finally: cap.stop() if started else None
def run_once(raw_dir, gallery_dir, out_json, out_html):
    if (frame := _capture_live_frame()) is None: logger.error("未能捕获到《崩坏：星穹铁道》窗口，请确认游戏已打开且未最小化。"); return 1
    panel = crop_right_panel(frame); parser = CodexEquipmentParser(gallery_dir=gallery_dir); rec = parser.parse_panel(panel, source_file="live_once", crop_out_dir=raw_dir)
    ts = datetime.datetime.now().strftime("%H%M%S"); title = rec["name"] or f"panel_{ts}"; saved_path = raw_dir / f"{_safe_filename(title)}.png"; imwrite_unicode(saved_path, panel)
    logger.info("已保存右侧详情框截图: %s", saved_path); print(json.dumps(rec, ensure_ascii=False, indent=2))
    build_codex_dataset(raw_dir=raw_dir, gallery_dir=gallery_dir, out_json=out_json, out_html=out_html); return 0
def run_watch(raw_dir, gallery_dir, out_json, out_html, poll_interval_s=0.12, overwrite=False):
    raw_dir.mkdir(parents=True, exist_ok=True); parser = CodexEquipmentParser(gallery_dir=gallery_dir); captured_names = set()
    if not overwrite:
        captured_names.update(p.stem for p in raw_dir.glob("*.png") if p.is_file())
        if out_json.exists():
            for eq_name in (load_json(out_json, {}).get("items") or {}).keys(): captured_names.add(str(eq_name)); captured_names.add(_safe_filename(str(eq_name)))
    for msg in ("=" * 68, "已启动【OCR 快速判重被动监听模式】（仅采集右侧详情框，已预加载 %d 件历史装备）" % len(captured_names), "请在游戏内「装备图鉴」快速逐个点击装备；采集完成后按 Ctrl+C 自动批量解析导出。", "=" * 68): logger.info(msg)
    pending_title = ""; pending_hits = 0; new_count = 0
    try:
        while True:
            frame = _capture_live_frame()
            if frame is None: time.sleep(max(0.4, poll_interval_s)); continue
            panel = crop_right_panel(frame); title, _raw, title_ms = parser.extract_title_fast(panel)
            if not title: pending_title = ""; pending_hits = 0; time.sleep(poll_interval_s); continue
            safe_title = _safe_filename(title)
            if title in captured_names or safe_title in captured_names: pending_title = ""; pending_hits = 0; time.sleep(poll_interval_s); continue
            pending_title, pending_hits = (pending_title, pending_hits + 1) if title == pending_title else (title, 1)
            if pending_hits >= 2:
                imwrite_unicode(raw_dir / f"{safe_title}.png", panel); captured_names.add(title); captured_names.add(safe_title); new_count += 1; pending_title = ""; pending_hits = 0
                logger.info("[+%03d | 总%03d] 已抓取: %s (标题OCR %.0fms)", new_count, len([p for p in raw_dir.glob("*.png") if p.is_file()]), title, title_ms)
            time.sleep(poll_interval_s)
    except KeyboardInterrupt: logger.info("\n收到 Ctrl+C（本次新抓取 %d 件），正在离线批量解析并导出 JSON + HTML 校对页...", new_count)
    build_codex_dataset(raw_dir=raw_dir, gallery_dir=gallery_dir, out_json=out_json, out_html=out_html); return 0
def main():
    ap = argparse.ArgumentParser(description="合规装备图鉴右侧详情框采集器（仅提取图标/装备名/推荐角色）"); mode = ap.add_mutually_exclusive_group()
    for flag, hlp in (("--init-gallery", "仅拉取/刷新 61 位 S2 角色透明原画模板库"), ("--once", "单次捕获并解析当前游戏窗口右侧详情框"), ("--watch", "被动监听采集模式（默认，按 Ctrl+C 结束导出）"), ("--parse-only", "仅离线解析 raw-dir 内已有右侧详情框截图")): mode.add_argument(flag, action="store_true", help=hlp)
    for flag, dest, default, hlp in (("--raw-dir", "raw_dir", DEFAULT_RAW_DIR, "右侧详情框原始截图目录"), ("--gallery-dir", "gallery_dir", DEFAULT_GALLERY_DIR, "角色透明模板缓存目录"), ("--out-json", "out_json", DEFAULT_OUT_JSON, "导出结构化 JSON 路径"), ("--out-html", "out_html", DEFAULT_OUT_HTML, "导出可视化 HTML 校对页路径")): ap.add_argument(flag, dest=dest, type=pathlib.Path, default=default, help=hlp)
    for flag, hlp in (("--force-gallery", "强制重新拉取角色模板"), ("--overwrite", "监听模式下不跳过 raw-dir 中已存在的同名装备")): ap.add_argument(flag, action="store_true", help=hlp)
    args = ap.parse_args()
    if args.init_gallery: ensure_character_gallery(args.gallery_dir, force=args.force_gallery); return 0
    if args.once: return run_once(args.raw_dir, args.gallery_dir, args.out_json, args.out_html)
    if args.parse_only: build_codex_dataset(args.raw_dir, args.gallery_dir, args.out_json, args.out_html); return 0
    return run_watch(args.raw_dir, args.gallery_dir, args.out_json, args.out_html, overwrite=args.overwrite)
if __name__ == "__main__": raise SystemExit(main())
