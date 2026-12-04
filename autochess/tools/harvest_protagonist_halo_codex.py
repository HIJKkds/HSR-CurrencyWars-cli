# -*- coding: utf-8 -*-
"""tools/harvest_protagonist_halo_codex.py - 游戏内《主角光环图鉴》适配角色自动采集脚本。"""
from __future__ import annotations
import argparse, contextlib, ctypes, datetime, difflib, json, os, re, shutil, sys, time, pathlib
from pathlib import Path; from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from tools._common import ensure_paths, imread_unicode as _imread_unicode, imwrite_unicode as _imwrite_unicode, load_json, save_json
ensure_paths()
import cv2, numpy as np
from core.infra.action import ActionExecutor, ClickMode, EmergencyAbortException, _mouse_input, MOUSEEVENTF_MOVE, MOUSEEVENTF_ABSOLUTE, MOUSEEVENTF_VIRTUALDESK; from core.infra.atomic_io import atomic_write_json
from core.infra.capture import get_shared_capture; from core.infra.config import get_gallery_dir
from core.infra.elevation import is_admin; from core.infra.geometry import CoordinateTransformer
from deep_metric.metric_engine import DeepMetricEngine; from rapid_ocr.ocr_engine import RapidOCREngine
GRID_COL_RX = (0.077, 0.168, 0.258, 0.349, 0.439, 0.530, 0.620); GRID_ROW_RY = (0.285, 0.505, 0.725)
GRID_CARD_W_R = 0.082; GRID_CARD_H_R = 0.205
RIGHT_TITLE_ROI = (0.71, 0.115, 0.965, 0.195); RIGHT_ADAPT_ROI = (0.705, 0.72, 0.985, 0.965)
_NORM_RE = re.compile(r"[\s·•・\.\-_:：,，!！\?？\[\]【】()（）]+"); _MOUSEEVENTF_WHEEL = 0x0800; PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
def _send_mouse_wheel(delta: int) -> None:
    inp = _mouse_input(0, 0, _MOUSEEVENTF_WHEEL); inp.u.mi.mouseData = ctypes.c_uint32(delta & 0xFFFFFFFF).value; ActionExecutor._send_inputs([inp])
def _norm_title(text: str) -> str: return _NORM_RE.sub("", str(text or "").strip()).lower()
def _load_canonical_season_names() -> Tuple[Set[str], Dict[str, str]]:
    chars_path = PROJECT_ROOT / "data" / "characters.json"; valid: Set[str] = set(); variant_to_canon: Dict[str, str] = {}
    if chars_path.is_file():
        data = load_json(chars_path); rows = data.get("characters", data) if isinstance(data, dict) else data
        for row in rows:
            if not isinstance(row, dict) or not row.get("name"): continue
            name = str(row["name"]).strip(); valid.add(name); variant_to_canon[name] = name
            for al in row.get("aliases") or ():
                if (als := str(al or "").strip()): variant_to_canon[als] = name
    for cname in list(valid): variant_to_canon.setdefault(cname, cname)
    return valid, variant_to_canon
def _canonicalize_codex_name(stem: str, valid_names: Set[str], variant_map: Dict[str, str]) -> str:
    s = str(stem or "").strip()
    if s in variant_map: return variant_map[s]
    if s in valid_names: return s
    for sep in ("·", "•", "・"):
        if sep in s:
            for p in [p.strip() for p in s.split(sep) if p.strip()]:
                if p in valid_names: return p
                if p in variant_map: return variant_map[p]
    return s
class CodexCircleAvatarMatcher:
    """面向「适配角色」圆形小头像的高精度双路匹配器（±2px 抗偏移 Lab ZNCC + 同尺度 DINOv2）。"""
    def __init__(self, device: str = "auto") -> None:
        self.valid_names, self.variant_map = _load_canonical_season_names(); self.size = 64; yy, xx = np.ogrid[: self.size, : self.size]; self.circ_mask = ((xx - (self.size - 1) / 2.0) ** 2 + (yy - (self.size - 1) / 2.0) ** 2) <= (self.size * 0.43) ** 2; self.bg_codex = np.array([78, 72, 74], dtype=np.float32); dev = device
        if dev == "auto":
            try: import torch; dev = "cuda" if torch.cuda.is_available() else "cpu"
            except Exception: dev = "cpu"
        self.me = DeepMetricEngine(gallery_dir=str(get_gallery_dir()), device=dev, backbone_type=("dinov2" if str(dev).startswith("cuda") else "mobilenet_v3")); self.ref_names: List[str] = []; self.ref_labs: List[np.ndarray] = []; self.ref_dino: Optional[np.ndarray] = None; self._build_reference_bank()
    def _prep_lab(self, bgr: np.ndarray) -> np.ndarray: return cv2.cvtColor(cv2.resize(bgr, (self.size, self.size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2LAB).astype(np.float32)
    def _masked_lab_vec(self, lab_im: np.ndarray, dx: int = 0, dy: int = 0) -> np.ndarray:
        shifted = np.roll(np.roll(lab_im, dy, axis=0), dx, axis=1) if (dx != 0 or dy != 0) else lab_im; v = shifted[self.circ_mask].reshape(-1); v = v - float(v.mean()); n = float(np.linalg.norm(v))
        return v / n if n > 1e-6 else v
    def _prep_masked_bgr(self, bgr: np.ndarray) -> np.ndarray:
        im = cv2.resize(bgr, (self.size, self.size), interpolation=cv2.INTER_AREA); out = np.full((self.size, self.size, 3), self.bg_codex, dtype=np.uint8); out[self.circ_mask] = im[self.circ_mask]
        return out
    def _build_reference_bank(self) -> None:
        rgba_dir = PROJECT_ROOT / "captures" / "codex_gallery" / "characters_rgba"; dino_vecs: List[np.ndarray] = []
        if rgba_dir.is_dir():
            for fp in sorted(rgba_dir.glob("*.png")):
                raw = cv2.imdecode(np.fromfile(str(fp), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
                if raw is None or raw.size == 0: continue
                if raw.ndim == 3 and raw.shape[2] == 4: a = raw[:, :, 3:4].astype(np.float32) / 255.0; comp = (raw[:, :, :3].astype(np.float32) * a + self.bg_codex * (1.0 - a)).astype(np.uint8)
                else: comp = raw[:, :, :3] if raw.ndim == 3 else cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
                self.ref_names.append(_canonicalize_codex_name(fp.stem, self.valid_names, self.variant_map)); self.ref_labs.append(self._prep_lab(comp)); dino_vecs.append(self.me.extract_feature(self._prep_masked_bgr(comp)))
        if not self.ref_names: raise RuntimeError(f"未找到角色图鉴参考图目录: {rgba_dir}")
        self.ref_pix_vecs = np.stack([self._masked_lab_vec(lab) for lab in self.ref_labs], axis=0); self.ref_dino = np.stack(dino_vecs, axis=0)
    def match_circle_crop(self, crop: np.ndarray) -> Tuple[str, float, List[Tuple[str, float]]]:
        q_lab = self._prep_lab(crop); best_pix = np.full(len(self.ref_names), -1.0, dtype=np.float32)
        for dy in (-2, -1, 0, 1, 2):
            for dx in (-2, -1, 0, 1, 2): best_pix = np.maximum(best_pix, self.ref_pix_vecs @ self._masked_lab_vec(q_lab, dx=dx, dy=dy))
        s_dino = self.ref_dino @ self.me.extract_feature(self._prep_masked_bgr(crop)) if self.ref_dino is not None else np.zeros_like(best_pix); fused = 0.62 * best_pix + 0.38 * s_dino; by_name: Dict[str, float] = {}
        for nm, sc in zip(self.ref_names, fused):
            fsc = float(sc)
            if nm not in by_name or fsc > by_name[nm]: by_name[nm] = fsc
        top3 = [(k, round(v, 4)) for k, v in sorted(by_name.items(), key=lambda kv: -kv[1])[:3]]
        return top3[0][0], top3[0][1], top3
def detect_adapt_circles(frame: np.ndarray) -> List[Tuple[int, int, int, np.ndarray]]:
    h, w = frame.shape[:2]; rx1, ry1, rx2, ry2 = RIGHT_ADAPT_ROI; ox, oy = int(w * rx1), int(h * ry1); roi = frame[oy : int(h * ry2), ox : int(w * rx2)]
    if roi.size == 0: return []
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY); blur = cv2.GaussianBlur(gray, (5, 5), 1.2); min_r = max(11, int(round(w * 0.013))); max_r = max(20, int(round(w * 0.023))); min_dist = max(24, int(round(w * 0.031))); circles = cv2.HoughCircles(blur, cv2.HOUGH_GRADIENT, dp=1.2, minDist=min_dist, param1=75, param2=23, minRadius=min_r, maxRadius=max_r)
    if circles is None: return []
    min_cy = int(roi.shape[0] * 0.20); filtered: List[Tuple[int, int, int]] = []
    for cx, cy, r in [tuple(int(v) for v in c) for c in np.round(circles[0, :]).astype(int)]:
        if cy < min_cy: continue
        pad = max(6, int(r * 0.7)); patch = roi[max(0, cy - pad) : cy + pad, max(0, cx - pad) : cx + pad]
        if patch.size == 0 or float(patch.std()) < 16.0: continue
        filtered.append((cx, cy, r))
    row_bucket = max(1, int(min_r * 2.2)); filtered.sort(key=lambda c: (c[1] // row_bucket, c[0])); results: List[Tuple[int, int, int, np.ndarray]] = []
    for cx, cy, r in filtered:
        pad = int(round(r * 1.02)); x1, y1 = max(0, cx - pad), max(0, cy - pad); crop = roi[y1 : min(roi.shape[0], cy + pad), x1 : min(roi.shape[1], cx + pad)]
        if crop.size > 0: results.append((ox + cx, oy + cy, r, crop.copy()))
    return results
class HaloCodexHarvester:
    """《主角光环图鉴》自动遍历与适配角色回填引擎"""
    def __init__(self, device: str = "auto", min_sim: float = 0.50) -> None:
        self.min_sim = float(min_sim); self.weights_path = PROJECT_ROOT / "data" / "protagonist_halo_weights.json"; self.weights_data = load_json(self.weights_path); self.by_title: Dict[str, Dict[str, Any]] = self.weights_data.get("by_title") or {}; self.norm_to_title: Dict[str, str] = {_norm_title(t): t for t in self.by_title}; self.ocr = RapidOCREngine(device="cpu"); self.matcher = CodexCircleAvatarMatcher(device=device)
    def match_official_halo_title(self, raw_text: str) -> Optional[str]:
        norm = _norm_title(raw_text)
        if not norm: return None
        if norm in self.norm_to_title: return self.norm_to_title[norm]
        candidates = [(abs(len(nk) - len(norm)), title) for nk, title in self.norm_to_title.items() if len(nk) >= 2 and (nk in norm or norm in nk) and abs(len(nk) - len(norm)) <= 1]
        if candidates: candidates.sort(key=lambda x: x[0]); return candidates[0][1]
        close = difflib.get_close_matches(norm, list(self.norm_to_title.keys()), n=1, cutoff=0.78)
        return self.norm_to_title[close[0]] if close else None
    def parse_right_panel(self, frame: np.ndarray) -> Dict[str, Any]:
        h, w = frame.shape[:2]; tx1, ty1, tx2, ty2 = RIGHT_TITLE_ROI; tdets, _ = self.ocr.detect_and_recognize(frame[int(h * ty1) : int(h * ty2), int(w * tx1) : int(w * tx2)]); raw_title = " ".join(d["text"] for d in tdets).strip(); roles: List[str] = []; details: List[Dict[str, Any]] = []
        for idx, (acx, acy, r, crop) in enumerate(detect_adapt_circles(frame)):
            name, score, top3 = self.matcher.match_circle_crop(crop); details.append({"index": idx, "center": [acx, acy], "radius": r, "matched_role": name, "score": score, "top3": top3})
            if score >= self.min_sim and name not in roles: roles.append(name)
        return {"raw_title": raw_title, "matched_title": self.match_official_halo_title(raw_title), "suitable_roles": roles, "avatar_details": details}
    def scan_visible_grid_titles(self, frame: np.ndarray) -> List[Tuple[int, int, Optional[str], str]]:
        h, w = frame.shape[:2]; boxes: List[List[int]] = []; centers: List[Tuple[int, int]] = []
        for ry in GRID_ROW_RY:
            for rx in GRID_COL_RX: cx, cy = int(w * rx), int(h * ry); centers.append((cx, cy)); boxes.append([max(0, int(cx - w * GRID_CARD_W_R * 0.50)), max(0, int(cy + h * GRID_CARD_H_R * 0.22)), min(w, int(cx + w * GRID_CARD_W_R * 0.50)), min(h, int(cy + h * GRID_CARD_H_R * 0.50))])
        ocr_res = self.ocr.recognize_rois_bypass_batch(frame, boxes, skip_detection=True, use_cache=False)
        return [(cx, cy, self.match_official_halo_title(txt), txt) for (cx, cy), (txt, _sc) in zip(centers, ocr_res)]
    def write_suitable_roles(self, harvested: Dict[str, List[str]]) -> int:
        updated = 0
        for title, roles in harvested.items():
            if title in self.by_title: self.by_title[title]["suitable_roles"] = list(roles); updated += 1
        atomic_write_json(self.weights_path, self.weights_data, indent=2, trailing_newline=True, backup=True)
        return updated
    def run_live(self, *, write: bool = False, max_scrolls: int = 24, wheel_steps_per_scroll: int = 4, click_delay_s: float = 0.25) -> Dict[str, Any]:
        cap = get_shared_capture()
        if not cap.start(): raise RuntimeError("未找到《崩坏：星穹铁道》窗口，请确认游戏已打开并停留在「主角光环图鉴」页面。")
        executor = ActionExecutor(dry_run=False, default_mode=ClickMode.PHYSICAL, require_foreground=True); hwnd = executor.get_game_hwnd(getattr(cap, "hwnd", None))
        if hwnd:
            with contextlib.suppress(Exception): ctypes.windll.user32.ShowWindow(hwnd, 9); ctypes.windll.user32.SetForegroundWindow(hwnd); time.sleep(0.35)
        harvested: Dict[str, Dict[str, Any]] = {}; out_dir = PROJECT_ROOT / "captures" / "codex_halo_harvest"; out_dir.mkdir(parents=True, exist_ok=True); report_path = out_dir / "report.json"
        with contextlib.suppress(Exception): harvested.update(load_json(report_path)["items"] if report_path.is_file() else {})
        def _flush_progress() -> None:
            atomic_write_json(report_path, {"generated_at": datetime.datetime.now().isoformat(timespec="seconds"), "harvested_count": len(harvested), "total_halos": len(self.by_title), "items": harvested}, indent=2)
            if write and harvested: self.write_suitable_roles({k: v["suitable_roles"] for k, v in harvested.items()})
        stale_scrolls = 0
        try:
            for scroll_idx in range(max_scrolls + 1):
                frame = cap.capture_single_frame(timeout=2.0)
                if frame is None or frame.size == 0: print("[WARN] 未获取到游戏画面，重试...", flush=True); time.sleep(0.5); continue
                h, w = frame.shape[:2]; new_in_page = 0
                for cx, cy, pre_title, raw_lbl in self.scan_visible_grid_titles(frame):
                    if pre_title and pre_title in harvested: continue
                    if raw_lbl and ("?" in raw_lbl or "？" in raw_lbl or "未解锁" in raw_lbl): continue
                    rec = executor.click(cx, cy, hwnd=hwnd, is_capture_coords=True, cap_w=w, cap_h=h, min_delay_ms=45, max_delay_ms=75)
                    if rec.get("skipped"): print(f"[WARN] 点击被跳过 ({rec.get('reason')})，请将焦点切回游戏窗口...", flush=True); time.sleep(1.0); continue
                    time.sleep(click_delay_s); f2 = cap.capture_single_frame(timeout=2.0)
                    if f2 is None or f2.size == 0: continue
                    parsed = self.parse_right_panel(f2); title = parsed["matched_title"] or pre_title
                    if not title or title in harvested: continue
                    harvested[title] = parsed; new_in_page += 1; print(f"[{len(harvested):02d}/{len(self.by_title)}] {title} -> 适配角色={parsed['suitable_roles']}", flush=True); _flush_progress()
                if len(harvested) >= len(self.by_title): print("[DONE] 全部 82 条主角光环采集完成！", flush=True); break
                if new_in_page == 0:
                    stale_scrolls += 1
                    if stale_scrolls >= 3: print("[STOP] 连续 3 次滚动无新光环，已到达已解锁图鉴底部。", flush=True); break
                else: stale_scrolls = 0
                scroll_x, scroll_y = int(w * 0.35), int(h * 0.50); sx, sy = CoordinateTransformer.capture_to_screen(hwnd, scroll_x, scroll_y, cap_w=w, cap_h=h) if hwnd else (scroll_x, scroll_y); nx, ny = ActionExecutor._to_normalized_coords(int(sx), int(sy)); ActionExecutor._send_inputs([_mouse_input(nx, ny, MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK)]); time.sleep(0.08)
                for _ in range(wheel_steps_per_scroll): executor.check_kill_switch(); _send_mouse_wheel(-120); time.sleep(0.06)
                time.sleep(0.40)
        except (EmergencyAbortException, KeyboardInterrupt): print("[ABORT] 触发中断，已实时保存所有已采集数据。", flush=True)
        finally:
            _flush_progress()
            with contextlib.suppress(Exception): cap.stop()
        report = {"generated_at": datetime.datetime.now().isoformat(timespec="seconds"), "harvested_count": len(harvested), "total_halos": len(self.by_title), "items": harvested}
        if write and harvested: print(f"[WRITE] 共计已原子更新 {len(harvested)} 条光环的 suitable_roles -> {self.weights_path}", flush=True)
        return report
    def run_watch(self, *, write: bool = True, poll_s: float = 0.25) -> Dict[str, Any]:
        cap = get_shared_capture()
        if not cap.start(): raise RuntimeError("未找到《崩坏：星穹铁道》窗口。")
        out_dir = PROJECT_ROOT / "captures" / "codex_halo_harvest"; out_dir.mkdir(parents=True, exist_ok=True); stop_flag = out_dir / "stop.flag"
        if stop_flag.exists(): stop_flag.unlink()
        (out_dir / "watch.pid").write_text(str(os.getpid()), encoding="utf-8"); harvested: Dict[str, Dict[str, Any]] = {}; report_path = out_dir / "report.json"
        with contextlib.suppress(Exception): harvested.update(load_json(report_path)["items"] if report_path.is_file() else {})
        print(f"[WATCH] 免提权被动采集已启动（已有 {len(harvested)}/{len(self.by_title)} 条），请在游戏内依次点击光环卡片...", flush=True); last_title = ""
        try:
            while True:
                if stop_flag.exists(): print("[WATCH] 检测到 stop.flag，停止采集。", flush=True); break
                frame = cap.capture_single_frame(timeout=1.5)
                if frame is not None and frame.size > 0:
                    parsed = self.parse_right_panel(frame); title = parsed.get("matched_title")
                    if title and (title != last_title or title not in harvested):
                        last_title = title; prev_roles = (harvested.get(title) or {}).get("suitable_roles"); new_roles = parsed["suitable_roles"]
                        if title not in harvested or (len(new_roles) > len(prev_roles or [])):
                            harvested[title] = parsed; print(f"[{len(harvested):02d}/{len(self.by_title)}] {title} -> 适配角色={new_roles}", flush=True); save_json(report_path, {"generated_at": datetime.datetime.now().isoformat(timespec="seconds"), "harvested_count": len(harvested), "total_halos": len(self.by_title), "items": harvested})
                            if write: self.write_suitable_roles({k: v["suitable_roles"] for k, v in harvested.items()})
                time.sleep(poll_s)
        except KeyboardInterrupt: print("[WATCH] 收到 Ctrl+C，安全退出。", flush=True)
        finally:
            with contextlib.suppress(Exception): cap.stop()
        return {"generated_at": datetime.datetime.now().isoformat(timespec="seconds"), "harvested_count": len(harvested), "total_halos": len(self.by_title), "items": harvested}
def main() -> int:
    parser = argparse.ArgumentParser(description="《主角光环图鉴》适配角色自动采集工具")
    for flags, kw in ((("--image",), {"type": str, "default": "", "help": "对单张离线截图执行解析自检（不操作游戏）"}), (("--probe-current",), {"action": "store_true", "help": "抓取当前游戏窗口并解析右侧面板（不点击）"}), (("--live",), {"action": "store_true", "help": "自动点击遍历游戏内《主角光环图鉴》（需管理员权限穿透星铁 UIPI）"}), (("--watch",), {"action": "store_true", "help": "免管理员被动监视模式：你手动点卡片，脚本实时识别并写入"}), (("--write",), {"action": "store_true", "help": "将采集到的 suitable_roles 写回 protagonist_halo_weights.json"}), (("--device",), {"type": str, "default": "auto", "help": "特征提取设备 (auto/cuda/cpu)"}), (("--min-sim",), {"type": float, "default": 0.50, "help": "圆形头像匹配最低融合分阈值"})):
        parser.add_argument(*flags, **kw)
    args = parser.parse_args(); harvester = HaloCodexHarvester(device=args.device, min_sim=args.min_sim)
    if args.image:
        img = _imread_unicode(Path(args.image))
        if img is None: print(f"[ERROR] 无法读取图片: {args.image}"); return 1
        print(json.dumps(harvester.parse_right_panel(img), ensure_ascii=False, indent=2)); return 0
    if args.probe_current:
        cap = get_shared_capture()
        if not cap.start(): print("[ERROR] 未找到游戏窗口"); return 1
        try:
            frame = cap.capture_single_frame(timeout=2.0)
            if frame is None: print("[ERROR] 未取到画面"); return 2
            res = harvester.parse_right_panel(frame); print(f"FRAME: {frame.shape[1]}x{frame.shape[0]}"); print(json.dumps(res, ensure_ascii=False, indent=2))
        finally: cap.stop()
        return 0
    if args.watch: harvester.run_watch(write=args.write); return 0
    if args.live:
        if not is_admin(): print("[WARN] 当前终端无管理员权限，点击可能被《崩坏：星穹铁道》UIPI 拦截！建议以管理员终端运行 --live，或改用免提权 --watch 模式。", flush=True)
        harvester.run_live(write=args.write); return 0
    parser.print_help(); return 0
if __name__ == "__main__":
    raise SystemExit(main())
