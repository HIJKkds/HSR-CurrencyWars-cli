# -*- coding: utf-8 -*-
"""tools/currency_wars_showcase_harvester.py - 官方『货币战争专题展示页』无损 JSON 采集与 HAR 导入工具。"""
from __future__ import annotations
import argparse, base64, contextlib, json, logging, sys, time, pathlib
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from tools._common import load_json, save_json
from core.ml.guide_parser import GuideParser
from core.ml.schema import GuideLineupRecord, load_lineup_records_jsonl, save_lineup_records_jsonl
logger = logging.getLogger("CurrencyWarsShowcaseHarvester")
SHOWCASE_BASE_URL = ("https://act.miyoushe.com/sr/event/currency-wars/index.html?sign_type=2&auth_appid=rpqcurrencywar&authkey_ver=1&open_bbs=0&mhy_presentation_style=fullscreen&utm_source=mkt&utm_medium=adv_page")
SHOWCASE_RECOMMEND_URL = f"{SHOWCASE_BASE_URL}#/lineup/home?tab=recommend"
PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
DEFAULT_RAW_OFFICIAL_DIR = PROJECT_ROOT / "data" / "ml" / "raw_official"; DEFAULT_OFFICIAL_CURATED_PATH = PROJECT_ROOT / "data" / "ml" / "official_curated_lineups.jsonl"
def _extract_id_from_detail_payload(payload: Mapping[str, Any]) -> str:
    data = payload.get("data") if isinstance(payload.get("data"), Mapping) else {}; lineup = data.get("lineup") if isinstance(data.get("lineup"), Mapping) else payload.get("lineup")
    return str(lineup.get("id") or "").strip() if isinstance(lineup, Mapping) else str(payload.get("id") or "").strip()
def _extract_index_items(payload: Mapping[str, Any]) -> List[Dict[str, Any]]:
    data = payload.get("data") if isinstance(payload.get("data"), Mapping) else {}
    for key in ("list", "lineups", "items"):
        val = data.get(key)
        if isinstance(val, list): return [x for x in val if isinstance(x, dict)]
    return []
def extract_official_details_from_har(har_path: Path) -> Tuple[List[Dict[str, Any]], Optional[Dict[str, Any]]]:
    raw = load_json(har_path); entries = ((raw.get("log") or {}).get("entries") or []) if isinstance(raw, dict) else []; details_by_id: Dict[str, Dict[str, Any]] = {}; config_obj: Optional[Dict[str, Any]] = None
    for entry in entries:
        if not isinstance(entry, dict): continue
        url = str((entry.get("request") or {}).get("url") or ""); resp = entry.get("response") or {}
        if int(resp.get("status") or 0) != 200: continue
        content = resp.get("content") or {}; text = content.get("text")
        if not text: continue
        if content.get("encoding") == "base64":
            try: text = base64.b64decode(text).decode("utf-8", errors="replace")
            except Exception: continue
        if "/event/rpgcurrencywar/game/lineup/detail" in url:
            try: payload = json.loads(text)
            except Exception: continue
            if isinstance(payload, dict) and payload.get("retcode") == 0:
                lid = _extract_id_from_detail_payload(payload)
                if lid: details_by_id[lid] = payload
        elif "/event/rpgcurrencywar/game/config" in url:
            try:
                payload = json.loads(text)
                if isinstance(payload, dict) and payload.get("retcode") == 0: config_obj = payload
            except Exception: pass
    return list(details_by_id.values()), config_obj
class CurrencyWarsShowcaseHarvester:
    """官方货币战争专题展示页无损 JSON 采集、HAR 导入与结构化入库器。"""
    def __init__(self, *, raw_dir: Path = DEFAULT_RAW_OFFICIAL_DIR, curated_path: Path = DEFAULT_OFFICIAL_CURATED_PATH, parser: Optional[GuideParser] = None, delay_s: float = 0.8) -> None:
        self.raw_dir = Path(raw_dir); self.details_dir = self.raw_dir / "details"; self.index_dir = self.raw_dir / "index_pages"; self.curated_path = Path(curated_path); self.parser = parser or GuideParser(); self.delay_s = max(0.5, float(delay_s))
    def _ensure_dirs(self) -> None:
        for d in (self.raw_dir, self.details_dir, self.index_dir): d.mkdir(parents=True, exist_ok=True)
    def _save_json(self, path: Path, obj: Any) -> None: save_json(path, obj)
    def reparse_raw_details(self, *, merge_existing: bool = False) -> Dict[str, Any]:
        self._ensure_dirs(); index_meta_by_id: Dict[str, Dict[str, Any]] = {}
        for idx_file in sorted(self.index_dir.glob("*.json")):
            with contextlib.suppress(Exception): index_meta_by_id.update({str(i.get("id") or "").strip(): i for i in _extract_index_items(load_json(idx_file)) if str(i.get("id") or "").strip()})
        records_by_id: Dict[str, GuideLineupRecord] = {}
        if merge_existing and self.curated_path.is_file():
            for existing in load_lineup_records_jsonl(self.curated_path):
                if existing.post_id: records_by_id[existing.post_id] = existing
        detail_files = sorted(self.details_dir.glob("*.json")); parsed_cnt = 0; failed_files: List[str] = []
        for df in detail_files:
            try:
                rec = self.parser.parse_official_lineup(load_json(df))
                if rec is not None:
                    prev = records_by_id.get(rec.post_id)
                    if prev is not None and prev.opening_conditions.summary_condition: rec.opening_conditions = prev.opening_conditions
                    records_by_id[rec.post_id] = rec; parsed_cnt += 1
            except Exception as exc: logger.warning("解析官方详情失败 (%s): %s", df.name, exc); failed_files.append(df.name)
        ordered = sorted(records_by_id.values(), key=lambda r: (r.quality_weight, r.bookmarks, r.likes), reverse=True); save_lineup_records_jsonl(ordered, self.curated_path)
        return {"raw_detail_files": len(detail_files), "parsed_count": parsed_cnt, "curated_total": len(ordered), "failed_files": failed_files, "curated_path": str(self.curated_path)}
    def import_har(self, har_path: Path, *, merge_existing: bool = True) -> Dict[str, Any]:
        self._ensure_dirs(); details, config_obj = extract_official_details_from_har(Path(har_path))
        if config_obj is not None: self._save_json(self.raw_dir / "game_config.json", config_obj)
        saved_ids: List[str] = []
        for payload in details:
            if (lid := _extract_id_from_detail_payload(payload)): self._save_json(self.details_dir / f"{lid}.json", payload); saved_ids.append(lid)
        res = self.reparse_raw_details(merge_existing=merge_existing); res["har_extracted_ids"] = len(saved_ids)
        return res
    def harvest_via_playwright(self, *, max_guides: int = 30, headless: bool = True, browser_channel: Optional[str] = None, refresh_existing: bool = False, scroll_rounds: int = 12) -> Dict[str, Any]:
        from playwright.sync_api import sync_playwright; self._ensure_dirs(); target_count = max(1, int(max_guides)); collected_ids: List[str] = []; collected_id_set = set(); existing_index_files = sorted(self.index_dir.glob("*.json"))
        for idx_f in existing_index_files:
            try:
                for item in _extract_index_items(load_json(idx_f)):
                    lid = str(item.get("id") or "").strip()
                    if lid and lid not in collected_id_set: collected_id_set.add(lid); collected_ids.append(lid)
            except Exception: continue
        captured_details: Dict[str, Dict[str, Any]] = {}; captured_config: List[Dict[str, Any]] = []; index_page_counter = [len(existing_index_files)]; live_index_hits = [0]; save_index_enabled = [len(collected_ids) < target_count]; rate_limited = [False]
        def _on_response(response: Any) -> None:
            url = str(getattr(response, "url", "") or ""); status = int(getattr(response, "status", 0) or 0)
            if "/event/rpgcurrencywar/" not in url: return
            if status in (403, 429): logger.warning("遇到限流/拦截 HTTP %d (%s)，准备优雅停止。", status, url); rate_limited[0] = True; return
            if status != 200: return
            try: payload = response.json()
            except Exception: return
            if not isinstance(payload, dict) or payload.get("retcode") != 0:
                if "/game/lineup/detail" in url: logger.warning("详情接口返回非 0 retcode=%s msg=%s", payload.get("retcode") if isinstance(payload, dict) else "?", payload.get("message") if isinstance(payload, dict) else "")
                return
            if "/game/config" in url: captured_config.append(payload); self._save_json(self.raw_dir / "game_config.json", payload)
            elif "/game/lineup/index" in url:
                live_index_hits[0] += 1
                if save_index_enabled[0]:
                    index_page_counter[0] += 1; self._save_json(self.index_dir / f"index_page_{index_page_counter[0]:03d}.json", payload)
                    for item in _extract_index_items(payload):
                        lid = str(item.get("id") or "").strip()
                        if lid and lid not in collected_id_set: collected_id_set.add(lid); collected_ids.append(lid)
            elif "/game/lineup/detail" in url:
                lid = _extract_id_from_detail_payload(payload)
                if lid: captured_details[lid] = payload; self._save_json(self.details_dir / f"{lid}.json", payload)
        channels_to_try = [browser_channel] if browser_channel else ["chrome", "msedge", None]
        with sync_playwright() as p:
            browser = None; last_err: Optional[Exception] = None
            for ch in channels_to_try:
                try:
                    launch_kwargs: Dict[str, Any] = {"headless": bool(headless)}
                    if ch: launch_kwargs["channel"] = ch
                    browser = p.chromium.launch(**launch_kwargs); logger.info("已启动 Playwright 浏览器 (channel=%s, headless=%s)", ch or "bundled", headless); break
                except Exception as exc: last_err = exc; continue
            if browser is None: raise RuntimeError(f"无法启动 Playwright Chromium/Chrome/Edge: {last_err}")
            try:
                context = browser.new_context(viewport={"width": 1440, "height": 900}, locale="zh-CN"); page = context.new_page(); page.set_default_timeout(12000); page.on("response", _on_response); logger.info("打开官方货币战争专题展示页 (已有缓存 ID=%d, 目标=%d)...", len(collected_ids), target_count); page.goto(SHOWCASE_RECOMMEND_URL, wait_until="domcontentloaded", timeout=30000); t_wait = time.monotonic()
                while live_index_hits[0] == 0 and (time.monotonic() - t_wait) < 15.0 and not rate_limited[0]: page.wait_for_timeout(300)
                page.wait_for_timeout(800)
                if len(collected_ids) < target_count:
                    stagnant_rounds = 0; eff_scroll_rounds = max(int(scroll_rounds), (target_count // 8) + 20)
                    for _ in range(eff_scroll_rounds):
                        if len(collected_ids) >= target_count or rate_limited[0]: break
                        prev_len = len(collected_ids); prev_hits = live_index_hits[0]
                        try:
                            page.mouse.move(720, 520); page.mouse.wheel(0, 3200); page.evaluate("() => { const scroller = document.querySelector('#page-scroller') || document.scrollingElement || document.body; scroller.scrollTop = scroller.scrollHeight; for (const el of document.querySelectorAll('*')) { if (el.scrollHeight > el.clientHeight + 50 && el.clientHeight > 200) { el.scrollTop = el.scrollHeight; } } window.scrollTo(0, document.body.scrollHeight); }")
                        except Exception as exc: logger.warning("滚动分页异常，停止继续滚动: %s", exc); break
                        page.wait_for_timeout(int(max(850, self.delay_s * 1400)))
                        stagnant_rounds = stagnant_rounds + 1 if len(collected_ids) == prev_len and live_index_hits[0] == prev_hits else 0
                        if stagnant_rounds >= 5: break
                save_index_enabled[0] = False; target_ids = collected_ids[:target_count]; logger.info("推荐列表共收集 %d 个阵容 ID，开始拉取前 %d 套完整详情...", len(collected_ids), len(target_ids)); fetched_new = 0; skipped_cached = 0; consecutive_timeouts = 0; since_recycle = 0; RECYCLE_EVERY = 15
                def _recycle_page(cur_ctx: Any, cur_page: Any) -> Tuple[Any, Any]:
                    with contextlib.suppress(Exception): cur_page.close()
                    with contextlib.suppress(Exception): cur_ctx.close()
                    new_ctx = browser.new_context(viewport={"width": 1440, "height": 900}, locale="zh-CN"); new_page = new_ctx.new_page(); new_page.set_default_timeout(12000); new_page.on("response", _on_response); new_page.goto(SHOWCASE_RECOMMEND_URL, wait_until="domcontentloaded", timeout=30000); new_page.wait_for_timeout(1200)
                    return new_ctx, new_page
                for idx, lid in enumerate(target_ids, start=1):
                    if rate_limited[0]: break
                    detail_file = self.details_dir / f"{lid}.json"
                    if detail_file.is_file() and not refresh_existing: skipped_cached += 1; continue
                    if since_recycle >= RECYCLE_EVERY: logger.info("已连续抓取 %d 条，重建页面上下文防止 Vue SPA 内存堆积...", since_recycle); context, page = _recycle_page(context, page); since_recycle = 0
                    captured_details.pop(lid, None)
                    try:
                        page.evaluate("() => { window.location.hash = '#/lineup/home?tab=recommend'; }"); page.wait_for_timeout(160); page.evaluate(f"() => {{ window.location.hash = '#/lineup/{lid}'; }}")
                    except Exception as exc:
                        consecutive_timeouts += 1; logger.warning("[%d/%d] 路由切换异常，重建页面并跳过 %s: %s", idx, len(target_ids), lid, exc)
                        if consecutive_timeouts >= 5: rate_limited[0] = True; break
                        context, page = _recycle_page(context, page); since_recycle = 0; continue
                    t0 = time.monotonic()
                    while lid not in captured_details and (time.monotonic() - t0) < 5.0 and not rate_limited[0]: page.wait_for_timeout(120)
                    since_recycle += 1
                    if lid in captured_details: fetched_new += 1; consecutive_timeouts = 0; logger.info("[%d/%d] 已无损捕获详情: %s (累计新增=%d)", idx, len(target_ids), lid, fetched_new)
                    else:
                        consecutive_timeouts += 1; logger.warning("[%d/%d] 详情捕获超时，跳过: %s (连续超时=%d)", idx, len(target_ids), lid, consecutive_timeouts)
                        if consecutive_timeouts >= 5: logger.warning("连续 5 次详情捕获超时，为尊重站点频率限制优雅中止并保存已落盘数据。"); rate_limited[0] = True; break
                    page.wait_for_timeout(int(self.delay_s * 1000))
                with contextlib.suppress(Exception): context.close()
            finally: browser.close()
        parse_summary = self.reparse_raw_details(merge_existing=True)
        return {"collected_index_ids": len(collected_ids), "target_ids": len(target_ids), "fetched_new_details": fetched_new, "skipped_cached": skipped_cached, "config_captured": bool(captured_config), "rate_limited": rate_limited[0], **parse_summary}
def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="货币战争官方专题展示页无损 JSON 采集与 HAR 导入工具")
    for flags, kw in ((("--max-guides",), {"type": int, "default": 30, "help": "最多采集的推荐阵容数量（默认 30）"}), (("--delay",), {"type": float, "default": 0.8, "help": "每套攻略详情切换间隔秒数（默认 0.8s）"}), (("--headed",), {"action": "store_true", "help": "有头模式运行浏览器（默认无头模式）"}), (("--channel",), {"type": str, "default": None, "help": "指定浏览器通道: chrome / msedge"}), (("--refresh",), {"action": "store_true", "help": "强制重新抓取已缓存的详情 JSON"}), (("--import-har",), {"type": str, "default": "", "help": "从浏览器导出的 .har 文件离线导入"}), (("--reparse-raw",), {"action": "store_true", "help": "仅重解析本地 raw_official/details/*.json"}), (("--raw-dir",), {"type": str, "default": str(DEFAULT_RAW_OFFICIAL_DIR), "help": "原始官方 JSON 存档目录"}), (("--output",), {"type": str, "default": str(DEFAULT_OFFICIAL_CURATED_PATH), "help": "结构化 JSONL 输出路径"})):
        p.add_argument(*flags, **kw)
    return p
def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s][%(levelname)s] %(message)s"); args = build_arg_parser().parse_args(argv); harvester = CurrencyWarsShowcaseHarvester(raw_dir=Path(args.raw_dir), curated_path=Path(args.output), delay_s=args.delay)
    if args.import_har: res = harvester.import_har(Path(args.import_har))
    elif args.reparse_raw: res = harvester.reparse_raw_details(merge_existing=False)
    else: res = harvester.harvest_via_playwright(max_guides=args.max_guides, headless=not args.headed, browser_channel=args.channel, refresh_existing=args.refresh)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
