# -*- coding: utf-8 -*-
"""scripts/fetch_bwiki_currency_chars.py - Gently fetch S2 Currency Wars character details from BWIKI.

Reads the 61 S2 character URLs from `autochess/data/bwiki_characters_s2.json` (plus the overview page
`https://wiki.biligame.com/sr/角色一览（货币）`), politely fetches each character's BWIKI page with
adaptive throttling, randomized jitter, batch cooldowns, HTTP 567/429/5xx exponential backoff, and
per-character atomic checkpointing/resume, then writes structured S2 (`入画奇航`) kits, 1★/2★/3★ base
stats, official recommended equips, and eidolons/lightcone effects to:
  `autochess/data/ssot/bwiki_character_details.json`

Usage (Windows PowerShell):
  A:\StarRailAutoChess\YOLO\.venv\Scripts\python.exe scripts/fetch_bwiki_currency_chars.py
"""
from __future__ import annotations

import argparse
import gzip
import http.cookiejar
import json
import random
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from bs4 import BeautifulSoup, Tag

ROOT = Path(__file__).resolve().parents[1]
INDEX_JSON = ROOT / "autochess" / "data" / "bwiki_characters_s2.json"
OUT_JSON = ROOT / "autochess" / "data" / "ssot" / "bwiki_character_details.json"
OVERVIEW_URL = "https://wiki.biligame.com/sr/%E8%A7%92%E8%89%B2%E4%B8%80%E8%A7%88%EF%BC%88%E8%B4%A7%E5%B8%81%EF%BC%89"
MIYOUSHE_S2_CONTENT_URL = "https://api-takumi-static.mihoyo.com/common/blackboard/sr_wiki/v1/content/info?app_sn=sr_wiki&content_id=8195"
PARSER_VERSION = "2.1"

_MIYOUSHE_NAME_ALIASES = {
    "开拓者·欢愉": "开拓者",
    "银狼lv.999": "银狼lv999",
    "三月七·巡猎": "三月七",
}

UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

RETRYABLE_HTTP_CODES = {408, 425, 429, 500, 502, 503, 504, 567}
CAPTCHA_MARKERS = ("geetest", "captcha", "安全验证", "人机验证", "请完成验证", "verify you are human")

STAT_LABELS = (
    "生命增幅",
    "基础前台强度",
    "基础后台强度",
    "速度增幅",
    "基础治疗强度",
    "基础护盾强度",
)


class CaptchaBlockedError(RuntimeError):
    """Raised when an anti-bot or CAPTCHA challenge is detected (must stop, never bypass)."""


class GentleBwikiClient:
    """Polite single-threaded HTTP client with cookie jar, jitter, batch pauses, and adaptive backoff."""

    def __init__(
        self,
        *,
        min_delay: float = 3.5,
        max_delay: float = 5.8,
        batch_size: int = 10,
        batch_pause_min: float = 14.0,
        batch_pause_max: float = 20.0,
        max_retries: int = 4,
        timeout: int = 30,
    ) -> None:
        self.min_delay = max(1.0, float(min_delay))
        self.max_delay = max(self.min_delay + 0.5, float(max_delay))
        self.batch_size = max(1, int(batch_size))
        self.batch_pause_min = max(2.0, float(batch_pause_min))
        self.batch_pause_max = max(self.batch_pause_min + 1.0, float(batch_pause_max))
        self.max_retries = max(0, int(max_retries))
        self.timeout = int(timeout)
        self._delay_scale = 1.0
        self._req_count = 0
        self._last_req_ts = 0.0
        self._cj = http.cookiejar.CookieJar()
        self._opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(self._cj))

    def _polite_wait(self) -> None:
        if self._req_count == 0:
            return
        if self._req_count % self.batch_size == 0:
            pause = random.uniform(self.batch_pause_min, self.batch_pause_max) * min(2.0, self._delay_scale)
            print(f"  [throttle] Completed {self._req_count} requests; cooling down {pause:.1f}s...", flush=True)
            time.sleep(pause)
            return
        target = random.uniform(self.min_delay, self.max_delay) * self._delay_scale
        elapsed = time.monotonic() - self._last_req_ts
        if elapsed < target:
            time.sleep(target - elapsed)

    def fetch_html(self, url: str, *, referer: str = OVERVIEW_URL) -> str:
        headers = {
            "User-Agent": UA,
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
            "Accept-Encoding": "gzip",
            "Referer": referer,
            "Connection": "keep-alive",
        }
        last_exc: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            self._polite_wait()
            self._req_count += 1
            self._last_req_ts = time.monotonic()
            req = urllib.request.Request(url, headers=headers)
            try:
                with self._opener.open(req, timeout=self.timeout) as resp:
                    raw = resp.read()
                    if resp.headers.get("Content-Encoding") == "gzip":
                        raw = gzip.decompress(raw)
                    html = raw.decode("utf-8", errors="replace")
                low = html[:4000].lower()
                if any(m in low for m in CAPTCHA_MARKERS) and "mw-content-text" not in html:
                    raise CaptchaBlockedError("Detected anti-bot/CAPTCHA challenge page from BWIKI")
                # Gently relax throttle back toward 1.0 after clean responses
                self._delay_scale = max(1.0, self._delay_scale * 0.96)
                return html
            except CaptchaBlockedError:
                raise
            except urllib.error.HTTPError as exc:
                last_exc = exc
                code = int(getattr(exc, "code", 0) or 0)
                if code not in RETRYABLE_HTTP_CODES or attempt >= self.max_retries:
                    raise
                self._delay_scale = min(3.0, self._delay_scale * 1.35)
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                if retry_after and str(retry_after).isdigit():
                    wait_s = max(10.0, float(retry_after)) + random.uniform(1.5, 4.0)
                else:
                    base = (22.0, 48.0, 95.0, 150.0)[min(attempt, 3)]
                    wait_s = base + random.uniform(2.0, 7.0)
                print(
                    f"  [backoff] HTTP {code} on attempt {attempt + 1}/{self.max_retries + 1}; "
                    f"sleeping {wait_s:.1f}s (delay_scale={self._delay_scale:.2f}x)...",
                    flush=True,
                )
                time.sleep(wait_s)
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_exc = exc
                if attempt >= self.max_retries:
                    raise
                wait_s = (12.0, 28.0, 60.0, 100.0)[min(attempt, 3)] + random.uniform(1.0, 4.0)
                print(
                    f"  [backoff] Network error ({exc}) on attempt {attempt + 1}/{self.max_retries + 1}; "
                    f"sleeping {wait_s:.1f}s...",
                    flush=True,
                )
                time.sleep(wait_s)
        raise RuntimeError(f"Fetch failed after retries: {last_exc}")


def _clean_text(node: Tag) -> str:
    """Extract clean readable text after stripping <style>, <script>, and inline tooltip popups."""
    clone = BeautifulSoup(str(node), "html.parser")
    for bad in clone.find_all(["style", "script", "noscript"]):
        bad.decompose()
    # Remove BWIKI hover tooltip popup bodies while preserving the highlighted term text
    for tip in clone.select(
        ".wiki-tooltip-content, .bwiki-tooltip-content, .tooltip-content, .tip-content, "
        ".hover-box, .hover-content, .mw-editsection"
    ):
        tip.decompose()
    # Also strip explicit "悬浮框" marker spans if present
    for sp in list(clone.find_all("span")):
        cls = " ".join(sp.get("class") or ()).lower()
        if "tooltip" in cls and ("content" in cls or "body" in cls or "popup" in cls):
            sp.decompose()
    txt = clone.get_text(" ", strip=True)
    txt = re.sub(r"\s*悬浮框\s*", "", txt)
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt


def parse_overview_table(html: str) -> Dict[str, Dict[str, Any]]:
    soup = BeautifulSoup(html, "html.parser")
    out: Dict[str, Dict[str, Any]] = {}
    for tr in soup.select("tr.divsort"):
        attrs = {k: v for k, v in tr.attrs.items() if k.startswith("data-")}
        cells = [re.sub(r"\s+", " ", td.get_text(" ", strip=True)) for td in tr.find_all(["td", "th"])]
        link = tr.find("a", href=True)
        name = (link.get("title") or link.get_text(strip=True)) if link else (cells[0] if cells else "")
        name = re.sub(r"^货币战争/", "", name).strip()
        if name:
            out[name] = {
                "overview_cells": cells,
                "data_attrs": attrs,
                "href": urllib.parse.urljoin("https://wiki.biligame.com", link["href"]) if link else "",
            }
    return out


def _extract_season_nodes(soup: BeautifulSoup, season_tab: str = "入画奇航") -> Tuple[str, List[Tag]]:
    content = soup.select_one("#mw-content-text .mw-parser-output") or soup.select_one("#mw-content-text")
    if content is None:
        return "missing", []
    # Check if explicit season <h2> headings exist
    h2s = [c for c in content.children if isinstance(c, Tag) and c.name == "h2"]
    has_season_h2 = any(season_tab in h.get_text(" ", strip=True) for h in h2s)
    nodes: List[Tag] = []
    if has_season_h2:
        in_sec = False
        for child in content.children:
            if not isinstance(child, Tag):
                continue
            if child.name == "h2":
                htxt = child.get_text(" ", strip=True)
                if season_tab in htxt:
                    in_sec = True
                    continue
                if in_sec:
                    break
            if in_sec:
                nodes.append(child)
        return season_tab, nodes
    # S2-only page without h2(入画奇航): collect until h2(零和博弈) / h2(历史调整)
    for child in content.children:
        if not isinstance(child, Tag):
            continue
        if child.name == "h2":
            htxt = child.get_text(" ", strip=True)
            if any(stop in htxt for stop in ("零和博弈", "历史调整")):
                break
        nodes.append(child)
    return "default", nodes


def _parse_star_stats(detail_nodes: List[Tag]) -> Dict[str, List[str]]:
    stats: Dict[str, List[str]] = {}
    for dn in detail_nodes:
        raw = _clean_text(dn)
        if not raw:
            continue
        for i, label in enumerate(STAT_LABELS):
            pos = raw.find(label)
            if pos < 0:
                continue
            start = pos + len(label)
            end = len(raw)
            for other in STAT_LABELS:
                if other == label:
                    continue
                op = raw.find(other, start)
                if op >= 0:
                    end = min(end, op)
            vals = [tok for tok in raw[start:end].strip().split() if re.match(r"^[0-9.]+%?$", tok)]
            if vals:
                stats[label] = vals[:3]
    return stats


def _parse_recommended_equips(char_cards: List[Tag]) -> List[str]:
    equips: List[str] = []
    seen = set()
    for card in char_cards:
        for a in card.find_all("a", title=True):
            t = str(a.get("title") or "").strip()
            if not t:
                continue
            m = re.match(r"^货币战争/装备/([^#]+)", t)
            if m:
                eq = m.group(1).strip()
                if eq and eq not in seen:
                    seen.add(eq)
                    equips.append(eq)
    return equips


def parse_character_page(html: str, season_tab: str = "入画奇航") -> Dict[str, Any]:
    soup = BeautifulSoup(html, "html.parser")
    season_found, s2_nodes = _extract_season_nodes(soup, season_tab=season_tab)
    wrapper = BeautifulSoup("", "html.parser")
    root = wrapper.new_tag("div")
    for n in s2_nodes:
        root.append(BeautifulSoup(str(n), "html.parser"))

    # 1. Row kits (前台 / 后台 / multi-cost tabs) from .concurrency-wars-character
    char_cards = root.select(".concurrency-wars-character")
    row_kits: Dict[str, str] = {}
    for card in char_cards:
        tab_labels = [li.get_text(" ", strip=True) for li in card.select(".resp-tabs-list li")]
        panes = card.select(".resp-tabs-container > div")
        if tab_labels and panes:
            for lbl, pane in zip(tab_labels, panes):
                clean = _clean_text(pane)
                if lbl and clean:
                    row_kits[lbl] = clean[:3500]
        else:
            clean = _clean_text(card)
            if clean:
                row_kits["default"] = clean[:3500]

    # 2. 1★ / 2★ / 3★ scaling stats from .concurrency-wars-character-details
    detail_nodes = root.select(".concurrency-wars-character-details")
    stats_1_2_3 = _parse_star_stats(detail_nodes)

    # 3. Official recommended equipments
    rec_equips = _parse_recommended_equips(char_cards)

    # 4. Tables & Eidolons / Signature Lightcone
    tables_data: List[List[List[str]]] = []
    eidolons: List[Dict[str, str]] = []
    for tbl in root.find_all("table"):
        rows_data: List[List[str]] = []
        for tr in tbl.find_all("tr"):
            cells = [_clean_text(c) for c in tr.find_all(["th", "td"])]
            if any(cells):
                rows_data.append(cells)
        if rows_data:
            tables_data.append(rows_data)
            hdr = "".join(rows_data[0])
            if "星魂" in hdr or "光锥" in hdr:
                for r in rows_data[1:]:
                    if len(r) >= 2 and r[0] and not r[0].startswith("文件:"):
                        eidolons.append({"name": r[0], "effect": r[1]})

    # 5. General sections fallback (preserving compatibility)
    sections: Dict[str, str] = {}
    if row_kits:
        for k, v in row_kits.items():
            sections[f"kit_{k}"] = v
    cur_h = "summary"
    buf: List[str] = []
    for el in root.find_all(["h3", "h4", "p", "li"]):
        if el.find_parent(class_="concurrency-wars-character") is not None:
            continue
        txt = _clean_text(el)
        if not txt or txt in {"编辑", "[编辑]"}:
            continue
        if el.name in ("h3", "h4"):
            if buf:
                sections[cur_h] = "\n".join(buf)[:3000]
                buf = []
            cur_h = txt.replace("[编辑]", "").strip()
        else:
            buf.append(txt)
    if buf:
        sections[cur_h] = "\n".join(buf)[:3000]

    is_stub_kit = (not row_kits) or all(("文件:.png" in v or len(v) < 80) for v in row_kits.values())
    is_wip_stub = is_stub_kit and (not stats_1_2_3)
    if stats_1_2_3:
        max_cols = max((len(vs) for vs in stats_1_2_3.values()), default=3)
        star_hdr = ["属性"] + [f"{i + 1}星" for i in range(max_cols)]
        stat_rows = [star_hdr] + [[k] + list(vs) for k, vs in stats_1_2_3.items()]
        tables_data.insert(0, stat_rows)
    return {
        "parser_version": PARSER_VERSION,
        "season_found": season_found,
        "is_wip_stub": is_wip_stub,
        "bwiki_is_wip_stub": is_wip_stub,
        "has_backline_eidolon_table": bool(eidolons),
        "kit_source": "bwiki_s2" if not is_stub_kit else "bwiki_stub",
        "row_kits": row_kits,
        "stats_1_2_3_star": stats_1_2_3,
        "recommended_equipments_official": rec_equips,
        "eidolons_and_lightcone": eidolons,
        "tables": tables_data,
        "sections": sections,
    }


def _norm_char_key(name: str) -> str:
    s = str(name or "").replace("•", "·").replace(" ", "").strip().lower()
    return _MIYOUSHE_NAME_ALIASES.get(s, s)


def _decode_row_glyph(raw: str) -> str:
    s = str(raw or "").strip()
    if "■" in s and "□" in s:
        return "前排" if s.find("■") < s.find("□") else "后排"
    if s.count("■") >= 2:
        return "前后排"
    return s


def fetch_miyoushe_s2_roles(timeout: int = 25) -> Dict[str, Dict[str, Any]]:
    """Fetch official Miyoushe SR Wiki S2 (入画奇航) 61-character summary table in 1 static CDN GET."""
    req = urllib.request.Request(
        MIYOUSHE_S2_CONTENT_URL,
        headers={"User-Agent": UA, "Accept-Encoding": "gzip"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
        if resp.headers.get("Content-Encoding") == "gzip":
            raw = gzip.decompress(raw)
        doc = json.loads(raw.decode("utf-8", errors="replace"))
    content = (doc.get("data") or {}).get("content") or {}
    role_tab = next((x for x in (content.get("contents") or []) if x.get("name") == "角色"), None)
    if not isinstance(role_tab, dict) or not role_tab.get("text"):
        return {}
    soup = BeautifulSoup(role_tab["text"], "html.parser")
    tbl = soup.find("table")
    if tbl is None:
        return {}
    out: Dict[str, Dict[str, Any]] = {}
    for tr in tbl.find_all("tr")[1:]:
        cells = [re.sub(r"\s+", " ", td.get_text(" ", strip=True)) for td in tr.find_all(["th", "td"])]
        if len(cells) < 6 or not cells[0]:
            continue
        rname, rcost, rrow, rtypes, rbonds, rskill = cells[:6]
        out[_norm_char_key(rname)] = {
            "official_name": rname,
            "official_cost": rcost,
            "official_position": _decode_row_glyph(rrow),
            "official_role_types": [x.strip() for x in re.split(r"[，,、/]", rtypes) if x.strip()],
            "official_bonds": [x.strip() for x in re.split(r"[，,、/]", rbonds) if x.strip()],
            "official_s2_skill": rskill,
            "source_url": "https://bbs.mihoyo.com/sr/wiki/content/8195/detail",
        }
    return out


def enrich_entry_with_miyoushe(entry: Dict[str, Any], mhy_map: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Merge official Miyoushe S2 skill summary & normalize tables/stubs without re-hitting BWIKI."""
    name = str(entry.get("name") or "").strip()
    mhy = mhy_map.get(_norm_char_key(name))
    kits = dict(entry.get("row_kits") or {})
    stats = dict(entry.get("stats_1_2_3_star") or {})
    eidolons = list(entry.get("eidolons_and_lightcone") or ())
    tables = list(entry.get("tables") or ())
    sections = dict(entry.get("sections") or {})

    is_stub_kit = (not kits) or all(("文件:.png" in str(v) or len(str(v)) < 80) for v in kits.values())
    bwiki_is_wip = is_stub_kit and (not stats)
    entry["bwiki_is_wip_stub"] = bwiki_is_wip
    entry["has_backline_eidolon_table"] = bool(eidolons)

    # Ensure 1★/2★/3★ scaling table is present in `tables` for pure-frontline heroes too
    if stats and not any(t and t[0] and t[0][0] == "属性" for t in tables):
        max_cols = max((len(vs) for vs in stats.values()), default=3)
        star_hdr = ["属性"] + [f"{i + 1}星" for i in range(max_cols)]
        tables.insert(0, [star_hdr] + [[k] + list(vs) for k, vs in stats.items()])

    if mhy:
        entry["official_s2_summary"] = mhy
        skill_txt = str(mhy.get("official_s2_skill") or "").strip()
        if skill_txt:
            sections["official_s2_skill"] = skill_txt
            if is_stub_kit:
                # Split 前台： / 后台： if explicitly structured in official summary
                m_fb = re.search(r"前台[：:]\s*(.+?)\s*后台[：:]\s*(.+)", skill_txt)
                if m_fb:
                    kits = {"前台": m_fb.group(1).strip(), "后台": m_fb.group(2).strip()}
                    sections["kit_前台"] = kits["前台"]
                    sections["kit_后台"] = kits["后台"]
                else:
                    kits = {"default": skill_txt}
                    sections["kit_default"] = skill_txt
                entry["kit_source"] = "miyoushe_official_s2"
                entry["is_wip_stub"] = False
            else:
                entry["kit_source"] = "bwiki_s2+miyoushe_official_s2"
                entry["is_wip_stub"] = False
        if not tables:
            tables.append([
                ["角色名称", "费用", "前后台", "定位", "羁绊", "S2官方技能"],
                [
                    mhy["official_name"],
                    mhy["official_cost"],
                    mhy["official_position"],
                    "、".join(mhy["official_role_types"]),
                    "、".join(mhy["official_bonds"]),
                    skill_txt,
                ],
            ])
    else:
        entry["is_wip_stub"] = bwiki_is_wip
        entry["kit_source"] = "bwiki_s2" if not is_stub_kit else "bwiki_stub"

    entry["row_kits"] = kits
    entry["tables"] = tables
    entry["sections"] = sections
    entry["parser_version"] = PARSER_VERSION
    return entry


def _atomic_save(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _load_existing(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(doc, dict) and isinstance(doc.get("characters"), dict):
            return dict(doc["characters"])
    except Exception:
        pass
    return {}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Gently fetch S2 Currency Wars character details from BWIKI.")
    ap.add_argument("--min-delay", type=float, default=3.5, help="Minimum delay (s) between requests (default: 3.5)")
    ap.add_argument("--max-delay", type=float, default=5.8, help="Maximum delay (s) between requests (default: 5.8)")
    ap.add_argument("--batch-size", type=int, default=10, help="Pause longer every N requests (default: 10)")
    ap.add_argument("--batch-pause-min", type=float, default=14.0, help="Batch pause min seconds (default: 14.0)")
    ap.add_argument("--batch-pause-max", type=float, default=20.0, help="Batch pause max seconds (default: 20.0)")
    ap.add_argument("--max-retries", type=int, default=4, help="Max retries on HTTP 567/429/5xx (default: 4)")
    ap.add_argument("--force", action="store_true", help="Re-fetch all characters even if already cached")
    ap.add_argument("--limit", type=int, default=0, help="Optional cap on number of characters to fetch in this run")
    args = ap.parse_args(argv)

    chars = json.loads(INDEX_JSON.read_text(encoding="utf-8"))
    results = {} if args.force else _load_existing(OUT_JSON)
    already_cached = sum(
        1
        for v in results.values()
        if isinstance(v, dict) and v.get("parser_version") in ("2.0", PARSER_VERSION) and "error" not in v
    )
    print(
        f"[init] Total S2 characters={len(chars)}, already cached (BWIKI v2.x)={already_cached}, "
        f"delay={args.min_delay:.1f}-{args.max_delay:.1f}s, batch_pause={args.batch_pause_min:.0f}-{args.batch_pause_max:.0f}s/{args.batch_size}",
        flush=True,
    )

    mhy_map: Dict[str, Dict[str, Any]] = {}
    print(f"[0/2] Fetching official Miyoushe SR Wiki S2 table (1 CDN request)...", flush=True)
    try:
        mhy_map = fetch_miyoushe_s2_roles()
        print(f"  Miyoushe official S2 roles parsed: {len(mhy_map)} entries", flush=True)
    except Exception as exc:
        print(f"  Miyoushe fetch warning (continuing with BWIKI): {exc}", flush=True)

    client = GentleBwikiClient(
        min_delay=args.min_delay,
        max_delay=args.max_delay,
        batch_size=args.batch_size,
        batch_pause_min=args.batch_pause_min,
        batch_pause_max=args.batch_pause_max,
        max_retries=args.max_retries,
    )

    overview_map: Dict[str, Dict[str, Any]] = {}
    need_overview = args.force or any(
        not (isinstance(results.get(str(e.get("name") or "").strip()), dict) and results[str(e.get("name") or "").strip()].get("parser_version") in ("2.0", PARSER_VERSION))
        for e in chars
    )
    if need_overview:
        print(f"[1/2] Gently fetching overview page: {OVERVIEW_URL}", flush=True)
        try:
            overview_map = parse_overview_table(client.fetch_html(OVERVIEW_URL, referer="https://wiki.biligame.com/sr/"))
            print(f"  Overview parsed: {len(overview_map)} entries", flush=True)
        except CaptchaBlockedError as exc:
            print(f"  [BLOCKED] {exc}", flush=True)
            return 2
        except Exception as exc:
            print(f"  Overview fetch warning (continuing with index JSON): {exc}", flush=True)
    else:
        print("[1/2] Overview already cached; skipping overview fetch.", flush=True)

    fetched_now = 0
    ok_count = 0
    fail_count = 0
    stub_count = 0
    print(f"[2/2] Fetching S2 character detail pages (resumable atomic checkpointing)...", flush=True)

    def _save_snapshot() -> None:
        ok_n = sum(1 for v in results.values() if isinstance(v, dict) and "error" not in v)
        err_n = sum(1 for v in results.values() if isinstance(v, dict) and "error" in v)
        _atomic_save(
            OUT_JSON,
            {
                "schema_version": "3.3-bwiki-details",
                "parser_version": PARSER_VERSION,
                "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "count": len(results),
                "ok_count": ok_n,
                "error_count": err_n,
                "characters": results,
            },
        )

    for idx, entry in enumerate(chars, 1):
        name = str(entry.get("name") or "").strip()
        raw_url = str(entry.get("url") or "").split("#", 1)[0]
        if not name or not raw_url:
            continue
        prev = results.get(name)
        if (
            not args.force
            and isinstance(prev, dict)
            and prev.get("parser_version") in ("2.0", PARSER_VERSION)
            and "error" not in prev
        ):
            results[name] = enrich_entry_with_miyoushe(prev, mhy_map)
            ok_count += 1
            if results[name].get("bwiki_is_wip_stub"):
                stub_count += 1
            continue
        if args.limit > 0 and fetched_now >= args.limit:
            print(f"  [limit] Reached --limit {args.limit}; stopping cleanly.", flush=True)
            break
        try:
            html = client.fetch_html(raw_url, referer=OVERVIEW_URL)
            parsed = parse_character_page(html, season_tab=str(entry.get("season_tab") or "入画奇航"))
            prev_ov = prev.get("overview") if isinstance(prev, dict) else {}
            results[name] = enrich_entry_with_miyoushe({
                "name": name,
                "cost": entry.get("cost"),
                "costs": entry.get("costs") or ([entry.get("cost")] if isinstance(entry.get("cost"), int) else entry.get("cost")),
                "position": entry.get("position"),
                "bonds": entry.get("bonds") or [],
                "tags": entry.get("tags") or [],
                "version": entry.get("version"),
                "url": entry.get("url"),
                "overview": overview_map.get(name) or prev_ov or {},
                **parsed,
            }, mhy_map)
            fetched_now += 1
            ok_count += 1
            if results[name].get("bwiki_is_wip_stub"):
                stub_count += 1
            print(
                f"  [{idx:2d}/{len(chars)}] OK {name} "
                f"(source={results[name]['kit_source']}, kits={list(results[name]['row_kits'].keys())}, "
                f"stats={len(results[name]['stats_1_2_3_star'])}, tables={len(results[name]['tables'])})",
                flush=True,
            )
            _save_snapshot()
        except CaptchaBlockedError as exc:
            print(f"  [{idx:2d}/{len(chars)}] BLOCKED {name}: {exc}", flush=True)
            _save_snapshot()
            return 2
        except Exception as exc:
            fail_count += 1
            fetched_now += 1
            print(f"  [{idx:2d}/{len(chars)}] FAIL {name}: {exc}", flush=True)
            results[name] = {
                "name": name,
                "cost": entry.get("cost"),
                "position": entry.get("position"),
                "bonds": entry.get("bonds") or [],
                "tags": entry.get("tags") or [],
                "url": entry.get("url"),
                "error": str(exc),
            }
            _save_snapshot()

    _save_snapshot()
    print(
        f"Done -> {OUT_JSON} (total={len(results)}, ok={ok_count}, stubs={stub_count}, failed={fail_count})",
        flush=True,
    )
    return 0 if fail_count == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
