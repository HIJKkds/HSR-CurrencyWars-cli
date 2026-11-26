# -*- coding: utf-8 -*-
"""
tools/builders/crawl_sr_wiki_equipment_8195.py - 抓取米游社《货币战争·入画奇航》专题页 (8195) 的全量装备数据

数据源：
  https://bbs.mihoyo.com/sr/wiki/content/8195/detail?bbs_presentation_style=no_header
  (官方公开接口: https://api-static.mihoyo.com/common/blackboard/sr_wiki/v1/content/info?app_sn=sr_wiki&content_id=8195)
输出：
  A:\working\data\sr_wiki_equipment_8195.json
"""
from __future__ import annotations

import datetime
import json
import re
import urllib.parse
import urllib.request
from html import unescape
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"

API_URL = "https://api-static.mihoyo.com/common/blackboard/sr_wiki/v1/content/info?app_sn=sr_wiki&content_id=8195"
SOURCE_URL = "https://bbs.mihoyo.com/sr/wiki/content/8195/detail?bbs_presentation_style=no_header"


class _GridTableParser(HTMLParser):
    """支持 rowspan/colspan 展开的零依赖 HTML 表格解析器，保留每格文本与图片 URL。"""

    def __init__(self) -> None:
        super().__init__()
        self.rows: List[List[Dict[str, Any]]] = []
        self._in_tr = False
        self._in_cell = False
        self._cur_row: List[Dict[str, Any]] = []
        self._cur_cell: Optional[Dict[str, Any]] = None

    def handle_starttag(self, tag: str, attrs: List[tuple[str, Optional[str]]]) -> None:
        am = {k: (v or "") for k, v in attrs}
        if tag == "tr":
            self._in_tr = True
            self._cur_row = []
        elif tag in ("td", "th") and self._in_tr:
            self._in_cell = True
            self._cur_cell = {
                "tag": tag,
                "rowspan": max(1, int(am.get("rowspan") or 1)),
                "colspan": max(1, int(am.get("colspan") or 1)),
                "parts": [],
                "imgs": [],
            }
        elif tag == "img" and self._in_cell and self._cur_cell is not None:
            src = am.get("src", "").strip()
            if src:
                self._cur_cell["imgs"].append(src)
        elif tag in ("br", "p", "div", "li") and self._in_cell and self._cur_cell is not None:
            if self._cur_cell["parts"] and not self._cur_cell["parts"][-1].endswith("\n"):
                self._cur_cell["parts"].append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in ("td", "th") and self._in_cell and self._cur_cell is not None:
            txt = unescape("".join(self._cur_cell["parts"]))
            lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in txt.splitlines()]
            clean_txt = "\n".join(ln for ln in lines if ln)
            self._cur_row.append(
                {
                    "tag": self._cur_cell["tag"],
                    "rowspan": self._cur_cell["rowspan"],
                    "colspan": self._cur_cell["colspan"],
                    "text": clean_txt,
                    "imgs": self._cur_cell["imgs"],
                }
            )
            self._in_cell = False
            self._cur_cell = None
        elif tag == "tr" and self._in_tr:
            if self._cur_row:
                self.rows.append(self._cur_row)
            self._in_tr = False
            self._cur_row = []

    def handle_data(self, data: str) -> None:
        if self._in_cell and self._cur_cell is not None:
            self._cur_cell["parts"].append(data)

    def to_expanded_grid(self) -> List[List[Dict[str, Any]]]:
        grid: List[List[Optional[Dict[str, Any]]]] = []
        for r_idx, raw_row in enumerate(self.rows):
            while len(grid) <= r_idx:
                grid.append([])
            c_idx = 0
            for cell in raw_row:
                while c_idx < len(grid[r_idx]) and grid[r_idx][c_idx] is not None:
                    c_idx += 1
                rs, cs = cell["rowspan"], cell["colspan"]
                for dr in range(rs):
                    while len(grid) <= r_idx + dr:
                        grid.append([])
                    row_arr = grid[r_idx + dr]
                    while len(row_arr) < c_idx + cs:
                        row_arr.append(None)
                    for dc in range(cs):
                        row_arr[c_idx + dc] = cell
                c_idx += cs
        return [[c if c is not None else {"text": "", "imgs": []} for c in r] for r in grid]


def fetch_raw_8195() -> Dict[str, Any]:
    req = urllib.request.Request(
        API_URL,
        headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36", "Referer": "https://bbs.mihoyo.com/"},
    )
    return json.loads(urllib.request.urlopen(req, timeout=20).read().decode("utf-8"))


def parse_and_save(raw_doc: Optional[Dict[str, Any]] = None, out_dir: Path = DATA_DIR) -> Dict[str, Any]:
    if raw_doc is None:
        raw_doc = fetch_raw_8195()

    contents = raw_doc.get("data", {}).get("content", {}).get("contents", [])
    eq_section = next((c for c in contents if "装备" in str(c.get("name", ""))), None)
    if eq_section is None:
        raise RuntimeError("未在 8195 专题页中找到「装备」板块")

    eq_html = str(eq_section.get("text", ""))
    blobs = re.findall(r'data-data="([^"]+)"', eq_html)
    table_html = eq_html
    if blobs:
        decoded = json.loads(urllib.parse.unquote(blobs[0]))
        if isinstance(decoded, list) and decoded and isinstance(decoded[0].get("data"), dict):
            table_html = str(decoded[0]["data"].get("text", eq_html))

    parser = _GridTableParser()
    parser.feed(table_html)
    grid = parser.to_expanded_grid()

    headers: List[str] = []
    equipment: List[Dict[str, Any]] = []
    by_name: Dict[str, Any] = {}
    category_counts: Dict[str, int] = {}

    for r_idx, row in enumerate(grid):
        texts = [c["text"] for c in row]
        if r_idx == 0:
            headers = texts
            continue
        if len(row) < 3:
            continue

        category = texts[0].replace("\n", "").strip()
        name_raw = texts[1].strip()
        detail = texts[2].strip()
        if not name_raw or name_raw == "装备名称":
            continue

        name = name_raw.splitlines()[0].strip()
        icon = row[1]["imgs"][0] if row[1].get("imgs") else ""

        # 尝试提取合成配方（常见写法：合成公式/配方/由【A】+【B】）
        recipe: List[str] = []
        m_rec = re.search(r"(?:合成(?:公式|方式|配方)?|由)[：:\s]*([^\n]+)", detail)
        if m_rec:
            parts = re.split(r"[+＋、,，/]+", m_rec.group(1))
            recipe = [p.strip(" 【】[]()（）") for p in parts if p.strip(" 【】[]()（）")]

        entry = {
            "name": name,
            "category": category,
            "description": detail,
            "icon": icon,
        }
        if recipe:
            entry["recipe_hint"] = recipe

        equipment.append(entry)
        by_name[name] = entry
        category_counts[category] = category_counts.get(category, 0) + 1

    now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z")
    payload = {
        "schema_version": "1.0",
        "source": SOURCE_URL,
        "content_id": 8195,
        "fetched_at": now_iso,
        "headers": headers,
        "total_count": len(equipment),
        "category_summary": category_counts,
        "equipment": equipment,
        "by_name": by_name,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "sr_wiki_equipment_8195.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    return {
        "out_path": str(out_path),
        "headers": headers,
        "total_count": len(equipment),
        "category_summary": category_counts,
        "samples": equipment[:3],
    }


if __name__ == "__main__":
    summary = parse_and_save()
    print(json.dumps(summary, ensure_ascii=False, indent=2))
