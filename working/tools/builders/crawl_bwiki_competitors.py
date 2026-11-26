# -*- coding: utf-8 -*-
"""
tools/builders/crawl_bwiki_competitors.py - 抓取 BWIKI「竞争对手一览」页面，生成 Boss 与敌人词条 JSON

数据源：
  https://wiki.biligame.com/sr/%E7%AB%9E%E4%BA%89%E5%AF%B9%E6%89%8B%E4%B8%80%E8%A7%88
输出：
  - A:\working\data\bwiki_bosses.json   (竞争对手组合与首领/精英/普通敌人清单)
  - A:\working\data\bwiki_affixes.json  (敌人标签 / 词条名称、描述与图标)
"""
from __future__ import annotations

import datetime
import json
import re
import urllib.request
from html import unescape
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"

API_URL = (
    "https://wiki.biligame.com/sr/api.php"
    "?action=parse&page=%E7%AB%9E%E4%BA%89%E5%AF%B9%E6%89%8B%E4%B8%80%E8%A7%88"
    "&prop=text&format=json"
)
SOURCE_URL = "https://wiki.biligame.com/sr/%E7%AB%9E%E4%BA%89%E5%AF%B9%E6%89%8B%E4%B8%80%E8%A7%88"


class _WikiTableParser(HTMLParser):
    """零依赖解析 MediaWiki <table class="wikitable">，保留每个单元格的文本与链接/图片信息。"""

    def __init__(self) -> None:
        super().__init__()
        self.tables: List[Dict[str, Any]] = []
        self._in_table = False
        self._table_depth = 0
        self._cur_table: Optional[Dict[str, Any]] = None
        self._in_caption = False
        self._in_row = False
        self._cur_row: List[Dict[str, Any]] = []
        self._in_cell = False
        self._cell_tag = ""
        self._cur_cell: Optional[Dict[str, Any]] = None
        self._cur_link: Optional[Dict[str, str]] = None

    def handle_starttag(self, tag: str, attrs: List[tuple[str, Optional[str]]]) -> None:
        attr_map = {k: (v or "") for k, v in attrs}
        if tag == "table":
            if not self._in_table and "wikitable" in attr_map.get("class", ""):
                self._in_table = True
                self._table_depth = 1
                self._cur_table = {"caption": "", "rows": []}
            elif self._in_table:
                self._table_depth += 1
            return

        if not self._in_table or self._table_depth != 1:
            return

        if tag == "caption":
            self._in_caption = True
        elif tag == "tr":
            self._in_row = True
            self._cur_row = []
        elif tag in ("td", "th") and self._in_row:
            self._in_cell = True
            self._cell_tag = tag
            self._cur_cell = {"tag": tag, "text_parts": [], "items": []}
        elif tag == "a" and self._in_cell and self._cur_cell is not None:
            self._cur_link = {
                "title": attr_map.get("title", "").strip(),
                "href": attr_map.get("href", "").strip(),
                "icon": "",
            }
        elif tag == "img" and self._in_cell and self._cur_cell is not None:
            src = attr_map.get("src", "").strip()
            alt = attr_map.get("alt", "").strip()
            if self._cur_link is not None:
                self._cur_link["icon"] = src
                if not self._cur_link["title"] and alt:
                    self._cur_link["title"] = re.sub(r"\.(png|jpg|jpeg|webp)$", "", alt, flags=re.I)
            else:
                name = re.sub(r"\.(png|jpg|jpeg|webp)$", "", alt, flags=re.I)
                self._cur_cell["items"].append({"name": name, "icon": src, "href": ""})
        elif tag == "br" and self._in_cell and self._cur_cell is not None:
            self._cur_cell["text_parts"].append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag == "table" and self._in_table:
            self._table_depth -= 1
            if self._table_depth == 0:
                if self._cur_table is not None:
                    self.tables.append(self._cur_table)
                self._in_table = False
                self._cur_table = None
            return

        if not self._in_table or self._table_depth != 1:
            return

        if tag == "caption":
            self._in_caption = False
        elif tag == "a" and self._in_cell and self._cur_link is not None and self._cur_cell is not None:
            name = self._cur_link["title"]
            if name or self._cur_link["icon"]:
                self._cur_cell["items"].append(
                    {
                        "name": name,
                        "icon": self._cur_link["icon"],
                        "href": self._cur_link["href"],
                    }
                )
            self._cur_link = None
        elif tag in ("td", "th") and self._in_cell and self._cur_cell is not None:
            text = unescape("".join(self._cur_cell["text_parts"])).strip()
            text = re.sub(r"[ \t]+", " ", text)
            text = re.sub(r"\n+", "\n", text)
            self._cur_row.append(
                {
                    "tag": self._cur_cell["tag"],
                    "text": text,
                    "items": self._cur_cell["items"],
                }
            )
            self._in_cell = False
            self._cur_cell = None
        elif tag == "tr" and self._in_row:
            if self._cur_row and self._cur_table is not None:
                self._cur_table["rows"].append(self._cur_row)
            self._in_row = False
            self._cur_row = []

    def handle_data(self, data: str) -> None:
        if not self._in_table or self._table_depth != 1:
            return
        if self._in_caption and self._cur_table is not None:
            self._cur_table["caption"] += data
        elif self._in_cell and self._cur_cell is not None:
            self._cur_cell["text_parts"].append(data)


def fetch_html() -> str:
    req = urllib.request.Request(
        API_URL,
        headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"},
    )
    raw = urllib.request.urlopen(req, timeout=20).read().decode("utf-8")
    parsed = json.loads(raw)
    return parsed["parse"]["text"]["*"]


def _clean_enemy_name(raw: str) -> str:
    return re.sub(r"（敌方）|\(敌方\)", "", str(raw or "").strip()).strip()


def parse_and_save(html: Optional[str] = None, out_dir: Path = DATA_DIR) -> Dict[str, Any]:
    if html is None:
        html = fetch_html()

    parser = _WikiTableParser()
    parser.feed(html)

    if len(parser.tables) < 2:
        raise RuntimeError(f"页面结构异常：仅解析到 {len(parser.tables)} 张 wikitable")

    now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z")

    # 1. 解析表 1：竞争对手 / Boss
    boss_table = parser.tables[0]
    competitors: List[Dict[str, Any]] = []
    by_group_name: Dict[str, Any] = {}
    unique_bosses: Dict[str, Dict[str, Any]] = {}

    for row in boss_table["rows"]:
        if len(row) < 4 or row[0]["tag"] == "th":
            continue
        group_name = row[0]["text"].strip()
        if not group_name:
            continue

        boss_items = [
            {
                "name": _clean_enemy_name(it["name"]),
                "raw_title": it["name"],
                "icon": it["icon"],
            }
            for it in row[1]["items"]
            if it.get("name")
        ]
        elites = [
            {"name": _clean_enemy_name(it["name"]), "raw_title": it["name"], "icon": it["icon"]}
            for it in row[2]["items"]
            if it.get("name")
        ]
        normals = [
            {"name": _clean_enemy_name(it["name"]), "raw_title": it["name"], "icon": it["icon"]}
            for it in row[3]["items"]
            if it.get("name")
        ]

        entry = {
            "group_name": group_name,
            "bosses": boss_items,
            "boss_names": [b["name"] for b in boss_items],
            "elite_enemies": [e["name"] for e in elites],
            "normal_enemies": [n["name"] for n in normals],
        }
        competitors.append(entry)
        by_group_name[group_name] = entry
        for b in boss_items:
            if b["name"] not in unique_bosses:
                unique_bosses[b["name"]] = {
                    "name": b["name"],
                    "raw_title": b["raw_title"],
                    "icon": b["icon"],
                    "groups": [],
                }
            if group_name not in unique_bosses[b["name"]]["groups"]:
                unique_bosses[b["name"]]["groups"].append(group_name)

    boss_payload = {
        "schema_version": "1.0",
        "source": SOURCE_URL,
        "fetched_at": now_iso,
        "total_groups": len(competitors),
        "total_unique_bosses": len(unique_bosses),
        "competitors": competitors,
        "by_group_name": by_group_name,
        "by_boss_name": unique_bosses,
    }

    # 2. 解析表 2：敌人标签 / 词条
    affix_table = parser.tables[1]
    affixes: List[Dict[str, Any]] = []
    by_affix_name: Dict[str, Any] = {}

    for row in affix_table["rows"]:
        if len(row) < 3 or row[0]["tag"] == "th":
            continue
        icon = row[0]["items"][0]["icon"] if row[0]["items"] else ""
        name = row[1]["text"].strip()
        desc = row[2]["text"].strip()
        if not name:
            continue
        item = {
            "name": name,
            "description": desc,
            "icon": icon,
        }
        affixes.append(item)
        by_affix_name[name] = item

    affix_payload = {
        "schema_version": "1.0",
        "source": SOURCE_URL,
        "fetched_at": now_iso,
        "total_count": len(affixes),
        "affixes": affixes,
        "by_name": by_affix_name,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    boss_path = out_dir / "bwiki_bosses.json"
    affix_path = out_dir / "bwiki_affixes.json"
    boss_path.write_text(json.dumps(boss_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    affix_path.write_text(json.dumps(affix_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    return {
        "boss_path": str(boss_path),
        "affix_path": str(affix_path),
        "total_groups": len(competitors),
        "total_unique_bosses": len(unique_bosses),
        "total_affixes": len(affixes),
        "sample_groups": [c["group_name"] for c in competitors[:5]],
        "sample_affixes": [a["name"] for a in affixes[:5]],
    }


if __name__ == "__main__":
    summary = parse_and_save()
    print(json.dumps(summary, ensure_ascii=False, indent=2))
