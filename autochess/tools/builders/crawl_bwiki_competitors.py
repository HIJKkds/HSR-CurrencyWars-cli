# -*- coding: utf-8 -*-
"""抓取 BWIKI「竞争对手一览」页面，生成 Boss 与敌人词条 JSON。"""
from __future__ import annotations
import datetime, html, html.parser, pathlib, re, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from tools._common import DATA_DIR, build_headers, http_get_json, save_json
API_URL = ("https://wiki.biligame.com/sr/api.php?action=parse&page=%E7%AB%9E%E4%BA%89%E5%AF%B9%E6%89%8B%E4%B8%80%E8%A7%88&prop=text&format=json")
SOURCE_URL = "https://wiki.biligame.com/sr/%E7%AB%9E%E4%BA%89%E5%AF%B9%E6%89%8B%E4%B8%80%E8%A7%88"
class _WikiTableParser(html.parser.HTMLParser):
    def __init__(self):
        super().__init__(); self.tables = []; self._in_table = False; self._depth = 0; self._tbl = None; self._in_cap = False; self._in_row = False; self._row = []; self._in_cell = False; self._cell = None; self._link = None
    def handle_starttag(self, tag, attrs):
        am = {k: (v or "") for k, v in attrs}
        if tag == "table":
            if not self._in_table and "wikitable" in am.get("class", ""): self._in_table = True; self._depth = 1; self._tbl = {"caption": "", "rows": []}
            elif self._in_table: self._depth += 1
            return
        if not self._in_table or self._depth != 1: return
        if tag == "caption": self._in_cap = True
        elif tag == "tr": self._in_row = True; self._row = []
        elif tag in ("td", "th") and self._in_row: self._in_cell = True; self._cell = {"tag": tag, "text_parts": [], "items": []}
        elif tag == "a" and self._in_cell and self._cell is not None: self._link = {"title": am.get("title", "").strip(), "href": am.get("href", "").strip(), "icon": ""}
        elif tag == "img" and self._in_cell and self._cell is not None:
            src = am.get("src", "").strip(); alt = am.get("alt", "").strip()
            if self._link is not None:
                self._link["icon"] = src
                if not self._link["title"] and alt: self._link["title"] = re.sub(r"\.(png|jpg|jpeg|webp)$", "", alt, flags=re.I)
            else: self._cell["items"].append({"name": re.sub(r"\.(png|jpg|jpeg|webp)$", "", alt, flags=re.I), "icon": src, "href": ""})
        elif tag == "br" and self._in_cell and self._cell is not None: self._cell["text_parts"].append("\n")
    def handle_endtag(self, tag):
        if tag == "table" and self._in_table:
            self._depth -= 1
            if self._depth == 0: (self.tables.append(self._tbl) if self._tbl is not None else None); self._in_table = False; self._tbl = None
            return
        if not self._in_table or self._depth != 1: return
        if tag == "caption": self._in_cap = False
        elif tag == "a" and self._in_cell and self._link is not None and self._cell is not None:
            (self._cell["items"].append({"name": self._link["title"], "icon": self._link["icon"], "href": self._link["href"]}) if (self._link["title"] or self._link["icon"]) else None); self._link = None
        elif tag in ("td", "th") and self._in_cell and self._cell is not None:
            self._row.append({"tag": self._cell["tag"], "text": re.sub(r"\n+", "\n", re.sub(r"[ \t]+", " ", html.unescape("".join(self._cell["text_parts"])).strip())), "items": self._cell["items"]})
            self._in_cell = False; self._cell = None
        elif tag == "tr" and self._in_row:
            (self._tbl["rows"].append(self._row) if (self._row and self._tbl is not None) else None); self._in_row = False; self._row = []
    def handle_data(self, data):
        if not self._in_table or self._depth != 1: return
        if self._in_cap and self._tbl is not None: self._tbl["caption"] += data
        elif self._in_cell and self._cell is not None: self._cell["text_parts"].append(data)
def fetch_html(): return http_get_json(API_URL, timeout=20, headers=build_headers(accept="application/json"))["parse"]["text"]["*"]
def _clean_enemy_name(raw): return re.sub(r"（敌方）|\(敌方\)", "", str(raw or "").strip()).strip()
def parse_and_save(html_text=None, out_dir=DATA_DIR):
    html_text = fetch_html() if html_text is None else html_text
    parser = _WikiTableParser(); parser.feed(html_text)
    if len(parser.tables) < 2: raise RuntimeError(f"页面结构异常：仅解析到 {len(parser.tables)} 张 wikitable")
    now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z"); competitors = []; by_group_name = {}; unique_bosses = {}
    for row in parser.tables[0]["rows"]:
        if len(row) < 4 or row[0]["tag"] == "th": continue
        if not (group_name := row[0]["text"].strip()): continue
        boss_items = [{"name": _clean_enemy_name(it["name"]), "raw_title": it["name"], "icon": it["icon"]} for it in row[1]["items"] if it.get("name")]
        entry = {"group_name": group_name, "bosses": boss_items, "boss_names": [b["name"] for b in boss_items], "elite_enemies": [_clean_enemy_name(it["name"]) for it in row[2]["items"] if it.get("name")], "normal_enemies": [_clean_enemy_name(it["name"]) for it in row[3]["items"] if it.get("name")]}
        competitors.append(entry); by_group_name[group_name] = entry
        for b in boss_items:
            ub = unique_bosses.setdefault(b["name"], {"name": b["name"], "raw_title": b["raw_title"], "icon": b["icon"], "groups": []})
            if group_name not in ub["groups"]: ub["groups"].append(group_name)
    boss_payload = {"schema_version": "1.0", "source": SOURCE_URL, "fetched_at": now_iso, "total_groups": len(competitors), "total_unique_bosses": len(unique_bosses), "competitors": competitors, "by_group_name": by_group_name, "by_boss_name": unique_bosses}
    affixes = []; by_affix_name = {}
    for row in parser.tables[1]["rows"]:
        if len(row) < 3 or row[0]["tag"] == "th": continue
        if not (name := row[1]["text"].strip()): continue
        item = {"name": name, "description": row[2]["text"].strip(), "icon": row[0]["items"][0]["icon"] if row[0]["items"] else ""}
        affixes.append(item); by_affix_name[name] = item
    affix_payload = {"schema_version": "1.0", "source": SOURCE_URL, "fetched_at": now_iso, "total_count": len(affixes), "affixes": affixes, "by_name": by_affix_name}
    out_dir.mkdir(parents=True, exist_ok=True); boss_path = out_dir / "bwiki_bosses.json"; affix_path = out_dir / "bwiki_affixes.json"
    save_json(boss_path, boss_payload, indent=2, newline=True); save_json(affix_path, affix_payload, indent=2, newline=True)
    return {"boss_path": str(boss_path), "affix_path": str(affix_path), "total_groups": len(competitors), "total_unique_bosses": len(unique_bosses), "total_affixes": len(affixes), "sample_groups": [c["group_name"] for c in competitors[:5]], "sample_affixes": [a["name"] for a in affixes[:5]]}
if __name__ == "__main__":
    print(json.dumps(parse_and_save(), ensure_ascii=False, indent=2))
