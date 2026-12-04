# -*- coding: utf-8 -*-
"""抓取米游社《货币战争·入画奇航》专题页 (8195) 的全量装备数据。"""
from __future__ import annotations
import datetime, html.parser, json, pathlib, re, sys, urllib.parse
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from tools._common import DATA_DIR, build_headers, http_get_json, save_json
API_URL, SOURCE_URL = "https://api-static.mihoyo.com/common/blackboard/sr_wiki/v1/content/info?app_sn=sr_wiki&content_id=8195", "https://bbs.mihoyo.com/sr/wiki/content/8195/detail?bbs_presentation_style=no_header"
class _GridTableParser(html.parser.HTMLParser):
    def __init__(self): super().__init__(); self.rows = []; self._in_tr = False; self._in_cell = False; self._cur_row = []; self._cur_cell = None
    def handle_starttag(self, tag, attrs):
        am = {k: (v or "") for k, v in attrs}
        if tag == "tr": self._in_tr = True; self._cur_row = []
        elif tag in ("td", "th") and self._in_tr: self._in_cell = True; self._cur_cell = {"tag": tag, "rowspan": max(1, int(am.get("rowspan") or 1)), "colspan": max(1, int(am.get("colspan") or 1)), "parts": [], "imgs": []}
        elif tag == "img" and self._in_cell and self._cur_cell is not None and am.get("src", "").strip(): self._cur_cell["imgs"].append(am["src"].strip())
        elif tag in ("br", "p", "div", "li") and self._in_cell and self._cur_cell is not None and self._cur_cell["parts"] and not self._cur_cell["parts"][-1].endswith("\n"): self._cur_cell["parts"].append("\n")
    def handle_endtag(self, tag):
        if tag in ("td", "th") and self._in_cell and self._cur_cell is not None:
            lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in html.unescape("".join(self._cur_cell["parts"])).splitlines()]
            self._cur_row.append({"tag": self._cur_cell["tag"], "rowspan": self._cur_cell["rowspan"], "colspan": self._cur_cell["colspan"], "text": "\n".join(ln for ln in lines if ln), "imgs": self._cur_cell["imgs"]}); self._in_cell = False; self._cur_cell = None
        elif tag == "tr" and self._in_tr: self.rows.append(self._cur_row) if self._cur_row else None; self._in_tr = False; self._cur_row = []
    def handle_data(self, data): self._cur_cell["parts"].append(data) if (self._in_cell and self._cur_cell is not None) else None
    def to_expanded_grid(self):
        grid = []
        for r_idx, raw_row in enumerate(self.rows):
            grid.extend([] for _ in range(max(0, r_idx + 1 - len(grid)))); c_idx = 0
            for cell in raw_row:
                while c_idx < len(grid[r_idx]) and grid[r_idx][c_idx] is not None: c_idx += 1
                for dr in range(cell["rowspan"]):
                    while len(grid) <= r_idx + dr: grid.append([])
                    while len(grid[r_idx + dr]) < c_idx + cell["colspan"]: grid[r_idx + dr].append(None)
                    for dc in range(cell["colspan"]): grid[r_idx + dr][c_idx + dc] = cell
                c_idx += cell["colspan"]
        return [[c if c is not None else {"text": "", "imgs": []} for c in r] for r in grid]
def fetch_raw_8195(): return http_get_json(API_URL, timeout=20, headers=build_headers(referer="https://bbs.mihoyo.com/"))
def parse_and_save(raw_doc=None, out_dir=DATA_DIR):
    raw_doc = fetch_raw_8195() if raw_doc is None else raw_doc
    contents = raw_doc.get("data", {}).get("content", {}).get("contents", []); eq_section = next((c for c in contents if "装备" in str(c.get("name", ""))), None)
    if eq_section is None: raise RuntimeError("未在 8195 专题页中找到「装备」板块")
    eq_html = str(eq_section.get("text", "")); table_html = eq_html; blobs = re.findall(r'data-data="([^"]+)"', eq_html)
    if blobs and isinstance(decoded := json.loads(urllib.parse.unquote(blobs[0])), list) and decoded and isinstance(decoded[0].get("data"), dict): table_html = str(decoded[0]["data"].get("text", eq_html))
    parser = _GridTableParser(); parser.feed(table_html); grid = parser.to_expanded_grid()
    headers: list = []; equipment: list = []; by_name: dict = {}; category_counts: dict = {}
    for r_idx, row in enumerate(grid):
        texts = [c["text"] for c in row]
        if r_idx == 0: headers = texts; continue
        if len(row) < 3: continue
        category = texts[0].replace("\n", "").strip(); name_raw = texts[1].strip(); detail = texts[2].strip()
        if not name_raw or name_raw == "装备名称": continue
        name = name_raw.splitlines()[0].strip(); icon = row[1]["imgs"][0] if row[1].get("imgs") else ""
        m_rec = re.search(r"(?:合成(?:公式|方式|配方)?|由)[：:\s]*([^\n]+)", detail); recipe = [p.strip(" 【】[]()（）") for p in re.split(r"[+＋、,，/]+", m_rec.group(1)) if p.strip(" 【】[]()（）")] if m_rec else []
        entry = {"name": name, "category": category, "description": detail, "icon": icon, **({"recipe_hint": recipe} if recipe else {})}
        equipment.append(entry); by_name[name] = entry; category_counts[category] = category_counts.get(category, 0) + 1
    payload = {"schema_version": "1.0", "source": SOURCE_URL, "content_id": 8195, "fetched_at": datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z"), "headers": headers, "total_count": len(equipment), "category_summary": category_counts, "equipment": equipment, "by_name": by_name}
    out_dir.mkdir(parents=True, exist_ok=True); out_path = out_dir / "sr_wiki_equipment_8195.json"; save_json(out_path, payload, indent=2, newline=True)
    return {"out_path": str(out_path), "headers": headers, "total_count": len(equipment), "category_summary": category_counts, "samples": equipment[:3]}
if __name__ == "__main__":
    print(json.dumps(parse_and_save(), ensure_ascii=False, indent=2))
