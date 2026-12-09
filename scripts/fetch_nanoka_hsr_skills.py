# -*- coding: utf-8 -*-
"""scripts/fetch_nanoka_hsr_skills.py - Polite, resumable fetcher for HSR real skill multipliers & mechanics.

Reads the 59 already-matched nanoka_id entries from autochess/data/ssot/nanoka_hsr_base_stats.json
and fetches each character's Lv6(Basic) / Lv10(Skill/Ult/Talent/Memosprite) skill numbers,
target tags, toughness values, energy regen, SP cost/gain, and rendered descriptions.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
SSOT_DIR = REPO_ROOT / "autochess" / "data" / "ssot"
BASE_STATS_PATH = SSOT_DIR / "nanoka_hsr_base_stats.json"
OUT_PATH = SSOT_DIR / "nanoka_hsr_skills.json"

DEFAULT_VER = "4.7"
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (compatible; Google-Agent; "
        "+https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"
    ),
    "Accept": "application/json, text/plain, */*",
    "Referer": "https://hsr.nanoka.cc/",
}


def _strip_tags(text: str) -> str:
    s = re.sub(r"<[^>]+>", "", str(text or ""))
    return re.sub(r"\s+", " ", s).strip()


def _render_desc(desc: str, params: List[float]) -> str:
    text = _strip_tags(desc)
    if not params:
        return text

    def _repl(m: re.Match) -> str:
        idx = int(m.group(1)) - 1
        fmt = m.group(2) or ""
        pct = m.group(3) or ""
        if idx < 0 or idx >= len(params):
            return m.group(0)
        val = float(params[idx])
        if pct == "%":
            val *= 100.0
            if "f1" in fmt:
                return f"{val:.1f}%"
            if "f2" in fmt:
                return f"{val:.2f}%"
            return f"{val:.0f}%" if abs(val - round(val)) < 1e-4 else f"{val:.1f}%"
        if "f1" in fmt:
            return f"{val:.1f}"
        if "f2" in fmt:
            return f"{val:.2f}"
        return f"{val:.0f}" if abs(val - round(val)) < 1e-4 else f"{val:.2f}"

    return re.sub(r"#(\d+)\[([^\]]+)\](%?)", _repl, text)


def _pick_level_params(level_map: Any, skill_type: str) -> Tuple[int, List[float]]:
    if not isinstance(level_map, dict) or not level_map:
        return 0, []
    preferred = ["6", "7", "5", "1"] if skill_type == "Normal" else ["10", "12", "8", "6", "1"]
    for k in preferred:
        if k in level_map and isinstance(level_map[k], dict):
            pl = level_map[k].get("param_list") or []
            return int(k), [float(x) for x in pl if isinstance(x, (int, float))]
    last_k = sorted(level_map.keys(), key=lambda x: int(x) if str(x).isdigit() else 0)[-1]
    entry = level_map.get(last_k) or {}
    pl = entry.get("param_list") or []
    return (int(last_k) if str(last_k).isdigit() else 0), [float(x) for x in pl if isinstance(x, (int, float))]


def _extract_skill(sid: str, raw: Dict[str, Any]) -> Dict[str, Any]:
    stype = str(raw.get("type") or "")
    if not stype:
        tname = str(raw.get("type_name") or "")
        if "天赋" in tname:
            stype = "Talent"
        elif "普攻" in tname:
            stype = "Normal"
        elif "战技" in tname:
            stype = "BPSkill"
        elif "终结技" in tname:
            stype = "Ultra"
        elif "忆灵" in tname:
            stype = "Memosprite"
        elif "欢愉" in tname:
            stype = "Elation"
    lvl, params = _pick_level_params(raw.get("level"), stype)
    rendered = _render_desc(str(raw.get("desc") or ""), params)
    simple = _strip_tags(str(raw.get("simple_desc") or ""))
    stance = raw.get("show_stance_list") or []
    stance_nums = [float(x) for x in stance if isinstance(x, (int, float))]
    return {
        "id": str(sid),
        "name": str(raw.get("name") or ""),
        "type": stype,
        "type_name": str(raw.get("type_name") or ""),
        "tag": str(raw.get("tag") or ""),
        "sp_base": raw.get("sp_base"),
        "bp_need": raw.get("bp_need"),
        "bp_add": raw.get("bp_add"),
        "stance": stance_nums,
        "level": lvl,
        "params": params,
        "desc": rendered,
        "simple_desc": simple,
    }


def _http_get_json(url: str, timeout: float = 20.0) -> Optional[Dict[str, Any]]:
    backoff = 3.0
    for attempt in range(3):
        req = urllib.request.Request(url, headers=HEADERS, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if attempt < 2:
                time.sleep(backoff)
                backoff *= 2
        except Exception:
            if attempt < 2:
                time.sleep(backoff)
                backoff *= 2
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ver", default=DEFAULT_VER)
    ap.add_argument("--min-delay", type=float, default=0.35)
    ap.add_argument("--max-delay", type=float, default=0.70)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    base = json.loads(BASE_STATS_PATH.read_text(encoding="utf-8"))
    chars_meta = base.get("characters") or {}

    if OUT_PATH.exists():
        state = json.loads(OUT_PATH.read_text(encoding="utf-8"))
    else:
        state = {"source": f"static.nanoka.cc/hsr/{args.ver}/zh/character", "characters": {}}
    saved: Dict[str, Any] = state.setdefault("characters", {})

    pending = [(name, info) for name, info in chars_meta.items() if name not in saved and info.get("nanoka_id")]
    if args.limit > 0:
        pending = pending[: args.limit]
    print(f"Total chars: {len(chars_meta)}, already saved: {len(saved)}, pending: {len(pending)}", flush=True)

    for idx, (ssot_name, info) in enumerate(pending, 1):
        nid = str(info["nanoka_id"])
        url = f"https://static.nanoka.cc/hsr/{args.ver}/zh/character/{nid}.json"
        raw = _http_get_json(url)
        if not raw:
            print(f"  [{idx}/{len(pending)}] MISS {ssot_name} (id={nid})", flush=True)
            continue

        skills_out: List[Dict[str, Any]] = []
        for sid, sraw in (raw.get("skills") or {}).items():
            if not isinstance(sraw, dict):
                continue
            st = str(sraw.get("type") or "")
            if st in ("Maze", "MazeNormal"):
                continue
            skills_out.append(_extract_skill(sid, sraw))

        memo_out: List[Dict[str, Any]] = []
        memo = raw.get("memosprite")
        if isinstance(memo, dict):
            ms = memo.get("skills") or {}
            if isinstance(ms, dict):
                for sid, sraw in ms.items():
                    if isinstance(sraw, dict):
                        memo_out.append(_extract_skill(sid, sraw))

        saved[ssot_name] = {
            "nanoka_id": nid,
            "nanoka_name": str(raw.get("name") or ssot_name),
            "rarity": raw.get("rarity"),
            "base_type": str(raw.get("base_type") or ""),
            "damage_type": str(raw.get("damage_type") or ""),
            "sp_need": raw.get("sp_need"),
            "skills": skills_out,
            "memosprite_skills": memo_out,
        }
        if idx % 5 == 0 or idx == len(pending):
            OUT_PATH.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"  [{idx}/{len(pending)}] saved {ssot_name} (id={nid}, skills={len(skills_out)}, memo={len(memo_out)})", flush=True)
        if idx < len(pending):
            time.sleep(random.uniform(args.min_delay, args.max_delay))

    OUT_PATH.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"DONE: {len(saved)}/{len(chars_meta)} characters saved to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
