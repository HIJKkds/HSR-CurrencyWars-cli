# -*- coding: utf-8 -*-
"""scripts/fetch_nanoka_hsr_stats.py - Polite, resumable fetcher for HSR base stats from hsr.nanoka.cc.

Design principles (anti-rate-limit / gentle by default):
  - Strictly single-threaded (zero concurrency)
  - Randomized human-like sleep between requests (default 1.8s - 3.2s)
  - Exponential backoff on HTTP 429 / 5xx
  - Incremental checkpointing every 5 items + clean Ctrl+C resume (never re-fetches saved IDs)
  - Targets ONLY the 61 Currency Wars SSOT characters + matched Currency Wars bosses/monsters

Usage:
  python scripts/fetch_nanoka_hsr_stats.py --dry-run
  python scripts/fetch_nanoka_hsr_stats.py --chars-only
  python scripts/fetch_nanoka_hsr_stats.py --include-monsters
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
SSOT_DIR = REPO_ROOT / "autochess" / "data" / "ssot"
DEFAULT_OUT = SSOT_DIR / "nanoka_hsr_base_stats.json"

BASE_ORIGIN = "https://static.nanoka.cc"
DEFAULT_HSR_VERSION = "4.7"

# Curated Currency Wars S2 fixed faction mobs & encounter elites (avoids scraping all 665 monsters)
CW_FIXED_MONSTERS: Tuple[str, ...] = (
    # 自动机兵 (Belobog)
    "自动机兵「甲虫」", "自动机兵「战犬」", "自动机兵「蜘蛛」", "自动机兵「齿狼」", "自动机兵「灰熊」",
    # 丰饶孽物 & 仙舟
    "魔阴身士卒", "药王秘传•炼形者", "丰饶灵兽•奎木", "丰饶灵兽•长右", "丰饶灵兽•娄金", "金人司阍", "金人勾魂使",
    # 惊梦剧团
    "惊梦剧团的圆幕先生", "发条木偶", "气泡犬", "惊梦剧团的「甜猿泰山」", "惊梦剧团的「暴龙厨师」",
    # 黑潮 & 泰坦眷属
    "黑潮参议", "黑潮蚀斧", "黑潮朽弓", "天谴斗士", "月下天马", "日光狮",
    # 公司 & 反物质军团
    "资深员工•组长", "虚卒•践踏者", "虚卒•篡改者", "虚卒•掠夺者", "蚕食者之影", "外宇宙之炎", "外宇宙之冰",
    # 二相乐园 (S2) & 回归首领
    "合金帕姆", "贪欢的神颅", "渊兽原体", "喜剧的残渣", "狂兽的胚芽", "乐变化天人", "喜剧学家", "步离战首•呼雷",
)
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
    "Referer": "https://hsr.nanoka.cc/",
}

# Candidate static index paths used by nanoka/hakush-style HSR static DBs
def _char_index_candidates(ver: str) -> Tuple[str, ...]:
    return (
        f"https://static.nanoka.cc/hsr/{ver}/character.json",
        f"https://hsr.nanoka.cc/data/chs/character.json",
        f"https://hsr.nanoka.cc/data/character.json",
    )


def _monster_index_candidates(ver: str) -> Tuple[str, ...]:
    return (
        f"https://static.nanoka.cc/hsr/{ver}/monster.json",
        f"https://hsr.nanoka.cc/data/chs/monster.json",
        f"https://hsr.nanoka.cc/data/monster.json",
    )


def _norm_name(s: str) -> str:
    return re.sub(r"[\s·•・★☆「」『』《》\[\]()（）\-_:：,，.。@]", "", str(s or "")).lower()


def _polite_sleep(min_s: float, max_s: float) -> None:
    if max_s <= 0:
        return
    lo = max(0.0, min_s)
    hi = max(lo, max_s)
    time.sleep(random.uniform(lo, hi))


def _http_get_json(url: str, *, timeout: float = 25.0, max_retries: int = 3) -> Optional[Any]:
    backoff = 5.0
    for attempt in range(max_retries):
        req = urllib.request.Request(url, headers=HEADERS, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                return json.loads(raw)
        except urllib.error.HTTPError as exc:
            if exc.code in (404, 410):
                return None
            if exc.code in (429, 500, 502, 503, 504) and attempt + 1 < max_retries:
                wait = backoff * (2.0 ** attempt) + random.uniform(0.5, 2.0)
                print(f"  [HTTP {exc.code}] backing off {wait:.1f}s for {url}", flush=True)
                time.sleep(wait)
                continue
            print(f"  [HTTP {exc.code}] failed: {url}", flush=True)
            return None
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            if attempt + 1 < max_retries:
                wait = backoff * (1.5 ** attempt)
                print(f"  [Retry {attempt + 1}] {type(exc).__name__} on {url}, sleeping {wait:.1f}s", flush=True)
                time.sleep(wait)
                continue
            print(f"  [Error] {type(exc).__name__} on {url}", flush=True)
            return None
    return None


def _discover_index(candidates: Sequence[str], *, min_delay: float, max_delay: float) -> Tuple[Optional[str], Optional[Any]]:
    for url in candidates:
        data = _http_get_json(url)
        if data is not None:
            # e.g. https://static.nanoka.cc/hsr/4.7/character.json -> https://static.nanoka.cc/hsr/4.7/zh/character
            base_dir = url.rsplit("/", 1)[0]
            kind = url.rsplit("/", 1)[1].replace(".json", "")
            prefix = f"{base_dir}/zh/{kind}" if "static.nanoka.cc" in url else f"{base_dir}/{kind}"
            return prefix, data
        _polite_sleep(min_delay * 0.5, max_delay * 0.5)
    return None, None


def _extract_index_entries(index_data: Any) -> Dict[str, str]:
    """Return {id_str: cn_name} from either dict-keyed or list-keyed index JSON."""
    out: Dict[str, str] = {}
    if isinstance(index_data, dict):
        for k, v in index_data.items():
            if isinstance(v, dict):
                name = (
                    v.get("zh")
                    or v.get("cn")
                    or v.get("chs")
                    or v.get("name")
                    or (v.get("Name") if isinstance(v.get("Name"), str) else None)
                    or (v.get("name", {}).get("cn") if isinstance(v.get("name"), dict) else None)
                    or ""
                )
                if name:
                    out[str(k)] = str(name).strip()
    elif isinstance(index_data, list):
        for v in index_data:
            if isinstance(v, dict) and v.get("id") is not None:
                name = v.get("zh") or v.get("cn") or v.get("chs") or v.get("name") or ""
                if name:
                    out[str(v["id"])] = str(name).strip()
    return out


def _compute_lv80_char_stats(detail: Mapping[str, Any]) -> Dict[str, Any]:
    """Extract Level-80 base HP/ATK/DEF/SPD/taunt and max_energy from nanoka character JSON."""
    max_energy = detail.get("SPNeed") or detail.get("sp_need") or detail.get("max_energy") or detail.get("Energy")
    # Stats often live under Stats["6"] (ascension 6) with Base + Add * 79
    stats_block = detail.get("Stats") or detail.get("stats") or {}
    asc = None
    if isinstance(stats_block, dict):
        asc = stats_block.get("6") or stats_block.get(6)
        if asc is None and stats_block:
            asc = stats_block[sorted(stats_block.keys(), key=lambda x: str(x))[-1]]
    elif isinstance(stats_block, list) and stats_block:
        asc = stats_block[-1]

    def _lv80(base_keys: Sequence[str], add_keys: Sequence[str]) -> Optional[float]:
        if not isinstance(asc, Mapping):
            return None
        b = next((asc.get(k) for k in base_keys if asc.get(k) is not None), None)
        a = next((asc.get(k) for k in add_keys if asc.get(k) is not None), 0.0)
        if b is None:
            return None
        try:
            return round(float(b) + float(a or 0.0) * 79.0, 2)
        except (TypeError, ValueError):
            return None

    base_spd = None
    if isinstance(asc, Mapping):
        for k in ("SpeedBase", "speed_base", "Speed", "spd"):
            if asc.get(k) is not None:
                try:
                    base_spd = round(float(asc[k]), 2)
                    break
                except (TypeError, ValueError):
                    pass
    taunt = None
    if isinstance(asc, Mapping):
        for k in ("BaseAggro", "base_aggro", "Taunt", "taunt"):
            if asc.get(k) is not None:
                try:
                    taunt = round(float(asc[k]), 2)
                    break
                except (TypeError, ValueError):
                    pass

    return {
        "max_energy": int(round(float(max_energy))) if max_energy is not None else None,
        "base_spd": base_spd,
        "base_hp_lv80": _lv80(("HPBase", "hp_base"), ("HPAdd", "hp_add")),
        "base_atk_lv80": _lv80(("AttackBase", "attack_base", "ATKBase"), ("AttackAdd", "attack_add", "ATKAdd")),
        "base_def_lv80": _lv80(("DefenceBase", "DefenseBase", "defence_base", "defense_base", "def_base"), ("DefenceAdd", "DefenseAdd", "defence_add", "defense_add", "def_add")),
        "taunt": taunt,
    }


def _extract_monster_stats(detail: Mapping[str, Any]) -> Dict[str, Any]:
    """Extract normalized monster base stats, multipliers, speed, toughness, and weaknesses."""
    child: Mapping[str, Any] = {}
    raw_child = detail.get("Child") if detail.get("Child") is not None else detail.get("child")
    if isinstance(raw_child, list) and raw_child and isinstance(raw_child[0], Mapping):
        child = raw_child[0]
    elif isinstance(raw_child, Mapping) and raw_child:
        first_v = next(iter(raw_child.values()))
        if isinstance(first_v, Mapping):
            child = first_v

    def _first(keys: Sequence[str]) -> Any:
        for src in (detail, child):
            for k in keys:
                if src.get(k) is not None:
                    return src[k]
        return None

    weak = _first(("Weak", "weak", "weaknesses", "stance_weak_list", "StanceWeakList")) or ()
    return {
        "rank": _first(("rank", "Rank")),
        "hp_base": _first(("hp_base", "HPBase")),
        "atk_base": _first(("attack_base", "AttackBase")),
        "def_base": _first(("defence_base", "defense_base", "DefenceBase", "DefenseBase")),
        "spd_base": _first(("speed_base", "SpeedBase", "speed_modify_value", "SpeedModifyValue", "Speed")),
        "toughness": _first(("stance_base", "StanceBase", "stance_value", "StanceValue", "Toughness")),
        "stance_count": _first(("stance_count", "StanceCount")),
        "hp_ratio": _first(("hp_modify_ratio", "HPModifyRatio", "hp_ratio")),
        "atk_ratio": _first(("attack_modify_ratio", "AttackModifyRatio", "atk_ratio")),
        "def_ratio": _first(("defence_modify_ratio", "DefenceModifyRatio", "def_ratio")),
        "weaknesses": list(weak) if isinstance(weak, (list, tuple)) else [],
    }


def _load_target_names(ssot_dir: Path, extra_monsters: Sequence[str]) -> Tuple[List[str], List[str]]:
    chars_doc = json.loads((ssot_dir / "characters_ssot.json").read_text(encoding="utf-8"))
    char_names = sorted((chars_doc.get("characters") or {}).keys())

    monster_names: List[str] = []
    boss_p = ssot_dir / "bosses_affixes_ssot.json"
    if boss_p.is_file():
        bdoc = json.loads(boss_p.read_text(encoding="utf-8"))
        monster_names.extend(sorted((bdoc.get("bosses") or {}).keys()))
    for m in CW_FIXED_MONSTERS:
        if m not in monster_names:
            monster_names.append(m)
    for m in extra_monsters:
        s = str(m).strip()
        if s and s not in monster_names:
            monster_names.append(s)
    return char_names, monster_names


def _match_targets(targets: Sequence[str], index_entries: Mapping[str, str]) -> List[Tuple[str, str, str]]:
    """Match SSOT names against nanoka index {id: cn_name}; returns [(ssot_name, nanoka_id, nanoka_name)]."""
    norm_to_id: Dict[str, Tuple[str, str]] = {}
    for nid, nname in index_entries.items():
        nk = _norm_name(nname)
        if nk and nk not in norm_to_id:
            norm_to_id[nk] = (nid, nname)

    matched: List[Tuple[str, str, str]] = []
    for t in targets:
        tk = _norm_name(t)
        if tk in norm_to_id:
            nid, nname = norm_to_id[tk]
            matched.append((t, nid, nname))
            continue
        # Substring fallback for prefixed names (e.g., 「星核猎手」卡芙卡 -> 卡芙卡)
        for nk, (nid, nname) in norm_to_id.items():
            if len(nk) >= 2 and (nk in tk or tk in nk):
                matched.append((t, nid, nname))
                break
    return matched


def _save_checkpoint(out_path: Path, state: Dict[str, Any]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(out_path)


def main() -> None:
    ap = argparse.ArgumentParser(description="Polite, resumable fetcher for HSR base stats from hsr.nanoka.cc")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--version", type=str, default=DEFAULT_HSR_VERSION, help="HSR static DB version on static.nanoka.cc (default 4.7)")
    ap.add_argument("--min-delay", type=float, default=1.8, help="Minimum sleep seconds between requests")
    ap.add_argument("--max-delay", type=float, default=3.2, help="Maximum sleep seconds between requests")
    ap.add_argument("--chars-only", action="store_true", help="Fetch only the 61 Currency Wars characters")
    ap.add_argument("--include-monsters", action="store_true", help="Also fetch matched Currency Wars bosses/monsters")
    ap.add_argument("--monster", action="append", default=[], help="Extra monster name(s) to include")
    ap.add_argument("--dry-run", action="store_true", help="Only fetch index JSON and print matched IDs")
    args = ap.parse_args()

    state: Dict[str, Any] = {"source": BASE_ORIGIN, "characters": {}, "monsters": {}}
    if args.out.is_file():
        try:
            loaded = json.loads(args.out.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                state.update(loaded)
                state.setdefault("characters", {})
                state.setdefault("monsters", {})
        except Exception:
            pass

    char_targets, monster_targets = _load_target_names(SSOT_DIR, args.monster)
    print(f"Loaded targets: {len(char_targets)} characters, {len(monster_targets)} bosses/monsters", flush=True)

    # 1. Discover & match character index (1 HTTP request)
    c_prefix, c_index = _discover_index(_char_index_candidates(args.version), min_delay=args.min_delay, max_delay=args.max_delay)
    if c_index is None or c_prefix is None:
        print("Could not locate static character index JSON on hsr.nanoka.cc; check network or endpoint path.", flush=True)
        sys.exit(1)
    c_entries = _extract_index_entries(c_index)
    c_matched = _match_targets(char_targets, c_entries)
    print(f"Character index found ({c_prefix}): {len(c_entries)} total, matched {len(c_matched)}/{len(char_targets)}", flush=True)

    # 2. Optional monster index
    m_prefix, m_matched = None, []
    if args.include_monsters and not args.chars_only:
        _polite_sleep(args.min_delay, args.max_delay)
        m_prefix, m_index = _discover_index(_monster_index_candidates(args.version), min_delay=args.min_delay, max_delay=args.max_delay)
        if m_index is not None and m_prefix is not None:
            m_entries = _extract_index_entries(m_index)
            m_matched = _match_targets(monster_targets, m_entries)
            print(f"Monster index found ({m_prefix}): {len(m_entries)} total, matched {len(m_matched)}/{len(monster_targets)}", flush=True)

    if args.dry_run:
        pending_c = [t for t, _, _ in c_matched if t not in state["characters"]]
        pending_m = [t for t, _, _ in m_matched if t not in state["monsters"]]
        print(f"[DRY-RUN] Pending requests: {len(pending_c)} chars, {len(pending_m)} monsters")
        return

    try:
        fetched = 0
        for ssot_name, nid, nname in c_matched:
            if ssot_name in state["characters"]:
                continue
            _polite_sleep(args.min_delay, args.max_delay)
            url = f"{c_prefix}/{nid}.json"
            detail = _http_get_json(url)
            if isinstance(detail, Mapping):
                parsed = _compute_lv80_char_stats(detail)
                parsed["nanoka_id"] = nid
                parsed["nanoka_name"] = nname
                state["characters"][ssot_name] = parsed
                fetched += 1
                print(
                    f"  [CHAR {len(state['characters'])}/{len(c_matched)}] {ssot_name} (id={nid}) "
                    f"spd={parsed['base_spd']} energy={parsed['max_energy']}",
                    flush=True,
                )
                if fetched % 5 == 0:
                    _save_checkpoint(args.out, state)

        if m_prefix and m_matched:
            for ssot_name, nid, nname in m_matched:
                if ssot_name in state["monsters"]:
                    continue
                _polite_sleep(args.min_delay, args.max_delay)
                url = f"{m_prefix}/{nid}.json"
                detail = _http_get_json(url)
                if isinstance(detail, Mapping):
                    parsed = _extract_monster_stats(detail)
                    parsed["nanoka_id"] = nid
                    parsed["nanoka_name"] = nname
                    state["monsters"][ssot_name] = parsed
                    fetched += 1
                    print(
                        f"  [MONSTER {len(state['monsters'])}/{len(m_matched)}] {ssot_name} (id={nid}) "
                        f"spd={parsed['spd_base']} tough={parsed['toughness']}",
                        flush=True,
                    )
                    if fetched % 5 == 0:
                        _save_checkpoint(args.out, state)
    except KeyboardInterrupt:
        print("\nInterrupted by user; saving checkpoint...", flush=True)
    finally:
        _save_checkpoint(args.out, state)
        print(f"Saved {args.out}: {len(state['characters'])} chars, {len(state['monsters'])} monsters.", flush=True)


if __name__ == "__main__":
    main()
