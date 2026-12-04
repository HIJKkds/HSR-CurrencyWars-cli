# -*- coding: utf-8 -*-
"""tools/crawler.py - 米游社 SR WIKI / nanoka.cc / 通用网页图鉴爬虫与项目数据同步工具。"""
from __future__ import annotations
import argparse, concurrent.futures, html, json, os, pathlib, re, sys, time, urllib.parse
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from tools._common import DEFAULT_UA, build_headers, clean_rich_text, http_get_bytes, http_get_json, load_json, save_json
try:
    import trafilatura; from trafilatura.downloads import decode_file; HAS_TRAFILATURA = True
except ImportError: trafilatura = decode_file = None; HAS_TRAFILATURA = False
try:
    import requests; from requests.adapters import HTTPAdapter; from urllib3.util.retry import Retry; HAS_REQUESTS = True
except ImportError: requests = HTTPAdapter = Retry = None; HAS_REQUESTS = False
try:
    import markdown; HAS_MARKDOWN = True
except ImportError: markdown = None; HAS_MARKDOWN = False
PROJECT_ROOT = Path(__file__).resolve().parents[1]; DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_SEASONS_DIR = PROJECT_ROOT / "assets" / "seasons"
MIYOUSHE_WIKI_LIST_API = "https://api-static.mihoyo.com/common/blackboard/sr_wiki/v1/home/content/list"; MIYOUSHE_WIKI_DETAIL_API = "https://api-static.mihoyo.com/common/blackboard/sr_wiki/v1/content/info"
DEFAULT_MIYOUSHE_CHANNEL_OUTPUTS: Dict[int, str] = {238: "sr_wiki_investment_strategies.json", 239: "sr_wiki_investment_environments.json", 240: "sr_wiki_bonds.json"}
NANOKA_CATEGORIES = (("currency/role", "role"), ("currency/augment", "augment"), ("currency/item", "item"), ("currency/buff", "buff"), ("currency/trait", "trait"))
RARITY_DEFAULTS = {"棱彩": ("T1", 80), "黄金": ("T2", 60), "白银": ("T3", 40)}
def clean_text_formatting(raw_text: Optional[str]) -> str:
    return clean_rich_text(raw_text)
def _parse_filter_tags(ext_raw: Any) -> List[str]:
    try: ext_obj = json.loads(ext_raw) if isinstance(ext_raw, str) else ext_raw
    except Exception: return []
    if not ext_raw or not isinstance(ext_obj, dict): return []
    tags: List[str] = []
    for val in ext_obj.values():
        flt = val.get("filter") if isinstance(val, dict) else None
        if not isinstance(flt, dict): continue
        txt = flt.get("text")
        if isinstance(txt, str):
            try:
                parsed = json.loads(txt)
                if isinstance(parsed, list): tags.extend(str(x).strip() for x in parsed if str(x).strip())
            except Exception:
                if txt.strip(): tags.append(txt.strip())
        elif isinstance(txt, list): tags.extend(str(x).strip() for x in txt if str(x).strip())
    return tags
def _parse_tier_effects(raw_html: str) -> Tuple[List[int], List[Dict[str, Any]]]:
    text = clean_text_formatting(raw_html)
    if not text: return [], []
    breakpoints: List[int] = []; effects: List[Dict[str, Any]] = []
    for line in text.splitlines():
        line_clean = line.strip()
        if not line_clean: continue
        m = re.match(r"^(\d+)\s*[：:]\s*(.+)$", line_clean)
        if not m: effects.append({"count": None, "desc": line_clean}); continue
        tier_num = int(m.group(1))
        if tier_num not in breakpoints: breakpoints.append(tier_num)
        effects.append({"count": tier_num, "desc": m.group(2).strip()})
    breakpoints.sort()
    return breakpoints, effects
class TrafilaturaCrawler:
    """米游社 SR WIKI / nanoka.cc 货币战争图鉴 / 通用网页 / BWIKI 爬虫。"""
    def __init__(self, timeout: int = 15, user_agent: Optional[str] = None):
        self.timeout, self.api_version = timeout, "4.6.54"; self.user_agent = user_agent or DEFAULT_UA
    def _get_http_session(self, referer: Optional[str] = None) -> Optional[Any]:
        if not HAS_REQUESTS: return None
        session = requests.Session(); session.trust_env = False; retries = Retry(total=5, backoff_factor=0.3, status_forcelist=[429, 500, 502, 503, 504])
        for prefix in ("https://", "http://"): session.mount(prefix, HTTPAdapter(max_retries=retries))
        session.headers.update(build_headers(user_agent=self.user_agent, referer=referer))
        return session
    def _fetch_json(self, url: str, referer: Optional[str] = None, session: Optional[Any] = None) -> Any:
        sess = session or self._get_http_session(referer=referer)
        if sess is None: return http_get_json(url, timeout=self.timeout, headers=build_headers(user_agent=self.user_agent, referer=referer))
        resp = sess.get(url, timeout=self.timeout); resp.raise_for_status()
        return resp.json()
    def _resolve_docsify_url(self, url: str) -> Optional[str]:
        if "#/" not in url: return None
        base, fragment = url.split("#/", 1); fragment = fragment.split("?")[0].strip("/")
        return f"{base.rstrip('/')}/{fragment}.md" if fragment and not fragment.endswith((".md", ".html")) else None
    @staticmethod
    def is_miyoushe_wiki_url(url: str) -> bool: return "bbs.mihoyo.com/sr/wiki" in url
    @staticmethod
    def is_bwiki_currency_characters_url(url: str) -> bool:
        decoded = urllib.parse.unquote(url)
        return "wiki.biligame.com/sr/" in decoded and "角色一览（货币）" in decoded
    @staticmethod
    def parse_miyoushe_channel_ids(url: str) -> Tuple[Optional[int], Optional[int]]:
        m = re.search(r"/channel/map/(\d+)(?:/(\d+))?", url); return (int(m.group(1)), (int(m.group(2)) if m.group(2) else None)) if m else (None, None)
    @staticmethod
    def is_nanoka_currency_url(url: str) -> bool: return "nanoka.cc" in url and "currency" in url
    @staticmethod
    def get_nanoka_currency_category(url: str) -> Optional[str]: return next((cat for key, cat in NANOKA_CATEGORIES if key in url.lower()), None)
    def fetch_miyoushe_channel_tree(self, parent_channel_id: int = 209) -> Dict[str, Any]:
        payload = self._fetch_json(f"{MIYOUSHE_WIKI_LIST_API}?app_sn=sr_wiki&channel_id={parent_channel_id}", referer="https://bbs.mihoyo.com/")
        if payload.get("retcode") != 0: raise RuntimeError(f"米游社 WIKI 接口异常: {payload.get('retcode')} {payload.get('message')}")
        top_list = payload.get("data", {}).get("list", [])
        if not top_list: raise RuntimeError(f"未找到父频道 channel_id={parent_channel_id} 的数据")
        return top_list[0]
    def _parse_miyoushe_detail_blocks(self, content_obj: Dict[str, Any]) -> Dict[str, Any]:
        material_blocks: List[Dict[str, Any]] = []; desc_blocks: List[Dict[str, Any]] = []
        for tab in content_obj.get("contents") or []:
            for encoded in re.findall(r'data-data="([^"]+)"', tab.get("text") or ""):
                try: decoded = json.loads(urllib.parse.unquote(encoded))
                except Exception: continue
                for blk in (decoded if isinstance(decoded, list) else [decoded]):
                    if isinstance(blk, dict) and blk.get("partKey") == "main" and blk.get("tmplKey") == "material": material_blocks.append(blk.get("data") or {})
                    elif isinstance(blk, dict) and blk.get("partKey") == "desc" and blk.get("tmplKey") == "general": desc_blocks.append(blk.get("data") or {})
        primary_mat = material_blocks[0] if material_blocks else {}; primary_desc_blk = desc_blocks[0] if desc_blocks else {}; item_type = str(primary_mat.get("type") or "").strip(); material_names: List[str] = []
        for m in primary_mat.get("material") or [] if isinstance(primary_mat.get("material") or [], list) else []:
            nm = str(m.get("name") or "").strip() if isinstance(m, dict) else (m.strip() if isinstance(m, str) else "")
            if nm and nm not in material_names: material_names.append(nm)
        breakpoints, tier_effects = _parse_tier_effects(primary_desc_blk.get("text") or ""); variants: List[Dict[str, Any]] = []
        for idx, mblk in enumerate(material_blocks[1:] if len(material_blocks) > 1 else []):
            v_bp, v_eff = _parse_tier_effects(desc_blocks[idx].get("text") or "") if idx < len(desc_blocks) else ([], [])
            variants.append({"variant_name": str(mblk.get("rate") or f"规则{idx + 1}").strip(), "type": str(mblk.get("type") or item_type).strip(), "desc": clean_text_formatting(mblk.get("desc") or ""), "members": [str(m.get("name") or "").strip() for m in (mblk.get("material") or []) if isinstance(m, dict) and str(m.get("name") or "").strip()], "breakpoints": v_bp, "tier_effects": v_eff})
        return {"icon": (primary_mat.get("image") or content_obj.get("icon") or "").strip(), "rate": str(primary_mat.get("rate") or "").strip(), "type": item_type, "desc": clean_text_formatting(primary_mat.get("desc") or ""), "materials": material_names, "tier_title": str(primary_desc_blk.get("title") or "").strip(), "breakpoints": breakpoints, "tier_effects": tier_effects, "variants": variants}
    def _fetch_miyoushe_item_detail(self, item_stub: Dict[str, Any], parent_info: Dict[str, Any], child_info: Dict[str, Any], session: Optional[Any] = None) -> Dict[str, Any]:
        content_id = int(item_stub["content_id"]); title = str(item_stub.get("title") or "").strip(); detail_obj: Dict[str, Any] = {}; last_err: Optional[Exception] = None
        for attempt in range(3):
            try:
                payload = self._fetch_json(f"{MIYOUSHE_WIKI_DETAIL_API}?app_sn=sr_wiki&content_id={content_id}", referer="https://bbs.mihoyo.com/", session=session)
                if payload.get("retcode") == 0: detail_obj = payload.get("data", {}).get("content") or {}; break
            except Exception as exc: last_err = exc
            time.sleep(0.3 * (attempt + 1))
        if not detail_obj and last_err is not None: print(f"[-] 抓取词条 {content_id} ({title}) 失败: {last_err}，使用列表概要回退")
        parsed = self._parse_miyoushe_detail_blocks(detail_obj) if detail_obj else {"icon": item_stub.get("icon", ""), "rate": "", "type": child_info.get("name", ""), "desc": "", "materials": [], "tier_title": "", "breakpoints": [], "tier_effects": [], "variants": []}; filter_tags = _parse_filter_tags(detail_obj.get("ext") or item_stub.get("ext")); child_name = str(child_info.get("name") or "").strip()
        rarity, planes, tag_type = parsed["rate"], [], ""
        for tag in filter_tags:
            head, _, tail = tag.partition("/")
            if head == "品质/" and not rarity: rarity = tail.strip()
            elif head == "位面/": planes.append(f"位面[{tail.strip()}]")
            elif head == "类型/": tag_type = tail.strip()
        basic_info: Dict[str, Any] = {"图标": parsed["icon"] or item_stub.get("icon", "")}
        if child_name == "投资策略": basic_info["稀有度"], basic_info["类型"] = rarity, parsed["type"] or "投资策略"; basic_info["介绍"] = parsed["desc"]; basic_info["来源"] = ",".join(parsed["materials"]) if parsed["materials"] else ",".join(planes)
        elif child_name == "投资环境":
            if rarity: basic_info["稀有度"] = rarity
            basic_info["类型"], basic_info["介绍"] = parsed["type"] or "投资环境", parsed["desc"]
        else:
            if rarity: basic_info["稀有度"] = rarity
            resolved_type = parsed["type"]
            if child_name == "羁绊" and tag_type and (not resolved_type or "羁绊" not in resolved_type): resolved_type = tag_type
            basic_info["类型"], basic_info["介绍"] = resolved_type or tag_type or child_name, parsed["desc"]
            if parsed["materials"]: basic_info["来源"] = parsed["materials"]
        record: Dict[str, Any] = {"content_id": content_id, "title": str(detail_obj.get("title") or title).strip(), "url": f"https://bbs.mihoyo.com/sr/wiki/content/{content_id}/detail?bbs_presentation_style=no_header", "channel": {"parent_id": int(parent_info["id"]), "parent_name": str(parent_info.get("name") or "").strip(), "child_id": int(child_info["id"]), "child_name": child_name}, "basic_info": basic_info}
        if filter_tags: record["filter_tags"] = filter_tags
        if parsed["breakpoints"] or parsed["tier_effects"]: record["breakpoints"], record["tier_effects"] = parsed["breakpoints"], parsed["tier_effects"]
        if parsed["variants"]:
            all_members: List[str] = []
            for v in parsed["variants"]:
                for m in v.get("members", []):
                    if m not in all_members: all_members.append(m)
            if all_members: record["basic_info"]["来源"] = all_members
            record["variants"] = parsed["variants"]
        return record
    def scrape_miyoushe_wiki(self, parent_channel_id: int = 209, child_ids: Optional[Sequence[int]] = None, child_names: Optional[Sequence[str]] = None, output_dir: Optional[Union[str, Path]] = None, max_workers: int = 8) -> Dict[str, List[Dict[str, Any]]]:
        tree = self.fetch_miyoushe_channel_tree(parent_channel_id); parent_info = {"id": tree["id"], "name": tree.get("name", "")}; children = tree.get("children") or []
        if child_ids: selected_children = [c for c in children if int(c["id"]) in {int(x) for x in child_ids}]
        elif child_names: want_names = {str(x).strip() for x in child_names}; selected_children = [c for c in children if str(c.get("name") or "").strip() in want_names]
        else: selected_children = [c for c in children if int(c["id"]) in DEFAULT_MIYOUSHE_CHANNEL_OUTPUTS]
        if not selected_children: raise ValueError(f"父频道 {parent_channel_id} 下未匹配到目标子频道 (child_ids={child_ids}, child_names={child_names})")
        out_root = Path(output_dir) if output_dir else DEFAULT_DATA_DIR; out_root.mkdir(parents=True, exist_ok=True); session = self._get_http_session(referer="https://bbs.mihoyo.com/"); results: Dict[str, List[Dict[str, Any]]] = {}
        for child in selected_children:
            cid, cname = int(child["id"]), str(child.get("name") or f"channel_{int(child['id'])}").strip(); stubs = child.get("list") or []; print(f"\n[+] 开始抓取米游社 WIKI 子频道 [{cid}] {cname}，共 {len(stubs)} 条词条..."); indexed_records: List[Tuple[int, Dict[str, Any]]] = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
                future_map = {pool.submit(self._fetch_miyoushe_item_detail, stub, parent_info, {"id": cid, "name": cname}, session): idx for idx, stub in enumerate(stubs)}
                for done_cnt, fut in enumerate(concurrent.futures.as_completed(future_map), 1):
                    indexed_records.append((future_map[fut], fut.result()))
                    if done_cnt % 50 == 0 or done_cnt == len(stubs): print(f"    [{cname}] 进度: {done_cnt}/{len(stubs)}")
            indexed_records.sort(key=lambda x: x[0]); results[cname] = [rec for _, rec in indexed_records]; self.save_as_readable_json(results[cname], str(out_root / DEFAULT_MIYOUSHE_CHANNEL_OUTPUTS.get(cid, f"sr_wiki_channel_{cid}.json")))
        return results
    def sync_miyoushe_to_project_data(self, data_dir: Optional[Union[str, Path]] = None, mirror_season_dir: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
        from datetime import datetime, timezone; d_dir = Path(data_dir) if data_dir else DEFAULT_DATA_DIR; m_dir = Path(mirror_season_dir) if mirror_season_dir else (DEFAULT_SEASONS_DIR / "season_2" / "data"); m_dir.mkdir(parents=True, exist_ok=True)
        def norm_name(text: Optional[str]) -> str: return "" if not text else str(text).replace("•", "·").replace(" ", "").strip()
        def norm_rarity(raw: str) -> str: return {"金色": "黄金", "黄金": "黄金", "银色": "白银", "白银": "白银", "棱彩": "棱彩"}.get((raw or "").strip(), "白银")
        summary: Dict[str, Any] = {}; now_iso = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"); strat_wiki_path, strat_weights_path = d_dir / "sr_wiki_investment_strategies.json", d_dir / "investment_strategy_weights.json"
        if strat_wiki_path.exists():
            wiki_strats, weights_obj = load_json(strat_wiki_path), load_json(strat_weights_path, {"schema_version": "1.0", "by_title": {}}); by_title: Dict[str, Dict[str, Any]] = weights_obj.setdefault("by_title", {}); norm_to_key = {norm_name(k): k for k in by_title.keys()}; added_titles: List[str] = []; updated_titles: List[str] = []
            for item in wiki_strats:
                title = str(item.get("title") or "").strip()
                if not title: continue
                info = item.get("basic_info") or {}; rarity, cid = norm_rarity(info.get("稀有度", "")), int(item.get("content_id", 0)); desc, icon = str(info.get("介绍") or "").strip(), str(info.get("图标") or "").strip(); source, nk = str(info.get("来源") or "").strip() or "全位面", norm_name(title)
                if nk not in norm_to_key: def_tier, def_weight = RARITY_DEFAULTS.get(rarity, ("T3", 40)); by_title[title] = {"content_id": cid, "tier": def_tier, "weight": def_weight, "rarity": rarity, "source": source, "description": desc, "icon": icon, "notes": ""}; norm_to_key[nk] = title; added_titles.append(title); continue
                entry = by_title[norm_to_key[nk]]
                if entry.get("description") != desc or entry.get("rarity") != rarity or entry.get("source") != source or entry.get("content_id") != cid: updated_titles.append(norm_to_key[nk])
                entry["content_id"], entry["rarity"], entry["source"], entry["description"] = cid, rarity, source, desc
                if icon: entry["icon"] = icon
            tier_counts = {"T0": 0, "T1": 0, "T2": 0, "T3": 0, "T4": 0, "未评级": 0}
            for v in by_title.values(): t = v.get("tier", "未评级"); tier_counts[t] = tier_counts.get(t, 0) + 1
            weights_obj.update({"export_time": now_iso, "total_count": len(by_title), "tier_summary": tier_counts})
            for path, obj in ((strat_weights_path, weights_obj), (m_dir / "sr_wiki_investment_strategies.json", wiki_strats), (m_dir / "investment_strategy_weights.json", weights_obj)): self.save_as_readable_json(obj, str(path))
            summary["investment_strategies"] = {"wiki_count": len(wiki_strats), "total_after": len(by_title), "added": len(added_titles), "updated": len(updated_titles), "added_titles": added_titles}
        env_wiki_path, env_weights_path = d_dir / "sr_wiki_investment_environments.json", d_dir / "investment_environment_weights.json"
        if env_wiki_path.exists():
            wiki_envs, env_obj = load_json(env_wiki_path), load_json(env_weights_path, {"schema_version": "1.0", "type": "investment_environments", "by_title": {}}); by_title_env: Dict[str, Dict[str, Any]] = env_obj.setdefault("by_title", {}); norm_to_env_key = {norm_name(k): k for k in by_title_env.keys()}; dedup_wiki_envs: Dict[str, Dict[str, Any]] = {}
            for item in wiki_envs:
                title = str(item.get("title") or "").strip()
                if not title: continue
                nk, prev = norm_name(title), dedup_wiki_envs.get(norm_name(title))
                if prev is None or len(str((item.get("basic_info") or {}).get("介绍") or "")) > len(str((prev.get("basic_info") or {}).get("介绍") or "")): dedup_wiki_envs[nk] = item
            prismatic_titles = {"欢愉契约", "星核猎手契约", "持续伤害契约", "彩虹时代", "红钻贵族", "蓝钻贵族", "进化算法", "策略大师", "英雄登场", "尾彩", "头彩", "深井角斗场"}; gold_titles = {"黄金时代", "经济过热", "经济严重过热", "长线利好", "增发货币", "战力飙升", "人才储备", "专家研讨会", "特权阶级", "劳务派遣合同", "人才引进", "联席决策", "火药味"}
            def classify_env(title: str, desc: str) -> Tuple[str, str, str, int]:
                if "邀请" in title: cat = "星徽邀请"
                elif "契约" in title: cat = "阵营契约"
                elif "概念股" in title: cat = "概念股"
                elif "特邀专家" in title or "顾问" in desc: cat = "特邀顾问"
                elif any(k in title for k in ("时代", "贵族", "过热", "利好", "金融", "红利", "通胀", "紧缩", "保险", "信用", "消费")): cat = "经济与时代"
                else: cat = "机制与特权"
                if title in prismatic_titles or cat == "阵营契约": rarity, tier, weight = "棱彩", "T1", 85
                elif title in gold_titles or cat in ("星徽邀请", "特邀顾问"): rarity, tier, weight = "黄金", "T2", 65
                else: rarity, tier, weight = "白银", "T3", 45
                if title in ("进化算法", "彩虹时代"): tier, weight = "T0", 100
                return cat, rarity, tier, weight
            added_envs: List[str] = []; updated_envs: List[str] = []
            for nk, item in dedup_wiki_envs.items():
                title = str(item.get("title") or "").strip(); info = item.get("basic_info") or {}; desc, icon, cid = str(info.get("介绍") or "").strip(), str(info.get("图标") or "").strip(), int(item.get("content_id", 0))
                if nk in norm_to_env_key:
                    existing_key = norm_to_env_key[nk]; entry = by_title_env[existing_key]
                    if entry.get("description") != desc or entry.get("content_id") != cid: updated_envs.append(existing_key)
                    entry["content_id"], entry["description"] = cid, desc
                    if icon: entry["icon"] = icon
                    continue
                cat, rarity, tier, weight = classify_env(title, desc); by_title_env[title] = {"content_id": cid, "tier": tier, "weight": weight, "rarity": rarity, "category": cat, "description": desc, "icon": icon, "notes": ""}; norm_to_env_key[nk] = title; added_envs.append(title)
            tier_s = {"T0": 0, "T1": 0, "T2": 0, "T3": 0, "T4": 0, "未评级": 0}; rarity_s = {"棱彩": 0, "黄金": 0, "白银": 0}; cat_s: Dict[str, int] = {}
            for v in by_title_env.values(): t, r, c = v.get("tier", "未评级"), v.get("rarity", "白银"), v.get("category", "机制与特权"); tier_s[t] = tier_s.get(t, 0) + 1; rarity_s[r] = rarity_s.get(r, 0) + 1; cat_s[c] = cat_s.get(c, 0) + 1
            env_obj.update({"export_time": now_iso, "total_count": len(by_title_env), "tier_summary": tier_s, "rarity_summary": rarity_s, "category_summary": cat_s})
            for path, obj in ((env_weights_path, env_obj), (m_dir / "sr_wiki_investment_environments.json", wiki_envs), (m_dir / "investment_environment_weights.json", env_obj)): self.save_as_readable_json(obj, str(path))
            summary["investment_environments"] = {"wiki_count": len(wiki_envs), "unique_wiki_count": len(dedup_wiki_envs), "total_after": len(by_title_env), "added": len(added_envs), "updated": len(updated_envs), "added_titles": added_envs}
        bonds_wiki_path, bonds_path, bond_tiers_path = d_dir / "sr_wiki_bonds.json", d_dir / "bonds.json", d_dir / "bond_tiers.json"
        if bonds_wiki_path.exists():
            wiki_bonds, existing_bonds = load_json(bonds_wiki_path), load_json(bonds_path, []); tiers_obj: Dict[str, Any] = load_json(bond_tiers_path, {"data_version": "4.7", "tiers": {}}); tiers_map: Dict[str, List[int]] = tiers_obj.setdefault("tiers", {}); char_lookup: Dict[str, Dict[str, Any]] = {}
            for c_path in [d_dir / "characters.json", DEFAULT_SEASONS_DIR / "season_2" / "data" / "characters.json"]:
                if c_path.exists():
                    for ch in load_json(c_path, []):
                        if isinstance(ch, dict) and ch.get("name"): char_lookup.setdefault(norm_name(ch["name"]), {"name": ch["name"], "id": str(ch.get("id", "")), "cost": int(ch.get("cost", 1))})
            wiki_typo_fix = {"桂奶芬": "桂乃芬"}
            def build_member_list(raw_sources: List[str]) -> Tuple[List[Dict[str, Any]], Optional[str]]:
                members: List[Dict[str, Any]] = []; emblem: Optional[str] = None; seen: set[str] = set()
                for raw_nm in raw_sources:
                    nm = wiki_typo_fix.get(str(raw_nm).strip(), str(raw_nm).strip())
                    if not nm: continue
                    if nm.endswith("星徽"): emblem = nm; continue
                    nk_m = norm_name(nm)
                    if nk_m in seen: continue
                    seen.add(nk_m); meta = char_lookup.get(nk_m); members.append(dict(meta) if meta else {"name": nm, "id": "", "cost": 0})
                return members, emblem
            existing_by_norm = {norm_name(b.get("name")): b for b in existing_bonds}; max_s = max((int(b["id"][1:]) for b in existing_bonds if re.match(r"^S\d+$", str(b.get("id", "")))), default=0); max_m = max((int(b["id"][1:]) for b in existing_bonds if re.match(r"^M\d+$", str(b.get("id", "")))), default=0); added_bonds: List[str] = []; updated_bonds: List[str] = []; updated_tiers: List[str] = []
            for item in wiki_bonds:
                title = str(item.get("title") or "").strip()
                if not title: continue
                info = item.get("basic_info") or {}; wiki_type = str(info.get("类型") or "").strip(); is_indep = "独立" in wiki_type; raw_src = info.get("来源") or []
                if isinstance(raw_src, str): raw_src = [x.strip() for x in raw_src.split(",") if x.strip()]
                members, emblem = build_member_list(raw_src); bp, tier_effects = item.get("breakpoints") or ([1] if is_indep else []), item.get("tier_effects") or []; cid, nk, desc = int(item.get("content_id", 0)), norm_name(title), str(info.get("介绍") or "").strip()
                if nk in existing_by_norm:
                    b_entry = existing_by_norm[nk]; b_id = str(b_entry["id"]); b_entry["wiki_content_id"], b_entry["wiki_type"], b_entry["description"] = cid, wiki_type, desc
                    if bp: b_entry["breakpoints"] = bp
                    if tier_effects: b_entry["tier_effects"] = tier_effects
                    if emblem: b_entry["emblem"] = emblem
                    if item.get("variants"): b_entry["variants"] = item["variants"]
                    updated_bonds.append(f"{b_id}:{title}")
                    if bp and tiers_map.get(b_id) != bp: tiers_map[b_id] = bp; updated_tiers.append(f"{b_id}:{title}->{bp}")
                    continue
                if is_indep: max_s += 1; new_id, b_type, base_w = f"S{max_s:02d}", "单人专属羁绊", 1.2
                else: max_m += 1; new_id, b_type, base_w = f"M{max_m:02d}", "多人通用羁绊", 1.0
                new_entry: Dict[str, Any] = {"type": b_type, "id": new_id, "name": title, "character_count": len(members), "characters": members, "base_weight": base_w, "wiki_content_id": cid, "wiki_type": wiki_type, "description": desc}
                if bp: new_entry["breakpoints"] = bp
                if tier_effects: new_entry["tier_effects"] = tier_effects
                if emblem: new_entry["emblem"] = emblem
                if item.get("variants"): new_entry["variants"] = item["variants"]
                existing_bonds.append(new_entry); existing_by_norm[nk] = new_entry; added_bonds.append(f"{new_id}:{title}")
                if bp: tiers_map[new_id] = bp; updated_tiers.append(f"{new_id}:{title}->{bp}")
            tiers_obj["data_version"] = "4.7"; tiers_obj["updated_at"] = time.strftime("%Y-%m-%d"); wiki_src_url = "https://bbs.mihoyo.com/sr/wiki/channel/map/209/240?bbs_presentation_style=no_header"; sources = tiers_obj.setdefault("source", [])
            if isinstance(sources, list) and wiki_src_url not in sources: sources.insert(0, wiki_src_url)
            if isinstance(tiers_obj.get("unverified"), list) and "M11" in tiers_obj["unverified"]: tiers_obj["unverified"] = [x for x in tiers_obj["unverified"] if x != "M11"]
            for path, obj in ((bonds_path, existing_bonds), (bond_tiers_path, tiers_obj), (m_dir / "sr_wiki_bonds.json", wiki_bonds), (m_dir / "bonds.json", existing_bonds), (m_dir / "bond_tiers.json", tiers_obj)): self.save_as_readable_json(obj, str(path))
            summary["bonds"] = {"wiki_count": len(wiki_bonds), "total_after": len(existing_bonds), "added": len(added_bonds), "updated": len(updated_bonds), "tiers_updated": len(updated_tiers), "added_bonds": added_bonds, "updated_tiers": updated_tiers}
        return summary
    def scrape_bwiki_currency_characters(self, season_tab: str = "入画奇航", output_dir: Optional[Union[str, Path]] = None) -> List[Dict[str, Any]]:
        print(f"[+] 开始抓取 BWIKI《角色一览（货币）》页签 [{season_tab}] ..."); payload = self._fetch_json("https://wiki.biligame.com/sr/api.php?action=parse&page=%E8%A7%92%E8%89%B2%E4%B8%80%E8%A7%88%EF%BC%88%E8%B4%A7%E5%B8%81%EF%BC%89&prop=text&format=json", referer="https://wiki.biligame.com/sr/"); html_text = payload.get("parse", {}).get("text", {}).get("*", "")
        if not html_text: raise RuntimeError("BWIKI MediaWiki API 未返回页面 HTML 内容")
        tables = re.findall(r'<table[^>]*id="CardSelectTr"[^>]*>.*?</table>', html_text, flags=re.S)
        if not tables: raise RuntimeError("未在 BWIKI 页面中找到 CardSelectTr 角色表格")
        target_table = next((tbl for tbl in tables if f"#{season_tab}" in tbl or urllib.parse.quote(season_tab) in tbl), None)
        if target_table is None: target_table = tables[0] if season_tab == "入画奇航" else tables[-1]
        pos_map = {"前": "前排", "后": "后排", "前后": "前后排"}; characters: List[Dict[str, Any]] = []
        for row in re.findall(r'<tr[^>]*class="[^"]*divsort[^"]*"[^>]*>.*?</tr>', target_table, flags=re.S):
            attrs = dict(re.findall(r'(data-param\d)="([^"]*)"', row)); tds = re.findall(r"<td[^>]*>(.*?)</td>", row, flags=re.S)
            if len(tds) < 2: continue
            name_m = re.search(r"<a[^>]*>([^<]+)</a>", tds[1]); name = html.unescape(name_m.group(1)).strip() if name_m else ""
            if not name: continue
            href_m, img_m = re.search(r'href="([^"]+)"', tds[1]), re.search(r'src="([^"]+)"', tds[0]); pos_raw = attrs.get("data-param2", "").strip(); cost_list = [int(x.strip()) for x in attrs.get("data-param6", "").split(",") if x.strip().isdigit()]
            characters.append({"name": name.replace("•", "·"), "raw_name": name, "season_tab": season_tab, "cost": cost_list[0] if len(cost_list) == 1 else (cost_list or 0), "costs": cost_list, "position": pos_map.get(pos_raw, pos_raw), "bonds": [b.strip() for b in attrs.get("data-param3", "").split(",") if b.strip()], "tags": [t.strip() for t in attrs.get("data-param1", "").split(",") if t.strip()], "version": attrs.get("data-param7", "").strip(), "is_advisor": attrs.get("data-param8", "").strip() == "是", "icon": img_m.group(1) if img_m else "", "url": f"https://wiki.biligame.com{href_m.group(1)}" if href_m else ""})
        print(f"[✓] BWIKI [{season_tab}] 角色抓取完成，共 {len(characters)} 名角色。")
        if output_dir: out_root = Path(output_dir); out_root.mkdir(parents=True, exist_ok=True); self.save_as_readable_json(characters, str(out_root / ("bwiki_characters_s2.json" if season_tab == "入画奇航" else f"bwiki_characters_{season_tab}.json")))
        return characters
    def fetch_raw_content(self, url: str) -> Optional[str]:
        md_url = self._resolve_docsify_url(url)
        if md_url:
            try:
                raw = http_get_bytes(md_url, timeout=self.timeout, retries=1, headers=build_headers(user_agent=self.user_agent, accept="text/plain,text/markdown,text/html,*/*")); return decode_file(raw) if decode_file else raw.decode("utf-8", errors="replace")
            except Exception as e: print(f"[!] 尝试获取 Docsify 关联源文件失败 ({md_url}): {e}，正在尝试直接抓取原 URL...")
        if HAS_TRAFILATURA and trafilatura is not None:
            try:
                downloaded = trafilatura.fetch_url(url)
                if downloaded: return downloaded
            except Exception as e: print(f"[-] 原生抓取遇到异常 ({url}): {e}")
        try:
            raw = http_get_bytes(url, timeout=self.timeout, retries=1, headers=build_headers(user_agent=self.user_agent, accept="text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8")); return decode_file(raw) if decode_file else raw.decode("utf-8", errors="replace")
        except Exception as e:
            print(f"[-] 回退请求抓取失败 ({url}): {e}")
            return None
    def _convert_markdown_to_html(self, md_content: str, fallback_title: str = "") -> str:
        title = fallback_title
        for line in [line.strip() for line in md_content.splitlines() if line.strip()]:
            if line.startswith("# "): title = line.lstrip("# ").strip(); break
        body_html = markdown.markdown(md_content, extensions=["extra", "tables"]) if (HAS_MARKDOWN and markdown is not None) else f"<pre>{md_content}</pre>"
        return f'<!DOCTYPE html><html><head><meta charset="utf-8"><title>{title}</title></head><body><article><h1>{title}</h1>{body_html}</article></body></html>'
    def scrape(self, url: str, include_tables: bool = True, include_images: bool = False, include_links: bool = False, season: int = 2, output_dir: Optional[str] = None) -> Optional[Dict[str, Any]]:
        data_dir = output_dir or str(DEFAULT_DATA_DIR)
        if self.is_bwiki_currency_characters_url(url):
            tab = "入画奇航" if season >= 2 else "零和博弈"
            return {"season_tab": tab, "characters": self.scrape_bwiki_currency_characters(season_tab=tab, output_dir=data_dir)}
        if self.is_miyoushe_wiki_url(url):
            parent_id, child_id = self.parse_miyoushe_channel_ids(url)
            if parent_id is not None: return self.scrape_miyoushe_wiki(parent_channel_id=parent_id, child_ids=([child_id] if child_id is not None else None), output_dir=data_dir)
        if self.is_nanoka_currency_url(url):
            cat = self.get_nanoka_currency_category(url); print(f"[+] 检测到 nanoka.cc 货币战争模块 URL: {url} (分类: {cat})"); dispatch = {"augment": ("augments", self.scrape_nanoka_augment), "item": ("equipment", self.scrape_nanoka_item), "buff": ("investment_environments", self.scrape_nanoka_buff), "trait": ("traits", self.scrape_nanoka_trait)}
            if cat == "role": return self.scrape_nanoka_season(season=season, lang="zh", output_dir=output_dir)
            if cat in dispatch: return {dispatch[cat][0]: dispatch[cat][1](lang="zh", output_dir=output_dir, season=season)}
            return self.scrape_nanoka_currency_all(lang="zh", output_dir=output_dir, season=season)
        if not HAS_TRAFILATURA or trafilatura is None: raise RuntimeError("当前环境未安装 trafilatura，无法解析普通 HTML 网页；请安装 trafilatura 或使用米游社/nanoka 专用接口。")
        print(f"[+] 正在抓取: {url}"); content = self.fetch_raw_content(url)
        if not content:
            print(f"[-] 抓取失败，未获取到内容: {url}")
            return None
        html_to_extract = self._convert_markdown_to_html(content, fallback_title=content.splitlines()[0].lstrip("#").strip() if content.strip() else "") if (self._resolve_docsify_url(url) or (not content.strip().startswith("<") and "# " in content)) else content
        doc = trafilatura.bare_extraction(html_to_extract, url=url, include_tables=include_tables, include_images=include_images, include_links=include_links, with_metadata=True, favor_recall=True)
        if not doc or not doc.text:
            print(f"[-] 内容提取失败，未能在网页中提取出有效正文: {url}")
            return None
        result = {"url": url, "title": doc.title or "未知标题", "author": doc.author, "date": doc.date, "sitename": doc.sitename, "description": doc.description, "categories": doc.categories, "tags": doc.tags, "text": doc.text, "comments": doc.comments if doc.comments else None, "fingerprint": doc.fingerprint}; print(f"[✓] 抓取成功! 标题: {result['title']} (正文长度: {len(result['text'])} 字符)")
        return result
    def scrape_nanoka_season(self, season: int = 2, lang: str = "zh", output_dir: Optional[str] = None) -> Dict[str, Any]:
        print(f"[+] 开始爬取 nanoka.cc 货币战争 赛季 {season} (语言: {lang}) 的所有角色数据..."); all_roles = self._fetch_json(f"https://static.nanoka.cc/hsr/{self.api_version}/{lang}/currency/role.json")
        all_traits = self._fetch_json(f"https://static.nanoka.cc/hsr/{self.api_version}/{lang}/currency/trait.json"); target_roles = {rid: rdata for rid, rdata in all_roles.items() if (int(str(rid)[5:]) if len(str(rid)) >= 6 else 1) == season}; print(f"[✓] 筛选出 赛季 {season} 角色共计 {len(target_roles)} 个。"); position_map = {"Front": "前排", "Back": "后排", "Both": "前后排"}
        def clean_character_name(raw_name: Optional[str], role_id: str) -> str:
            if not raw_name or str(raw_name).strip() in ("", "None", "null"): return "帕姆王" if str(role_id) == "604202" else f"角色_{role_id}"
            name = re.sub(r"</?unbreak>", "", str(raw_name))
            return (name.replace("{NICKNAME}", "开拓者") if "{NICKNAME}" in name else name).strip()
        roles_detail_list: List[Dict[str, Any]] = []; characters_std_list: List[Dict[str, Any]] = []; bonds_used: Dict[str, Dict[str, Any]] = {}; total = len(target_roles)
        for idx, (rid, basic_info) in enumerate(target_roles.items(), 1):
            print(f"[{idx}/{total}] 正在抓取角色详情 ({clean_character_name(basic_info.get('name'), rid)} - ID: {rid})..."); detail_data = {}
            for attempt in range(3):
                try: detail_data = self._fetch_json(f"https://static.nanoka.cc/hsr/{self.api_version}/{lang}/currency/role/{rid}.json"); break
                except Exception as e:
                    if attempt == 2: print(f"[-] 获取角色 {rid} 失败: {e}，回退使用基础信息"); detail_data = basic_info
                    time.sleep(0.5)
            final_name = clean_character_name(detail_data.get("name") or basic_info.get("name"), rid); detail_data["name"] = final_name; roles_detail_list.append(detail_data); cost = int(detail_data.get("rarity", basic_info.get("rarity", 1))); single_bond, multi_bonds = None, []
            for tid in detail_data.get("trait_list", basic_info.get("trait_list", [])):
                t_str, t_obj = str(tid), all_traits.get(str(tid), {}); is_exclusive = tid >= 300000
                if t_str not in bonds_used: bonds_used[t_str] = {"id": t_str, "name": t_obj.get("name", f"羁绊_{tid}"), "type": "单人专属羁绊" if is_exclusive else "多人羁绊", "desc": t_obj.get("desc", ""), "simple_desc": t_obj.get("simple_desc", ""), "icon_path": t_obj.get("icon_path", ""), "activation_type": t_obj.get("activation_type", ""), "character_count": 0, "characters": []}
                bonds_used[t_str]["character_count"] += 1; bonds_used[t_str]["characters"].append({"id": str(rid), "name": final_name, "cost": cost}); bond_entry = {"id": t_str, "name": t_obj.get("name", f"羁绊_{tid}")}
                if is_exclusive and single_bond is None: single_bond = bond_entry
                else: multi_bonds.append(bond_entry)
            characters_std_list.append({"id": str(rid), "name": final_name, "cost": cost, "position": position_map.get(detail_data.get("front_back_type", basic_info.get("front_back_type", "Both")), "前后排"), "single_bond": single_bond, "multi_bonds": multi_bonds, "season": [f"S{season}"], "status": "active", "base_score": 100.0, "charge_type": detail_data.get("charge_type", []), "heal_or_shield_display": detail_data.get("heal_or_shield_display", "")})
            time.sleep(0.02)
        bonds_list = list(bonds_used.values()); crawl_bundle = {"season": season, "season_id": f"season_{season}", "crawled_at": time.strftime("%Y-%m-%d %H:%M:%S"), "source_url": "https://hsr.nanoka.cc/currency/role", "total_characters": len(characters_std_list), "characters": characters_std_list, "bonds": bonds_list, "roles_detail": roles_detail_list}
        print(f"\n[✓] 赛季 {season} 角色数据抓取全部完成！共抓取 {len(characters_std_list)} 个角色，{len(bonds_list)} 个羁绊。")
        if output_dir: self.save_season_results(crawl_bundle, output_dir, season=season)
        return crawl_bundle
    def _nanoka_rows(self, lang: str, module: str) -> Dict[str, Any]: return self._fetch_json(f"https://static.nanoka.cc/hsr/{self.api_version}/{lang}/currency/{module}.json")
    @staticmethod
    def _sorted_rows(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        results.sort(key=lambda x: int(x["id"]) if x["id"].isdigit() else str(x["id"]))
        return results
    def scrape_nanoka_augment(self, lang: str = "zh", output_dir: Optional[str] = None, season: int = 2) -> List[Dict[str, Any]]:
        print(f"[+] 开始爬取 nanoka.cc 投资策略图鉴 (语言: {lang})..."); quality_zh_map = {"Silver": "白银", "Gold": "黄金", "Prismatic": "棱彩"}; results: List[Dict[str, Any]] = []
        for aid, item in self._nanoka_rows(lang, "augment").items():
            quality_raw = item.get("quality", "Silver")
            results.append({"id": str(aid), "name": item.get("name", ""), "quality": quality_raw, "quality_zh": quality_zh_map.get(quality_raw, quality_raw), "category_id": item.get("category_id"), "desc": item.get("desc", ""), "clean_desc": clean_text_formatting(item.get("desc", "")), "param_list": item.get("param_list", []), "chapter_limit_list": item.get("chapter_limit_list", []), "icon_path": item.get("icon_path", ""), "source_url": "https://hsr.nanoka.cc/currency/augment"})
        self._sorted_rows(results); print(f"[✓] 投资策略数据爬取完成！共计 {len(results)} 项策略。")
        if output_dir: self.save_nanoka_dataset("augments", results, output_dir, season=season)
        return results
    def scrape_nanoka_item(self, lang: str = "zh", output_dir: Optional[str] = None, season: int = 2) -> List[Dict[str, Any]]:
        print(f"[+] 开始爬取 nanoka.cc 装备图鉴 (语言: {lang})..."); raw_data = self._nanoka_rows(lang, "item"); type_zh_map = {"Consumable": "消耗品", "Equipment": "装备"}; category_zh_map = {"Front": "前排装备", "Back": "后排装备", "Special": "专属装备", "Consumable": "消耗道具"}; item_name_map = {str(k): v.get("name", "") for k, v in raw_data.items()}; results: List[Dict[str, Any]] = []
        for iid, item in raw_data.items():
            type_raw = item.get("type", "Equipment"); equip_cat = item.get("equip_category") or item.get("category") or ""; craft_ids = item.get("craft", [])
            results.append({"id": str(iid), "name": item.get("name", ""), "type": type_raw, "type_zh": type_zh_map.get(type_raw, type_raw), "category": item.get("category", ""), "equip_category": equip_cat, "equip_category_zh": category_zh_map.get(equip_cat, equip_cat), "forge_type_desc": item.get("forge_type_desc", ""), "craft": craft_ids, "craft_details": [{"id": str(cid), "name": item_name_map.get(str(cid), f"道具_{cid}")} for cid in (craft_ids if isinstance(craft_ids, list) else [])], "desc": item.get("desc", ""), "clean_desc": clean_text_formatting(item.get("desc", "")), "param_list": item.get("param_list", []), "recommend": item.get("recommend", []), "general_property_list": item.get("general_property_list", []), "tag_list": item.get("tag_list", []), "icon_path": item.get("icon_path", ""), "if_stack": item.get("if_stack"), "if_consume": item.get("if_consume"), "consumable_rule": item.get("consumable_rule", ""), "source_url": "https://hsr.nanoka.cc/currency/item"})
        self._sorted_rows(results); print(f"[✓] 装备/道具数据爬取完成！共计 {len(results)} 件。")
        if output_dir: self.save_nanoka_dataset("equipment", results, output_dir, season=season)
        return results
    def scrape_nanoka_buff(self, lang: str = "zh", output_dir: Optional[str] = None, season: int = 2) -> List[Dict[str, Any]]:
        print(f"[+] 开始爬取 nanoka.cc 投资环境图鉴 (语言: {lang})...")
        results = [{"id": str(bid), "name": item.get("name", ""), "desc": item.get("desc", ""), "clean_desc": clean_text_formatting(item.get("desc", "")), "param_list": item.get("param_list", []), "bonus": item.get("bonus", {}), "icon_path": item.get("icon_path", ""), "source_url": "https://hsr.nanoka.cc/currency/buff"} for bid, item in self._nanoka_rows(lang, "buff").items()]
        self._sorted_rows(results); print(f"[✓] 投资环境数据爬取完成！共计 {len(results)} 个。")
        if output_dir: self.save_nanoka_dataset("investment_environments", results, output_dir, season=season)
        return results
    def scrape_nanoka_trait(self, lang: str = "zh", output_dir: Optional[str] = None, season: int = 2) -> List[Dict[str, Any]]:
        print(f"[+] 开始爬取 nanoka.cc 羁绊图鉴 (语言: {lang})..."); results: List[Dict[str, Any]] = []
        for tid, item in self._nanoka_rows(lang, "trait").items():
            layers_parsed = {str(l_cnt): {"count": int(l_cnt) if str(l_cnt).isdigit() else l_cnt, "id": l_val.get("id"), "buff_name": l_val.get("buff_name", ""), "buff_desc": l_val.get("buff_desc", ""), "clean_buff_desc": clean_text_formatting(l_val.get("buff_desc", "")), "buff_simple_desc": l_val.get("buff_simple_desc", ""), "clean_buff_simple_desc": clean_text_formatting(l_val.get("buff_simple_desc", "")), "buff_param_list": l_val.get("buff_param_list", []), "quality": l_val.get("quality", "None"), "trait_member_property_list": l_val.get("trait_member_property_list", [])} for l_cnt, l_val in item.get("layer", {}).items()}
            results.append({"id": str(tid), "name": item.get("name", ""), "type": "单人专属羁绊" if (int(tid) if str(tid).isdigit() else 0) >= 300000 else "多人羁绊", "activation_type": item.get("activation_type", "GreaterEqualThan"), "desc": item.get("desc", ""), "simple_desc": item.get("simple_desc", ""), "clean_desc": clean_text_formatting(item.get("desc", "")), "clean_simple_desc": clean_text_formatting(item.get("simple_desc", "")), "param_list": item.get("param_list", []), "layer": layers_parsed, "effect_list": item.get("effect_list", []), "sub_trait": item.get("sub_trait", {}), "remark": item.get("remark", {}), "icon_path": item.get("icon_path", ""), "source_url": "https://hsr.nanoka.cc/currency/trait"})
        self._sorted_rows(results); print(f"[✓] 羁绊特性数据爬取完成！共计 {len(results)} 种羁绊。")
        if output_dir: self.save_nanoka_dataset("traits", results, output_dir, season=season)
        return results
    def scrape_nanoka_currency_all(self, lang: str = "zh", output_dir: Optional[str] = None, season: int = 2) -> Dict[str, Any]:
        print("=" * 70); print(f"[+] 开始全量爬取 nanoka.cc 货币战争全图鉴 (赛季: {season}, 语言: {lang})..."); print("=" * 70)
        return {"characters": self.scrape_nanoka_season(season=season, lang=lang, output_dir=output_dir), "augments": self.scrape_nanoka_augment(lang=lang, output_dir=output_dir, season=season), "equipment": self.scrape_nanoka_item(lang=lang, output_dir=output_dir, season=season), "investment_environments": self.scrape_nanoka_buff(lang=lang, output_dir=output_dir, season=season), "traits": self.scrape_nanoka_trait(lang=lang, output_dir=output_dir, season=season)}
    def save_nanoka_dataset(self, dataset_name: str, data: Any, output_path: str, season: int = 2) -> Dict[str, str]:
        output_path = os.path.abspath(output_path); saved = {}
        if output_path.endswith(".json"): saved["direct"] = self.save_as_readable_json(data, output_path); base_dir = os.path.dirname(output_path)
        else: base_dir = output_path
        saved["root"] = self.save_as_readable_json(data, os.path.join(base_dir, f"{dataset_name}.json")); season_dir = os.path.join(base_dir, f"season_{season}"); saved["season"] = self.save_as_readable_json(data, os.path.join(season_dir, f"{dataset_name}.json")); saved["season_data"] = self.save_as_readable_json(data, os.path.join(season_dir, "data", f"{dataset_name}.json"))
        return saved
    def save_season_results(self, bundle: Dict[str, Any], output_path: str, season: int = 2) -> Dict[str, str]:
        output_path = os.path.abspath(output_path); saved_files = {}
        if output_path.endswith(".json"): self.save_as_readable_json(bundle["characters"], output_path); saved_files["characters_json"] = output_path; target_base_dir = os.path.dirname(output_path)
        else: target_base_dir = output_path
        season_dir_name = f"season_{season}"
        if os.path.basename(target_base_dir).lower() == season_dir_name: s_dir, parent_seasons_dir = target_base_dir, os.path.dirname(target_base_dir)
        else: s_dir, parent_seasons_dir = os.path.join(target_base_dir, season_dir_name), target_base_dir
        data_dir = os.path.join(s_dir, "data"); os.makedirs(data_dir, exist_ok=True)
        jobs = (("data_characters_json", bundle["characters"], os.path.join(data_dir, "characters.json")), ("season_characters_json", bundle["characters"], os.path.join(s_dir, "characters.json")), ("bonds_json", bundle["bonds"], os.path.join(data_dir, "bonds.json")), ("roles_detail_json", bundle["roles_detail"], os.path.join(data_dir, "roles_detail.json")), ("root_season_characters_json", bundle["characters"], os.path.join(parent_seasons_dir, f"{season_dir_name}_characters.json")))
        for key, obj, path in jobs: saved_files[key] = self.save_as_readable_json(obj, path)
        manifest_path = os.path.join(s_dir, "manifest.json")
        if not os.path.exists(manifest_path):
            manifest_data = {"season_id": f"season_{season}", "season_name": f"S{season}_货币战争", "version": "2.0.0", "base_resolution": [1920, 1080], "hyperparams": {"standard_interest_floor": 50, "standard_buy_exp_threshold": 54, "standard_reroll_threshold": 52, "overclock_reroll_threshold": 10, "eviction_utility_min_gain": 15.0, "backbone_type": "dinov2"}}
            self.save_as_readable_json(manifest_data, manifest_path); saved_files["manifest_json"] = manifest_path
        return saved_files
    def scrape_batch(self, urls: List[str], save_path: Optional[str] = None) -> List[Dict[str, Any]]:
        results = []
        for i, url in enumerate(urls, 1):
            print(f"\n[{i}/{len(urls)}] 处理目标: {url}"); item = self.scrape(url)
            if item: results.append(item)
        if save_path: self.save_as_readable_json(results, save_path)
        return results
    def deduplicate_against_season(self, base_dir: Optional[Union[str, Path]] = None, ref_season: str = "season_1", target_season: int = 2) -> Dict[str, Dict[str, int]]:
        resolved_base = os.path.abspath(str(base_dir or DEFAULT_SEASONS_DIR)); ref_data_dir = os.path.join(resolved_base, ref_season, "data"); target_data_dir = os.path.join(resolved_base, f"season_{target_season}", "data")
        if not os.path.exists(ref_data_dir):
            print(f"[-] 参考赛季数据目录不存在: {ref_data_dir}")
            return {}
        def norm_name(text: Optional[str]) -> str: return "" if not text else str(text).replace("•", "·").replace(" ", "").strip()
        def collect_names(file_names: List[str]) -> set:
            names: set = set()
            for f_name in file_names:
                p = os.path.join(ref_data_dir, f_name)
                if not os.path.exists(p): continue
                content = load_json(p)
                if isinstance(content, list): names.update(norm_name(x.get("title") or x.get("name")) for x in content)
                elif isinstance(content, dict): names.update(norm_name(k) for k in content.get("by_title", content).keys())
            return names
        stats: Dict[str, Dict[str, int]] = {}
        def dedup_save(key: str, file_name: str, dataset: str, ref_names: set) -> None:
            path = os.path.join(target_data_dir, file_name)
            if not os.path.exists(path): return
            rows = load_json(path); kept = [x for x in rows if norm_name(x.get("name")) not in ref_names]; self.save_nanoka_dataset(dataset, kept, resolved_base, season=target_season); stats[key] = {"before": len(rows), "after": len(kept), "removed": len(rows) - len(kept)}
        dedup_save("augments", "augments.json", "augments", collect_names(["sr_wiki_investment_strategies.json", "investment_strategy_weights.json", "augments.json"])); p_eq = os.path.join(ref_data_dir, "equipment.json"); dedup_save("equipment", "equipment.json", "equipment", {norm_name(x.get("name")) for x in load_json(p_eq)} if os.path.exists(p_eq) else set())
        dedup_save("investment_environments", "investment_environments.json", "investment_environments", collect_names(["sr_wiki_investment_environments.json", "investment_environment_weights.json", "investment_environments.json"]))
        p_bonds = os.path.join(ref_data_dir, "bonds.json"); s1_bond_names = {norm_name(x.get("name")) for x in load_json(p_bonds)} if os.path.exists(p_bonds) else set(); dedup_save("traits", "traits.json", "traits", s1_bond_names); s2_bonds_file = os.path.join(target_data_dir, "bonds.json")
        if os.path.exists(s2_bonds_file): b_list = load_json(s2_bonds_file); dedup_bonds = [x for x in b_list if norm_name(x.get("name")) not in s1_bond_names]; self.save_as_readable_json(dedup_bonds, s2_bonds_file); stats["bonds"] = {"before": len(b_list), "after": len(dedup_bonds), "removed": len(b_list) - len(dedup_bonds)}
        return stats
    def save_as_readable_json(self, data: Union[Dict[str, Any], List[Dict[str, Any]]], file_path: str) -> str:
        save_json(file_path, data); abs_path = os.path.abspath(file_path); print(f"[✓] 可读 JSON 结果已保存至: {abs_path}")
        return abs_path
def main() -> None:
    if sys.platform == "win32":
        for stream in (sys.stdout, sys.stderr):
            if hasattr(stream, "reconfigure"):
                try: stream.reconfigure(encoding="utf-8")
                except Exception: pass
    parser = argparse.ArgumentParser(description="项目图鉴与网页爬虫工具（支持米游社 SR WIKI 货币战争图鉴 & nanoka.cc）")
    specs = ((('-u', '--url'), {'nargs': '+', 'help': '目标 URL（支持米游社 SR WIKI / nanoka.cc / 普通网页）'}), (('--miyoushe-parent',), {'type': int, 'default': 209, 'help': '米游社 WIKI 父频道 ID（默认 209 货币战争图鉴）'}), (('--miyoushe-children',), {'type': int, 'nargs': '+', 'help': '指定要抓取的米游社 WIKI 子频道 ID（如 238 239 240）'}), (('-o', '--output'), {'type': str, 'help': '保存结果的目标文件或目录路径'}), (('-s', '--season'), {'type': int, 'default': 2, 'help': 'nanoka 爬取赛季编号（默认 2）'}), (('--lang',), {'type': str, 'default': 'zh', 'help': '数据语言（默认 zh）'}), (('--workers',), {'type': int, 'default': 8, 'help': '米游社详情页并发抓取线程数（默认 8）'}), (('--sync-existing',), {'action': 'store_true', 'help': '抓取米游社 WIKI 后自动合并更新项目现有权重表与羁绊表'}), (('--sync-only',), {'action': 'store_true', 'help': '仅基于本地已抓取的 data/sr_wiki_*.json 合并更新项目现有表（不联网）'}), (('--dedup',), {'action': 'store_true', 'help': '是否与参考赛季数据比对并剔除重复内容'}), (('--ref-season',), {'type': str, 'default': 'season_1', 'help': '比对去重的基准赛季（默认 season_1）'}))
    for flags, kw in specs: parser.add_argument(*flags, **kw)
    args = parser.parse_args(); crawler = TrafilaturaCrawler(); out_dir = Path(args.output) if args.output else DEFAULT_DATA_DIR
    def sync_report() -> None:
        print("\n[✓] 项目现有数据同步汇总:"); print(json.dumps(crawler.sync_miyoushe_to_project_data(data_dir=out_dir), ensure_ascii=False, indent=2))
    if args.sync_only: sync_report(); return
    if args.miyoushe_children:
        crawler.scrape_miyoushe_wiki(parent_channel_id=args.miyoushe_parent, child_ids=args.miyoushe_children, output_dir=out_dir, max_workers=args.workers)
        if args.sync_existing: sync_report()
        return
    if args.dedup and not args.url: crawler.deduplicate_against_season(base_dir=args.output or str(DEFAULT_SEASONS_DIR), ref_season=args.ref_season, target_season=args.season); return
    if args.url:
        if [u for u in args.url if crawler.is_bwiki_currency_characters_url(u)]: crawler.scrape_bwiki_currency_characters(season_tab=("入画奇航" if args.season >= 2 else "零和博弈"), output_dir=out_dir); return
        miyoushe_urls = [u for u in args.url if crawler.is_miyoushe_wiki_url(u)]
        if miyoushe_urls:
            parent_id, child_ids = args.miyoushe_parent, []
            for u in miyoushe_urls:
                pid, cid = crawler.parse_miyoushe_channel_ids(u)
                if pid is not None: parent_id = pid
                if cid is not None and cid not in child_ids: child_ids.append(cid)
            crawler.scrape_miyoushe_wiki(parent_channel_id=parent_id, child_ids=child_ids or None, output_dir=out_dir, max_workers=args.workers)
            if args.sync_existing: sync_report()
            return
        nanoka_urls = [u for u in args.url if crawler.is_nanoka_currency_url(u)]
        if nanoka_urls:
            out = args.output or str(DEFAULT_SEASONS_DIR); handlers = {"augment": crawler.scrape_nanoka_augment, "item": crawler.scrape_nanoka_item, "buff": crawler.scrape_nanoka_buff, "trait": crawler.scrape_nanoka_trait}
            for u in nanoka_urls:
                cat = crawler.get_nanoka_currency_category(u)
                if cat == "role": crawler.scrape_nanoka_season(season=args.season, lang=args.lang, output_dir=out)
                elif cat in handlers: handlers[cat](lang=args.lang, output_dir=out, season=args.season)
                else: crawler.scrape_nanoka_currency_all(lang=args.lang, output_dir=out, season=args.season)
            if args.dedup: crawler.deduplicate_against_season(base_dir=out, ref_season=args.ref_season, target_season=args.season)
            return
        if len(args.url) == 1:
            result = crawler.scrape(args.url[0], season=args.season, output_dir=args.output)
            if result: crawler.save_as_readable_json(result, args.output or str(DEFAULT_DATA_DIR / "crawl_result.json"))
        else: crawler.scrape_batch(args.url, save_path=args.output or str(DEFAULT_DATA_DIR / "batch_crawl_results.json"))
        return
    print("=" * 60); print(f"默认抓取米游社货币战争图鉴 (238/239/240) 至 {DEFAULT_DATA_DIR} ..."); print("=" * 60); crawler.scrape_miyoushe_wiki(parent_channel_id=args.miyoushe_parent, child_ids=[238, 239, 240], output_dir=out_dir, max_workers=args.workers)
    if args.sync_existing: sync_report()
if __name__ == "__main__":
    main()
