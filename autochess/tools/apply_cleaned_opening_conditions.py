# -*- coding: utf-8 -*-
"""基于用户拍板的别名词表与边界口径，把零臆断清洗草稿与官方 V4.7 攻略做确定性语义回填，更新 official_curated_lineups.jsonl。"""
from __future__ import annotations
import functools, json, pathlib, re, shutil, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
from tools._common import PROJECT_ROOT, load_json, read_text
from core.ml.schema import GuideLineupRecord, OpeningConditionSpec, load_lineup_records_jsonl, save_lineup_records_jsonl
ORIG_PATH = PROJECT_ROOT / "data" / "ml" / "official_curated_lineups.jsonl"; DRAFT_PATH = PROJECT_ROOT / "data" / "ml" / "opening_conditions_cleaned_draft.jsonl"
BACKUP_PATH = PROJECT_ROOT / "data" / "ml" / "official_curated_lineups.pre_clean.bak.jsonl"; BATCH2_IDS_PATH = PROJECT_ROOT / "data" / "ml" / "opening_conditions_batch2_ids.json"
ROLE_ALIASES: Dict[str, str] = {"虚照": "星神★阿哈", "阿哈": "星神★阿哈", "啊哈": "星神★阿哈", "老杨": "瓦尔特", "周日": "星期日", "刻律": "刻律德菈", "刻率德菈": "刻律德菈", "刻夏": "那刻夏", "阿雅": "阿格莱雅", "狼尊": "银狼LV.999", "银狼LV999": "银狼LV.999", "银狼": "银狼LV.999", "连击狼": "银狼LV.999", "水鸟": "知更鸟·晴歌", "水砂": "砂金·戏浪", "bto": "波提欧", "BTO": "波提欧", "龙丹": "丹恒·饮月", "饮月": "丹恒·饮月", "盾丹": "丹恒·腾荒", "sp刃": "千冶·刃", "SP刃": "千冶·刃", "千冶刃": "千冶·刃", "千冶•刃": "千冶·刃", "干治刀": "千冶·刃", "火刀哥": "千冶·刃", "点刀哥": "刃", "老大": "不死途", "不死徒": "不死途", "提宝": "缇宝", "霍霍": "藿藿", "绯樱": "绯英", "小桂子": "桂乃芬", "桂神": "桂乃芬", "小敌": "万敌", "小白": "白厄", "托帕": "托帕&账账", "欢愉主": "开拓者", "主角": "开拓者", "姬子": "姬子·启行", "卡妈": "卡芙卡", "三月": "三月七"}
ROLE_ALIASES_BATCH2: Dict[str, str] = {"剑三月": "三月七", "小三月": "三月七", "那老师": "那刻夏", "夏师": "那刻夏", "千刃": "千冶·刃", "周天哥": "星期日", "瑕蝶": "遐蝶", "鲨鲨": "波提欧", "刀哥": "刃", "芝麻酥": "刃", "静流": "镜流", "nkx": "那刻夏", "NKX": "那刻夏"}
MULTI_ROLE_ALIASES: Dict[str, Tuple[str, ...]] = {"4火狼爻真": ("火花", "银狼LV.999", "爻光", "真珠"), "真主爻": ("真珠", "开拓者", "爻光"), "狼爻": ("银狼LV.999", "爻光"), "没有爻和主": ("爻光", "开拓者")}
BOND_ALIASES: Dict[str, str] = {"dot": "持续伤害", "DoT": "持续伤害", "DOT": "持续伤害", "持续": "持续伤害", "奇美拉": "奇兽花园", "奇兽": "奇兽花园", "仙舟": "仙舟舰队", "星穹列车": "开拓银轨", "列车": "开拓银轨", "开拓": "开拓银轨", "云五": "云上五骁", "云上": "云上五骁", "幻月": "幻月游戏", "迷境饭": "黄金大饭店", "饭店": "黄金大饭店", "千星": "千星商会", "商会": "千星商会", "星旅": "星间旅人", "旅人": "星间旅人", "少女": "少女乐队", "少乐": "少女乐队", "游侠": "巡海游侠", "星核": "星核猎手", "猎手": "星核猎手", "梦境": "梦境交织"}
ITEM_ALIASES: List[Tuple[str, Tuple[str, ...]]] = [("折叠小刀", ("折叠小刀",)), ("小刀", ("折叠小刀",)), ("生命之花", ("生命之花",)), ("幸运星", ("幸运星",)), ("星星", ("幸运星",)), ("光能电池", ("光能电池",)), ("电池", ("光能电池",)), ("红蓝宝石", ("红钻", "蓝钻")), ("红钻", ("红钻",)), ("蓝钻", ("蓝钻",)), ("宝钻", ("红钻", "蓝钻")), ("反重力皮靴", ("反重力皮靴",)), ("三鞋", ("反重力皮靴",)), ("双鞋", ("反重力皮靴",)), ("鞋子", ("反重力皮靴",)), ("光速螺旋桨", ("光速螺旋桨",)), ("风扇", ("光速螺旋桨",)), ("物质分解液", ("物质分解液",)), ("奶瓶", ("物质分解液",)), ("幻造巨铠", ("幻造巨铠",)), ("反甲", ("幻造巨铠",)), ("火力风暴潮", ("火力风暴潮",)), ("火力风暴", ("火力风暴潮",)), ("永动机", ("永动机",)), ("反螺旋舞步", ("反螺旋舞步",)), ("螺旋鞋", ("反螺旋舞步",)), ("轮滑鞋", ("轮滑鞋",))]
STRATEGY_TYPOS: Dict[str, str] = {"变宝为废": "变废为宝", "边宝为废": "变废为宝", "光速提拨": "超光速提拔"}
ACHIEVEMENT_FARM_KEYWORDS: Tuple[str, ...] = ("星琼", "星穹奖励", "逃课图鉴", "速刷羁绊", "解锁16羁绊", "解锁7羁绊", "17链路", "三星五费胡局", "三星翡翠", "两把拿完")
CN_NUM_MAP = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}
def norm_dot(text: str) -> str: return str(text or "").strip().replace("•", "·").replace("・", "·")
def is_achievement_farm(title: str, desc: str) -> bool: return any(k in f"{title} {desc}" for k in ACHIEVEMENT_FARM_KEYWORDS)
def _dedup(seq: Sequence[str]) -> List[str]:
    out: List[str] = []; seen: Set[str] = set()
    for x in seq:
        s = norm_dot(x)
        if s and s not in seen: seen.add(s); out.append(s)
    return out
def _load_canonical_sets() -> Tuple[Set[str], Set[str], Set[str], Set[str]]:
    chars_raw = load_json(PROJECT_ROOT / "data" / "characters.json")
    roles: Set[str] = {norm_dot(c["name"]) for c in chars_raw if isinstance(c, dict) and c.get("name")} if isinstance(chars_raw, list) else {norm_dot(k) for k in chars_raw} if isinstance(chars_raw, dict) else set()
    bonds_raw = load_json(PROJECT_ROOT / "data" / "bonds.json")
    if isinstance(bonds_raw, dict) and "bonds" in bonds_raw: bonds_raw = bonds_raw["bonds"]
    bonds = {str(b["name"]).strip() for b in bonds_raw if isinstance(b, dict) and b.get("name")} if isinstance(bonds_raw, list) else set()
    strat_raw = load_json(PROJECT_ROOT / "data" / "investment_strategy_weights.json"); env_raw = load_json(PROJECT_ROOT / "data" / "investment_environment_weights.json")
    return roles, bonds, set((strat_raw.get("by_title") or {}).keys()) if isinstance(strat_raw, dict) else set(), set((env_raw.get("by_title") or {}).keys()) if isinstance(env_raw, dict) else set()
def _disambiguate_danheng(guide: GuideLineupRecord) -> Optional[str]:
    all_r = {norm_dot(r) for r in guide.roles}
    for st in (guide.early_stage, guide.mid_stage, guide.final_stage):
        if st: all_r.update(norm_dot(u.name) for u in list(st.front_roles) + list(st.back_roles))
    return "丹恒·饮月" if "丹恒·饮月" in all_r else ("丹恒·腾荒" if "丹恒·腾荒" in all_r else None)
def _extract_opening_transition_bonds(desc: str, canonical_bonds: Set[str]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    text = " ".join(seg.strip() for seg in re.split(r"[。！？\n;；]", desc or "") if any(k in seg for k in ("过渡", "过度", "前期", "开局", "打工", "护航", "凑出", "开出", "1-1", "1-3")))
    if not text: return out
    tokens = sorted(list(canonical_bonds) + list(BOND_ALIASES.keys()) + ["车"], key=lambda t: (-len(t), t))
    pattern = re.compile(r"([1-9一二两三四五六七八九])\s*(" + "|".join(re.escape(t) for t in tokens) + r")", flags=re.IGNORECASE)
    for m in pattern.finditer(text):
        num = CN_NUM_MAP.get(m.group(1), int(m.group(1)) if m.group(1).isdigit() else 0)
        raw_bond = m.group(2)
        canon = "开拓银轨" if raw_bond == "车" else raw_bond if raw_bond in canonical_bonds else (BOND_ALIASES.get(raw_bond) or BOND_ALIASES.get(raw_bond.lower()) or "")
        if num > 0 and canon and canon in canonical_bonds and (canon not in out or num < out[canon]): out[canon] = num
    return out
def _extract_items(desc: str) -> List[str]:
    if not desc: return []
    cleaned = desc.replace("w反击", "").replace("W反击", "").replace("从师", "")
    found = [t for token, targets in ITEM_ALIASES if token in cleaned for t in targets]
    if re.search(r"(找钻|拿钻|多的钻|有钻)", cleaned): found.extend(["红钻", "蓝钻"])
    if "有花合" in cleaned or "找花" in cleaned: found.append("生命之花")
    if "加鞋" in cleaned or "有鞋" in cleaned: found.append("反重力皮靴")
    return _dedup(found)
def _extract_roles_from_early_text(desc: str, guide: GuideLineupRecord, canonical_roles: Set[str]) -> Tuple[List[str], List[str]]:
    req: List[str] = []; rec: List[str] = []
    if not desc: return req, rec
    def _find_roles_in_seg(seg: str) -> List[str]:
        hits: List[str] = []
        [hits.extend(vals) for k, vals in MULTI_ROLE_ALIASES.items() if k in seg]
        [hits.append(canon) for alias, canon in sorted(ROLE_ALIASES.items(), key=lambda kv: (-len(kv[0]), kv[0])) if alias in seg and canon in canonical_roles]
        [hits.append(canon) for canon in sorted(canonical_roles, key=lambda s: (-len(s), s)) if canon in seg]
        [hits.append(canon) for alias, canon in sorted(ROLE_ALIASES_BATCH2.items(), key=lambda kv: (-len(kv[0]), kv[0])) if not (alias == "刀哥" and "火刀哥" in seg) and alias in seg and canon in canonical_roles]
        if "搜2星海" in seg: hits.append("海瑟音")
        if "娜塔莎 椒" in seg or "海和椒丘" in seg: hits.append("椒丘")
        if "波奖励关" in seg or re.search(r"(?<![大巨])鲨(?!鱼)", seg): hits.append("波提欧")
        if re.search(r"(?<![万无克宿大强对天])敌(?![人方军我阵对意])", seg): hits.append("万敌")
        if re.search(r"(?<![遐瑕蝴])蝶", seg): hits.append("遐蝶")
        if "单写丹恒" not in seg and "丹恒" in seg and "丹恒·" not in seg and (dh := _disambiguate_danheng(guide)): hits.append(dh)
        if "知更鸟" in seg and "知更鸟·晴歌" not in seg and "知更鸟·晴歌" in canonical_roles: hits.append("知更鸟·晴歌")
        if re.search(r"(?:^|[，,、\s])猫(?:换|摇摆|前台|后台|[，,、\s]|$)", seg): hits.append("赛飞儿")
        return _dedup([h for h in hits if h in canonical_roles])
    for seg in re.split(r"[。！？\n;；]", desc):
        s = seg.strip()
        is_req = bool(s) and any(k in s for k in ("没有", "刚需", "必备", "玩不了", "才玩", "时游玩", "前期：需"))
        is_rec = bool(s) and any(k in s for k in ("过渡", "过度", "开局", "前期", "1-1", "1-3", "打工", "建议"))
        if is_req and not any(k in s for k in ("不刚需", "无需", "不要", "没有也", "没有获得", "没有奶", "就换")): req.extend(_find_roles_in_seg(s))
        elif is_rec: rec.extend(_find_roles_in_seg(s))
    req = _dedup(req)
    return req, [r for r in _dedup(rec) if r not in req]
def _extract_levels_and_stage(desc: str, title: str, draft_oc: Dict[str, Any]) -> Tuple[Optional[int], str, Optional[int], str]:
    blob = f"{title}\n{desc}"
    roll_level: Optional[int] = draft_oc.get("roll_level"); roll_stage: str = str(draft_oc.get("roll_stage") or "").strip()
    target_level: Optional[int] = draft_oc.get("target_level"); tempo_mode: str = str(draft_oc.get("tempo_mode") or "balanced").strip() or "balanced"
    if not roll_stage and (m_stage := re.search(r"([1-3]-[1-9])\s*(?:需要|开始|最后一次[^，。]*?)?(?:搜|D|d|刷|启动|大搜|大d|大D)", desc)): roll_stage = m_stage.group(1)
    roll_candidates: List[int] = [int(roll_level)] if roll_level is not None else []
    for m in re.finditer(r"([4-9四五六七八九])\s*(?:级|人口)(?:前|卡利息|停|左右|开始|慢)?\s*(?:大?[dD]|搜|刷|找|追)", blob):
        v = CN_NUM_MAP.get(m.group(1), int(m.group(1)) if m.group(1).isdigit() else 0)
        if 4 <= v <= 9: roll_candidates.append(v)
    if re.search(r"4级4/6经验", desc): roll_candidates.append(4)
    if roll_candidates: roll_level = min(roll_candidates)
    target_candidates: List[int] = [int(target_level)] if target_level is not None else []
    for m in re.finditer(r"(?:速升|直冲|升到|升|上|拉到?|奔)\s*([7-9七八九]|10)\s*(?:或|/|或者)?\s*([8-9八九]|10)?\s*(?:级|人口|本)?(?![dD])", blob):
        for grp in (m.group(1), m.group(2)):
            v = CN_NUM_MAP.get(grp, int(grp) if grp.isdigit() else 0) if grp else 0
            if 7 <= v <= 10: target_candidates.append(v)
    if target_candidates: target_level = min(target_candidates)
    if tempo_mode == "balanced": tempo_mode = "slow_roll_5" if roll_level is not None and roll_level <= 5 else "slow_roll_6" if roll_level == 6 else "slow_roll_7" if roll_level == 7 else "fast_9" if target_level is not None and target_level >= 9 else "fast_8" if target_level == 8 else tempo_mode
    return roll_level, roll_stage, target_level, tempo_mode
def _resolve_trial_friendly(title: str, desc: str, draft_val: bool) -> bool:
    blob = f"{title}\n{desc}"
    if any(k in blob for k in ("全试用可玩", "试用可玩", "0命也能玩", "试用则建议")): return True
    if any(k in blob for k in ("刚需龙丹额外星魂", "需要点出奇缘星魂", "局外点出景元奇缘星魂", "EX黄泉", "没有EX景元", "自有刃带三星记忆光锥")): return False
    return False if "奇缘星魂" in title and "没有奇缘星魂" not in desc else bool(draft_val)
def _normalize_guide_roles(guide: GuideLineupRecord) -> None:
    guide.roles = _dedup([norm_dot(r) for r in guide.roles]); guide.main_carries = _dedup([norm_dot(r) for r in guide.main_carries])
    for st in (guide.early_stage, guide.mid_stage, guide.final_stage):
        [setattr(u, "name", norm_dot(u.name)) for u in (list(st.front_roles) + list(st.back_roles) if st else [])]
    if hasattr(guide, "core_equipments") and isinstance(guide.core_equipments, dict): guide.core_equipments = {norm_dot(k): v for k, v in guide.core_equipments.items()}
    if hasattr(guide, "role_halos") and isinstance(guide.role_halos, dict): guide.role_halos = {norm_dot(k): v for k, v in guide.role_halos.items()}
def main() -> int:
    if not ORIG_PATH.is_file() or not DRAFT_PATH.is_file():
        print("ERROR: missing official_curated_lineups.jsonl or opening_conditions_cleaned_draft.jsonl"); return 1
    canonical_roles, canonical_bonds, canonical_strats, canonical_envs = _load_canonical_sets()
    batch2_ids: Set[str] = {str(x) for x in load_json(BATCH2_IDS_PATH)} if BATCH2_IDS_PATH.is_file() else set()
    if not BATCH2_IDS_PATH.is_file(): print("WARN: missing opening_conditions_batch2_ids.json; Batch 2 guard disabled")
    guides = load_lineup_records_jsonl(ORIG_PATH); draft_map: Dict[str, Dict[str, Any]] = {str(obj.get("post_id") or ""): obj for obj in (json.loads(line) for line in read_text(DRAFT_PATH).splitlines() if line.strip())}
    shutil.copy2(ORIG_PATH, BACKUP_PATH)
    stats = {"total": len(guides), "achievement_farm_cleared": 0, "with_transition_bonds": 0, "with_opening_roles": 0, "with_items": 0, "with_roll_level": 0, "with_roll_stage": 0, "with_target_level": 0, "non_trial_hard": 0, "requires_emblem": 0}; env_index = {norm_dot(e): e for e in canonical_envs}; strat_index = {norm_dot(s): s for s in canonical_strats}
    for g in guides:
        _normalize_guide_roles(g); draft_oc = dict(draft_map.get(g.post_id, {}).get("opening_conditions") or {})
        if is_achievement_farm(title := str(g.title or ""), desc := str(g.description or "")):
            g.opening_conditions = OpeningConditionSpec(summary_condition="三星五费胡局/速刷羁绊图鉴攻略（常规通关决策忽略开局条件）"); stats["achievement_farm_cleared"] += 1; continue
        desc_fixed = functools.reduce(lambda s, kv: s.replace(kv[0], kv[1]), STRATEGY_TYPOS.items(), desc)
        is_batch2 = g.post_id in batch2_ids
        req_roles = _dedup([ROLE_ALIASES.get(r, norm_dot(r)) for r in (draft_oc.get("required_opening_roles") or [])]); rec_roles = _dedup([ROLE_ALIASES.get(r, norm_dot(r)) for r in (draft_oc.get("recommended_opening_roles") or [])])
        ex_req, ex_rec = _extract_roles_from_early_text(desc_fixed, g, canonical_roles)
        ex_req = [] if is_batch2 else ex_req; req_roles = _dedup([r for r in req_roles + ex_req if r in canonical_roles]); rec_roles = _dedup([r for r in rec_roles + ex_rec if r in canonical_roles and r not in req_roles])
        trans_bonds: Dict[str, int] = dict(draft_oc.get("opening_transition_bonds") or {})
        for b, cnt in (_extract_opening_transition_bonds(desc_fixed, canonical_bonds) if not is_batch2 else {}).items():
            if b not in trans_bonds or cnt < trans_bonds[b]: trans_bonds[b] = cnt
        trans_bonds = {k: int(v) for k, v in trans_bonds.items() if k in canonical_bonds and int(v) > 0}
        fav_envs = _dedup([env_index[norm_dot(x)] for x in list(draft_oc.get("favorable_environments") or []) + list(g.recommended_environments or []) + [e for e in sorted(canonical_envs) if e in desc_fixed] if norm_dot(x) in env_index])
        fav_strats = _dedup([strat_index[norm_dot(x)] for x in list(draft_oc.get("favorable_strategies") or []) + list(g.preferred_strategies or []) + [s for s in sorted(canonical_strats) if s in desc_fixed] if norm_dot(x) in strat_index])
        items = _dedup(list(draft_oc.get("key_starting_items") or []) + _extract_items(desc_fixed)); roll_level, roll_stage, target_level, tempo_mode = _extract_levels_and_stage(desc_fixed, title, draft_oc)
        trial_friendly = _resolve_trial_friendly(title, desc_fixed, bool(draft_oc.get("trial_friendly", True)))
        requires_emblem = bool(draft_oc.get("requires_emblem", False)) or (bool(re.search(r"(刚需|必须有|只能).*?(星徽|星辉|梦转|梦境转|连击转|反击转|追击转|击破转)", desc_fixed)) and not re.search(r"不刚需.*?(星徽|星辉|梦转|梦境转|连击转|反击转|追击转|击破转)", desc_fixed))
        allow_lose = bool(draft_oc.get("allow_lose_streak", False)) or any(k in desc_fixed for k in ("连败", "卖血", "掉血")); summary = str(draft_oc.get("summary_condition") or "").strip() or (desc_fixed.splitlines()[0].strip()[:120] if desc_fixed else "")
        g.opening_conditions = OpeningConditionSpec(required_opening_roles=req_roles, recommended_opening_roles=rec_roles, opening_transition_bonds=trans_bonds, favorable_environments=fav_envs, favorable_strategies=fav_strats, key_starting_items=items, roll_level=roll_level, roll_stage=roll_stage, target_level=target_level, tempo_mode=tempo_mode, allow_lose_streak=allow_lose, trial_friendly=trial_friendly, requires_emblem=requires_emblem, summary_condition=summary)
        [(stats.__setitem__(k, stats[k] + (1 if cond else 0))) for k, cond in (("with_transition_bonds", trans_bonds), ("with_opening_roles", req_roles or rec_roles), ("with_items", items), ("with_roll_level", roll_level is not None), ("with_roll_stage", roll_stage), ("with_target_level", target_level is not None), ("non_trial_hard", not trial_friendly), ("requires_emblem", requires_emblem))]
    save_lineup_records_jsonl(guides, ORIG_PATH); print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
