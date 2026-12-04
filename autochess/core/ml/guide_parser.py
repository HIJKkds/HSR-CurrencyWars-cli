# -*- coding: utf-8 -*-
"""core/ml/guide_parser.py - S2 货币战争社区攻略解析与结构化去重提取器（角色/羁绊/装备全部来自 SSOT 动态解析）。"""
from __future__ import annotations

import hashlib, html, json, math, re
from datetime import datetime, timezone
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from core.ml.schema import GuideLineupRecord, OpeningConditionSpec, StageLineupSnapshot, StageRoleUnit, _coerce_int
from core.season.repository import get_data_repository
from core.season.schema import EquipmentCategory

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_SEPARATOR_RE = re.compile(r"[·•&・★\s]+")
_HAS_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_TIER_RE = re.compile(r"(?<![A-Za-z0-9])(T0\.5|T0|T1|T2)(?![A-Za-z0-9.])", re.IGNORECASE)
_S1_ONLY_RE = re.compile(r"(?:仅限?\s*S1|S1\s*(?:限定|专属|旧版|版本|攻略)|第一赛季|零和博弈|1\.0\s*赛季|已退环境|旧赛季)", re.IGNORECASE)
_S2_HINT_RE = re.compile(r"(?:S2|第二赛季|入画奇航|4\.7)", re.IGNORECASE)
_BLADE_COMPOUND_PREFIX_CHARS = "刀利双锋兵剑铁锐风冰鬼血"
_BLADE_COMPOUND_SUFFIX_CHARS = "口甲片锋"
_IGNORED_EQUIPMENT_NAMES = frozenset({"财富", "垃圾袋", "金垃圾袋", "黄金垃圾袋"})
_TIER_SET = {"T0", "T0.5", "T1", "T2"}

def _clean_post_text(raw: Any) -> str:
    if raw is None: return ""
    if isinstance(raw, (list, dict)): raw = json.dumps(raw, ensure_ascii=False)
    text = str(raw).replace("\\n", "\n")
    text = re.sub(r"</p>\s*<p[^>]*>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.IGNORECASE)
    return re.sub(r"[ \t]+", " ", html.unescape(_HTML_TAG_RE.sub(" ", text))).strip()

def _format_created_at(raw_val: Any) -> str:
    if raw_val is None or raw_val == "": return ""
    if isinstance(raw_val, (int, float)):
        ts = float(raw_val) / (1000.0 if float(raw_val) > 1e12 else 1.0)
        try: return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()
        except (OSError, OverflowError, ValueError): return str(raw_val)
    s = str(raw_val).strip()
    return _format_created_at(int(s)) if (s.isdigit() and len(s) in (10, 13)) else s

def _extract_nested(raw_post: Mapping[str, Any], *paths: Tuple[str, ...]) -> Any:
    for path in paths:
        cur: Any = raw_post
        for key in path:
            if isinstance(cur, Mapping) and key in cur: cur = cur[key]
            else: cur = None; break
        if cur not in (None, ""): return cur
    return None

class GuideParser:
    """社区攻略文本解析器：提取现役 S2 阵容、主攻/辅助羁绊、主 C、核心装备与质量权重。"""

    def __init__(self, policy_engine: Optional[Any] = None, season_manager: Optional[Any] = None, *,
                 min_roles: int = 4, target_season: str = "S2") -> None:
        self._policy_engine = policy_engine; self._season_manager = season_manager
        self.min_roles = max(1, int(min_roles)); self.target_season = str(target_season or "S2").strip() or "S2"
        self._indexes_built: bool = False; self._active_s2_roles: Set[str] = set()
        self._role_patterns: List[Tuple[str, str]] = []; self._role_regex: Optional[re.Pattern[str]] = None
        self._equip_patterns: List[Tuple[str, str]] = []; self._equip_regex: Optional[re.Pattern[str]] = None
        self._equip_mask_regex: Optional[re.Pattern[str]] = None

    @property
    def policy_engine(self) -> Any:
        if self._policy_engine is None:
            from core.decision.currency_war_policy import CurrencyWarPolicyEngine
            self._policy_engine = CurrencyWarPolicyEngine()
        return self._policy_engine

    @property
    def season_manager(self) -> Any:
        if self._season_manager is None:
            from core.season.manager import get_season_manager
            self._season_manager = get_season_manager()
        return self._season_manager

    def _ensure_indexes(self) -> None:
        if self._indexes_built: return
        eng, mgr = self.policy_engine, self.season_manager
        repo = get_data_repository(getattr(eng, "data_path", None))
        # 1. 动态识别当前目标赛季的 active 角色集合
        active_roles: Set[str] = set(); raw_chars = repo.get_json("characters.json", default=None)
        if isinstance(raw_chars, dict): raw_list = raw_chars.get("characters") or list(raw_chars.values())
        elif isinstance(raw_chars, list): raw_list = raw_chars
        else: raw_list = []
        target_upper = self.target_season.upper()
        for entry in raw_list:
            if not isinstance(entry, dict): continue
            cname = str(entry.get("name") or "").strip()
            if not cname: continue
            status = str(entry.get("status") or "active").strip().lower()
            seasons = [str(s).strip().upper() for s in (entry.get("season") or [self.target_season])]
            if status == "active" and (not seasons or target_upper in seasons): active_roles.add(cname)
        if not active_roles: active_roles.update(getattr(eng, "_char_base_scores", {}).keys())
        self._active_s2_roles = active_roles
        # 2. 角色匹配表（标准名 + 去分隔符变体 + 中文别名，按长度降序避免短名截断长名）
        token_to_role: Dict[str, str] = {}

        def _register_role_token(token: str, canonical: str) -> None:
            t = str(token or "").strip()
            if t and canonical in active_roles and _HAS_CJK_RE.search(t): token_to_role.setdefault(t.lower(), canonical)

        for cname in sorted(active_roles):
            _register_role_token(cname, cname)
            stripped = _SEPARATOR_RE.sub("", cname); _register_role_token(stripped, cname) if stripped != cname else None
        for entry in raw_list:
            cname = str(entry.get("name") or "").strip() if isinstance(entry, dict) else ""
            if cname in active_roles:
                for al in entry.get("aliases") or (): _register_role_token(str(al), cname)
        for alias_src in (getattr(eng, "_alias_map", {}) or {}, getattr(mgr, "_alias_to_char_name", {}) or {}):
            for alias_k, target_v in alias_src.items():
                resolved = eng.resolve_role_name(str(target_v)) or str(target_v).strip()
                if resolved in active_roles: _register_role_token(str(alias_k), resolved)
        sorted_tokens = sorted(token_to_role.keys(), key=len, reverse=True); self._role_patterns = [(tok, token_to_role[tok]) for tok in sorted_tokens]
        if sorted_tokens: self._role_regex = re.compile("|".join(re.escape(tok) for tok in sorted_tokens), re.IGNORECASE)
        # 3. 可穿戴装备匹配表（SeasonAssetManager SSOT）
        equip_to_canon: Dict[str, str] = {}
        allowed_cats = {EquipmentCategory.BASIC, EquipmentCategory.ADVANCED, EquipmentCategory.EMBLEM, EquipmentCategory.DIAMOND}
        for eq_name, eq_cfg in (getattr(mgr, "equipment", {}) or {}).items():
            cname = str(eq_name or "").strip()
            if not cname or cname in _IGNORED_EQUIPMENT_NAMES or getattr(eq_cfg, "category", None) not in allowed_cats: continue
            if len(cname) >= 2 and _HAS_CJK_RE.search(cname): equip_to_canon.setdefault(cname.lower(), cname)
            for al in getattr(eq_cfg, "aliases", ()) or ():
                als = str(al or "").strip()
                if len(als) >= 2 and _HAS_CJK_RE.search(als) and als not in _IGNORED_EQUIPMENT_NAMES:
                    canon_al = mgr.resolve_equipment_name(als) or cname
                    if canon_al not in _IGNORED_EQUIPMENT_NAMES: equip_to_canon.setdefault(als.lower(), canon_al)
        sorted_eq_tokens = sorted(equip_to_canon.keys(), key=len, reverse=True); self._equip_patterns = [(tok, equip_to_canon[tok]) for tok in sorted_eq_tokens]
        if sorted_eq_tokens:
            self._equip_regex = re.compile("|".join(re.escape(tok) for tok in sorted_eq_tokens), re.IGNORECASE)
            mask_tokens = [tok for tok in sorted_eq_tokens if len(tok) >= 3]
            if mask_tokens: self._equip_mask_regex = re.compile("|".join(re.escape(tok) for tok in mask_tokens), re.IGNORECASE)
        self._indexes_built = True

    def _is_obsolete_or_non_s2(self, raw_post: Mapping[str, Any], title: str, text: str) -> bool:
        explicit = str(raw_post.get("season") or "").strip()
        if explicit:
            norm_s = explicit.upper()
            if self.target_season.upper() not in norm_s and norm_s in {"S1", "SEASON_1", "1.0"}: return True
        combined = f"{title}\n{text}"
        if _S1_ONLY_RE.search(combined) and not _S2_HINT_RE.search(combined): return True
        return bool(re.search(r"\bS1\b", combined, re.IGNORECASE) and not _S2_HINT_RE.search(combined))

    def _resolve_active_role(self, raw_name: str) -> str:
        self._ensure_indexes()
        clean = str(raw_name or "").strip()
        if not clean: return ""
        resolved = self.policy_engine.resolve_role_name(clean) or clean
        if resolved in self._active_s2_roles: return resolved
        mgr_res = self.season_manager.resolve_character_name(clean)
        return mgr_res if mgr_res in self._active_s2_roles else ""

    def extract_roles_from_text(self, text: str, prefilled_roles: Sequence[Any] = ()) -> List[str]:
        """从结构化列表及攻略文本中按出现顺序提取去重后的现役 S2 标准角色名列表。"""
        self._ensure_indexes()
        roles: List[str] = []; seen: Set[str] = set()

        def _add_role(canon: str) -> None:
            if canon and canon in self._active_s2_roles and canon not in seen:
                seen.add(canon); roles.append(canon)

        for item in prefilled_roles or (): _add_role(self._resolve_active_role(str(item or "")))
        if not text or self._role_regex is None: return roles
        # 遮蔽多字装备名（如 阿哈·冶金炉），防止装备前缀误触发角色识别
        scan_text = self._equip_mask_regex.sub(lambda m: " " * len(m.group(0)), text) if self._equip_mask_regex is not None else text
        token_map = dict(self._role_patterns)
        for match in self._role_regex.finditer(scan_text):
            matched_raw = match.group(0)
            canon = token_map.get(matched_raw.lower(), "")
            if not canon: continue
            if len(matched_raw) == 1:
                start, end = match.span()
                prev_ch = scan_text[start - 1] if start > 0 else ""
                next_ch = scan_text[end] if end < len(scan_text) else ""
                if prev_ch in _BLADE_COMPOUND_PREFIX_CHARS or next_ch in _BLADE_COMPOUND_SUFFIX_CHARS: continue
            _add_role(canon)
        return roles

    def extract_equipments_from_text(self, text: str, prefilled_equipments: Sequence[Any] = ()) -> List[str]:
        """从文本或结构化字段中提取并规范化核心装备名列表。"""
        self._ensure_indexes()
        mgr = self.season_manager
        equips: List[str] = []; seen: Set[str] = set()

        def _add_equip(name: str) -> None:
            if name and name not in _IGNORED_EQUIPMENT_NAMES and name not in seen:
                seen.add(name); equips.append(name)

        for item in prefilled_equipments or ():
            raw = str(item or "").strip()
            if not raw: continue
            resolved = mgr.resolve_equipment_name(raw)
            if resolved in getattr(mgr, "equipment", {}): _add_equip(resolved)
        if text and self._equip_regex is not None:
            eq_map = dict(self._equip_patterns)
            for match in self._equip_regex.finditer(text):
                canon = eq_map.get(match.group(0).lower(), "")
                if canon: _add_equip(canon)
        return equips

    def _infer_main_bond(self, roles: Sequence[str], title: str, text: str, explicit: str = "") -> str:
        eng = self.policy_engine
        offensive = list(eng.get_offensive_bonds() or ())
        if not offensive: return ""
        clean_explicit = str(explicit or "").strip()
        if clean_explicit in set(offensive): return clean_explicit
        scores: Dict[str, float] = {b: 0.0 for b in offensive}
        for role in roles:
            for b in eng.get_character_bonds(role):
                if b in scores: scores[b] += 1.0
        for b in offensive:
            if b in title: scores[b] += 1.5
            elif b in text: scores[b] += 0.5
        best_bond = max(offensive, key=lambda b: (scores[b], eng.get_bond_base_weight(b)))
        return best_bond if scores[best_bond] > 0.0 else ""

    def _infer_support_bond(self, roles: Sequence[str], main_bond: str, title: str, text: str, explicit: str = "") -> str:
        eng = self.policy_engine
        clean_explicit = str(explicit or "").strip()
        if clean_explicit and clean_explicit != main_bond and not eng.is_trap_bond(clean_explicit): return clean_explicit
        if not main_bond: return ""
        overlapping = list(eng.get_overlapping_support_bonds(main_bond) or ())
        if not overlapping: return ""
        bond_members = getattr(eng, "_bond_members", {}) or {}
        mb_members = bond_members.get(main_bond, frozenset())
        scores: Dict[str, float] = {b: 0.0 for b in overlapping}
        for role in roles:
            for b in eng.get_character_bonds(role):
                if b in scores: scores[b] += 1.0
        for b in overlapping:
            if b in title: scores[b] += 1.2
            elif b in text: scores[b] += 0.4
        best = max(overlapping, key=lambda b: (scores[b], len(mb_members & bond_members.get(b, frozenset())), eng.get_bond_base_weight(b)))
        return best if scores[best] > 0.0 else ""

    def _infer_main_carries(self, roles: Sequence[str], main_bond: str, explicit_carries: Sequence[Any] = ()) -> List[str]:
        eng = self.policy_engine
        role_set = set(roles)
        bond_carries = set(eng.get_main_bond_carries(main_bond) if main_bond else ())
        carries: List[str] = []; seen: Set[str] = set()

        def _add(name: str) -> None:
            if name and name in role_set and name not in seen:
                seen.add(name); carries.append(name)

        for item in explicit_carries or (): _add(self._resolve_active_role(str(item or "")))
        # 优先排入主羁绊核心主 C，其次排入阵容内其余带「主c」职责标签的角色
        for r in roles:
            if r in bond_carries: _add(r)
        for r in roles:
            if "主c" in eng.get_character_role_types(r): _add(r)
        return carries

    @staticmethod
    def extract_tier_hint(title: str, text: str) -> str:
        for segment in (title, text):
            m = _TIER_RE.search(segment or "")
            if m: return m.group(1).upper()
        return ""

    @staticmethod
    def compute_quality_weight(likes: int, bookmarks: int, tier_hint: str) -> float:
        safe_likes = max(0, int(likes or 0)); safe_bookmarks = max(0, int(bookmarks or 0))
        engagement = 1.0 + 0.35 * math.log1p(safe_likes) + 0.50 * math.log1p(safe_bookmarks)
        tier_mult = {"T0": 1.35, "T0.5": 1.25, "T1": 1.10, "T2": 0.95}.get(str(tier_hint or "").upper(), 1.0)
        return round(float(engagement * tier_mult), 4)

    def parse_post(self, raw_post: Mapping[str, Any]) -> Optional[GuideLineupRecord]:
        """解析单篇帖子/攻略字典；非 S2 过时帖或现役角色不足 min_roles 时返回 None。"""
        if not isinstance(raw_post, Mapping): return None
        g = raw_post.get
        title = _clean_post_text(_extract_nested(raw_post, ("title",), ("subject",), ("post", "subject"), ("post", "title")))
        body = _clean_post_text(_extract_nested(raw_post, ("text",), ("content",), ("body",), ("post", "content"), ("post", "describe")))
        if not title and not body and not g("roles"): return None
        if self._is_obsolete_or_non_s2(raw_post, title, body): return None
        combined_text = f"{title}\n{body}".strip()
        prefilled_roles = g("roles") if isinstance(g("roles"), (list, tuple)) else ()
        roles = self.extract_roles_from_text(combined_text, prefilled_roles=prefilled_roles)
        if len(roles) < self.min_roles: return None
        raw_post_id = _extract_nested(raw_post, ("post_id",), ("id",), ("post", "post_id")); source = str(g("source") or "miyoushe").strip() or "miyoushe"
        post_id = str(raw_post_id).strip() if raw_post_id is not None else f"post_{hashlib.sha1(combined_text.encode('utf-8')).hexdigest()[:12]}"
        main_bond = self._infer_main_bond(roles, title, body, explicit=str(g("main_bond") or ""))
        support_bond = self._infer_support_bond(roles, main_bond, title, body, explicit=str(g("support_bond") or ""))
        explicit_carries = g("main_carries") if isinstance(g("main_carries"), (list, tuple)) else ()
        main_carries = self._infer_main_carries(roles, main_bond, explicit_carries=explicit_carries)
        prefilled_equips = g("core_equipments") if isinstance(g("core_equipments"), (list, tuple)) else ()
        core_equipments = self.extract_equipments_from_text(combined_text, prefilled_equipments=prefilled_equips)
        tier_hint = str(g("tier_hint") or "").strip().upper()
        if tier_hint not in _TIER_SET: tier_hint = self.extract_tier_hint(title, body)
        raw_likes = _extract_nested(raw_post, ("likes",), ("like_num",), ("stat", "like_num"))
        raw_bookmarks = _extract_nested(raw_post, ("bookmarks",), ("bookmark_num",), ("collect_num",), ("stat", "bookmark_num"), ("stat", "collect_num"))
        try: likes = max(0, int(raw_likes or 0))
        except (TypeError, ValueError): likes = 0
        try: bookmarks = max(0, int(raw_bookmarks or 0))
        except (TypeError, ValueError): bookmarks = 0
        quality_weight = self.compute_quality_weight(likes, bookmarks, tier_hint)
        created_at = _format_created_at(_extract_nested(raw_post, ("created_at",), ("created_time",), ("post", "created_at")))
        raw_url = str(_extract_nested(raw_post, ("raw_url",), ("url",))
                      or (f"https://www.miyoushe.com/sr/article/{post_id}" if source == "miyoushe" and post_id else "")).strip()
        return GuideLineupRecord(post_id=post_id, title=title, source=source, season=self.target_season, roles=roles, main_bond=main_bond,
                                 support_bond=support_bond, main_carries=main_carries, core_equipments=core_equipments, tier_hint=tier_hint,
                                 likes=likes, bookmarks=bookmarks, quality_weight=quality_weight, created_at=created_at, raw_url=raw_url)

    def parse_batch(self, raw_posts: Sequence[Mapping[str, Any]]) -> List[GuideLineupRecord]:
        """批量解析攻略并按 post_id 与阵容角色集合指纹去重（冲突时保留更高质量权重记录）。"""
        records: List[GuideLineupRecord] = []
        by_post_id: Dict[str, int] = {}; by_role_fp: Dict[frozenset[str], int] = {}
        for raw_post in raw_posts or ():
            rec = self.parse_post(raw_post)
            if rec is None: continue
            fp = frozenset(rec.roles)
            dup_idx: Optional[int] = None
            if rec.post_id and rec.post_id in by_post_id: dup_idx = by_post_id[rec.post_id]
            elif fp in by_role_fp: dup_idx = by_role_fp[fp]
            if dup_idx is not None:
                if rec.quality_weight > records[dup_idx].quality_weight:
                    records[dup_idx] = rec
                    if rec.post_id: by_post_id[rec.post_id] = dup_idx
                    by_role_fp[fp] = dup_idx
                continue
            idx = len(records)
            records.append(rec)
            if rec.post_id: by_post_id[rec.post_id] = idx
            by_role_fp[fp] = idx
        return records

    def extract_opening_conditions(self, description: str, *, tempo_tag: str = "", early_stage: Optional[StageLineupSnapshot] = None,
                                   preferred_strategies: Sequence[str] = (), recommended_environments: Sequence[str] = (),
                                   basic_equip_priority: Sequence[str] = (),
                                   explicit_override: Optional[Mapping[str, Any]] = None) -> OpeningConditionSpec:
        """基于攻略『运营思路』文本与结构化元数据提取可量化的开局条件（支持 LLM 整理结果覆盖）。"""
        def dedupe(seq: Sequence[Any]) -> List[str]: return list(dict.fromkeys(str(x).strip() for x in seq if x))
        if isinstance(explicit_override, Mapping) and explicit_override:
            base_oc = OpeningConditionSpec.from_dict(explicit_override)
            if not base_oc.favorable_environments and recommended_environments: base_oc.favorable_environments = dedupe(recommended_environments)
            if not base_oc.favorable_strategies and preferred_strategies: base_oc.favorable_strategies = dedupe(preferred_strategies)
            if not base_oc.key_starting_items and basic_equip_priority: base_oc.key_starting_items = dedupe(basic_equip_priority[:3])
            return base_oc
        self._ensure_indexes()
        desc = _clean_post_text(description); tag = str(tempo_tag or "").strip()
        tempo_mode, roll_level, target_level = "balanced", None, None
        if "速升9" in tag or "速9" in desc: tempo_mode, roll_level, target_level = "fast_9", 9, 9
        elif "速升8" in tag or "速8" in desc: tempo_mode, roll_level, target_level = "fast_8", 8, 8
        else:
            m_roll = re.search(r"([5-9])级搜牌", tag) or re.search(r"([5-9])人口(?:先)?[dD搜刷]|升([5-9])启动", desc)
            if m_roll:
                lv = int(next(grp for grp in m_roll.groups() if grp))
                roll_level = lv; target_level = max(lv, 8)
                tempo_mode = f"slow_roll_{lv}" if lv <= 7 else f"fast_{lv}"
        m_stage = re.search(r"([1-3]-[1-9])(?:升[5-9]|启动|开局)", desc)
        m_req = re.search(r"(?:没有|缺)([^，。,.；;\n]{1,16}?)(?:玩不了|不能玩|别玩|不建议)", desc)
        required_roles = self.extract_roles_from_text(m_req.group(1)) if m_req else []
        recommended_roles = early_stage.all_role_names() if early_stage is not None else self.extract_roles_from_text(desc[:120])
        transition_bonds = dict(early_stage.active_bonds) if (early_stage is not None and early_stage.active_bonds) else {}
        allow_lose_streak = bool(re.search(r"连败|扣血不要紧|卖血|断连胜", desc))
        trial_friendly = not bool(re.search(r"命座|星魂.*质变|高星魂|非试用|需要[1246]魂", desc))
        if "全试用可玩" in desc or "试用可玩" in desc: trial_friendly = True
        return OpeningConditionSpec(required_opening_roles=required_roles, recommended_opening_roles=recommended_roles,
                                    opening_transition_bonds=transition_bonds, favorable_environments=dedupe(recommended_environments),
                                    favorable_strategies=dedupe(preferred_strategies), key_starting_items=dedupe(basic_equip_priority[:3]),
                                    roll_level=roll_level, roll_stage=(m_stage.group(1) if m_stage else ""), target_level=target_level,
                                    tempo_mode=tempo_mode, allow_lose_streak=allow_lose_streak, trial_friendly=trial_friendly,
                                    requires_emblem=bool(re.search(r"必须.*星徽|需要.*星徽|转职|合星徽|合星辉", desc)),
                                    summary_condition=desc[:140])

    def _canonicalize_stage_snapshot(self, raw_stage: Mapping[str, Any], default_stage: str) -> StageLineupSnapshot:
        """把官方 tourn_detail.role_stages 或精简导出字典规范化为 StageLineupSnapshot。"""
        self._ensure_indexes(); eng = self.policy_engine; costs = getattr(eng, "_char_costs", {}) or {}

        def _names(item: Mapping[str, Any], keys: Sequence[str]) -> List[str]:
            for key in keys:
                if item.get(key): return [str(x.get("name") if isinstance(x, Mapping) else x).strip()
                                          for x in item[key] if x and str(x.get("name") if isinstance(x, Mapping) else x).strip()]
            return []

        def _norm_role_list(items: Any, row_label: str) -> List[StageRoleUnit]:
            out: List[StageRoleUnit] = []; seen: Set[str] = set()
            for item in items or ():
                if isinstance(item, str):
                    raw_n = item.strip().replace("•", "·").replace("・", "·")
                    std_n = eng.resolve_role_name(raw_n) or raw_n
                    if not std_n or std_n in seen: continue
                    seen.add(std_n)
                    out.append(StageRoleUnit(name=std_n, cost=int(costs.get(std_n, 1) or 1), row=row_label))
                    continue
                if not isinstance(item, Mapping): continue
                raw_n = str(item.get("name") or "").strip().replace("•", "·").replace("・", "·")
                std_n = eng.resolve_role_name(raw_n) or raw_n
                if not std_n or std_n in seen: continue
                seen.add(std_n)
                cost = _coerce_int(item.get("cost", item.get("rarity")), int(costs.get(std_n, 1) or 1))
                out.append(StageRoleUnit(name=std_n, cost=max(1, cost), star=max(1, _coerce_int(item.get("star"), 1)),
                                         is_carry=bool(item.get("is_carry", False)), row=row_label,
                                         preferred_equipments=_names(item, ("first_equipments", "preferred_equipments")),
                                         secondary_equipments=_names(item, ("second_equipments", "secondary_equipments")),
                                         preferred_halos=_names(item, ("first_spot_lights", "preferred_halos")),
                                         secondary_halos=_names(item, ("second_spot_lights", "secondary_halos"))))
            return out

        front = _norm_role_list(raw_stage.get("front_roles") if "front_roles" in raw_stage else raw_stage.get("front"), "front")
        back = _norm_role_list(raw_stage.get("back_roles") if "back_roles" in raw_stage else raw_stage.get("back"), "back")
        active_bonds: Dict[str, int] = {}
        raw_traits = raw_stage.get("traits") or raw_stage.get("trait_details") or raw_stage.get("active_bonds") or raw_stage.get("bonds")
        if isinstance(raw_traits, Mapping):
            for bn, cnt in raw_traits.items():
                bns = str(bn or "").strip()
                if bns: active_bonds[bns] = max(0, _coerce_int(cnt, 0))
        elif isinstance(raw_traits, list):
            for tr in raw_traits:
                if not isinstance(tr, Mapping): continue
                bns = str(tr.get("trait_name") or tr.get("name") or "").strip()
                if bns: active_bonds[bns] = max(0, _coerce_int(tr.get("current_role_count", tr.get("num", tr.get("count", tr.get("role_num")))), 0))
        explicit_carries = {(eng.resolve_role_name(str(c)) or str(c).strip()) for c in (raw_stage.get("carries") or ()) if c}
        for u in front + back:
            if u.name in explicit_carries: u.is_carry = True
        return StageLineupSnapshot(stage=str(raw_stage.get("stage") or default_stage).strip() or default_stage,
                                   front_roles=front, back_roles=back, active_bonds=active_bonds)

    def parse_official_lineup(self, raw_obj: Mapping[str, Any]) -> Optional[GuideLineupRecord]:
        """解析官方货币战争专题展示页阵容详情（支持原生 tourn_detail API 响应与精简 JSON 导出）。"""
        if not isinstance(raw_obj, Mapping): return None
        self._ensure_indexes()
        eng = self.policy_engine

        def _nl(v: Any) -> List[str]: return [str(x).strip() for x in (v or ()) if str(x).strip()]
        def _pick(items: Any, *keys: str) -> List[str]:
            return [str(next((x.get(k) for k in keys if x.get(k)), "") or "").strip() for x in (items or ())
                    if isinstance(x, Mapping) and str(next((x.get(k) for k in keys if x.get(k)), "") or "").strip()]
        def _merge(*lists: Sequence[str]) -> List[str]: return list(dict.fromkeys([s for lst in lists for s in lst]))

        lineup = raw_obj
        if isinstance(raw_obj.get("data"), Mapping) and isinstance(raw_obj["data"].get("lineup"), Mapping): lineup = raw_obj["data"]["lineup"]
        elif isinstance(raw_obj.get("lineup"), Mapping): lineup = raw_obj["lineup"]
        lg = lineup.get
        lineup_id = str(lg("id") or lg("post_id") or "").strip()
        title = _clean_post_text(lg("title") or ""); description = _clean_post_text(lg("description") or "")
        tempo_tag = str(lg("tempo_tag") or "").strip(); author = str(lg("nickname") or lg("author") or "").strip()
        overclock = bool(lg("overclock_applicable", False))
        td = lg("tourn_detail") if isinstance(lg("tourn_detail"), Mapping) else {}
        # 过滤官方标记的过期/旧赛季阵容
        if td.get("is_expired") is True or td.get("is_sub_expired") is True: return None
        if str(td.get("season_id") or "").strip() not in ("", "2") and self.target_season == "S2": return None
        version = str(td.get("rpg_game_big_version") or lg("version") or "4.7").strip()
        if not tempo_tag and isinstance(td.get("labels"), list):
            lbl_texts = _pick(td["labels"], "text")
            if lbl_texts: tempo_tag = lbl_texts[0]
        if not overclock and td.get("support_hard") is True: overclock = True
        # 互动数据
        gd = lg("game_data") if isinstance(lg("game_data"), Mapping) else {}
        interact = gd.get("interact") if isinstance(gd.get("interact"), Mapping) else {}
        recent = gd.get("recent_interact") if isinstance(gd.get("recent_interact"), Mapping) else {}
        bookmarks = _coerce_int(interact.get("favour", lg("favour", lg("bookmarks"))), 0)
        likes = _coerce_int(interact.get("like", lg("like", lg("likes"))), 0)
        views = _coerce_int(interact.get("view", lg("views")), 0); use_count = _coerce_int(recent.get("use", interact.get("use", lg("use_count"))), 0)
        # 三阶段棋盘解析
        early_stage: Optional[StageLineupSnapshot] = None; mid_stage: Optional[StageLineupSnapshot] = None; final_stage: Optional[StageLineupSnapshot] = None
        if isinstance(td.get("role_stages"), list):
            for st in td["role_stages"]:
                if not isinstance(st, Mapping): continue
                st_name = str(st.get("stage") or "").strip().lower()
                if st_name in ("early", "前期"): early_stage = self._canonicalize_stage_snapshot(st, "Early")
                elif st_name in ("mid", "middle", "中期"): mid_stage = self._canonicalize_stage_snapshot(st, "Mid")
                else: final_stage = self._canonicalize_stage_snapshot(st, "Final")
        else:
            if isinstance(lg("early_roles") or lg("early_stage"), Mapping): early_stage = self._canonicalize_stage_snapshot(lg("early_roles") or lg("early_stage"), "Early")
            if isinstance(lg("mid_roles") or lg("mid_stage"), Mapping): mid_stage = self._canonicalize_stage_snapshot(lg("mid_roles") or lg("mid_stage"), "Mid")
            if isinstance(lg("final_roles") or lg("final_stage"), Mapping): final_stage = self._canonicalize_stage_snapshot(lg("final_roles") or lg("final_stage"), "Final")
        roles = final_stage.all_role_names() if final_stage is not None else []
        if not roles and mid_stage is not None: roles = mid_stage.all_role_names()
        if not roles and early_stage is not None: roles = early_stage.all_role_names()
        if len(roles) < self.min_roles: return None
        # 汇总主角光环与角色装备
        protagonist_halos: Dict[str, Dict[str, List[str]]] = {}; role_equipments: Dict[str, Dict[str, List[str]]] = {}
        for snap in (final_stage, mid_stage, early_stage):
            if snap is None: continue
            for u in snap.front_roles + snap.back_roles:
                if u.preferred_halos or u.secondary_halos:
                    protagonist_halos.setdefault(u.name, {"preferred": list(u.preferred_halos), "secondary": list(u.secondary_halos)})
                if u.preferred_equipments or u.secondary_equipments:
                    role_equipments.setdefault(u.name, {"preferred": list(u.preferred_equipments), "secondary": list(u.secondary_equipments)})
        raw_halos = lg("protagonist_halos")
        if isinstance(raw_halos, list):
            for h_item in raw_halos:
                if isinstance(h_item, Mapping) and h_item.get("role"):
                    rn = eng.resolve_role_name(str(h_item["role"])) or str(h_item["role"]).strip()
                    protagonist_halos[rn] = {"preferred": _nl(h_item.get("preferred")), "secondary": _nl(h_item.get("secondary"))}
        elif isinstance(raw_halos, Mapping):
            for k, v in raw_halos.items():
                if isinstance(v, Mapping):
                    protagonist_halos[eng.resolve_role_name(str(k)) or str(k).strip()] = {"preferred": _nl(v.get("preferred")), "secondary": _nl(v.get("secondary"))}
        raw_eq_prio = lg("equip_priority") if isinstance(lg("equip_priority"), Mapping) else {}
        basic_eq_prio = _merge(_pick(td.get("order_basic"), "name"), _nl(raw_eq_prio.get("basic") or lg("basic_equip_priority")))
        adv_eq_prio = _merge(_pick(td.get("order_compose"), "name"), _nl(raw_eq_prio.get("advanced") or lg("advanced_equip_priority")))
        raw_strats = lg("strategies") if isinstance(lg("strategies"), Mapping) else {}
        pref_strats = _merge(_pick(td.get("first_fight_augments"), "name"), _nl(raw_strats.get("preferred") or lg("preferred_strategies")))
        sec_strats = _merge(_pick(td.get("second_fight_augments"), "name"), _nl(raw_strats.get("secondary") or lg("secondary_strategies")))
        rec_envs = _merge(_pick(td.get("portals"), "title", "name"), _nl(lg("environments") or lg("recommended_environments")))
        # 推断主攻/辅助双羁绊（优先参考标题/最终阵容最高激活羁绊）
        explicit_main = str(lg("main_bond") or "").strip()
        if not explicit_main and final_stage and final_stage.active_bonds:
            off_set = set(eng.get_offensive_bonds())
            ranked_b = sorted(((cnt, bn) for bn, cnt in final_stage.active_bonds.items() if bn in off_set), reverse=True)
            if ranked_b: explicit_main = ranked_b[0][1]
        main_bond = self._infer_main_bond(roles, title, description, explicit=explicit_main)
        support_bond = self._infer_support_bond(roles, main_bond, title, description, explicit=str(lg("support_bond") or ""))
        main_carries = self._infer_main_carries(roles, main_bond, explicit_carries=final_stage.carry_names() if final_stage is not None else [])
        core_equipments = list(dict.fromkeys(adv_eq_prio + [eq for cfg in role_equipments.values() for eq in cfg.get("preferred", ())]))
        tier_hint = str(lg("tier_hint") or "").strip().upper()
        if tier_hint not in _TIER_SET: tier_hint = "T0" if (bookmarks >= 150000 or use_count >= 1000000) else ("T1" if bookmarks >= 50000 else "")
        q_weight = self.compute_quality_weight(likes, bookmarks, tier_hint)  # 结合官方收藏/点赞/使用量平滑
        if use_count > 0: q_weight = round(q_weight + 0.15 * math.log1p(use_count / 10000.0), 4)
        opening_cond = self.extract_opening_conditions(
            description, tempo_tag=tempo_tag, early_stage=early_stage, preferred_strategies=pref_strats,
            recommended_environments=rec_envs, basic_equip_priority=basic_eq_prio,
            explicit_override=lg("opening_conditions") if isinstance(lg("opening_conditions"), Mapping) else None)
        raw_url = str(lg("raw_url") or (f"https://act.miyoushe.com/sr/event/currency-wars/index.html#/lineup/{lineup_id}" if lineup_id else "")).strip()
        return GuideLineupRecord(post_id=lineup_id or hashlib.md5(title.encode("utf-8")).hexdigest()[:12], title=title, source="currency_wars_showcase",
                                 season=self.target_season, version=version, author=author, tempo_tag=tempo_tag, overclock_applicable=overclock, roles=roles,
                                 main_bond=main_bond, support_bond=support_bond, main_carries=main_carries, core_equipments=core_equipments, tier_hint=tier_hint,
                                 likes=likes, bookmarks=bookmarks, views=views, use_count=use_count, quality_weight=q_weight,
                                 created_at=_format_created_at(lg("created_at")), raw_url=raw_url, description=description,
                                 early_stage=early_stage, mid_stage=mid_stage, final_stage=final_stage, protagonist_halos=protagonist_halos,
                                 role_equipments=role_equipments, basic_equip_priority=basic_eq_prio, advanced_equip_priority=adv_eq_prio,
                                 preferred_strategies=pref_strats, secondary_strategies=sec_strats, recommended_environments=rec_envs,
                                 opening_conditions=opening_cond)

__all__ = ["GuideParser"]
