# -*- coding: utf-8 -*-
# cw_sim/agents.py - 高速自博弈启发式智能体 + 可进化策略 DNA（纯 stdlib，零外部依赖）
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from cw_sim.combat_model import (
    _MECHANISM_BONDS, AFFIX_ECONOMY_PRESSURE_SET, AFFIX_EQUIP_URGENCY_SET, AFFIX_NEGATIVE_RULES,
    AFFIX_SURVIVAL_PRESSURE_SET, BACK_ROW_ONLY_ITEMS, FRONT_ROW_ONLY_ITEMS, SPECIALIST_SUPPORT_RULES,
    SUPPORT_ONLY_NON_CARRY_ITEMS, canonical_affix_name, is_defensive_or_support_item,
    is_pure_carry_roles, is_viable_late_carry,
)
from cw_sim.guide_prior import evaluate_ally_context_compatibility
from cw_sim.schemas import CharacterSpec, SimUnit

_NON_COMBAT_SHARED_BONDS = frozenset({"奇兽花园", "治疗", "守护", "护盾", "存护"})

_SHIELD_BONDS_FS = frozenset({"守护", "护盾", "存护"}); _SUSTAIN_BONDS_FS = frozenset({"治疗", "守护"}); SCORE_CACHE_MAXSIZE = 6000
# 模块级累计命中统计：Agent 实例回收后仍可读（get_score_cache_stats 的唯一数据源）
_SCORE_CACHE_TOTALS: Dict[str, int] = {"hits": 0, "misses": 0, "evictions": 0, "agents": 0}

class _VersionedDict(dict):
    __slots__ = ("version",)

    def __init__(self, *a: Any, **k: Any) -> None: super().__init__(*a, **k); self.version = 0

    def _bump(self) -> None: self.version += 1

    def __setitem__(self, key: Any, value: Any) -> None: super().__setitem__(key, value); self._bump()

    def __delitem__(self, key: Any) -> None: super().__delitem__(key); self._bump()

    def update(self, *a: Any, **k: Any) -> None:  # type: ignore[override]
        super().update(*a, **k); self._bump()

    def clear(self) -> None:  # type: ignore[override]
        super().clear(); self._bump()

    def __ior__(self, other: Any) -> "_VersionedDict":  # type: ignore[override]
        super().__ior__(other); self._bump(); return self

    def pop(self, *a: Any) -> Any:  # type: ignore[override]
        val = super().pop(*a); self._bump(); return val

    def popitem(self) -> Any: val = super().popitem(); self._bump(); return val

    def setdefault(self, key: Any, default: Any = None) -> Any:  # type: ignore[override]
        existed = key in self; val = super().setdefault(key, default)
        if not existed: self._bump()
        return val

class _ScoreLRUCache:
    __slots__ = ("_data", "maxsize", "hits", "misses", "evictions", "track_global")

    def __init__(self, maxsize: int = SCORE_CACHE_MAXSIZE, *, track_global: bool = False) -> None:
        self._data: Dict[Any, Any] = {}; self.maxsize = max(1, int(maxsize)); self.hits = self.misses = self.evictions = 0; self.track_global = bool(track_global)

    def _note(self, key: str) -> None:
        if self.track_global: _SCORE_CACHE_TOTALS[key] += 1

    def get(self, key: Any) -> Tuple[Any, bool]:
        data = self._data
        if key in data: val = data.pop(key); data[key] = val; self.hits += 1; self._note("hits"); return val, True
        self.misses += 1; self._note("misses"); return None, False

    def put(self, key: Any, value: Any) -> None:
        data = self._data
        if key in data: data.pop(key, None)
        data[key] = value; over = len(data) - self.maxsize
        while over > 0:
            try: data.pop(next(iter(data)))
            except StopIteration: break  # pragma: no cover
            self.evictions += 1; self._note("evictions"); over -= 1

    def clear(self) -> None: self._data.clear()

    def note_hit(self) -> None: self.hits += 1; self._note("hits")

    def note_miss(self) -> None: self.misses += 1; self._note("misses")

    def __len__(self) -> int: return len(self._data)

    def stats(self) -> Dict[str, Any]:
        total = self.hits + self.misses; return {"entries": len(self._data), "capacity": self.maxsize, "hits": self.hits,
                "misses": self.misses, "requests": total,
                "hit_rate": round(self.hits / total, 4) if total else 0.0, "evictions": self.evictions}

def get_score_cache_stats(reset: bool = False) -> Dict[str, Any]:
    hits = int(_SCORE_CACHE_TOTALS["hits"]); misses = int(_SCORE_CACHE_TOTALS["misses"]); total = hits + misses; out: Dict[str, Any] = {"hits": hits, "misses": misses, "requests": total,
                           "hit_rate": round(hits / total, 4) if total else 0.0,
                           "evictions": int(_SCORE_CACHE_TOTALS["evictions"]),
                           "agents": int(_SCORE_CACHE_TOTALS["agents"]), "maxsize": SCORE_CACHE_MAXSIZE}
    if reset:
        for k in _SCORE_CACHE_TOTALS: _SCORE_CACHE_TOTALS[k] = 0
    return out

# 角色静态标志位 memo：(role, cost, role_types, bonds) -> (纯主C, 合格后期主C)
_ROLE_FLAG_MEMO: Dict[Tuple[Any, ...], Tuple[bool, bool]] = {}; _COMBAT_BOND_MEMO: Dict[Tuple[str, ...], frozenset] = {}; _MECH_BOND_MEMO: Dict[Tuple[str, ...], frozenset] = {}

def _bonds_key(bonds: Any) -> Tuple[str, ...]: return bonds if isinstance(bonds, tuple) else tuple(bonds or ())

def _combat_bonds(bonds: Any) -> frozenset:
    key = _bonds_key(bonds); hit = _COMBAT_BOND_MEMO.get(key)
    if hit is None:
        hit = frozenset(key) - _NON_COMBAT_SHARED_BONDS
        if len(_COMBAT_BOND_MEMO) > 20000: _COMBAT_BOND_MEMO.clear()
        _COMBAT_BOND_MEMO[key] = hit
    return hit

def _mech_bonds(bonds: Any) -> frozenset:
    key = _bonds_key(bonds); hit = _MECH_BOND_MEMO.get(key)
    if hit is None:
        hit = frozenset(key) & _MECHANISM_BONDS
        if len(_MECH_BOND_MEMO) > 20000: _MECH_BOND_MEMO.clear()
        _MECH_BOND_MEMO[key] = hit
    return hit

def _role_flags(role_name: str, cost: int, role_types: Sequence[str], bonds: Sequence[str] = ()) -> Tuple[bool, bool]:
    rts = role_types if isinstance(role_types, tuple) else tuple(role_types or ()); bnd = bonds if isinstance(bonds, tuple) else tuple(bonds or ()); key = (role_name, int(cost), rts, bnd)
    hit = _ROLE_FLAG_MEMO.get(key)
    if hit is None:
        hit = (is_pure_carry_roles(rts, bnd), is_viable_late_carry(role_name, int(cost), rts, bnd))
        if len(_ROLE_FLAG_MEMO) > 50000: _ROLE_FLAG_MEMO.clear()
        _ROLE_FLAG_MEMO[key] = hit
    return hit

class _RoleIndex:
    __slots__ = ("chars", "names", "cost", "bonds", "bonds_fs", "combat_bonds", "mech_bonds", "is_shield", "role_types", "flags", "by_cost", "by_role_type", "basic_items", "guide_prior")

    def __init__(self, bundle: Any) -> None:
        chars = getattr(bundle, "characters", {}) or {}; self.chars = chars; self.basic_items = frozenset(getattr(bundle, "basic_items", ()) or ()); self.names: Tuple[str, ...] = tuple(sorted(chars))
        self.guide_prior = getattr(bundle, "guide_prior", None) or {}
        self.cost: Dict[str, int] = {}; self.bonds: Dict[str, Tuple[str, ...]] = {}; self.bonds_fs: Dict[str, frozenset] = {}
        self.combat_bonds: Dict[str, frozenset] = {}; self.mech_bonds: Dict[str, frozenset] = {}; self.is_shield: Dict[str, bool] = {}
        self.role_types: Dict[str, Tuple[str, ...]] = {}
        # (is_carry, is_support, is_sustain, is_pure_carry, is_viable_late_carry)
        self.flags: Dict[str, Tuple[bool, bool, bool, bool, bool]] = {}; by_cost: Dict[int, List[str]] = {}; by_rt: Dict[str, List[str]] = {}
        for name in self.names:
            sp = chars[name]; c = int(getattr(sp, "cost", 1) or 1); rts = tuple(getattr(sp, "role_types", ()) or ()); bnd = tuple(getattr(sp, "bonds", ()) or ()); bset = frozenset(bnd)
            pure, viable = _role_flags(name, c, rts, bnd); self.cost[name] = c; self.bonds[name] = bnd; self.bonds_fs[name] = bset; self.role_types[name] = rts
            self.combat_bonds[name] = _combat_bonds(bnd); self.mech_bonds[name] = _mech_bonds(bnd); self.is_shield[name] = not _SHIELD_BONDS_FS.isdisjoint(bset)
            self.flags[name] = (("主c" in rts) or ("输出" in rts), "辅助" in rts, ("生存" in rts) or not _SUSTAIN_BONDS_FS.isdisjoint(bset), pure, viable); by_cost.setdefault(c, []).append(name)
            for rt in rts: by_rt.setdefault(rt, []).append(name)
        self.by_cost: Dict[int, Tuple[str, ...]] = {k: tuple(v) for k, v in sorted(by_cost.items())}; self.by_role_type: Dict[str, Tuple[str, ...]] = {k: tuple(v) for k, v in sorted(by_rt.items())}

    def role_names_by_role_type(self, role_type: str) -> Tuple[str, ...]: return self.by_role_type.get(role_type, ())

    def role_names_by_cost(self, cost: int) -> Tuple[str, ...]: return self.by_cost.get(int(cost), ())

class _EnvState: __slots__ = ("plane", "sig", "sig_hash", "units", "n_field", "field", "active_bonds", "by_id",
                 "bonds_by_id", "owned_names", "copies", "three_star", "missing", "sustains", "best_sus",
                 "owned_has_shield", "owned_has_healer", "carry_count", "ally_units", "halo_targets", "sel_env",
                 "env_focus", "env_focus_fs", "active_affixes", "level", "role_scores", "unit_scores",
                 "pc_memo")

DEFAULT_POLICY_DNA: Dict[str, float] = {
    "buy_threshold": 115.0, "main_bond_bonus": 42.0, "secondary_bond_bonus": 22.0, "carry_role_bonus": 26.0,
    "missing_role_bonus": 34.0, "pair_upgrade_bonus": 38.0, "high_cost_late_bonus": 28.0,
    "partner_binding_bonus": 48.0, "partner_prior_weight": 0.65, "unrelated_carry_penalty": 58.0,
    "triad_compat_bonus": 24.0, "extra_sustain_penalty": 18.0, "interest_floor_early": 30.0,
    "interest_floor_mid": 50.0, "panic_hp_threshold": 35.0, "exp_aggressiveness": 0.65,
    "roll_aggressiveness": 0.55, "modal_refresh_threshold": 62.0, "strategy_refresh_threshold": 68.0,
    "halo_refresh_threshold": 74.0, "env_bond_steer_weight": 22.0, "env_card_prior_weight": 1.0,
    "strategy_lineup_synergy_weight": 18.0, "halo_lineup_synergy_weight": 24.0, "affix_avoid_weight": 22.0,
    "affix_sustain_boost": 18.0, "affix_equip_urgency": 1.0, "encounter_high_risk_hp": 65.0,
}; DEFAULT_EXCELLENT_SUPPORTS: Tuple[str, ...] = (  "昔涟", "千冶·刃", "风堇", "星期日", "知更鸟", "知更鸟·晴歌", "缇宝", "藿藿", "花火", "寒鸦", "丹恒·腾荒", "开拓者·欢愉", )
SOFT_CARRY_EXEMPT_ROLES = frozenset({"瓦尔特", "那刻夏", "景元", "绯英", "大黑塔", "遐蝶"})
# 优质辅助（花火/昔涟/缇宝/千冶·刃）与优质生存位（风堇）的显式正向权重：
# 风堇 = 唯一被认定的一线治疗/生存核心（治疗+召唤体系），任何阵容的保活铁三角都值得为其让位，
# 因此在软性奖励中与顶级辅助同级，并同步通过 rust_bridge 的 CF_SOFT_BONUS 位传递给 Rust 快速引擎（两端同分）。
SOFT_BONUS_ROLES = frozenset({"花火", "昔涟", "缇宝", "千冶·刃", "千冶刃", "风堇"})
# 优质生存位（治疗/守护职责）先验白名单：供知识蒸馏与自博弈报告区分「顶级生存」与普通生存。
# SOFT_EXCELLENT_SUSTAIN_BONUS 是该白名单的显式正向权重（叠加在 SOFT_ROLE_BONUS 之上）：
# 风堇 = 治疗+召唤体系的一线保活核心，故其综合软性先验达 +30（18+12），与顶级辅助同级甚至更高。
# rust_bridge 把该加成折算进 soft_extra_penalty 透传给 Rust 快速引擎，保证双引擎同分。
SOFT_EXCELLENT_SUSTAIN_ROLES = frozenset({"风堇", "丹恒·腾荒"})
SOFT_EXCELLENT_SUSTAIN_BONUS: float = 12.0
SOFT_LOW_COST_CARRY_PENALTY: float = 24.0
SOFT_EXTRA_CARRY_CROWDING_PENALTY: float = 14.0
SOFT_FRONT_SUBCARRY_CROWDING_PENALTY: float = 10.0
SOFT_EXTRA_ROLE_PENALTIES: Dict[str, float] = {"银狼LV.999": 32.0, "银狼": 32.0, "白厄": 45.0}
SOFT_ROLE_BONUS: float = 18.0

# 主C ↔ 绑定搭档先验（S2：无 S1 幽灵角色；含刻律德菈专辅体系与欢愉/击破/持续伤害体系）
DEFAULT_CARRY_PARTNERS: Dict[str, Tuple[str, ...]] = {
    "遐蝶": ("风堇", "长夜月", "缇宝", "昔涟"), "阿格莱雅": ("星期日", "知更鸟", "知更鸟·晴歌", "藿藿"),
    "万敌": ("风堇", "符玄", "星期日", "藿藿", "缇宝"), "黄泉": ("赛飞儿", "花火", "椒丘", "灵砂"),
    "那刻夏": ("刻律德菈", "星期日", "寒鸦", "花火", "昔涟", "风堇", "藿藿"),
    "瓦尔特": ("刻律德菈", "星期日", "寒鸦", "花火", "灵砂", "风堇"),
    "姬子·启行": ("刻律德菈", "星期日", "藿藿", "知更鸟", "缇宝"),
    "白厄": ("刻律德菈", "星期日", "知更鸟", "藿藿"),
    "大黑塔": ("刻律德菈", "缇宝", "星期日", "灵砂", "风堇"),
    "镜流": ("刻律德菈", "星期日", "白露", "知更鸟", "风堇"),
    "绯英": ("爻光", "星神★阿哈", "风堇", "丹恒·腾荒", "花火", "昔涟", "缇宝", "千冶·刃"),
    "银狼LV.999": ("星神★阿哈", "真珠", "爻光", "火花", "风堇"),
    "砂金·戏浪": ("星神★阿哈", "真珠", "爻光", "火花", "缇宝"),
    "不死途": ("千冶·刃", "缇宝", "昔涟", "花火", "知更鸟"),
    "丹恒·饮月": ("丹恒·腾荒", "白露", "风堇", "知更鸟·晴歌", "花火"),
    "波提欧": ("忘归人", "大丽花", "雪衣", "灵砂"), "流萤": ("忘归人", "大丽花", "雪衣", "灵砂"),
    "乱破": ("忘归人", "大丽花", "雪衣", "灵砂"), "飞霄": ("知更鸟", "托帕&账账", "砂金", "缇宝"),
    "海瑟音": ("卡芙卡", "黑天鹅", "藿藿", "风堇"), "桂乃芬": ("卡芙卡", "黑天鹅", "椒丘", "藿藿"),
}

# 条件专辅门控（均为「辅助」职责，不参与主 C 判定；与 KB bond_main_carries 同步）
DEFAULT_CONDITIONAL_SUPPORTS: Dict[str, Tuple[str, ...]] = {
    "刻律德菈": ("那刻夏", "瓦尔特", "姬子·启行", "白厄", "大黑塔", "镜流"),
    "卡芙卡": ("黑天鹅", "海瑟音", "桂乃芬", "椒丘", "希露瓦"),
    "忘归人": ("波提欧", "流萤", "乱破", "大丽花"),
    "长夜月": ("遐蝶", "景元", "万敌", "阿格莱雅"),
    "黑天鹅": ("卡芙卡", "海瑟音", "桂乃芬", "椒丘", "希露瓦"),
    "星神★阿哈": ("银狼LV.999", "砂金·戏浪", "火花", "开拓者·欢愉"),
}

def _fm(src: Any) -> _VersionedDict: return _VersionedDict({str(k): float(v) for k, v in (src or {}).items()})

class HeuristicSelfPlayAgent: 
    def __init__(
        self,
        dna: Optional[Dict[str, float]] = None,
        *,
        carry_partners: Optional[Dict[str, Sequence[str]]] = None,
        excellent_supports: Optional[Sequence[str]] = None,
        learned_model: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.dna: Dict[str, float] = _VersionedDict(DEFAULT_POLICY_DNA)
        if dna:
            for k, v in dna.items(): self.dna[str(k)] = float(v)
        # set 固化成 sorted tuple：成员判定语义不变，同时消除 PYTHONHASHSEED 遍历序隐患
        self.carry_partners: Dict[str, Tuple[str, ...]] = _VersionedDict({
            k: tuple(sorted({str(x) for x in v})) for k, v in (carry_partners or DEFAULT_CARRY_PARTNERS).items()}); self.conditional_supports: Dict[str, Tuple[str, ...]] = _VersionedDict({
            k: tuple(sorted({str(x) for x in v})) for k, v in DEFAULT_CONDITIONAL_SUPPORTS.items()}); self.excellent_supports: Tuple[str, ...] = tuple(
            sorted({str(x) for x in (excellent_supports or DEFAULT_EXCELLENT_SUPPORTS)})); lm = learned_model or {}; self.role_bias: Dict[str, float] = _fm(lm.get("role_bias"))
        self.bond_bias: Dict[str, float] = _fm(lm.get("bond_bias")); self.synergy_bias: Dict[str, float] = _fm(lm.get("synergy_bias")); self.combo_bias: Dict[Tuple[str, ...], float] = _VersionedDict()
        for ck, cv in (lm.get("combo_bias") or {}).items():
            members = tuple(sorted(x.strip() for x in str(ck).split("+") if x.strip()))
            if len(members) >= 2: self.combo_bias[members] = float(cv)
        self.explore_role_bonus: Dict[str, float] = _fm(lm.get("explore_role_bonus")); self.explore_bond_bonus: Dict[str, float] = _fm(lm.get("explore_bond_bonus"))
        self.env_bias: Dict[str, float] = _fm(lm.get("env_bias")); self.strategy_bias: Dict[str, float] = _fm(lm.get("strategy_bias")); self.halo_bias: Dict[str, float] = _fm(lm.get("halo_bias"))
        self.env_bond_bias: Dict[str, float] = _fm(lm.get("env_bond_bias")); self.bond_strategy_bias: Dict[str, float] = _fm(lm.get("bond_strategy_bias"))
        self.bond_halo_bias: Dict[str, float] = _fm(lm.get("bond_halo_bias")); self.affix_bond_bias: Dict[str, float] = _fm(lm.get("affix_bond_bias"))
        self.affix_role_bias: Dict[str, float] = _fm(lm.get("affix_role_bias")); self.main_bond: str = ""; self.locked_carry: str = ""
        self._excluded_equip_roles: Dict[str, Set[str]] = {}  # item_name -> 禁装来源职责
        self._score_cache = _ScoreLRUCache(SCORE_CACHE_MAXSIZE, track_global=True); self._index: Optional[_RoleIndex] = None; self._index_bundle: Any = None; self._index_bundle_id: int = 0
        self._dna_ver: int = -1; self._dna_fast: Tuple[float, ...] = ()
        self._cp_ver: int = -1; self._cp_sets: Dict[str, frozenset] = {}; self._cp_rev: Dict[str, Tuple[str, ...]] = {}
        self._cs_ver: int = -1; self._cs_sets: Dict[str, frozenset] = {}; self._cs_rev: Dict[str, Tuple[str, ...]] = {}
        self._affix_src_val: Tuple[str, ...] = (); self._affix_eff_val: Tuple[str, ...] = ()
        _SCORE_CACHE_TOTALS["agents"] += 1

    def _role_index(self, env: Any) -> _RoleIndex:
        bundle = getattr(env, "bundle", None)
        if self._index is None or self._index_bundle_id != id(bundle):
            self._index = _RoleIndex(bundle); self._index_bundle_id = id(bundle)
            self._index_bundle = bundle  # 强引用，防 id 复用导致索引串味
            self._score_cache.clear()
        return self._index

    def _config_version(self) -> Tuple[int, ...]: return (self.dna.version, self.role_bias.version, self.bond_bias.version, self.synergy_bias.version,
                self.combo_bias.version, self.explore_role_bonus.version, self.explore_bond_bonus.version,
                self.env_bond_bias.version, self.affix_bond_bias.version, self.affix_role_bias.version,
                self.carry_partners.version, self.conditional_supports.version)

    def get_score_cache_stats(self) -> Dict[str, Any]:
        out = self._score_cache.stats(); out["pc_memo"] = "per_state"; out["unit_memo"] = "per_state"; out["global"] = get_score_cache_stats()
        out["indexed_roles"] = len(self._index.names) if self._index is not None else 0; return out

    def on_match_start(self, env: Any) -> None: self.main_bond = ""; self.locked_carry = ""; self._excluded_equip_roles = {}; self._score_cache.clear()

    @staticmethod
    def _effective_active_affixes(env: Any) -> Tuple[str, ...]:
        raw = getattr(getattr(env, "modifiers", None), "active_affixes", None) or ()
        if not raw: return ()
        canon = [canonical_affix_name(a) for a in raw if str(a or "").strip()]
        # 「吸星魔王」之后才真正生效：只保留其后缀词缀
        if "吸星魔王" in canon: canon = canon[canon.index("吸星魔王") + 1:]
        return tuple(canon)

    def _affix_bond_delta(self, bond: str, active_affixes: Tuple[str, ...]) -> float:
        if not active_affixes or not bond: return 0.0
        avoid_w = float(self.dna.get("affix_avoid_weight", 22.0)); delta = 0.0
        for af in active_affixes:
            rule = AFFIX_NEGATIVE_RULES.get(af)
            if rule and bond in (rule.get("avoid_bonds") or ()): delta -= avoid_w * 0.85
            if self.affix_bond_bias: delta += self.affix_bond_bias.get(f"{af}|{bond}", 0.0) * 0.75
        return max(-36.0, min(20.0, delta))

    def _extract_mentioned_bonds(self, opt: Dict[str, Any], env: Any) -> List[str]:
        txt = f"{opt.get('title') or opt.get('name') or ''} {opt.get('description') or opt.get('desc') or ''}"
        if not txt.strip(): return []
        known_bonds = getattr(env.bundle, "bond_types", {}) or {}; hits: List[str] = []
        for b in known_bonds:
            if b and b != "奇兽花园" and (f"【{b}" in txt or f"{b}概念股" in txt or f"{b}邀请" in txt or f"{b}星徽" in txt): hits.append(b)
        return hits

    def _score_env_card(self, opt: Dict[str, Any], env: Any) -> float:
        title = str(opt.get("title") or opt.get("name") or "").strip(); desc = str(opt.get("description") or opt.get("desc") or "")
        base_w = float(opt.get("weight", 50.0) or 50.0) * float(self.dna.get("env_card_prior_weight", 1.0)); score = base_w + self.env_bias.get(title, 0.0)
        active_affixes = self._effective_active_affixes(env); mentioned = self._extract_mentioned_bonds(opt, env)
        if mentioned: # 羁绊自身胜率偏置 + env|bond 联合偏置 + 敌方词缀避坑
            score += max(self.bond_bias.get(b, 0.0) * 0.45 + self.env_bond_bias.get(f"{title}|{b}", 0.0) + self._affix_bond_delta(b, active_affixes) * 0.75 for b in mentioned)
        elif self.env_bond_bias:
            rel = [v for k, v in self.env_bond_bias.items() if k.startswith(f"{title}|")]
            if rel: score += max(rel) * 0.5
        if active_affixes:
            if any(af in AFFIX_ECONOMY_PRESSURE_SET for af in active_affixes) and any( k in desc for k in ("金币", "刷新", "利息", "免费")): score += float(self.dna.get("affix_avoid_weight", 22.0)) * 0.35
            if any(af in AFFIX_SURVIVAL_PRESSURE_SET or af == "开局不利" for af in active_affixes) and any( k in desc for k in ("生命", "回复", "护盾", "治疗")):
                score += float(self.dna.get("affix_sustain_boost", 18.0)) * 0.40
        return score

    def _score_strategy_card(self, opt: Dict[str, Any], env: Any) -> float:
        title = str(opt.get("title") or opt.get("name") or "").strip(); desc = str(opt.get("description") or opt.get("desc") or ""); base_w = float(opt.get("weight", 50.0) or 50.0)
        syn_w = float(self.dna.get("strategy_lineup_synergy_weight", 18.0)); score = base_w + self.strategy_bias.get(title, 0.0); active_affixes = self._effective_active_affixes(env)
        active_bonds = env.combat_model.compute_active_bonds(env.field_units) if env.field_units else {}
        mb = self.main_bond or (max(active_bonds.items(), key=lambda kv: kv[1])[0] if active_bonds else "")
        if mb: score += self.bond_strategy_bias.get(f"{mb}|{title}", 0.0)
        mentioned = self._extract_mentioned_bonds(opt, env)
        if mentioned:
            if mb and mb in mentioned: score += syn_w * 1.15
            elif any(active_bonds.get(b, 0) >= 2 for b in mentioned): score += syn_w * 0.70
            elif mb: score -= syn_w * 0.55  # 羁绊型策略与主羁绊无关时降权
            if active_affixes: score += max(self._affix_bond_delta(b, active_affixes) for b in mentioned) * 0.45
        if active_affixes:
            if any(af in AFFIX_ECONOMY_PRESSURE_SET for af in active_affixes) and any( k in desc for k in ("金币", "刷新", "免费", "利息", "经验")): score += syn_w * 0.45
            if any(af in AFFIX_SURVIVAL_PRESSURE_SET or af == "开局不利" for af in active_affixes) and any( k in desc for k in ("回复", "生命", "护盾", "治疗", "免战")):
                score += float(self.dna.get("affix_sustain_boost", 18.0)) * 0.45
            if any(af in AFFIX_EQUIP_URGENCY_SET for af in active_affixes) and any( k in desc for k in ("装备", "武装", "散件")): score += syn_w * 0.40
        if env.hp <= float(self.dna.get("panic_hp_threshold", 35.0)) + 15.0:
            if any(k in desc for k in ("回复", "生命", "护盾", "治疗", "免战")): score += syn_w * 0.65
            if any(k in desc for k in ("战败", "连败", "消耗", "扣除")): score -= syn_w * 0.75
        if env.gold >= 40 and ("利息" in desc or "人口" in desc or "经验" in desc): score += syn_w * 0.35
        return score

    def _score_halo_card(self, opt: Dict[str, Any], env: Any) -> float:
        title = str(opt.get("title") or opt.get("name") or "").strip(); desc = str(opt.get("description") or opt.get("desc") or ""); base_w = float(opt.get("weight", 50.0) or 50.0)
        syn_w = float(self.dna.get("halo_lineup_synergy_weight", 24.0))
        # 规则门控：如「与死神赛跑」限定 max_hp_to_pick
        max_hp_pick = opt.get("max_hp_to_pick")
        if max_hp_pick is not None and env.hp > int(max_hp_pick): return base_w - 40.0
        score = base_w + self.halo_bias.get(title, 0.0); active_bonds = env.combat_model.compute_active_bonds(env.field_units) if env.field_units else {}
        mb = self.main_bond or (max(active_bonds.items(), key=lambda kv: kv[1])[0] if active_bonds else "")
        if mb: score += self.bond_halo_bias.get(f"{mb}|{title}", 0.0)
        field_names = {u.role_name for u in env.field_units}; suit_roles = set(opt.get("suitable_roles") or ()); suit_bonds = set(opt.get("suitable_bonds") or ())
        plane = 2 if env.round_index < 13 else 3; primary_carry = self._get_primary_carry_unit(env, plane=plane); pc_name = primary_carry.role_name if primary_carry is not None else ""
        if pc_name and pc_name in suit_roles: score += syn_w * 1.15
        elif suit_roles & field_names: score += syn_w * 0.60
        if mb and mb in suit_bonds: score += syn_w * 0.55
        # 低血/生存高压词缀保活光环显著加分；「霸占舞台」加权主C输出光环
        active_affixes = self._effective_active_affixes(env); is_survival_halo = any(k in title or k in desc for k in ("替罪羊", "死神", "守阵", "仰卧", "回复", "护盾", "治疗"))
        if env.hp <= 45 and is_survival_halo: score += syn_w * 0.70
        elif (active_affixes and any(af in AFFIX_SURVIVAL_PRESSURE_SET or af == "开局不利" for af in active_affixes) and is_survival_halo): score += float(self.dna.get("affix_sustain_boost", 18.0)) * 0.50
        if "霸占舞台" in active_affixes and not is_survival_halo and ( pc_name in suit_roles or any(k in desc for k in ("伤害", "暴击", "攻击", "终结技"))): score += syn_w * 0.45
        return score

    def should_refresh_modal(self, modal_kind: str, options: List[Dict[str, Any]], env: Any) -> bool:
        if not options: return False
        if modal_kind == "env_select": return max(self._score_env_card(o, env) for o in options) < float(self.dna.get("modal_refresh_threshold", 62.0))
        if modal_kind == "strategy_select": return max(self._score_strategy_card(o, env) for o in options) < float(self.dna.get("strategy_refresh_threshold", 68.0))
        if modal_kind == "protagonist_halo": return env.gold >= 15 and max(self._score_halo_card(o, env) for o in options) < float(self.dna.get("halo_refresh_threshold", 74.0))
        return max(float(o.get("weight", 50.0) or 50.0) for o in options) < float(self.dna.get("modal_refresh_threshold", 62.0))

    def choose_modal_card(self, modal_kind: str, options: List[Dict[str, Any]], env: Any) -> Dict[str, Any]:
        if not options: return {}
        if modal_kind == "encounter": # 血量健康选高危遭遇拿双倍奖励，低血稳妥选普通遭遇
            want_high = env.hp >= self.dna["encounter_high_risk_hp"]
            for opt in options:
                if (want_high and opt.get("risk") == "high") or (not want_high and opt.get("risk") == "low"): return opt
        if modal_kind == "supply": return max(options, key=lambda o: ( self._score_role(str(o.get("hero") or ""), env, plane=2) + (35.0 if str(o.get("item") or "") in env.bundle.emblems else 10.0)))
        if modal_kind == "env_select": return max(options, key=lambda o: self._score_env_card(o, env))
        if modal_kind == "strategy_select": return max(options, key=lambda o: self._score_strategy_card(o, env))
        if modal_kind == "protagonist_halo": return max(options, key=lambda o: self._score_halo_card(o, env))
        return max(options, key=lambda o: float(o.get("weight", 50.0) or 50.0))

    def choose_halo_target(self, env: Any, halo_card: Dict[str, Any]) -> str:
        if not env.field_units: return ""
        title = str(halo_card.get("title") or halo_card.get("name") or ""); already_haloed = {t for _, t in (env.modifiers.selected_halos or ()) if t}
        pool = [u for u in env.field_units if u.role_name not in already_haloed] or list(env.field_units)
        prefer_low = bool(halo_card.get("prefer_low_weight_role", False) or title in ("替罪羊", "意志传承", "薪火相传")); avoid_carry = bool(halo_card.get("avoid_main_carry", False) or prefer_low)
        is_carry = lambda u: "主c" in u.role_types or "输出" in u.role_types
        if prefer_low: # 保活/献祭光环严格装在权重最低的非主C挂件身上
            cands = [u for u in pool if not is_carry(u)] or pool; return min(cands, key=lambda u: (1 if is_carry(u) else 0, len(u.equipped_items), u.star, u.cost,
                                            1 if (self.main_bond and self.main_bond in u.effective_bonds) else 0)).role_name
        suit_roles = set(halo_card.get("suitable_roles") or ()); suit_bonds = set(halo_card.get("suitable_bonds") or ())
        if avoid_carry:
            non_carries = [u for u in pool if "主c" not in u.role_types]
            if non_carries: pool = non_carries
        # 常规光环：优先命中 suitable_roles / 锁定主C / 主羁绊高星核心
        return max(pool, key=lambda u: (
            1 if u.role_name in suit_roles else 0,
            1 if (self.locked_carry and u.role_name == self.locked_carry) else 0,
            1 if is_carry(u) else 0,
            1 if (suit_bonds and (suit_bonds & set(u.effective_bonds))) else 0,
            u.star, u.cost, len(u.equipped_items))).role_name

    def _update_main_bond(self, env: Any) -> None:
        all_u = env.field_units + env.bench_units
        if not all_u: return
        counts: Dict[str, float] = {}
        for u in all_u:
            w = (1.2 if u.zone != "bench" else 0.7) * (1.0 + 0.35 * (u.star - 1)) * (1.0 + 0.12 * u.cost)
            for b in u.effective_bonds:
                if b in ("奇兽花园", "幻月游戏") or "陷阱" in env.bundle.bond_types.get(b, ()): continue
                counts[b] = counts.get(b, 0.0) + w
        if not counts: return
        # 仅在尚未定型或 1-6 前允许切主羁绊；结合投资环境定向羁绊与 env_bond_bias 引导
        if self.main_bond and env.round_index > 4: return
        sel_env = str(getattr(env.modifiers, "selected_env", "") or ""); env_focus = set(getattr(env.modifiers, "env_focus_bonds", ()) or ())
        env_steer = float(self.dna.get("env_bond_steer_weight", 22.0)); active_affixes = self._effective_active_affixes(env); self.main_bond = max(counts.items(), key=lambda kv: (
            kv[1] + self.bond_bias.get(kv[0], 0.0) * 0.08 + self.explore_bond_bonus.get(kv[0], 0.0) * 0.12
            + (env_steer * 0.09 if kv[0] in env_focus else 0.0)
            + (self.env_bond_bias.get(f"{sel_env}|{kv[0]}", 0.0) * 0.14 if sel_env else 0.0)
            + self._affix_bond_delta(kv[0], active_affixes) * 0.11))[0]

    def _missing_role_types(self, env: Any) -> Set[str]:
        present: Set[str] = set()
        for u in env.field_units + env.bench_units:
            for rt in u.role_types: present.add(rt)
            if "治疗" in u.effective_bonds or "守护" in u.effective_bonds: present.add("生存")
        return {"主c", "辅助", "生存"} - present

    def _sync_fast_tables(self) -> Tuple[float, ...]:
        dv = self.dna.version
        if self._dna_ver != dv:
            d = self.dna
            self._dna_fast = (
                d["main_bond_bonus"], d["secondary_bond_bonus"], float(d.get("env_bond_steer_weight", 22.0)),
                float(d.get("affix_avoid_weight", 22.0)), float(d.get("affix_sustain_boost", 18.0)),
                float(d.get("unrelated_carry_penalty", 58.0)), d["carry_role_bonus"], d["missing_role_bonus"],
                float(d.get("triad_compat_bonus", 24.0)), max(0.15, min(1.2, float(d.get("partner_prior_weight", 0.65)))),
                d["partner_binding_bonus"], float(d.get("extra_sustain_penalty", 18.0)),
                d["high_cost_late_bonus"], d["pair_upgrade_bonus"],
            )
            self._dna_ver = dv
        if self._cp_ver != self.carry_partners.version:
            self._cp_sets = {k: frozenset(v) for k, v in self.carry_partners.items()}
            rev: Dict[str, List[str]] = {}
            for c, ps in self.carry_partners.items():
                for p in ps: rev.setdefault(p, []).append(c)
            self._cp_rev = {p: tuple(cs) for p, cs in rev.items()}
            self._cp_ver = self.carry_partners.version
        if self._cs_ver != self.conditional_supports.version:
            self._cs_sets = {k: frozenset(v) for k, v in self.conditional_supports.items()}
            rev_cs: Dict[str, List[str]] = {}
            for s, ts in self.conditional_supports.items():
                for t in ts: rev_cs.setdefault(t, []).append(s)
            self._cs_rev = {t: tuple(ss) for t, ss in rev_cs.items()}
            self._cs_ver = self.conditional_supports.version
        return self._dna_fast

    def _build_env_state(self, env: Any, plane: int) -> _EnvState:
        field = env.field_units; bench = env.bench_units; units = field + bench; mods = env.modifiers
        raw_halos = mods.selected_halos
        halo_targets = tuple({t for _h, t in raw_halos if t}) if raw_halos else ()
        sel_env = mods.selected_env or ""
        raw_focus = mods.env_focus_bonds
        env_focus_fs = frozenset(raw_focus) if raw_focus else frozenset()
        raw_af = mods.active_affixes
        if not raw_af:
            active_affixes: Tuple[str, ...] = ()
        else:
            t_af = tuple(raw_af)
            if t_af == self._affix_src_val: active_affixes = self._affix_eff_val
            else:
                active_affixes = self._effective_active_affixes(env)
                self._affix_src_val = t_af; self._affix_eff_val = active_affixes
        level = env.level
        st = _EnvState(); st.plane = int(plane); st.level = level; st.field = field; st.units = units; n_field = len(field); st.n_field = n_field
        st.sel_env = sel_env; st.env_focus = tuple(raw_focus) if raw_focus else (); st.env_focus_fs = env_focus_fs; st.active_affixes = active_affixes; st.halo_targets = halo_targets
        by_id: Dict[int, SimUnit] = {}; bonds_by_id: Dict[int, Tuple[str, ...]] = {}; owned_names: Set[str] = set(); copies: Dict[str, int] = {}; three_star: Set[str] = set()
        present: Set[str] = set(); sustains: List[SimUnit] = []; ally_units: List[SimUnit] = []; carry_roles: Set[str] = set()
        active_counts: Dict[str, int] = {}; active_seen: Set[str] = set()
        for pos, u in enumerate(units):
            eb = u.effective_bonds if u.emblem_bonds else u.bonds; rts = u.role_types; name = u.role_name; star = u.star
            if pos < n_field and name not in active_seen:
                active_seen.add(name)
                for b in eb: active_counts[b] = active_counts.get(b, 0) + 1
            uid = id(u); by_id[uid] = u; bonds_by_id[uid] = eb; owned_names.add(name)
            copies[name] = copies.get(name, 0) + (9 if star >= 3 else (3 if star == 2 else 1))
            if star >= 3: three_star.add(name)
            for rt in rts: present.add(rt)
            if ("主c" in rts) or ("输出" in rts): carry_roles.add(name)
            is_sus = ("生存" in rts) or ("治疗" in eb) or ("守护" in eb)
            if is_sus: present.add("生存"); sustains.append(u)
            if is_sus or ("辅助" in rts): ally_units.append(u)
        st.active_bonds = active_counts; st.by_id = by_id; st.bonds_by_id = bonds_by_id; st.owned_names = frozenset(owned_names); st.copies = copies; st.three_star = frozenset(three_star)
        st.missing = frozenset({"主c", "辅助", "生存"} - present); st.sustains = sustains; st.ally_units = ally_units; st.carry_count = len(carry_roles)
        if sustains:
            st.best_sus = max(sustains, key=lambda x: (x.star, x.cost)); has_shield = has_healer = False
            for x in sustains:
                if _SHIELD_BONDS_FS.isdisjoint(bonds_by_id[id(x)]): has_healer = True
                else: has_shield = True
            st.owned_has_shield = has_shield; st.owned_has_healer = has_healer
        else: st.best_sus = None; st.owned_has_shield = False; st.owned_has_healer = False
        st.sig = None; st.sig_hash = 0; st.role_scores = {}; st.unit_scores = {}; st.pc_memo = {}; return st

    def _get_primary_carry_unit(self, env: Any, *, plane: int, _state: Optional[_EnvState] = None) -> Optional[SimUnit]:
        st = _state if (_state is not None and _state.plane == int(plane)) else self._build_env_state(env, plane); carries = [u for u in st.units if ("主c" in u.role_types or "输出" in u.role_types)]
        if not carries: self.locked_carry = ""; return None
        halo_targets = st.halo_targets; bonds_by_id = st.bonds_by_id; basic_set = self._role_index(env).basic_items

        def _rank(u: SimUnit) -> Tuple[int, int, int, int, int, int, int, int, int]:
            eb = bonds_by_id[id(u)]; adv_eq = sum(1 for it in u.equipped_items if it and it not in basic_set); in_main = 1 if (self.main_bond and self.main_bond in eb) else 0
            is_locked_same = 1 if (self.locked_carry and u.role_name == self.locked_carry) else 0; _pure, _viable = _role_flags(u.role_name, u.cost, u.role_types, eb)
            viable_late = 1 if _viable else 0
            # 主动探索期允许高 UCB 的 3~5 费大 C 接管核心位，避免低费打工卡锁死探索
            ucb_pri = 1 if (viable_late and self.explore_role_bonus.get(u.role_name, 0.0) >= 14.0 and u.cost >= 3) else 0
            # 仅合格中后期主C 有黏性；弱势 1~2 费打工卡随时让位
            sticky = 1 if (viable_late and is_locked_same and not ucb_pri
                           and (plane >= 2 or u.star >= 2 or adv_eq >= 1)) else 0; return (1 if u.role_name in halo_targets else 0, viable_late, ucb_pri, sticky, in_main, u.star, adv_eq,
                    1 if _pure else 0, u.cost)

        best = max(carries, key=_rank); best_viable = _role_flags(best.role_name, best.cost, best.role_types, bonds_by_id[id(best)])[1]
        if best_viable:
            if (plane >= 2 or best.star >= 2 or any(it not in basic_set for it in best.equipped_items) or best.role_name in halo_targets): self.locked_carry = best.role_name
            elif not self.locked_carry: self.locked_carry = best.role_name
        else: self.locked_carry = ""
        return best

    def _resolve_primary_carry(self, env: Any, *, plane: int, state: Optional[_EnvState] = None) -> Optional[SimUnit]:
        st = state if (state is not None and state.plane == int(plane)) else self._build_env_state(env, plane); memo = st.pc_memo; locked_key = self.locked_carry; hit = memo.get(locked_key)
        if hit is not None:
            uid, locked, has_unit = hit
            if not has_unit: self.locked_carry = locked; return None
            unit = st.by_id.get(uid)
            if unit is not None: self.locked_carry = locked; return unit
        unit = self._get_primary_carry_unit(env, plane=plane, _state=st); memo[locked_key] = (id(unit) if unit is not None else 0, self.locked_carry, unit is not None); return unit

    def _is_ally_compatible_with_carry(self, role_name: str, spec: CharacterSpec, primary_carry: Optional[SimUnit], env: Any) -> bool:
        if primary_carry is None or role_name == primary_carry.role_name: return False
        pc_name = primary_carry.role_name
        self._sync_fast_tables()
        cp = self._cp_sets.get(pc_name)
        if cp is not None and role_name in cp: return True
        spec_rule = SPECIALIST_SUPPORT_RULES.get(role_name)
        if spec_rule and pc_name in spec_rule["targets"]: return True
        idx = self._role_index(env)
        pc_cb = _combat_bonds(primary_carry.effective_bonds) if primary_carry.emblem_bonds else idx.combat_bonds.get(pc_name, _combat_bonds(primary_carry.bonds))
        sp_cb = idx.combat_bonds.get(role_name)
        if sp_cb is None: sp_cb = _combat_bonds(spec.bonds)
        return not pc_cb.isdisjoint(sp_cb)

    def _is_unrelated_pure_carry(self, role_name: str, spec: CharacterSpec, primary_carry: Optional[SimUnit]) -> bool:
        if primary_carry is None or role_name == primary_carry.role_name: return False
        idx = self._index
        if idx is not None and role_name in idx.flags:
            if not idx.flags[role_name][3]: return False
        elif not _role_flags(role_name, spec.cost, spec.role_types, spec.bonds)[0]: return False
        pc_name = primary_carry.role_name
        self._sync_fast_tables()
        cp1 = self._cp_sets.get(pc_name)
        if cp1 is not None and role_name in cp1: return False
        cp2 = self._cp_sets.get(role_name)
        if cp2 is not None and pc_name in cp2: return False
        pc_mb = _mech_bonds(primary_carry.effective_bonds) if primary_carry.emblem_bonds else (idx.mech_bonds.get(pc_name) if idx is not None else None)
        if pc_mb is None: pc_mb = _mech_bonds(primary_carry.bonds)
        sp_mb = idx.mech_bonds.get(role_name) if idx is not None else None
        if sp_mb is None: sp_mb = _mech_bonds(spec.bonds)
        return pc_mb.isdisjoint(sp_mb)

    def _score_role(self, role_name: str, env: Any, *, plane: int, _state: Optional[_EnvState] = None) -> float:
        idx = self._role_index(env); spec: Optional[CharacterSpec] = idx.chars.get(role_name)
        if spec is None: return 0.0
        st = _state if (_state is not None and _state.plane == int(plane)) else self._build_env_state(env, plane); primary_carry = self._resolve_primary_carry(env, plane=plane, state=st)
        pc_key = None
        if primary_carry is not None: pc_key = (primary_carry.role_name, primary_carry.star, primary_carry.cost, len(primary_carry.equipped_items), st.bonds_by_id.get(id(primary_carry)))
        local_key = (role_name, pc_key); local = st.role_scores; cached = local.get(local_key)
        if cached is not None: self._score_cache.note_hit(); return cached
        self._score_cache.note_miss(); score = self._compute_role_score(role_name, spec, env, plane, st, primary_carry, pc_key)
        if len(local) > 4096: local.clear()
        local[local_key] = score; return score

    def _compute_role_score(self, role_name: str, spec: CharacterSpec, env: Any, plane: int, st: _EnvState, primary_carry: Optional[SimUnit], pc_key: Any) -> float:
        idx = self._role_index(env)
        (main_bond_bonus, secondary_bond_bonus, env_steer, avoid_w, sustain_w, unrel_pen, carry_role_bonus,
         missing_role_bonus, triad_bonus, prior_w, partner_binding_bonus, extra_sustain_pen,
         high_cost_late_bonus, pair_upgrade_bonus) = self._sync_fast_tables()
        score = 80.0 + spec.cost * (4.0 if plane == 1 else (7.0 if plane == 2 else 10.0)); active_bonds = st.active_bonds; owned_names = st.owned_names
        owned_copies = st.copies.get(role_name, 0); pc_name = primary_carry.role_name if primary_carry is not None else ""
        is_carry, is_support, is_sustain, is_pure_carry, is_viable_carry = idx.flags[role_name]
        if primary_carry is None: pc_viable = False
        elif not primary_carry.emblem_bonds and pc_name in idx.flags: pc_viable = idx.flags[pc_name][4]
        else: pc_viable = _role_flags(pc_name, primary_carry.cost, primary_carry.role_types, st.bonds_by_id.get(id(primary_carry)))[1]
        # 1. 主/副羁绊加权 + 投资环境定向羁绊引导
        if self.main_bond and self.main_bond in spec.bonds: score += main_bond_bonus
        elif any(active_bonds.get(b, 0) >= 1 for b in spec.bonds): score += secondary_bond_bonus
        sel_env = st.sel_env; env_focus = st.env_focus_fs
        if env_focus and (env_focus & idx.bonds_fs[role_name]): score += env_steer * (0.95 if plane == 1 else 0.60)
        if sel_env and self.env_bond_bias:
            eb_hits = [self.env_bond_bias.get(f"{sel_env}|{b}", 0.0) for b in spec.bonds]
            if eb_hits: score += max(eb_hits) * (0.70 if plane <= 2 else 0.45)
        # 1B. 敌方词缀负面判定避坑（羁绊/角色/站位/生存权重）
        active_affixes = st.active_affixes
        if active_affixes:
            affix_delta = 0.0; has_surv_pressure = False
            for af in active_affixes:
                rule = AFFIX_NEGATIVE_RULES.get(af)
                if rule:
                    if any(b in (rule.get("avoid_bonds") or ()) for b in spec.bonds): affix_delta -= avoid_w * (0.75 if is_carry else 0.45)
                    if role_name in (rule.get("avoid_roles") or ()): affix_delta -= avoid_w * 0.55
                    avoid_row = rule.get("avoid_carry_row")
                    if avoid_row and is_carry:
                        pref_row = str(getattr(spec, "preferred_row", "front") or "front")
                        if pref_row == avoid_row: affix_delta -= avoid_w * 0.65
                        elif pref_row in ("front", "back"): affix_delta += avoid_w * 0.25
                    if rule.get("need_sustain"): has_surv_pressure = True
                    if rule.get("punish_low_star") and owned_copies >= 1 and role_name not in st.three_star: affix_delta += avoid_w * 0.30
                if self.affix_role_bias: affix_delta += self.affix_role_bias.get(f"{af}|{role_name}", 0.0) * 0.70
                if self.affix_bond_bias:
                    for b in spec.bonds: affix_delta += self.affix_bond_bias.get(f"{af}|{b}", 0.0) * 0.40
            if has_surv_pressure and is_sustain and not st.sustains: affix_delta += sustain_w
            score += max(-40.0, min(28.0, affix_delta))
        # 2. 单核主C 排他 + 低费软约束 + 三职责补缺
        if is_carry:
            if not is_viable_carry: # 弱势低费/功能型挂名输出软约束；若同时是无关纯主C 则叠加完整排斥惩罚
                if pc_viable and self._is_unrelated_pure_carry(role_name, spec, primary_carry):
                    unrel_pen = float(self.dna.get("unrelated_carry_penalty", 58.0))
                    if plane == 1: score -= unrel_pen * (0.75 if primary_carry.star >= 2 else 0.35) + 6.0
                    elif plane == 2: score -= unrel_pen + 16.0
                    else: score -= unrel_pen * 1.35 + 24.0
                elif plane == 1: score += self.dna["carry_role_bonus"] * 0.45 - 6.0
                elif pc_viable and self._is_ally_compatible_with_carry(role_name, spec, primary_carry, env): score -= 6.0 if plane == 2 else 10.0
                else: score -= 16.0 if plane == 2 else 28.0
            elif primary_carry is None or role_name == pc_name:
                score += self.dna["carry_role_bonus"]
                if role_name == pc_name and plane >= 2: score += 14.0
            elif not pc_viable: # 场上仅有弱势过渡主C：立刻放行合格后期主C 接管
                score += self.dna["carry_role_bonus"] * (1.05 if is_pure_carry else 0.70)
            elif self._is_unrelated_pure_carry(role_name, spec, primary_carry):
                unrel_pen = float(self.dna.get("unrelated_carry_penalty", 58.0))
                # 探索期高 UCB 目标大 C 或低星低费过渡时刷出高费纯主C，放行换核
                is_high_cost_pivot = (primary_carry.cost <= 2 and primary_carry.star <= 2 and spec.cost >= 3 and (
                    self.explore_role_bonus.get(role_name, 0.0) >= 12.0
                    or (primary_carry.star == 1 and spec.cost >= primary_carry.cost + 2)
                    or (plane >= 2 and spec.cost == 5 and is_pure_carry and self.role_bias.get(role_name, 0.0) >= 2.0)))
                if is_high_cost_pivot: score += self.dna["carry_role_bonus"] * 0.85
                elif plane == 1: score -= unrel_pen * (0.75 if primary_carry.star >= 2 else 0.35)
                elif plane == 2: score -= unrel_pen
                else: score -= unrel_pen * 1.35
            elif is_pure_carry and plane >= 2: # 同机制共生双核放行
                if primary_carry.star == 1 and spec.cost >= primary_carry.cost + 2 and plane == 2: score += self.dna["carry_role_bonus"] * 0.55
                else: score += self.dna["carry_role_bonus"] * 0.20
            elif not is_pure_carry: # 4~5 费兼具辅助词条的副C 作为功能副手小幅加分
                score += self.dna["carry_role_bonus"] * 0.35
        missing = st.missing
        if not missing.isdisjoint(spec.role_types): score += self.dna["missing_role_bonus"]
        elif "生存" in missing and not _SUSTAIN_BONDS_FS.isdisjoint(spec.bonds): score += self.dna["missing_role_bonus"]
        # 3. 辅助/生存 ↔ 核心主C 真实适配性加权
        partner_matched = False
        if pc_name:
            cp_set = self._cp_sets.get(pc_name)
            if cp_set is not None and role_name in cp_set: score += partner_binding_bonus * prior_w; partner_matched = True
        elif owned_names:
            for carry_name in self._cp_rev.get(role_name, ()):
                if carry_name in owned_names: score += partner_binding_bonus * 0.65 * prior_w; partner_matched = True; break
        if (is_support or is_sustain) and not partner_matched and self._is_ally_compatible_with_carry( role_name, spec, primary_carry, env): score += triad_bonus
        cs_targets = self._cs_sets.get(role_name)
        if cs_targets is not None:
            if pc_name:
                if pc_name not in cs_targets: score -= 36.0
            elif cs_targets.isdisjoint(owned_names): score -= 32.0
        elif not partner_matched and is_carry and (primary_carry is None or role_name == pc_name) and owned_names:
            for sup_name in self._cs_rev.get(role_name, ()):
                if sup_name in owned_names: score += partner_binding_bonus * 0.60 * prior_w; break
        # 生存位互补：高难鼓励「1 盾 + 1 奶」双生存，只抑制第 3+ 个或同质冗余奶
        if is_sustain and role_name not in owned_names:
            owned_sustains = st.sustains
            if owned_sustains:
                best_sus = st.best_sus; cand_is_shield = bool({"守护", "护盾", "存护"} & idx.bonds_fs[role_name]); is_hetero_complement = (len(owned_sustains) == 1) and (
                    (cand_is_shield and not st.owned_has_shield) or ((not cand_is_shield) and not st.owned_has_healer))
                cand_compat = self._is_ally_compatible_with_carry(role_name, spec, primary_carry, env)
                if is_hetero_complement and plane >= 2: score += 12.0
                elif len(owned_sustains) == 1 and cand_compat: pass
                else:
                    best_sus_spec = env.bundle.characters.get(best_sus.role_name); best_compat = (self._is_ally_compatible_with_carry(best_sus.role_name, best_sus_spec, primary_carry, env)
                                   if best_sus_spec is not None else False); is_clear_upgrade = ((spec.cost >= best_sus.cost + 2 and best_sus.star <= 1)
                                        or (cand_compat and not best_compat and spec.cost >= best_sus.cost))
                    if not is_clear_upgrade: pen_mult = 0.55 if len(owned_sustains) == 1 else 1.5; score -= float(self.dna.get("extra_sustain_penalty", 18.0)) * pen_mult
        # 4. 零硬编码结构先验：跨羁绊高熵通辅 / 跨体系专辅错配
        guide_prior = idx.guide_prior
        if primary_carry is None: shares_pc_bond = False
        else:
            pc_cb = _combat_bonds(primary_carry.effective_bonds) if primary_carry.emblem_bonds else idx.combat_bonds.get(pc_name, _combat_bonds(primary_carry.bonds))
            shares_pc_bond = not pc_cb.isdisjoint(idx.combat_bonds[role_name])
        ally_ctx_compat: Optional[Dict[str, Any]] = None
        if (is_support or is_sustain) and not is_pure_carry and role_name != pc_name:
            ally_ctx_compat = evaluate_ally_context_compatibility( guide_prior, role_name, primary_carry=pc_name, main_bond=self.main_bond, shares_combat_bond=shares_pc_bond, is_sustain=is_sustain)
            if ally_ctx_compat["status"] == "universal": # 数据自动发现的跨体系通辅/通生存：中后期作为核心拼图加分
                if plane >= 2 or env.level >= 6: score += self.dna["high_cost_late_bonus"] * (0.65 + 0.45 * ally_ctx_compat["compat_score"])
            elif ally_ctx_compat["status"] == "matched" and not partner_matched: score += triad_bonus * (0.55 + 0.45 * ally_ctx_compat["compat_score"])
            elif ally_ctx_compat["status"] == "mismatch" and not partner_matched: # 跨体系无用专辅软惩罚
                score += ally_ctx_compat["compat_score"] * (34.0 if plane >= 2 else 14.0)
        elif (plane >= 2 or env.level >= 6) and role_name in self.excellent_supports: score += self.dna["high_cost_late_bonus"]
        # 5. 已持有对子/升星加权（无关纯主C 不追星；弱势低费输出不盲目追 3★）
        is_unrel_pure = self._is_unrelated_pure_carry(role_name, spec, primary_carry); weak_chase_mult = 0.35 if (is_carry and not is_viable_carry and plane >= 2 and owned_copies >= 3) else 1.0
        if not is_unrel_pure and owned_copies >= 2 and role_name not in st.three_star: score += self.dna["pair_upgrade_bonus"] * weak_chase_mult
        elif not is_unrel_pure and owned_copies == 1: score += self.dna["pair_upgrade_bonus"] * 0.45 * weak_chase_mult
        # 6. 自博弈学习偏置（对非通辅的全局正向 role_bias 施加攻略上下文门控，防体系间泄漏）
        if self.role_bias:
            rb_val = self.role_bias.get(role_name, 0.0)
            if rb_val > 0.0 and ally_ctx_compat is not None and (pc_name or self.main_bond): rb_val *= float(ally_ctx_compat.get("bias_gate", 1.0))
            score += rb_val
        if self.bond_bias and spec.bonds: score += max((self.bond_bias.get(b, 0.0) for b in spec.bonds), default=0.0) * 0.65
        if self.synergy_bias and pc_name and role_name != pc_name:
            if (is_support or is_sustain) and not is_pure_carry: pair_key = f"{role_name}|{pc_name}" if role_name < pc_name else f"{pc_name}|{role_name}"; score += self.synergy_bias.get(pair_key, 0.0)
            elif is_carry and primary_carry is None: # 尚无主C 时参考场上辅助/生存位的残差适配度
                syn_gain = 0.0
                for u in st.ally_units:
                    if u.role_name == role_name: continue
                    pair_key = f"{role_name}|{u.role_name}" if role_name < u.role_name else f"{u.role_name}|{role_name}"; w = self.synergy_bias.get(pair_key, 0.0)
                    if abs(w) > abs(syn_gain): syn_gain = w
                score += syn_gain
        # 7. 发掘出的高胜率 2~3 人核心组合激励
        if self.combo_bias and owned_names:
            best_combo_gain = 0.0
            for members, c_val in self.combo_bias.items():
                if role_name not in members: continue
                others = [m for m in members if m != role_name]; matched_others = sum(1 for m in others if m in owned_names)
                if matched_others == len(others): gain = c_val
                elif matched_others >= 1: gain = c_val * (0.45 * matched_others / max(1, len(others)))
                else: continue
                if abs(gain) > abs(best_combo_gain): best_combo_gain = gain
            score += best_combo_gain
        # 8. 主动探索 UCB 偏置（仅训练探索阶段非空）
        if self.explore_role_bonus and (primary_carry is None or role_name == pc_name or not is_unrel_pure): score += self.explore_role_bonus.get(role_name, 0.0)
        if self.explore_bond_bonus and spec.bonds: score += max((self.explore_bond_bonus.get(b, 0.0) for b in spec.bonds), default=0.0) * 0.70
        # 9. 角色软性约束：对非豁免 3 费及以下主C 施加软性惩罚；对指定核心辅助施加软性奖励
        if is_carry and spec.cost <= 3 and role_name not in SOFT_CARRY_EXEMPT_ROLES:
            score -= SOFT_LOW_COST_CARRY_PENALTY
        if (
            is_carry and plane >= 2 and primary_carry is not None
            and role_name != pc_name and pc_viable and primary_carry.star >= 2
            and not partner_matched and not is_support and not is_sustain
            and owned_copies == 0
        ):
            if st.carry_count >= 2:
                score -= SOFT_EXTRA_CARRY_CROWDING_PENALTY * (1.4 if plane >= 3 else 1.0)
            if spec.preferred_row == "front":
                score -= SOFT_FRONT_SUBCARRY_CROWDING_PENALTY
        if role_name in SOFT_EXTRA_ROLE_PENALTIES:
            score -= SOFT_EXTRA_ROLE_PENALTIES[role_name]
        if role_name in SOFT_BONUS_ROLES:
            score += SOFT_ROLE_BONUS
        # 优质生存位显式正向权重（风堇等保活核心）：与 Rust 端 soft_extra_penalty 折算后同分
        if is_sustain and role_name in SOFT_EXCELLENT_SUSTAIN_ROLES:
            score += SOFT_EXCELLENT_SUSTAIN_BONUS
        return score

    def _score_unit(self, unit: SimUnit, env: Any, *, plane: int, _state: Optional[_EnvState] = None) -> float:
        st = _state if (_state is not None and _state.plane == int(plane)) else self._build_env_state(env, plane); spec = env.bundle.characters.get(unit.role_name)
        primary_carry = self._resolve_primary_carry(env, plane=plane, state=st); pc_fp = None
        if primary_carry is not None: pc_fp = (primary_carry.role_name, primary_carry.star, primary_carry.cost, len(primary_carry.equipped_items))
        # key 含星级/装备数/主C 对象身份：同名同星但星徽/主C 不同时必须重算
        cache_key = (id(unit), pc_fp, id(primary_carry) if primary_carry is not None else 0, unit.star, len(unit.equipped_items)); cached = st.unit_scores.get(cache_key)
        if cached is not None: return cached
        base = self._score_role(unit.role_name, env, plane=plane, _state=st)
        # 前期过渡留下的无关纯主C：中后期剥离星级留场红利并额外扣分，促其立刻换下
        if spec is not None and self._is_unrelated_pure_carry(unit.role_name, spec, primary_carry):
            if plane >= 2: val = base + (unit.star - 1) * 14.0 + len(unit.equipped_items) * 8.0 - (48.0 if plane == 2 else 82.0)
            else: val = base + (unit.star - 1) * 32.0 + len(unit.equipped_items) * 12.0 - 15.0
        else: val = base + (unit.star - 1) * 52.0 + len(unit.equipped_items) * 20.0
        if len(st.unit_scores) > 512: st.unit_scores.clear()
        st.unit_scores[cache_key] = val; return val

    def _optimize_board(self, env: Any, plane: int) -> List[str]:
        if not env.bench_units or getattr(env, "prep_budget_exhausted", False): return []
        acts: List[str] = []; attempts = 0; max_attempts = max(4, len(env.bench_units) + 2)
        while env.current_pop < env.max_pop and env.bench_units and attempts < max_attempts:
            if getattr(env, "prep_budget_exhausted", False): break
            attempts += 1; field_names = {u.role_name for u in env.field_units}; cands = (list(env.bench_units) if getattr(env.config, "allow_duplicate_deploy", False)
                     else [u for u in env.bench_units if u.role_name not in field_names])
            if not cands: break
            st = self._build_env_state(env, plane); best = max(cands, key=lambda u: self._score_unit(u, env, plane=plane, _state=st) - (40.0 if u.role_name in field_names else 0.0))
            if env.deploy_unit(best.uid): acts.append(f"deploy:{best.role_name}")
            elif getattr(env, "prep_budget_exhausted", False): break
        for _ in range(4):
            if not env.bench_units or not env.field_units or getattr(env, "prep_budget_exhausted", False): break
            field_names = {u.role_name for u in env.field_units}; cands = [u for u in env.bench_units if u.role_name not in field_names]
            if not cands: break
            st = self._build_env_state(env, plane)

            sc_b = [(self._score_unit(u, env, plane=plane, _state=st), u) for u in cands]
            sc_f = [(self._score_unit(u, env, plane=plane, _state=st), u) for u in env.field_units]
            best_b_sc, best_b = max(sc_b, key=lambda x: x[0]); worst_f_sc, worst_f = min(sc_f, key=lambda x: x[0])
            if best_b_sc >= worst_f_sc + 15.0:
                if env.replace_field_unit(best_b.uid, worst_f.uid): acts.append(f"replace:{worst_f.role_name}->{best_b.role_name}"); continue
            break
        return acts

    @staticmethod
    def _is_emblem_item(item_name: str, env: Any) -> bool: return bool(item_name and (item_name in env.bundle.emblems or "星徽" in item_name))

    @staticmethod
    def _is_item_unsuitable_for_unit(item_name: str, unit: SimUnit, env: Any) -> bool:
        base = item_name[:-3] if item_name.endswith("·特权") else item_name; spec = env.bundle.characters.get(unit.role_name); rec_items = set(spec.recommended_items) if spec else set()
        if item_name in rec_items or base in rec_items: return False
        if ("主c" in unit.role_types or "输出" in unit.role_types) and is_defensive_or_support_item( item_name, unit.role_name, unit.effective_bonds): return True
        if unit.zone == "front" and base in BACK_ROW_ONLY_ITEMS: return True
        if unit.zone == "back" and base in FRONT_ROW_ONLY_ITEMS: return True
        return False

    def _manage_equipment(self, env: Any, plane: int) -> List[str]:
        acts: List[str] = []
        if not env.field_units or getattr(env, "prep_budget_exhausted", False): return acts
        # 全队唯一核心主C（优先锁定主C / 纯主C / 光环 / 高星 / 高费）
        pc_all = self._get_primary_carry_unit(env, plane=plane); locked_pc_name = pc_all.role_name if pc_all is not None else self.locked_carry
        halo_targets = {t for _, t in env.modifiers.selected_halos if t}; st_eq = self._build_env_state(env, plane); ordered = sorted(env.field_units, key=lambda u: (
            1 if (locked_pc_name and u.role_name == locked_pc_name) else 0,
            1 if u.role_name in halo_targets else 0,
            1 if _role_flags(u.role_name, u.cost, u.role_types, st_eq.bonds_by_id[id(u)])[0] else 0,
            1 if ("主c" in u.role_types or "输出" in u.role_types) else 0,
            u.star, u.cost, self._score_unit(u, env, plane=plane, _state=st_eq)), reverse=True); primary_carry = ordered[0]; basic_set = set(env.bundle.basic_items)
        support_order = sorted([u for u in ordered if u is not primary_carry], key=lambda u: (
            1 if ("生存" in u.role_types or bool({"治疗", "守护"} & set(u.effective_bonds))) else 0,
            1 if "辅助" in u.role_types else 0, u.star, u.cost), reverse=True)

        def _is_fit_offensive_adv(it_name: str, unit: SimUnit) -> bool:
            if not it_name or it_name in basic_set or self._is_emblem_item(it_name, env): return False
            return not self._is_item_unsuitable_for_unit(it_name, unit, env)

        # 1A. 主C 穿错装/被星徽占格且有拆装扳手：拆主C，错装禁回穿并分流给辅助/前排
        if env.wrench_count > 0 and primary_carry.equipped_items:
            bad_on_carry = [it for it in primary_carry.equipped_items if it not in basic_set and (
                self._is_item_unsuitable_for_unit(it, primary_carry, env) or self._is_emblem_item(it, env))]; has_bag_carry_fit = any(_is_fit_offensive_adv(it, primary_carry) for it in env.bag_items)
            has_open_ally = any(len(u.equipped_items) < 3 for u in support_order)
            if bad_on_carry and (has_bag_carry_fit or has_open_ally):
                if env.use_wrench_detach(primary_carry.uid):
                    for bad_it in bad_on_carry: self._excluded_equip_roles.setdefault(bad_it, set()).add(primary_carry.role_name)
                    acts.append(f"wrench_clean:{primary_carry.role_name}({','.join(bad_on_carry)})")
        # 1B. 主C 有效输出成装不足 3 件：位面 2+ 从低优先级单位剥离输出成装集中转移
        pc_off_cnt = sum(1 for it in primary_carry.equipped_items if _is_fit_offensive_adv(it, primary_carry))
        if env.wrench_count > 0 and pc_off_cnt < 3 and len(primary_carry.equipped_items) < 3 and plane >= 2:
            donor = next((u for u in reversed(ordered[1:]) if any(_is_fit_offensive_adv(it, primary_carry) for it in u.equipped_items) and (u.cost <= 3 or len(u.equipped_items) >= 2)), None)
            if donor is not None:
                detached = env.use_wrench_detach(donor.uid)
                if detached:
                    for it in detached: self._excluded_equip_roles.setdefault(it, set()).add(donor.role_name)
                    acts.append(f"wrench:{donor.role_name}({len(detached)})->{primary_carry.role_name}")
        # 2. 背包分流：星徽->辅助/前排；防御/辅助成装->前排生存；输出成装/散件->核心主C
        active_affixes_eq = self._effective_active_affixes(env); equip_urgent = (float(self.dna.get("affix_equip_urgency", 1.0)) >= 0.5
                        and any(af in AFFIX_EQUIP_URGENCY_SET for af in active_affixes_eq))

        def _pick(order: Any, forbidden: Set[str], item_name: str, need_fit: bool) -> Optional[SimUnit]:
            for h in order:
                if h.role_name in forbidden or len(h.equipped_items) >= 3: continue
                if need_fit and self._is_item_unsuitable_for_unit(item_name, h, env): continue
                return h
            return None

        for _ in range(18):
            if not env.bag_items or getattr(env, "prep_budget_exhausted", False): break
            progressed = False; bag_near_full = equip_urgent or (len(env.bag_items) >= env.config.max_bag_items - 1); pc_has_open_slot = len(primary_carry.equipped_items) < 3
            for b_idx, item_name in enumerate(list(env.bag_items)):
                forbidden = self._excluded_equip_roles.get(item_name, set()); chosen: Optional[SimUnit] = None; is_emblem = self._is_emblem_item(item_name, env)
                if is_emblem: # 星徽优先给辅助/挂件凑羁绊，绝不抢占主C 输出格
                    chosen = _pick(support_order, forbidden, item_name, False)
                    if (chosen is None and bag_near_full and primary_carry.role_name not in forbidden and pc_has_open_slot): chosen = primary_carry
                elif item_name in basic_set: # 优先给主C 合成适配输出成装；主C 未满 3 格且能合好装时不被辅助截胡
                    for h in ordered:
                        if h.role_name in forbidden: continue
                        if (h is not primary_carry and pc_has_open_slot and not bag_near_full and any(ex in basic_set for ex in primary_carry.equipped_items)): continue  # 主C 身上有散件待合成时保护散件不被辅助拿走
                        can_good_synth = False
                        for ex in h.equipped_items:
                            if ex in basic_set:
                                adv = env.bundle.synthesis_recipes.get(tuple(sorted((item_name, ex))))
                                if adv and not self._is_item_unsuitable_for_unit(adv, h, env): can_good_synth = True; break
                        if can_good_synth: chosen = h; break
                    if chosen is None and (len(env.bag_items) >= 2 or plane >= 2): # 无立即可合成配方：输出散件优先挂主C；肉/防散件优先给前排生存
                        is_def_basic = item_name in ("量产型装甲", "生命之花"); pref_b = (support_order + [primary_carry]) if is_def_basic else ([primary_carry] + support_order)
                        for h in pref_b:
                            if h.role_name in forbidden or len(h.equipped_items) >= 3: continue
                            if (h is primary_carry and is_def_basic and any(ex in basic_set for ex in h.equipped_items)): continue  # 避免合出肉甲
                            chosen = h; break
                else:
                    # 非星徽成装：防装/纯辅装分流给辅助/生存位；输出成装 100% 优先核心主C
                    is_def_sup = is_defensive_or_support_item(item_name, primary_carry.role_name)
                    if is_def_sup: chosen = _pick(support_order, forbidden, item_name, True)
                    else:
                        if (primary_carry.role_name not in forbidden and pc_has_open_slot and not self._is_item_unsuitable_for_unit(item_name, primary_carry, env)): chosen = primary_carry
                        else: chosen = _pick(ordered[1:], forbidden, item_name, True)
                    if chosen is None and bag_near_full: # 背包快溢出时的最后兜底
                        chosen = _pick((support_order + [primary_carry]) if is_def_sup else ordered, forbidden, item_name, False)
                if chosen is not None and env.equip_bag_item(b_idx, chosen.uid): acts.append(f"equip:{item_name}->{chosen.role_name}"); progressed = True; break
            if not progressed: break
        return acts

    def act_prep(self, env: Any, *, stage_id: str, plane: int, node_type: str) -> List[str]:
        acts: List[str] = []; self._excluded_equip_roles.clear(); acts.extend(self._optimize_board(env, plane)); self._update_main_bond(env); buy_thresh = self.dna["buy_threshold"]
        panic = env.hp <= self.dna["panic_hp_threshold"] or (
            plane == 3 and env.round_index >= len(env.bundle.stage_flow) - 3); gold_floor = 0 if panic else int(self.dna["interest_floor_early"] if plane == 1 else self.dna["interest_floor_mid"])
        for _ in range(env.config.max_shop_steps_per_round):
            if getattr(env, "prep_budget_exhausted", False): break
            self._update_main_bond(env)
            # 1. 商店买牌（评分达标 / 场上同名升星 / 人口不足；跳过 OCR 漏识别槽位）
            bought_any = False; field_names = {u.role_name for u in env.field_units}; avail_slots = [s for s in env.shop_slots
                           if not s.purchased and not getattr(s, "ocr_missed", False) and s.cost <= env.gold]
            st_step = self._build_env_state(env, plane)  # 同一商店步内局面不变，只快照一次
            st_dirty = False; avail_slots.sort(key=lambda s: self._score_role(s.role_name, env, plane=plane, _state=st_step), reverse=True)
            for slot in avail_slots:
                if getattr(env, "prep_budget_exhausted", False): break
                if st_dirty: st_step = self._build_env_state(env, plane); st_dirty = False
                if slot.cost > env.gold: continue
                sc = self._score_role(slot.role_name, env, plane=plane, _state=st_step); need_pop = env.current_pop + len(env.bench_units) < env.max_pop
                if not (sc >= buy_thresh or (slot.role_name in field_names and sc >= buy_thresh - 20.0) or need_pop): continue
                # 备战席满时：能直接 3 合 1 则无需腾位；否则卖掉最弱备战席角色腾位
                if len(env.bench_units) >= env.config.bench_size and not env.can_immediate_merge(slot.role_name):
                    worst_b = min(env.bench_units, key=lambda u: self._score_unit(u, env, plane=plane, _state=st_step))
                    if sc > self._score_unit(worst_b, env, plane=plane, _state=st_step) + 12.0: env.sell_unit(worst_b.uid); acts.append(f"sell:{worst_b.role_name}"); st_dirty = True
                    else: continue
                if env.buy_shop_slot(slot.slot_idx): acts.append(f"buy:{slot.role_name}"); bought_any = True; st_dirty = True; acts.extend(self._optimize_board(env, plane))
            if bought_any: continue
            # 2. 满息余钱或危机时：升人口 vs 刷商店分流
            exp_cost = int(env.bundle.economy.get("buy_exp_cost", 4)); ref_cost = env.refresh_cost; want_exp = (env.level < env.max_level and env.gold - exp_cost >= gold_floor
                        and (env.level < 8 or (plane == 3 and env.level < 9))
                        and (env.rng.random() < self.dna["exp_aggressiveness"] or env.level < 6))
            if want_exp and env.buy_exp(): acts.append(f"buy_exp:Lv{env.level}"); acts.extend(self._optimize_board(env, plane)); continue
            can_roll = (env.modifiers.free_refreshes_banked > 0 or ( env.gold - ref_cost >= gold_floor and (panic or env.level >= 7 or env.rng.random() < self.dna["roll_aggressiveness"])))
            if can_roll and env.refresh_shop(free=False): acts.append("refresh"); continue
            break
        acts.extend(self._optimize_board(env, plane))
        # 位面 2+ 主动清退备战席滞留的「无关纯主C」（溢出换下的过渡卡直接变现吃息）
        if plane >= 2 and env.bench_units and not getattr(env, "prep_budget_exhausted", False):
            primary_carry = self._get_primary_carry_unit(env, plane=plane)
            if primary_carry is not None:
                for bu in list(env.bench_units):
                    if getattr(env, "prep_budget_exhausted", False): break
                    sp_b = env.bundle.characters.get(bu.role_name)
                    if (sp_b is not None and not bu.equipped_items and self._is_unrelated_pure_carry(bu.role_name, sp_b, primary_carry)):
                        if env.sell_unit(bu.uid): acts.append(f"sell_unrel_carry:{bu.role_name}")
        acts.extend(self._manage_equipment(env, plane)); return acts

class RandomBaselineAgent:
    main_bond: str = ""

    def choose_modal_card(self, modal_kind: str, options: List[Dict[str, Any]], env: Any) -> Dict[str, Any]: return env.rng.choice(options) if options else {}

    def choose_halo_target(self, env: Any, halo_card: Dict[str, Any]) -> str: return env.rng.choice(env.field_units).role_name if env.field_units else ""

    def act_prep(self, env: Any, *, stage_id: str, plane: int, node_type: str) -> List[str]:
        acts: List[str] = []
        for s in list(env.shop_slots):
            if getattr(env, "prep_budget_exhausted", False): break
            if (not s.purchased and not getattr(s, "ocr_missed", False) and s.cost <= env.gold and env.rng.random() < 0.45):
                if env.buy_shop_slot(s.slot_idx): acts.append(f"buy:{s.role_name}")
        for _ in range(max(1, len(env.bench_units))):
            if (env.current_pop >= env.max_pop or not env.bench_units
                    or getattr(env, "prep_budget_exhausted", False)): break
            field_names = {u.role_name for u in env.field_units}; cands = (list(env.bench_units) if getattr(env.config, "allow_duplicate_deploy", False)
                     else [u for u in env.bench_units if u.role_name not in field_names])
            if not cands: break
            env.deploy_unit(env.rng.choice(cands).uid)
        if env.bag_items and env.field_units and not getattr(env, "prep_budget_exhausted", False): env.equip_bag_item(0, env.rng.choice(env.field_units).uid)
        return acts

