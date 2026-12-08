from __future__ import annotations; import functools, math, random, re; from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple; from cw_sim.data_loader import SimDataBundle
from cw_sim.guide_prior import evaluate_ally_context_compatibility; from cw_sim.schemas import CharacterSpec, CombatReport, SimActiveModifiers, SimUnit, default_base_score, resolve_base_score
CARRY_ROLE_TAGS: frozenset = frozenset({"主c", "主攻", "输出", "进攻", "carry", "output"}); SUPPORT_ROLE_TAGS: frozenset = frozenset({"辅助", "功能", "support"})
SUSTAIN_ROLE_TAGS: frozenset = frozenset({"生存", "防御", "治疗", "守护", "护盾", "存护", "tank", "sustain", "healer"}); CARRY_BOND_TAGS: frozenset = frozenset({"主c", "主攻", "输出", "进攻"})
SUPPORT_BOND_TAGS: frozenset = frozenset({"辅助", "功能"})
TRAP_BOND_TAGS: frozenset = frozenset({"陷阱"}); SOLO_BOND_TAGS: frozenset = frozenset({"单人专属羁绊"}); _DEFENSIVE_BONDS: frozenset = frozenset({"治疗", "守护", "护盾", "存护"})
_NON_COMBAT_SHARED_BONDS: frozenset = frozenset({"奇兽花园", "治疗", "守护", "护盾", "存护"})
SUPPORT_ONLY_NON_CARRY_ITEMS: frozenset = frozenset({"信心注入器", "痛觉阻断芯片", "掩体生成枪", "光能盾牌", "绝对热量", "很硬的甲", "生命之环", "胜利之旗", "闪光手榴弹", "流星飞翼", "武器大师"})
CONDITIONAL_TANK_ITEMS: frozenset = frozenset({"幻造巨铠"}); MASK_PATH_BONDS: frozenset = frozenset({"记忆", "欢愉"})
VULNERABILITY_AURA_ITEMS: frozenset = frozenset({"追逐星辰", "行星钻地弹"}); BACK_ROW_ONLY_ITEMS: frozenset = frozenset({"反卫星狙击枪", "天基轨道炮", "电磁弹射器"})
FRONT_ROW_ONLY_ITEMS: frozenset = frozenset({"高周波电锯", "碎星斩舰刀"}); _STAR_DPS_MULT: Dict[int, float] = {1: 1.00, 2: 1.88, 3: 3.40}; _STAR_EHP_MULT: Dict[int, float] = {1: 1.00, 2: 1.80, 3: 3.15}
_THREE_STAR_DPS_BY_COST: Dict[int, float] = {1: 4.55, 2: 4.05, 3: 3.65, 4: 3.40, 5: 3.40}; _THREE_STAR_EHP_BY_COST: Dict[int, float] = {1: 3.90, 2: 3.55, 3: 3.30, 4: 3.15, 5: 3.15}
_SUPPORT_STAR_AMP: Dict[int, float] = {1: 1.00, 2: 1.28, 3: 1.68}; _EHP_RATIO_BY_COST: Dict[int, float] = {1: 1.20, 2: 1.10, 3: 0.98, 4: 0.88, 5: 0.80}
_SUSTAIN_EHP_STRUCTURAL: float = 1.45; _SUPPORT_DPS_STRUCTURAL: float = 0.89; _SUPPORT_AMP_BASE: float = 0.088; _SUPPORT_AMP_PER_COST: float = 0.016; _SUSTAIN_DPS_STRUCTURAL: float = 0.72
_BASE_SCORE_POWER_LAW_COEF: float = 10.0; _BASE_SCORE_POWER_LAW_EXP: float = 1.6; LATE_CARRY_STRENGTH_RATIO: float = 0.40
BASE_SCORE_TIER_SPREAD_MIN: float = 1.45; BASE_SCORE_INDEX_CLAMP: Tuple[float, float] = (0.55, 2.10); _LATE_CARRY_TRAIT_KEYS: Tuple[str, ...] = ("后期主c", "大核", "核爆", "成型", "long_game", "late_carry")
_TRANSITION_TRAIT_KEYS: Tuple[str, ...] = ("过渡", "前期", "早熟", "transition", "early_game"); SPECIALIST_PMI_MIN: float = 0.50; SPECIALIST_PROB_MIN: float = 0.40; SPECIALIST_MAX_TARGETS: int = 6
STAGE_POWER_ANCHOR_INDEX: float = 100.0; STAGE_HP_ANCHOR: float = 25.0; STAGE_DPS_ANCHOR: float = 15.0
STAGE_HP_EXPONENT: float = 1.4377; STAGE_DPS_EXPONENT: float = 1.446; BOSS_TABLE_MULT_EXPONENT: float = 0.5; _ENEMY_CURVE_SCALE: float = 1.0
_LEGACY_STAGE_ENEMY_FALLBACK: Dict[str, Tuple[float, float]] = { "1-1": (25.0, 15.0), "1-2": (36.0, 20.0), "1-3": (48.0, 25.0), "1-4": (64.0, 32.0), "1-5": (68.0, 34.0), "1-6": (86.0, 42.0), "1-7":
    (108.0, 52.0), "1-8": (132.0, 62.0), "1-9": (175.0, 82.0), "2-1": (215.0, 100.0), "2-2": (258.0, 120.0), "2-3": (258.0, 120.0), "2-4": (335.0, 158.0), "2-5": (395.0, 188.0), "2-6": (455.0, 215.0),
    "2-7": (540.0, 255.0), "3-1": (590.0, 298.0), "3-2": (655.0, 338.0), "3-3": (655.0, 338.0), "3-4": (725.0, 382.0), "3-5": (805.0, 432.0), "3-6": (885.0, 488.0), "3-7": (980.0, 560.0), }
_BOSS_BASE_HP_MULT: float = 1.35; _BOSS_BASE_DPS_MULT: float = 1.25; _BOSS_SEVERITY_HP_GAIN: float = 0.35; _BOSS_SEVERITY_DPS_GAIN: float = 0.25
_BOSS_SEVERITY_SCALE: Dict[str, float] = {"critical": 1.0, "high": 0.72, "medium": 0.45, "low": 0.22, "ignore": 0.0}
_BOSS_COUNTER_BOND_BONUS: float = 0.04; _BOSS_COUNTER_ROLE_BONUS: float = 0.02; _BOSS_COUNTER_DPS_CAP: float = 0.12; _BOSS_COUNTER_DPS_FLOOR: float = -0.10
_AFFIX_PREFIXES: Tuple[str, ...] = ("侵蚀•", "侵蚀·", "狂化•", "狂化·")
def canonical_affix_name(name: str) -> str:
    clean = str(name or "").strip()
    for pref in _AFFIX_PREFIXES:
        if clean.startswith(pref): clean = clean[len(pref):].strip()
    return clean
AFFIX_NEGATIVE_RULES: Dict[str, Dict[str, Any]] = { "追忆时耗": {"avoid_bonds": ("召唤",), "avoid_roles": ("遐蝶", "风堇", "长夜月", "昔涟", "阿格莱雅"), "countdown_delta": -0.10, "dps_delta": -0.06}, "笑面可惩":
    {"avoid_bonds": ("欢愉",), "dps_delta": -0.13}, "能量逃逸": {"avoid_bonds": ("能量",), "dps_delta": -0.11}, "破而后立": {"avoid_bonds": ("击破",), "enemy_dps_delta": 0.18, "dps_delta": -0.05}, "净化身心":
    {"avoid_bonds": ("持续伤害",), "dps_delta": -0.11}, "忍无可忍": {"avoid_bonds": ("追击", "仙舟舰队", "连击"), "enemy_dps_delta": 0.14}, "过热保护": {"avoid_bonds": ("连击", "追击"), "dps_delta": -0.09, "ehp_delta": -
    0.06}, "同步行动": {"avoid_bonds": ("连击", "群攻"), "avoid_roles": ("星期日", "知更鸟", "知更鸟·晴歌", "花火", "阿格莱雅"), "boss_enemy_dps_delta": 0.15}, "前台熄火": {"avoid_carry_row": "front", "dps_delta": -0.11,
    "other_row_relief": 0.05}, "后台熄火": {"avoid_carry_row": "back", "dps_delta": -0.11, "other_row_relief": 0.05}, "霸凌弱者": {"punish_low_star": True}, "区别对待": {"punish_low_star": True,
    "reward_three_star": True}, "软弱无力": {"require_full_carry_items": True}, "额外打击": {"punish_empty_slots": True}, "库藏生锈": {"punish_idle_bag": True}, "霸占舞台": {"require_carry_halo": True}, "正当防卫":
    {"need_sustain": True, "no_sustain_ehp_delta": -0.14}, "重症难题": {"need_sustain": True, "no_sustain_ehp_delta": -0.14}, "永久创伤": {"need_sustain": True, "no_sustain_ehp_delta": -0.12}, "灼热轰炸":
    {"need_sustain": True, "no_sustain_ehp_delta": -0.13}, "冷冻冬眠": {"need_sustain": True, "no_sustain_ehp_delta": -0.10}, "坠入陷阱": {"need_sustain": True, "no_sustain_ehp_delta": -0.10}, "吸星魔王":
    {"absorbs_left_affixes": True}, }
AFFIX_SURVIVAL_PRESSURE_SET = frozenset(k for k, v in AFFIX_NEGATIVE_RULES.items() if v.get("need_sustain")); AFFIX_ECONOMY_PRESSURE_SET = frozenset({"融资危机", "供不应求", "成长的烦恼", "变宝为废"})
AFFIX_EQUIP_URGENCY_SET = frozenset({"库藏生锈", "软弱无力", "额外打击"}); _PERCENT_RE = re.compile(r"(\d+(?:,\d{3})*(?:\.\d+)?)\s*%"); _TAG_SPLIT_RE = re.compile(r"[/、,，;；+|\s]+")
_TIER_DPS_KEYWORDS: Tuple[str, ...] = ("伤害增幅", "增伤", "前/后台强度", "前后台强度", "强度", "攻击力", "暴击", "幸运一击", "连击率", "击破伤害", "持续伤害", "反击", "速度增幅", "倍率", "易伤", "伤害提高", "增伤")
_TIER_EHP_KEYWORDS: Tuple[str, ...] = ("生命上限", "最大生命", "防御力", "减伤", "受到伤害降低", "护盾", "治疗", "回复", "免伤", "韧性条", "生命值", "抗性")
_TIER_DPS_WEIGHT: float = 3.0; _TIER_EHP_WEIGHT: float = 2.8; _TIER_BOND_DPS_CAP: float = 1.2; _TIER_BOND_EHP_CAP: float = 0.9
_TIER_TOTAL_DPS_CAP: float = 6.0; _TIER_TOTAL_EHP_CAP: float = 4.0; _TIER_BOND_SUPPRESS: float = 0.5; _TIER_TRAP_DPS_CAP: float = 0.10; _TIER_SOLO_DPS_SCALE: float = 0.85
_BOND_BREAK_SCALE_BY_PLANE: Dict[int, float] = {1: 0.85, 2: 0.58, 3: 0.44}; _MIDDLE_DOTS: Tuple[str, ...] = ("•", "・", "‧", "∙", "⋅", "\u2027", "\u2219")
def _num(value: Any, default: float = 0.0) -> float:
    try: out = float(value)
    except (TypeError, ValueError): return float(default)
    return float(default) if math.isnan(out) or math.isinf(out) else out
def _field(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None: return default
    return obj.get(name, default) if isinstance(obj, dict) else getattr(obj, name, default)
def _clamp_cost(cost: Any) -> int:
    try: value = int(cost)
    except (TypeError, ValueError): return 1
    return max(1, min(5, value))
def _median(values: Sequence[float]) -> float:
    rows = sorted(float(v) for v in values)
    if not rows: return 0.0
    mid = len(rows) // 2; return rows[mid] if len(rows) % 2 else (rows[mid - 1] + rows[mid]) / 2.0
def _hashable_text_tuple(values: Any) -> Tuple[str, ...]:
    if values is None: return ()
    if isinstance(values, str): return (values,)
    if isinstance(values, tuple) and all(isinstance(item, str) for item in values): return values
    if isinstance(values, tuple): items = values
    else:
        try: items = tuple(values)
        except TypeError: items = (values,)
    return tuple("" if v is None else str(v) for v in items)
@functools.lru_cache(maxsize=8192)
def _normalize_tags_cached(key: Tuple[str, ...]) -> frozenset:
    out: set = set()
    for raw in key:
        text = str(raw or "").strip()
        if not text: continue
        for dot in _MIDDLE_DOTS: text = text.replace(dot, "·")
        out.update(token.strip() for token in _TAG_SPLIT_RE.split(text) if token.strip())
    return frozenset(out)
def normalize_tags(values: Any) -> frozenset: return _normalize_tags_cached(_hashable_text_tuple(values))
def _cost_power_law(cost: Any) -> float: return _BASE_SCORE_POWER_LAW_COEF * (float(_clamp_cost(cost)) ** _BASE_SCORE_POWER_LAW_EXP)
def _spec_base_score(spec: Any, active_bonds: Optional[Dict[str, int]] = None) -> float:
    try: score = float(resolve_base_score(spec, active_bonds or {}))
    except Exception: score = _num(_field(spec, "base_score", 0.0), 0.0)
    return score if score > 0.0 else 0.0
def character_damage_profile(spec: Any) -> Dict[str, float]:
    raw = _field(spec, "damage_profile", None) or {}
    if not isinstance(raw, dict): raw = {}
    return {"dps_factor": max(0.25, min(3.0, _num(raw.get("dps_factor"), 1.0))), "ehp_factor": max(0.25, min(3.0, _num(raw.get("ehp_factor"), 1.0)))}
def character_archetype(spec: Any) -> str: raw = _field(spec, "damage_profile", None) or {}; return str(raw.get("archetype") or "").strip().lower() if isinstance(raw, dict) else ""
_SPEC_REGISTRY: Dict[int, Any] = {}; _ROLE_TOKEN_CACHE: Dict[Tuple[int, Tuple[str, ...]], frozenset] = {}; _ROLE_FLAGS_CACHE: Dict[Tuple[int, Tuple[str, ...], Tuple[str, ...]], Dict[str, Any]] = {}
def _spec_id(spec: Any) -> int:
    if spec is None: return 0
    if len(_SPEC_REGISTRY) > 4096: clear_role_caches()
    sid = id(spec); _SPEC_REGISTRY.setdefault(sid, spec); return sid
def character_role_tokens(spec: Any, role_types: Any = None) -> frozenset:
    key_rt: Tuple[str, ...] = ("\x00",) if role_types is None else _hashable_text_tuple(role_types); cache_key = (_spec_id(spec), key_rt); hit = _ROLE_TOKEN_CACHE.get(cache_key)
    if hit is not None: return hit
    tokens = normalize_tags(_field(spec, "role_types", ())) if role_types is None else normalize_tags(key_rt)
    if not tokens: tokens = normalize_tags(_field(spec, "role_types", ()))
    if not tokens: tokens = normalize_tags(_field(spec, "tags", ()))
    if not tokens: tokens = normalize_tags(_field(spec, "traits", ()))
    _ROLE_TOKEN_CACHE[cache_key] = tokens; return tokens
def character_role_flags(spec: Any, role_types: Any = None, bonds: Any = None) -> Dict[str, Any]:
    key_rt = ("\x00",) if role_types is None else _hashable_text_tuple(role_types); key_bd = _hashable_text_tuple(_field(spec, "bonds", ()) if bonds is None else bonds)
    cache_key = (_spec_id(spec), key_rt, key_bd); cached = _ROLE_FLAGS_CACHE.get(cache_key)
    if cached is not None: return cached
    tokens = character_role_tokens(spec, key_rt if role_types is not None else None)
    is_carry = bool(tokens & CARRY_ROLE_TAGS); is_support = bool(tokens & SUPPORT_ROLE_TAGS); is_sustain = bool(tokens & SUSTAIN_ROLE_TAGS)
    if not (is_carry or is_support or is_sustain): archetype = character_archetype(spec); is_carry = archetype == "carry"; is_support = archetype == "support"; is_sustain = archetype == "sustain"
    bond_tokens = normalize_tags(bonds if bonds is not None else _field(spec, "bonds", ()))
    if not is_sustain and (bond_tokens & _DEFENSIVE_BONDS): is_sustain = True
    cost = _clamp_cost(_field(spec, "cost", 1)); name = str(_field(spec, "name", "") or ""); traits_text = "".join(sorted(normalize_tags(_field(spec, "traits", ()))))
    flags = {"name": name, "cost": cost, "tokens": tokens, "is_carry": is_carry, "is_support": is_support, "is_sustain": is_sustain, "is_pure_carry": bool(is_carry and not is_support and
        not is_sustain), "trait_late_hint": any(k in traits_text for k in _LATE_CARRY_TRAIT_KEYS), "trait_transition_hint": any(k in traits_text for k in _TRANSITION_TRAIT_KEYS)}
    _ROLE_FLAGS_CACHE[cache_key] = flags; return flags
@functools.lru_cache(maxsize=8192)
def _is_pure_carry_cached(role_types_key: Tuple[str, ...], bonds_key: Tuple[str, ...]) -> bool: return bool(character_role_flags(None, role_types_key, bonds_key)["is_pure_carry"])
def is_pure_carry_roles(role_types: Sequence[str], bonds: Sequence[str] = ()) -> bool: return _is_pure_carry_cached(_hashable_text_tuple(role_types), _hashable_text_tuple(bonds))
def is_defensive_or_support_item(item_name: str, role_name: str = "", role_bonds: Sequence[str] = ()) -> bool:
    base = item_name[:-3] if item_name.endswith("·特权") else item_name
    if base == "垃圾袋" or base in SUPPORT_ONLY_NON_CARRY_ITEMS: return True
    if base in CONDITIONAL_TANK_ITEMS and role_name not in _lazy_view("HP_DRAIN_OR_COUNTER_CARRIES"): return True
    return bool(base == "未唱名面具" and role_bonds and not (set(role_bonds) & MASK_PATH_BONDS))
def _build_cost_stat_index_impl(bundle: SimDataBundle) -> Dict[int, Tuple[float, float]]:
    acc: Dict[int, List[float]] = {}
    for _name, spec in (getattr(bundle, "characters", None) or {}).items():
        cost = _clamp_cost(_field(spec, "cost", 1)); score = _num(_field(spec, "base_score", 0.0), 0.0)
        if score > 0.0: acc.setdefault(cost, []).append(score)
    out: Dict[int, Tuple[float, float]] = {}
    for cost in range(1, 6):
        rows = acc.get(cost) or []; dps_ref = _median(rows) if rows else _cost_power_law(cost)
        if dps_ref <= 0.0: dps_ref = _cost_power_law(cost)
        out[cost] = (dps_ref, dps_ref * _EHP_RATIO_BY_COST.get(cost, 0.9))
    return out
class BondTierBonus(Tuple[float, float]):
    def __new__(cls, dps_mult: float, ehp_mult: float, notes: Iterable[str] = ()): obj = super().__new__(cls, (float(dps_mult), float(ehp_mult))); obj.notes = tuple(str(n) for n in notes); return obj
def _parse_tier_effect_text(desc: str) -> Tuple[float, float]:
    if not desc: return 0.0, 0.0
    dps_pct = 0.0; ehp_pct = 0.0
    for match in _PERCENT_RE.finditer(desc):
        value = _num(str(match.group(1)).replace(",", ""), 0.0) / 100.0
        if value <= 0.0: continue
        window = desc[max(0, match.start() - 10): match.end() + 12]; hit_dps = any(k in window for k in _TIER_DPS_KEYWORDS); hit_ehp = any(k in window for k in _TIER_EHP_KEYWORDS)
        if hit_dps and not hit_ehp: dps_pct += value
        elif hit_ehp and not hit_dps: ehp_pct += value
        elif hit_dps and hit_ehp: dps_pct += value * 0.5; ehp_pct += value * 0.5
        else: dps_pct += value * 0.6; ehp_pct += value * 0.4
    return min(dps_pct, 4.0), min(ehp_pct, 4.0)
_BOND_EFFECT_CACHE: Dict[int, Tuple[Any, Dict[str, Dict[int, Tuple[float, float]]]]] = {}
def _bond_effect_tiers(bundle: SimDataBundle) -> Dict[str, Dict[int, Tuple[float, float]]]:
    key = id(bundle); hit = _BOND_EFFECT_CACHE.get(key)
    if hit is not None and hit[0] is bundle: return hit[1]
    table = _parse_bond_effect_tiers(bundle); _BOND_EFFECT_CACHE[key] = (bundle, table)
    if len(_BOND_EFFECT_CACHE) > 16:
        for stale in list(_BOND_EFFECT_CACHE)[:8]: _BOND_EFFECT_CACHE.pop(stale, None)
    return table
def _parse_bond_effect_tiers(bundle: SimDataBundle) -> Dict[str, Dict[int, Tuple[float, float]]]:
    raw = getattr(bundle, "bond_tier_effects", None) or {}
    if not isinstance(raw, dict) or not raw: return {}
    out: Dict[str, Dict[int, Tuple[float, float]]] = {}
    for bname, tiers in raw.items():
        if isinstance(tiers, dict): items = tiers.items()
        elif isinstance(tiers, (list, tuple)): items = [(_field(row, "count", 0), _field(row, "desc", "")) for row in tiers]
        else: continue
        conv: Dict[int, Tuple[float, float]] = {}
        for key, desc in items:
            try: count = int(key)
            except (TypeError, ValueError): continue
            conv[count] = _parse_tier_effect_text(str(desc or ""))
        if conv: out[str(bname)] = conv
    return out
_STRUCTURED_BOND_CURVES: Dict[str, Dict[int, Tuple[float, float]]] = {
    "仙舟舰队": {2: (0.16, 0.03), 4: (0.36, 0.06), 6: (0.64, 0.11), 9: (1.05, 0.18)},
    "黄金大饭店": {2: (0.08, 0.08), 3: (0.16, 0.16), 4: (0.30, 0.30)},
    "星核猎手": {2: (0.22, 0.04), 3: (0.42, 0.08), 4: (0.68, 0.12), 5: (1.00, 0.18)},
    "千星商会": {1: (0.08, 0.03), 2: (0.18, 0.06), 3: (0.34, 0.10), 4: (0.54, 0.15), 5: (0.76, 0.20), 6: (1.02, 0.26)},
    "开拓银轨": {2: (0.10, 0.05), 4: (0.24, 0.10), 6: (0.44, 0.16), 8: (0.70, 0.22), 10: (1.05, 0.30)},
    "少女乐队": {1: (0.12, 0.04), 4: (0.56, 0.16)},
    "星间旅人": {1: (0.08, 0.04), 2: (0.16, 0.08), 3: (0.26, 0.12), 4: (0.38, 0.16), 5: (0.52, 0.20), 6: (0.68, 0.25), 7: (0.86, 0.30), 8: (1.05, 0.36)},
    "云上五骁": {2: (0.12, 0.03), 3: (0.26, 0.06), 4: (0.48, 0.11), 5: (0.86, 0.18)},
    "守护": {2: (0.03, 0.22), 3: (0.06, 0.38), 4: (0.10, 0.56)},
    "双龙吟": {1: (0.20, 0.14)},
    "巡海游侠": {1: (0.10, 0.03), 2: (0.34, 0.08)},
    "黑市主理人": {1: (0.10, 0.05)},
    "机心巧匠": {1: (0.18, 0.08)},
    "幻乐之主": {1: (0.20, 0.06)},
}

def compute_bond_tier_bonus(bundle: SimDataBundle, active_bonds: Dict[str, int], *, plane: int = 3) -> BondTierBonus:
    effects = _bond_effect_tiers(bundle); bond_tiers = getattr(bundle, "bond_tiers", None) or {}; bond_types = getattr(bundle, "bond_types", None) or {}
    plane_key = max(1, min(3, int(_num(plane, 3) or 3))); dps_bonus = 0.0; ehp_bonus = 0.0; notes: List[str] = []
    for bname in sorted((active_bonds or {})):
        try: count = int((active_bonds or {}).get(bname, 0) or 0)
        except (TypeError, ValueError): continue
        if count <= 0: continue
        if bname == "少女乐队" and count not in (1, 4):
            continue
        tiers = bond_tiers.get(bname) or [2, 4, 6]; reached = sorted(int(t) for t in tiers if count >= int(t))
        if not reached: continue
        types = normalize_tags(bond_types.get(bname, ())); is_trap = bool(types & TRAP_BOND_TAGS); is_solo = bool(types & SOLO_BOND_TAGS); tier_map = effects.get(str(bname)) or {}; top = reached[-1]
        prog = len(reached) / float(max(1, len(tiers)))
        struct_curve = _STRUCTURED_BOND_CURVES.get(str(bname))
        if struct_curve is not None:
            eligible_s = [k for k in sorted(struct_curve) if k <= top]
            step_dps, step_ehp = struct_curve[eligible_s[-1]] if eligible_s else (0.0, 0.0)
        elif tier_map:
            dps_pct, ehp_pct = tier_map.get(top, (0.0, 0.0))
            if bname == "击破":
                ehp_pct = 0.0  # 敌方多重韧性条并非我方护盾/EHP
            step_dps = min(_TIER_BOND_DPS_CAP, dps_pct * _TIER_DPS_WEIGHT); step_ehp = min(_TIER_BOND_EHP_CAP, ehp_pct * _TIER_EHP_WEIGHT)
        elif is_trap: step_dps, step_ehp = 0.02 * prog, 0.02 * prog
        elif (types & SUSTAIN_ROLE_TAGS) or bname in _DEFENSIVE_BONDS: step_dps, step_ehp = 0.06 * prog, 0.34 * prog + 0.036 * top
        elif types & CARRY_BOND_TAGS: step_dps, step_ehp = 0.50 * prog + 0.042 * top, 0.08 * prog
        else: step_dps, step_ehp = 0.30 * prog + 0.026 * top, 0.10 * prog
        if struct_curve is None:
            if tier_map and step_ehp <= 0.0 and (types & SUPPORT_BOND_TAGS): step_ehp = 0.05 + 0.08 * prog
            if is_trap: step_dps = min(step_dps, _TIER_TRAP_DPS_CAP); step_ehp = min(step_ehp, _TIER_TRAP_DPS_CAP)
            if is_solo: step_dps *= _TIER_SOLO_DPS_SCALE
        if bname == "击破": step_dps *= _BOND_BREAK_SCALE_BY_PLANE.get(plane_key, 0.44)
        if not step_dps and not step_ehp: continue
        dps_bonus += step_dps; ehp_bonus += step_ehp; notes.append("%s@%d" % (bname, top))
    return BondTierBonus(1.0 + min(_TIER_TOTAL_DPS_CAP, dps_bonus), 1.0 + min(_TIER_TOTAL_EHP_CAP, ehp_bonus), notes)
def _resolve_stage_boss_record(bundle: SimDataBundle, stage_id: str, plane: int) -> Dict[str, Any]:
    bosses = getattr(bundle, "bosses", None) or {}
    if not isinstance(bosses, dict) or not bosses: return {}
    by_stage = bosses.get("by_stage") or {}; rec = by_stage.get(str(stage_id)) if isinstance(by_stage, dict) else None
    if isinstance(rec, dict): return dict(rec)
    if isinstance(rec, str): return {"stage_id": str(stage_id), "boss_name": rec, "plane": int(plane)}
    if isinstance(rec, (list, tuple)) and rec: first = rec[0]; return dict(first) if isinstance(first, dict) else {"stage_id": str(stage_id), "boss_name": str(first), "plane": int(plane)}
    plane_int = int(_num(plane, 1) or 1)
    candidates = [dict(v) for v in (by_stage.values() if isinstance(by_stage, dict) else ()) if isinstance(v, dict) and int(_num(v.get("plane"), -1)) == plane_int]
    return candidates[0] if len(candidates) == 1 else {}
def resolve_boss_mechanic(bundle: SimDataBundle, stage_id: str, plane: int = 1) -> Dict[str, Any]:
    rec = _resolve_stage_boss_record(bundle, stage_id, plane)
    if not rec: return {}
    bosses = getattr(bundle, "bosses", None) or {}; by_boss = bosses.get("by_boss_name") or {}; boss_name = str(rec.get("boss_name") or rec.get("name") or "").strip()
    entry = by_boss.get(boss_name) if isinstance(by_boss, dict) and boss_name else None
    if not isinstance(entry, dict): entry = {}
    severity = str(rec.get("severity") or entry.get("severity") or "").strip().lower(); weight = _num(entry.get("weight"), 0.0); severity_scale = _BOSS_SEVERITY_SCALE.get(severity, 0.0)
    explicit_hp = _num(rec.get("hp_mult"), 0.0); explicit_dps = _num(rec.get("dps_mult"), 0.0)
    hp_mult = explicit_hp if explicit_hp > 1.0 else _BOSS_BASE_HP_MULT + _BOSS_SEVERITY_HP_GAIN * severity_scale * (weight if weight > 0 else 1.0)
    dps_mult = explicit_dps if explicit_dps > 1.0 else _BOSS_BASE_DPS_MULT + _BOSS_SEVERITY_DPS_GAIN * severity_scale * (weight if weight > 0 else 1.0)
    mechanic = str(rec.get("mechanic") or entry.get("mechanic") or "").strip(); tags = normalize_tags(entry.get("mechanic_tags", ())); summary = str(entry.get("summary") or "").strip()
    counter_bonds = normalize_tags(entry.get("counter_bonds", ())); counter_roles = normalize_tags(entry.get("counter_roles", ()))
    avoid_bonds = normalize_tags(entry.get("avoid_bonds", ())); avoid_roles = normalize_tags(entry.get("avoid_roles", ()))
    if not counter_bonds:
        bond_tiers = getattr(bundle, "bond_tiers", None) or {}; blob = " ".join((boss_name, str(rec.get("group") or entry.get("group_name") or "")))
        counter_bonds = {str(b) for b in bond_tiers if str(b) in blob}
    counters = {"counter_bonds": tuple(sorted(counter_bonds)), "counter_roles": tuple(sorted(counter_roles)), "avoid_bonds": tuple(sorted(avoid_bonds)), "avoid_roles": tuple(sorted(avoid_roles)),
        "need_healer": bool(entry.get("need_healer") or False), "need_cleanse": bool(entry.get("need_cleanse") or False), "mechanic_tags": tuple(sorted(tags)), "summary": summary}
    return {"boss_name": boss_name, "hp_mult": float(hp_mult), "dps_mult": float(dps_mult), "mechanic": mechanic or summary or "/".join(sorted(tags)), "counters": counters, "group":
        str(rec.get("group") or entry.get("group_name") or ""), "elites": list(rec.get("elites") or ()), "severity": severity, "weight": float(weight)}
_DEFAULT_BUNDLE: Optional[SimDataBundle] = None

_DEFAULT_BUNDLE_TRIED: bool = False
def default_sim_bundle() -> Optional[SimDataBundle]:
    global _DEFAULT_BUNDLE, _DEFAULT_BUNDLE_TRIED
    if _DEFAULT_BUNDLE_TRIED: return _DEFAULT_BUNDLE
    _DEFAULT_BUNDLE_TRIED = True
    try: from cw_sim.data_loader import load_sim_data; _DEFAULT_BUNDLE = load_sim_data()
    except Exception: _DEFAULT_BUNDLE = None
    return _DEFAULT_BUNDLE
def _derive_mechanism_bonds_impl(bundle: Optional[SimDataBundle]) -> frozenset:
    if bundle is None: return frozenset()
    out = set()
    for bname, raw_types in (getattr(bundle, "bond_types", None) or {}).items():
        if (t := normalize_tags(raw_types)) & CARRY_BOND_TAGS and not (t & TRAP_BOND_TAGS): out.add(str(bname))
    return frozenset(sorted(out))
def _derive_universal_support_roles_impl(bundle: Optional[SimDataBundle]) -> frozenset:
    if bundle is None: return frozenset()
    guide_prior = getattr(bundle, "guide_prior", None) or {}; universality = guide_prior.get("universality") or {}
    threshold = _num(guide_prior.get("universal_threshold"), 0.76); characters = getattr(bundle, "characters", None) or {}; out = set()
    for name in sorted(characters):
        flags = character_role_flags(characters[name])
        if (flags["is_support"] or flags["is_sustain"]) and _num(universality.get(name), 0.0) >= threshold: out.add(name)
    return frozenset(sorted(out))
def _unmatched_mult(target_count: int, avg_pmi: float, *, support_side: bool) -> float:
    n = max(1, int(target_count)); base = (0.90 if n >= 4 else (0.74 if n == 3 else 0.50)) if support_side else (0.98 if n >= 4 else (0.90 if n == 3 else 0.78))
    return max(0.45, min(0.95, base - 0.15 * (avg_pmi - 0.60))) if support_side else max(0.72, min(0.98, base - 0.10 * (avg_pmi - 0.60)))
def _derive_specialist_support_rules_impl(bundle: Optional[SimDataBundle]) -> Dict[str, Dict[str, Any]]:
    if bundle is None: return {}
    guide_prior = getattr(bundle, "guide_prior", None) or {}; pmi_table = guide_prior.get("carry_ally_pmi") or {}; prob_table = guide_prior.get("carry_ally_prob") or {}
    if not isinstance(pmi_table, dict) or not pmi_table: return {}
    universal = derive_universal_support_roles(bundle); characters = getattr(bundle, "characters", None) or {}
    carries = [n for n in sorted(characters) if character_role_flags(characters[n])["is_carry"] and n in pmi_table]; rules: Dict[str, Dict[str, Any]] = {}
    for name in sorted(characters):
        flags = character_role_flags(characters[name])
        if not (flags["is_support"] or flags["is_sustain"]): continue
        if name in universal: continue
        targets: Dict[str, float] = {}
        for carry in carries:
            if carry == name: continue
            row = pmi_table.get(carry) or {}; prob_row = prob_table.get(carry) or {}
            pmi = _num(row.get(name), -1.0) if isinstance(row, dict) else -1.0; prob = _num(prob_row.get(name), 0.0) if isinstance(prob_row, dict) else 0.0
            if pmi >= SPECIALIST_PMI_MIN and prob >= SPECIALIST_PROB_MIN: targets[carry] = pmi
        if not targets: continue
        if len(targets) > SPECIALIST_MAX_TARGETS: targets = dict(sorted(targets.items(), key=lambda kv: (-kv[1], kv[0]))[:SPECIALIST_MAX_TARGETS])
        values = sorted(targets.values()); avg_pmi = sum(values) / len(values); best_target = max(sorted(targets), key=lambda c: targets[c]); narrow = 1.0 - min(0.55, 0.07 * max(0, len(targets) - 1))
        base_bonus = max(0.08, min(0.34, (0.06 + 0.36 * avg_pmi) * narrow))
        rules[name] = {"targets": frozenset(targets), "carry_dps_bonus_by_star": {1: round(base_bonus, 4), 2: round(base_bonus * 1.45, 4), 3: round(base_bonus * 2.00, 4)}, "signature_bonus":
            {best_target: round(max(0.05, min(0.18, 0.04 + 0.22 * targets[best_target])), 4)}, "unmatched_support_mult": round(_unmatched_mult(len(targets), avg_pmi, support_side=True), 4),
            "unmatched_dps_mult": round(_unmatched_mult(len(targets), avg_pmi, support_side=False), 4), "specialization": round(avg_pmi, 4), "target_count": float(len(targets))}
    return rules
def _derive_carry_late_sets_impl(bundle: Optional[SimDataBundle]) -> Tuple[frozenset, frozenset]:
    if bundle is None: return frozenset(), frozenset()
    stat_index = build_cost_stat_index(bundle); characters = getattr(bundle, "characters", None) or {}
    strengths: Dict[str, float] = {}; hints: Dict[str, Tuple[bool, bool]] = {}; pure_flags: Dict[str, bool] = {}
    for name in sorted(characters):
        spec = characters[name]; flags = character_role_flags(spec)
        if not flags["is_carry"]: continue
        cost = _clamp_cost(flags["cost"]); dps_ref = stat_index.get(cost, (_cost_power_law(cost), 0.0))[0]; score = _spec_base_score(spec)
        if score <= 0.0: score = dps_ref * character_damage_profile(spec)["dps_factor"]
        strengths[name] = score * _THREE_STAR_DPS_BY_COST.get(cost, 3.4)
        hints[name] = (bool(flags["trait_late_hint"]), bool(flags["trait_transition_hint"])); pure_flags[name] = bool(flags["is_pure_carry"])
    if not strengths: return frozenset(), frozenset()
    top = max(strengths.values()); viable: List[str] = []; weak: List[str] = []
    for name, score in strengths.items():
        ok = bool(pure_flags.get(name)) or ((score / top) if top > 0 else 0.0) >= LATE_CARRY_STRENGTH_RATIO; late_hint, transition_hint = hints.get(name, (False, False))
        ok = False if (transition_hint and not late_hint) else (ok or late_hint); (viable if ok else weak).append(name)
    viable_low = frozenset(n for n in viable if _clamp_cost(_field(bundle.characters.get(n), "cost", 1)) <= 2); return viable_low, frozenset(weak)
def _derive_hp_drain_counter_carries_impl(bundle: Optional[SimDataBundle]) -> frozenset:
    if bundle is None: return frozenset()
    characters = getattr(bundle, "characters", None) or {}; out = set()
    for name in sorted(characters):
        spec = characters[name]; rec = {str(it) for it in (_field(spec, "recommended_items", ()) or ())}; traits_text = "".join(sorted(normalize_tags(_field(spec, "traits", ()))))
        if rec & CONDITIONAL_TANK_ITEMS or ("受击" in traits_text) or ("烧血" in traits_text): out.add(name)
    return frozenset(sorted(out))
_BUNDLE_MEMO: Dict[Tuple[str, int], Tuple[Any, Any]] = {}
def _memo_bundle(kind: str, bundle: Any, factory: Any) -> Any:
    if bundle is None: return factory(None)
    key = (kind, id(bundle)); hit = _BUNDLE_MEMO.get(key)
    if hit is not None and hit[0] is bundle: return hit[1]
    value = factory(bundle); _BUNDLE_MEMO[key] = (bundle, value)
    for stale in (list(_BUNDLE_MEMO)[:32] if len(_BUNDLE_MEMO) > 64 else ()): _BUNDLE_MEMO.pop(stale, None)
    return value
def build_cost_stat_index(bundle: SimDataBundle) -> Dict[int, Tuple[float, float]]: return _memo_bundle("cost_stat", bundle, _build_cost_stat_index_impl)
def derive_mechanism_bonds(bundle: Optional[SimDataBundle]) -> frozenset: return _memo_bundle("mechanism_bonds", bundle, _derive_mechanism_bonds_impl)
def derive_universal_support_roles(bundle: Optional[SimDataBundle]) -> frozenset: return _memo_bundle("universal_support", bundle, _derive_universal_support_roles_impl)
def derive_specialist_support_rules(bundle: Optional[SimDataBundle]) -> Dict[str, Dict[str, Any]]: return _memo_bundle("specialist_rules", bundle, _derive_specialist_support_rules_impl)
def derive_carry_late_sets(bundle: Optional[SimDataBundle]) -> Tuple[frozenset, frozenset]: return _memo_bundle("carry_late", bundle, _derive_carry_late_sets_impl)
def derive_hp_drain_counter_carries(bundle: Optional[SimDataBundle]) -> frozenset: return _memo_bundle("hp_drain", bundle, _derive_hp_drain_counter_carries_impl)
def clear_role_caches() -> None:
    _normalize_tags_cached.cache_clear(); _is_pure_carry_cached.cache_clear(); _ROLE_TOKEN_CACHE.clear()
    _ROLE_FLAGS_CACHE.clear(); _SPEC_REGISTRY.clear(); _BUNDLE_MEMO.clear(); _BOND_EFFECT_CACHE.clear(); _VIABLE_LATE_CACHE.clear()
def _lazy_view(name: str) -> Any:
    cached = globals().get(name)
    if cached is not None: return cached
    factories = {"UNIVERSAL_SUPPORT_ROLES": derive_universal_support_roles, "SPECIALIST_SUPPORT_RULES": derive_specialist_support_rules,
        "HP_DRAIN_OR_COUNTER_CARRIES": derive_hp_drain_counter_carries, "_MECHANISM_BONDS": derive_mechanism_bonds}
    if name in ("VIABLE_LOW_COST_LATE_CARRIES", "WEAK_LATE_CARRY_ROLES"):
        viable_low, weak = derive_carry_late_sets(default_sim_bundle()); globals()["VIABLE_LOW_COST_LATE_CARRIES"] = viable_low; globals()["WEAK_LATE_CARRY_ROLES"] = weak; return globals()[name]
    value = factories[name](default_sim_bundle()); globals()[name] = value; return value
def __getattr__(name: str) -> Any:
    if name in ("UNIVERSAL_SUPPORT_ROLES", "SPECIALIST_SUPPORT_RULES", "HP_DRAIN_OR_COUNTER_CARRIES", "_MECHANISM_BONDS",
                "VIABLE_LOW_COST_LATE_CARRIES", "WEAK_LATE_CARRY_ROLES"): return _lazy_view(name)
    raise AttributeError("module %r has no attribute %r" % (__name__, name))
_VIABLE_LATE_CACHE: Dict[Tuple[int, str, int, Tuple[str, ...], Tuple[str, ...]], Tuple[Any, bool]] = {}
def is_viable_late_carry(role_name: str, cost: int, role_types: Sequence[str], bonds: Sequence[str] = (), *, bundle: Optional[SimDataBundle] = None) -> bool:
    try: tier = _clamp_cost(cost)
    except (TypeError, ValueError): tier = 1
    key = (id(bundle) if bundle is not None else -1, str(role_name), tier, _hashable_text_tuple(role_types), _hashable_text_tuple(bonds)); hit = _VIABLE_LATE_CACHE.get(key)
    if hit is not None and hit[0] is bundle: return hit[1]
    spec = (getattr(bundle, "characters", None) or {}).get(str(role_name)) if bundle is not None else None; flags = character_role_flags(spec, role_types, bonds)
    if not flags["is_carry"]: return False
    if bundle is not None: viable_low, weak = derive_carry_late_sets(bundle)
    else: viable_low = _lazy_view("VIABLE_LOW_COST_LATE_CARRIES"); weak = _lazy_view("WEAK_LATE_CARRY_ROLES")
    if flags["trait_transition_hint"] or (str(role_name) in weak and not flags["trait_late_hint"]): return False
    if tier <= 2 and viable_low and str(role_name) not in viable_low and not flags["trait_late_hint"]: _VIABLE_LATE_CACHE[key] = (bundle, False); return False
    _VIABLE_LATE_CACHE[key] = (bundle, True); return True
SURVIVAL_GAMMA_BASE = 1.35; SURVIVAL_GAMMA_RAMP = 0.55; SURVIVAL_WIPE_GATE = 0.55; SURVIVAL_WIPE_EXP = 0.80; SURVIVAL_SF_FLOOR = 0.06; SURVIVAL_DOMINANCE_BONUS = 0.05; SURVIVAL_SF_CAP = 1.06

class DualAxisCombatModel:
    def __init__(self, bundle: SimDataBundle, *, sigma: float = 0.14, enemy_global_scale: float = 1.0) -> None:
        self.bundle = bundle; self.sigma = max(0.05, float(sigma)); self.enemy_global_scale = float(enemy_global_scale); self.basic_set = set(getattr(bundle, "basic_items", ()) or ())
        self.advanced_set = set((getattr(bundle, "advanced_items", {}) or {}).keys()); self.emblem_set = set((getattr(bundle, "emblems", {}) or {}).keys())
        self.cost_stat_index = build_cost_stat_index(bundle); self.specialist_rules = derive_specialist_support_rules(bundle)
        self.universal_supports = derive_universal_support_roles(bundle); self.viable_low_carries, self.weak_late_carries = derive_carry_late_sets(bundle)
        self.mechanism_bonds = derive_mechanism_bonds(bundle); self.bond_type_tokens = {str(b): normalize_tags(t) for b, t in (getattr(bundle, "bond_types", None) or {}).items()}
        self._env_cards_map = {str(c.get("name") or c.get("title") or ""): c for c in (getattr(bundle, "env_cards", ()) or ())}
        self._strat_cards_map = {str(c.get("name") or c.get("title") or ""): c for c in (getattr(bundle, "strategy_cards", ()) or ())}
        self._halo_cards_map = {str(c.get("name") or c.get("title") or ""): c for c in (getattr(bundle, "halo_cards", ()) or ())}; self._stage_curve: Dict[str, Dict[str, Any]] = {}
        curve = (getattr(bundle, "combat_benchmark", {}) or {}).get("stage_power_curve") or ()
        if isinstance(curve, (list, tuple)):
            for row in curve:
                if isinstance(row, dict) and row.get("stage_id"): self._stage_curve[str(row["stage_id"])] = row
    def compute_active_bonds(self, field_units: Sequence[SimUnit]) -> Dict[str, int]:
        seen = set(); counts: Dict[str, int] = {}; has_bushitu = False; has_front_ally = False
        qiansxing_3star = 0; qiansxing_emblems = 0
        for u in field_units:
            if u.role_name in seen: continue
            seen.add(u.role_name)
            if u.role_name == "不死途": has_bushitu = True
            elif u.zone == "front": has_front_ally = True
            for b in u.effective_bonds:
                if b == "千星商会":
                    if int(getattr(u, "star", 1) or 1) >= 3: qiansxing_3star += 1
                    if b in (getattr(u, "emblem_bonds", ()) or ()): qiansxing_emblems += 1
                counts[b] = counts.get(b, 0) + 1
        if has_bushitu and has_front_ally and counts.get("巡海游侠", 0) == 1:
            counts["巡海游侠"] = 2
        if "千星商会" in counts:
            # 千星商会实机按 3 星成员数升档（至少 1 档需 1 名 3 星或含星徽兜底）
            counts["千星商会"] = min(6, qiansxing_3star + qiansxing_emblems)
        return counts
    def _fast_base_score(self, spec: Any, active_bonds: Optional[Dict[str, int]]) -> float:
        if spec is None: return 0.0
        profile = getattr(spec, "damage_profile", None)
        if isinstance(profile, dict) and profile.get("bond_base_score"): return _spec_base_score(spec, active_bonds)
        return _num(getattr(spec, "base_score", 0.0), 0.0)
    def unit_base_stats(self, unit: SimUnit, active_bonds: Optional[Dict[str, int]] = None) -> Tuple[float, float]:
        cost = _clamp_cost(getattr(unit, "cost", 1)); spec = (getattr(self.bundle, "characters", None) or {}).get(str(getattr(unit, "role_name", "")))
        dps_ref, ehp_ref = self.cost_stat_index.get(cost, (_cost_power_law(cost), _cost_power_law(cost) * _EHP_RATIO_BY_COST.get(cost, 0.9)))
        if spec is None: return dps_ref, ehp_ref
        profile = character_damage_profile(spec); score = self._fast_base_score(spec, active_bonds)
        if score <= 0.0: score = dps_ref * profile["dps_factor"]
        return score, ehp_ref * profile["ehp_factor"]
    def is_viable_late_carry(self, role_name: str, cost: int, role_types: Sequence[str], bonds: Sequence[str] = ()) -> bool:
        return is_viable_late_carry(role_name, cost, role_types, bonds, bundle=self.bundle)
    def _select_primary_carry(self, carry_units: Sequence[SimUnit], *, halo_targets: set, unit_flags: Dict[int, Dict[str, Any]], plane: int) -> Optional[SimUnit]:
        if not carry_units: return None
        chars = getattr(self.bundle, "characters", None) or {}
        def _count_fit_offensive(u: SimUnit) -> int:
            spec_u = chars.get(str(u.role_name)); rec_u = set(_field(spec_u, "recommended_items", ()) or ()); cnt = 0
            for it in (getattr(u, "equipped_items", ()) or ()):
                if not it or it in self.basic_set or it in self.emblem_set or "星徽" in it: continue
                base_it = it[:-3] if it.endswith("·特权") else it; in_rec = (it in rec_u) or (base_it in rec_u)
                row_bad = (u.zone == "front" and base_it in BACK_ROW_ONLY_ITEMS) or (u.zone == "back" and base_it in FRONT_ROW_ONLY_ITEMS)
                if not in_rec and (is_defensive_or_support_item(it, u.role_name, u.effective_bonds) or row_bad): continue
                cnt += 1
            return cnt
        def _carry_rank_key(u: SimUnit) -> Tuple[int, int, int, int, int, int, int]:
            flags_u = unit_flags.get(u.uid, {}); viable_late = 1 if (plane >= 2 and self.is_viable_late_carry(u.role_name, u.cost, u.role_types or (), u.effective_bonds)) else 0
            return (1 if u.role_name in halo_targets else 0, 1 if flags_u.get("is_pure_carry") else 0, _count_fit_offensive(u), int(getattr(u, "star", 1) or 1), int(getattr(u, "cost", 1) or 1), len(getattr(u, "equipped_items", ()) or ()), viable_late)
        return max(carry_units, key=_carry_rank_key)
    def evaluate_team(self, field_units: Sequence[SimUnit], modifiers: SimActiveModifiers, *, stage_id: str = "3-7", plane: int = 3) -> Dict[str, Any]:
        active_bonds = self.compute_active_bonds(field_units)
        if not field_units: return {"team_dps": 0.0, "team_ehp": 0.0, "team_power": 0.0, "active_bonds": active_bonds, "breakdown": {"empty_board": 1.0}}
        halo_targets = {target for _, target in (modifiers.selected_halos or ()) if target}; carry_units: List[SimUnit] = []; unit_flags: Dict[int, Dict[str, Any]] = {}
        for u in field_units:
            spec_u = (getattr(self.bundle, "characters", None) or {}).get(str(u.role_name)); flags_u = character_role_flags(spec_u, u.role_types or (), u.effective_bonds); unit_flags[u.uid] = flags_u
            if flags_u["is_carry"]: carry_units.append(u)
        primary_carry: Any = None
        primary_carry = self._select_primary_carry(carry_units, halo_targets=halo_targets, unit_flags=unit_flags, plane=plane)
        primary_combat_bonds = set(primary_carry.effective_bonds) - _NON_COMBAT_SHARED_BONDS if primary_carry is not None else set()
        primary_mech_bonds = set(primary_carry.effective_bonds) & self.mechanism_bonds if primary_carry is not None else set()
        primary_carry_name = primary_carry.role_name if primary_carry is not None else ""; dominant_combat_bond = ""
        combat_bond_counts = [(cnt, b) for b, cnt in active_bonds.items() if b not in _NON_COMBAT_SHARED_BONDS and not (self.bond_type_tokens.get(b, frozenset()) & TRAP_BOND_TAGS)]
        if combat_bond_counts: dominant_combat_bond = max(combat_bond_counts, key=lambda x: (x[0], 1 if x[1] in primary_mech_bonds else 0, x[1]))[1]
        elif primary_mech_bonds: dominant_combat_bond = sorted(primary_mech_bonds)[0]
        guide_prior = getattr(self.bundle, "guide_prior", None) or {}; specialist_carry_bonus: Dict[int, float] = {}; unmatched_specialists: set = set(); specialist_synergy_hits = 0
        for sup in field_units:
            rule = self.specialist_rules.get(sup.role_name)
            if not rule: continue
            matched_carries = [u for u in field_units if u.role_name in rule["targets"] and u.uid != sup.uid]
            if not matched_carries: unmatched_specialists.add(sup.uid); continue
            best_c = max(matched_carries, key=lambda u: (1 if (primary_carry is not None and u.uid == primary_carry.uid) else 0, u.star, len(u.equipped_items), u.cost, u.uid))
            sup_star = max(1, min(3, int(sup.star))); bonus = float(rule["carry_dps_bonus_by_star"].get(sup_star, 0.30)); bonus += float((rule.get("signature_bonus") or {}).get(best_c.role_name, 0.0))
            specialist_carry_bonus[best_c.uid] = specialist_carry_bonus.get(best_c.uid, 0.0) + bonus; specialist_synergy_hits += 1
        raw_dps = raw_ehp = support_amp_sum = 0.0; has_carry = has_support = has_sustain = False
        front_count = unrelated_pure_carry_count = unrelated_heavy_carry_count = front_subcarry_hijack_count = 0; same_bond_extra_pure_carry_count = extra_hybrid_carry_count = 0
        primary_fit_offensive_adv = primary_basic_comp = primary_carry_star = primary_carry_cost = 0; compatible_support_hits = compatible_sustain_hits = 0
        sustain_entries: List[Tuple[float, float, bool, str]] = []; team_vuln_aura_active = False
        for u in field_units:
            c = _clamp_cost(u.cost); st = max(1, min(3, int(u.star))); spec = (getattr(self.bundle, "characters", None) or {}).get(str(u.role_name))
            flags = unit_flags.get(u.uid) or character_role_flags(spec, u.role_types or (), u.effective_bonds); rec_items = set(_field(spec, "recommended_items", ()) or ())
            is_carry, is_support, is_sustain, is_pure_carry = (bool(flags[k]) for k in ("is_carry", "is_support", "is_sustain", "is_pure_carry"))
            has_carry, has_support, has_sustain = has_carry or is_carry, has_support or is_support, has_sustain or is_sustain
            if u.zone == "front": front_count += 1
            star_dps_m = _THREE_STAR_DPS_BY_COST[c] if st >= 3 else _STAR_DPS_MULT[st]; star_ehp_m = _THREE_STAR_EHP_BY_COST[c] if st >= 3 else _STAR_EHP_MULT[st]
            base_dps_u, base_ehp_u = self.unit_base_stats(u, active_bonds); u_dps = base_dps_u * star_dps_m; u_ehp = base_ehp_u * star_ehp_m
            u_combat_bonds = set(u.effective_bonds) - _NON_COMBAT_SHARED_BONDS; u_mech_bonds = set(u.effective_bonds) & self.mechanism_bonds
            shares_carry_bond = bool(primary_combat_bonds and (u_combat_bonds & primary_combat_bonds)); shares_carry_mech = bool(primary_mech_bonds and (u_mech_bonds & primary_mech_bonds))
            is_primary_carry_unit = bool(primary_carry is not None and u.uid == primary_carry.uid)
            is_extra_pure_carry = bool(is_pure_carry and primary_carry is not None and not is_primary_carry_unit)
            is_front_subcarry_hijack = bool(
                is_extra_pure_carry and primary_carry is not None and primary_carry.zone == "front"
                and u.preferred_row == "both" and u.zone == "front"
            )
            if is_front_subcarry_hijack: front_subcarry_hijack_count += 1
            is_extra_hybrid_carry = bool(is_carry and not is_pure_carry and primary_carry is not None and not is_primary_carry_unit)
            is_viable_carry_u = self.is_viable_late_carry(u.role_name, c, u.role_types or (), u.effective_bonds)
            if is_primary_carry_unit: u_dps *= (1.48 if is_pure_carry else 1.24) if is_viable_carry_u else (1.35 if is_pure_carry else 1.20); primary_carry_star = st; primary_carry_cost = c
            elif is_extra_pure_carry:
                if shares_carry_mech: same_bond_extra_pure_carry_count += 1; u_dps *= 0.95 if plane == 1 else (0.92 if plane == 2 else 0.88)
                else:
                    unrelated_pure_carry_count += 1; u_adv_cnt = sum(1 for it in u.equipped_items if it and it not in self.basic_set and it != "垃圾袋")
                    front_ok = u.role_name in _lazy_view("HP_DRAIN_OR_COUNTER_CARRIES")
                    if u_adv_cnt > 0 or (u.zone == "front" and not front_ok): unrelated_heavy_carry_count += 1
                    u_dps *= 0.72 if plane == 1 else (0.50 if plane == 2 else 0.36); u_ehp *= 0.88 if plane >= 2 else 1.0
            elif is_extra_hybrid_carry:
                extra_hybrid_carry_count += 1
                ctx_compat = evaluate_ally_context_compatibility(guide_prior, u.role_name, primary_carry=primary_carry_name,
                                                                 main_bond=dominant_combat_bond, shares_combat_bond=shares_carry_bond, is_sustain=is_sustain)
                u_dps *= 0.84 if shares_carry_bond else 0.68; sup_amp_h = (_SUPPORT_AMP_BASE * 0.62 + _SUPPORT_AMP_PER_COST * 0.72 * c) * _SUPPORT_STAR_AMP[st]
                if u.uid in unmatched_specialists:
                    rule = self.specialist_rules.get(u.role_name, {}); sup_amp_h *= float(rule.get("unmatched_support_mult", 0.55)); u_dps *= float(rule.get("unmatched_dps_mult", 0.78))
                elif ctx_compat["status"] == "mismatch": sup_amp_h *= 0.42; u_dps *= 0.76
                elif ctx_compat["status"] == "universal": sup_amp_h *= 1.06; compatible_support_hits += 1
                elif shares_carry_bond or ctx_compat["status"] == "matched" or u.role_name in self.universal_supports or u.role_name in self.specialist_rules:
                    sup_amp_h *= 1.08; compatible_support_hits += 1
                else: sup_amp_h *= 0.58
                support_amp_sum += sup_amp_h
            elif is_carry: u_dps *= 1.20
            elif is_sustain: u_dps *= _SUSTAIN_DPS_STRUCTURAL; u_ehp *= _SUSTAIN_EHP_STRUCTURAL
            elif is_support:
                u_dps *= _SUPPORT_DPS_STRUCTURAL; sup_amp = (_SUPPORT_AMP_BASE + _SUPPORT_AMP_PER_COST * c) * _SUPPORT_STAR_AMP[st]; is_specialist = u.role_name in self.specialist_rules
                ctx_compat = evaluate_ally_context_compatibility(guide_prior, u.role_name, primary_carry=primary_carry_name,
                                                                 main_bond=dominant_combat_bond, shares_combat_bond=shares_carry_bond, is_sustain=False)
                if u.uid in unmatched_specialists:
                    rule = self.specialist_rules.get(u.role_name, {}); sup_amp *= float(rule.get("unmatched_support_mult", 0.55)); u_dps *= float(rule.get("unmatched_dps_mult", 0.78))
                elif primary_carry is not None:
                    if ctx_compat["status"] == "mismatch": sup_amp *= 0.38; u_dps *= 0.72
                    elif is_specialist or shares_carry_bond: sup_amp *= 1.14; compatible_support_hits += 1
                    elif ctx_compat["status"] == "matched": sup_amp *= 1.08; compatible_support_hits += 1
                    elif ctx_compat["status"] == "universal" or u.role_name in self.universal_supports: sup_amp *= 1.06; compatible_support_hits += 1
                    else: sup_amp *= 0.65
                support_amp_sum += sup_amp
            if u.uid in specialist_carry_bonus: u_dps *= 1.0 + specialist_carry_bonus[u.uid]
            if is_carry and "击破" in u.effective_bonds:
                if plane == 2: u_dps *= 0.85
                elif plane >= 3: u_dps *= 0.70
            if is_carry and not is_viable_carry_u:
                if plane == 1: u_dps *= 0.94
                elif plane == 2: u_dps *= 0.92 if is_primary_carry_unit else 0.94
                else: u_dps *= 0.88 if is_primary_carry_unit else 0.92
            if u.preferred_row != "both" and u.zone in ("front", "back") and u.zone != u.preferred_row: u_dps *= 0.86; u_ehp *= 0.88
            elif u.zone == "front" and not is_front_subcarry_hijack: u_ehp *= 1.15
            adv_cnt = fit_adv_cnt = mismatch_adv_cnt = emblem_cnt = sup_fit_cnt = bis_cnt = comp_cnt = 0
            for it in u.equipped_items:
                if not it or it == "垃圾袋": continue
                if it in self.basic_set: comp_cnt += 1; continue
                if it in self.emblem_set or "星徽" in it: emblem_cnt += 1; continue
                adv_cnt += 1; base_it = it[:-3] if it.endswith("·特权") else it
                if base_it in VULNERABILITY_AURA_ITEMS:
                    if not team_vuln_aura_active: team_vuln_aura_active = True; support_amp_sum += 0.12
                    continue
                in_rec = (it in rec_items) or (base_it in rec_items)
                if in_rec: bis_cnt += 1
                row_mismatch = (u.zone == "front" and base_it in BACK_ROW_ONLY_ITEMS) or (u.zone == "back" and base_it in FRONT_ROW_ONLY_ITEMS)
                if is_carry and not in_rec and (is_defensive_or_support_item(it, u.role_name, u.effective_bonds) or row_mismatch): mismatch_adv_cnt += 1
                else:
                    fit_adv_cnt += 1
                    if is_defensive_or_support_item(it, u.role_name, u.effective_bonds): sup_fit_cnt += 1
            if is_primary_carry_unit:
                primary_fit_offensive_adv = fit_adv_cnt; primary_basic_comp = comp_cnt
                equip_dps_mult = (1.0 + 0.38 * fit_adv_cnt + 0.12 * fit_adv_cnt * max(0, fit_adv_cnt - 1) + 0.04 * mismatch_adv_cnt + 0.09 * bis_cnt + 0.07 * comp_cnt)
                equip_ehp_mult = 1.0 + 0.08 * adv_cnt + 0.05 * emblem_cnt + 0.03 * comp_cnt
            elif is_carry:
                equip_dps_mult = 1.0 + 0.22 * fit_adv_cnt + 0.04 * mismatch_adv_cnt + 0.05 * bis_cnt + 0.05 * comp_cnt; equip_ehp_mult = 1.0 + 0.10 * adv_cnt + 0.05 * emblem_cnt + 0.04 * comp_cnt
            elif is_sustain: equip_dps_mult = 1.0 + 0.08 * adv_cnt + 0.03 * comp_cnt; equip_ehp_mult = 1.0 + 0.28 * adv_cnt + 0.08 * sup_fit_cnt + 0.08 * bis_cnt + 0.06 * emblem_cnt + 0.07 * comp_cnt
            else:
                equip_dps_mult = 1.0 + 0.14 * adv_cnt + 0.05 * comp_cnt; equip_ehp_mult = 1.0 + 0.14 * adv_cnt + 0.06 * emblem_cnt + 0.04 * comp_cnt
                if adv_cnt > 0: support_amp_sum += 0.045 * adv_cnt + 0.035 * sup_fit_cnt
            u_dps *= equip_dps_mult; u_ehp *= equip_ehp_mult
            if u.role_name in halo_targets: u_dps *= 1.24 if is_carry else 1.12; u_ehp *= 1.16
            if is_sustain:
                is_sus_compat = bool(primary_carry is not None and (shares_carry_bond or (u.role_name in self.specialist_rules
                                                                          and primary_carry.role_name in self.specialist_rules[u.role_name]["targets"])))
                if is_sus_compat: compatible_sustain_hits += 1
                sus_amp = 0.0
                if is_support:
                    sus_amp = (0.042 + 0.009 * c) * _SUPPORT_STAR_AMP[st]
                    if u.uid in unmatched_specialists: rule = self.specialist_rules.get(u.role_name, {}); sus_amp *= float(rule.get("unmatched_support_mult", 0.55))
                sus_kind = "shield" if ({"守护", "护盾", "存护"} & set(u.effective_bonds)) else "healer"; sustain_entries.append((u_ehp, sus_amp, is_sus_compat, sus_kind)); raw_dps += u_dps
            else: raw_dps += u_dps; raw_ehp += u_ehp
        sustain_count = len(sustain_entries); sustain_overstack_dps_mult = 1.0
        if sustain_entries:
            sustain_entries.sort(key=lambda x: (1 if x[2] else 0, x[0]), reverse=True); first_kind = sustain_entries[0][3]
            for s_idx, (s_ehp, s_amp, _s_compat, s_kind) in enumerate(sustain_entries):
                if s_idx == 0: raw_ehp += s_ehp; support_amp_sum += s_amp
                elif s_idx == 1: hetero = (s_kind != first_kind); raw_ehp += s_ehp * (0.84 if hetero else 0.68); support_amp_sum += s_amp * (0.75 if hetero else 0.55)
                else: raw_ehp += s_ehp * 0.36; support_amp_sum += s_amp * 0.15
            if sustain_count >= 3 and plane >= 2: sustain_overstack_dps_mult = max(0.78, 0.92 - 0.06 * (sustain_count - 3))
        support_amp_mult = 1.0 + min(0.75, support_amp_sum) if has_carry else (1.0 + min(0.22, support_amp_sum * 0.4)); carry_crowding_mult = 1.0
        if unrelated_heavy_carry_count > 0: per_heavy = 0.95 if plane == 1 else (0.89 if plane == 2 else 0.84); carry_crowding_mult *= per_heavy ** unrelated_heavy_carry_count
        light_unrel = max(0, unrelated_pure_carry_count - unrelated_heavy_carry_count)
        if light_unrel > 0: per_light = 0.99 if plane == 1 else (0.96 if plane == 2 else 0.93); carry_crowding_mult *= per_light ** light_unrel
        if extra_hybrid_carry_count >= 4 and plane >= 2: carry_crowding_mult *= (0.94 if plane == 2 else 0.90) ** (extra_hybrid_carry_count - 3)
        if front_subcarry_hijack_count > 0 and has_support:
            per_hijack = 0.96 if plane == 1 else (0.92 if plane == 2 else 0.90)
            carry_crowding_mult *= per_hijack ** front_subcarry_hijack_count
        carry_gear_readiness_mult = 1.0
        if primary_carry is not None:
            eff_off = primary_fit_offensive_adv + 0.35 * primary_basic_comp
            if plane == 2:
                if eff_off < 1.0: carry_gear_readiness_mult *= 0.90
                elif primary_fit_offensive_adv >= 2: carry_gear_readiness_mult *= 1.03
            elif plane >= 3:
                if primary_fit_offensive_adv == 0: carry_gear_readiness_mult *= 0.74
                elif primary_fit_offensive_adv == 1: carry_gear_readiness_mult *= 0.88
                elif primary_fit_offensive_adv >= 3: carry_gear_readiness_mult *= 1.05
                if primary_carry_star <= 1: carry_gear_readiness_mult *= 0.84
                elif primary_carry_cost <= 2 and primary_carry_star < 3 and primary_fit_offensive_adv < 2: carry_gear_readiness_mult *= 0.88
        triad_compat_dps_mult = 1.0; triad_compat_ehp_mult = 1.0
        if primary_carry is not None:
            if compatible_support_hits > 0: triad_compat_dps_mult *= 1.0 + min(0.08, 0.025 * compatible_support_hits)
            if compatible_sustain_hits > 0: triad_compat_ehp_mult *= 1.0 + min(0.09, 0.07 * compatible_sustain_hits); triad_compat_dps_mult *= 1.0 + min(0.04, 0.03 * compatible_sustain_hits)
        bond_bonus = compute_bond_tier_bonus(self.bundle, active_bonds, plane=plane); bond_dps_mult_raw = float(bond_bonus[0]); bond_ehp_mult_raw = float(bond_bonus[1])
        bond_dps_mult = bond_dps_mult_raw ** _TIER_BOND_SUPPRESS; bond_ehp_mult = bond_ehp_mult_raw ** _TIER_BOND_SUPPRESS; active_bond_tiers = len(bond_bonus.notes)
        triad_dps_mult = 1.0; triad_ehp_mult = 1.0
        if has_carry and has_support and has_sustain: triad_dps_mult = 1.08; triad_ehp_mult = 1.12
        else:
            if not has_carry: triad_dps_mult *= 0.60
            if not has_sustain and plane >= 3: triad_ehp_mult *= 0.36; triad_dps_mult *= 0.72
            elif not has_sustain and plane == 2: triad_ehp_mult *= 0.55; triad_dps_mult *= 0.85
            elif not has_sustain and plane == 1: triad_ehp_mult *= 0.85
            if front_count == 0 and plane >= 2: triad_ehp_mult *= 0.72
        meta_mult = 1.0; env_cards_map = self._env_cards_map; strat_cards_map = self._strat_cards_map; halo_cards_map = self._halo_cards_map
        if modifiers.selected_env: ec = env_cards_map.get(modifiers.selected_env) or {}; ew = float(ec.get("weight", 65.0) or 65.0); meta_mult += 0.025 + max(-0.02, min(0.055, (ew - 55.0) / 800.0))
        for st_name in (modifiers.selected_strategies or ()):
            sc = strat_cards_map.get(st_name) or {}; sw = float(sc.get("weight", 60.0) or 60.0); meta_mult += 0.032 + max(-0.02, min(0.055, (sw - 55.0) / 850.0))
        for bname, bmult in (modifiers.bond_power_mults or {}).items():
            cnt_b = int(active_bonds.get(bname, 0) or 0)
            if cnt_b >= 2 and bmult > 1.0: scale_b = min(1.0, 0.55 + 0.15 * (cnt_b - 2)); meta_mult *= 1.0 + (float(bmult) - 1.0) * scale_b
        field_name_set = {u.role_name for u in field_units}; primary_c_name = primary_carry.role_name if primary_carry is not None else ""
        for h_name, h_target in (modifiers.selected_halos or ()):
            hc = halo_cards_map.get(h_name) or {}; hw = float(hc.get("weight", 60.0) or 60.0)
            if not h_target or h_target not in field_name_set: continue
            avoid_c = bool(hc.get("avoid_main_carry", False) or hc.get("prefer_low_weight_role", False))
            if avoid_c and primary_c_name and h_target == primary_c_name: meta_mult *= 0.86; continue
            suit_roles = set(hc.get("suitable_roles") or ()); suit_bonds = set(hc.get("suitable_bonds") or ()); fit_bonus = 0.0
            if h_target in suit_roles: fit_bonus += 0.045
            if suit_bonds and any(active_bonds.get(sb, 0) >= 2 for sb in suit_bonds): fit_bonus += 0.03
            qual_bonus = max(-0.015, min(0.05, (hw - 55.0) / 850.0)); meta_mult *= 1.0 + qual_bonus + fit_bonus
        team_dps = (raw_dps * support_amp_mult * carry_crowding_mult * carry_gear_readiness_mult * triad_compat_dps_mult * sustain_overstack_dps_mult * bond_dps_mult * triad_dps_mult * meta_mult *
            float(modifiers.team_dps_mult) * float(modifiers.team_power_mult))
        team_ehp = (raw_ehp * triad_compat_ehp_mult * bond_ehp_mult * triad_ehp_mult * meta_mult * float(modifiers.team_ehp_mult) * float(modifiers.team_power_mult))
        team_power = (max(1.0, team_dps) ** 0.62) * (max(1.0, team_ehp) ** 0.38) * 1.15
        return { "team_dps": team_dps, "team_ehp": team_ehp, "team_power": team_power, "active_bonds": active_bonds, "breakdown": { "raw_dps": round(raw_dps, 1), "raw_ehp": round(raw_ehp, 1),
            "support_amp_mult": round(support_amp_mult, 3), "carry_crowding_mult": round(carry_crowding_mult, 3), "carry_gear_readiness_mult": round(carry_gear_readiness_mult, 3),
            "primary_fit_offensive_adv": float(primary_fit_offensive_adv), "triad_compat_dps_mult": round(triad_compat_dps_mult, 3), "triad_compat_ehp_mult": round(triad_compat_ehp_mult, 3),
            "sustain_overstack_dps_mult": round(sustain_overstack_dps_mult, 3), "bond_dps_mult": round(bond_dps_mult, 3), "bond_ehp_mult": round(bond_ehp_mult, 3), "bond_dps_mult_raw":
            round(bond_dps_mult_raw, 3), "bond_ehp_mult_raw": round(bond_ehp_mult_raw, 3), "triad_dps_mult": round(triad_dps_mult, 3), "triad_ehp_mult": round(triad_ehp_mult, 3), "active_bond_tiers":
            float(active_bond_tiers), "bond_tier_notes": "|".join(bond_bonus.notes), "specialist_synergy_hits": float(specialist_synergy_hits), "unrelated_pure_carry_count":
            float(unrelated_pure_carry_count), "extra_hybrid_carry_count": float(extra_hybrid_carry_count), "front_subcarry_hijack_count": float(front_subcarry_hijack_count), "sustain_count": float(sustain_count), }, }

    def stage_power_base(self, stage_id: str, *, plane: int = 1) -> Tuple[float, float]:
        index: Optional[float] = None; row = self._stage_curve.get(str(stage_id))
        if row is None:
            plane_int = max(1, int(_num(plane, 1) or 1))
            for cand in (str(stage_id), "plane%d" % plane_int):
                row = self._stage_curve.get(cand)
                if row is not None: break
        if row is not None: index = _num(row.get("enemy_power_index"), 0.0)
        if index is None or index <= 0.0:
            legacy = _LEGACY_STAGE_ENEMY_FALLBACK.get(str(stage_id))
            if legacy is not None: return float(legacy[0]) * _ENEMY_CURVE_SCALE, float(legacy[1]) * _ENEMY_CURVE_SCALE
            plane_int = max(1, int(_num(plane, 1) or 1)); index = STAGE_POWER_ANCHOR_INDEX * (2.2 ** max(0, plane_int - 1))
        ratio = float(index) / STAGE_POWER_ANCHOR_INDEX
        return (STAGE_HP_ANCHOR * (ratio ** STAGE_HP_EXPONENT) * _ENEMY_CURVE_SCALE, STAGE_DPS_ANCHOR * (ratio ** STAGE_DPS_EXPONENT) * _ENEMY_CURVE_SCALE)
    def get_enemy_profile(self, *, stage_id: str, plane: int, node_type: str, difficulty: str, modifiers: SimActiveModifiers, extra_enemy_mult: float = 1.0) -> Tuple[float, float, float]:
        base_hp, base_dps = self.stage_power_base(stage_id, plane=plane); boss_info: Dict[str, Any] = {}
        if node_type == "boss":
            boss_info = resolve_boss_mechanic(self.bundle, stage_id, plane)
            if boss_info: base_hp *= max(1.0, _num(boss_info.get("hp_mult"), 1.0)) ** BOSS_TABLE_MULT_EXPONENT; base_dps *= max(1.0, _num(boss_info.get("dps_mult"), 1.0)) ** BOSS_TABLE_MULT_EXPONENT
        diff_map = (getattr(self.bundle, "combat_benchmark", {}) or {}).get("difficulty_map") or {}
        d_cfg = diff_map.get(difficulty)
        if not isinstance(d_cfg, dict):
            if hasattr(self.bundle, "difficulty_tier") and re.match(r"^A8_\d+$", str(difficulty or "")):
                d_cfg = self.bundle.difficulty_tier(str(difficulty))
            else:
                d_cfg = diff_map.get("A8_20") or {"enemy_hp_mult": 1.0, "enemy_atk_mult": 1.0, "enemy_speed_pct": 0.0}
        hp_diff = float(d_cfg.get("enemy_hp_mult", 1.0)) ** 0.55; atk_diff = float(d_cfg.get("enemy_atk_mult", 1.0)) ** 0.50
        spd_mult = 1.0 + (float(d_cfg.get("enemy_speed_pct", 0.0)) + float(modifiers.enemy_speed_pct)) / 250.0; plane_mult = float(modifiers.plane_enemy_mults.get(plane, 1.0))
        _raw_non_boss = getattr(modifiers, "non_boss_enemy_mult", None)
        boss_mult = float(modifiers.boss_enemy_mult) if node_type == "boss" else (1.0 if _raw_non_boss is None else float(_raw_non_boss))
        _raw_soft_ehp = getattr(modifiers, "enemy_ehp_soft_mult", None)
        raw_soft_ehp = max(1.0, 1.0 if _raw_soft_ehp is None else float(_raw_soft_ehp)); plane_soft_scale = 0.45 if plane <= 1 else (0.80 if plane == 2 else 1.0)
        soft_ehp_mult = 1.0 + (raw_soft_ehp - 1.0) * plane_soft_scale
        enemy_hp = base_hp * hp_diff * float(modifiers.enemy_hp_mult) * soft_ehp_mult * plane_mult * boss_mult * extra_enemy_mult * self.enemy_global_scale
        enemy_dps = base_dps * atk_diff * spd_mult * float(modifiers.enemy_atk_mult) * plane_mult * boss_mult * extra_enemy_mult * self.enemy_global_scale
        enemy_power = (max(1.0, enemy_hp) ** 0.62) * (max(1.0, enemy_dps) ** 0.38) * 1.15; return enemy_hp, enemy_dps, enemy_power
    def survival_collapse_factor(self, t_clear: float, t_survive: float) -> float:
        tc = max(1e-6, float(t_clear)); ts = max(0.0, float(t_survive)); s = ts / tc
        if s >= 1.0: sf = 1.0 + SURVIVAL_DOMINANCE_BONUS * math.tanh(0.9 * (s - 1.0)); return min(SURVIVAL_SF_CAP, sf)
        gamma = SURVIVAL_GAMMA_BASE + SURVIVAL_GAMMA_RAMP * (1.0 - s); sf = s ** gamma
        if s < SURVIVAL_WIPE_GATE: sf *= (s / SURVIVAL_WIPE_GATE) ** SURVIVAL_WIPE_EXP
        return max(SURVIVAL_SF_FLOOR, sf)

    def account_profile_multiplier(self, role_name: str, account_profile: Optional[Dict[str, Any]] = None) -> float:
        prof = account_profile or {"preset": "trial_only", "characters": {}}
        preset = str(prof.get("preset") or "trial_only")
        chars_cfg = prof.get("characters") or {}
        tier = str(chars_cfg.get(str(role_name), "") or "")
        spikes = getattr(self.bundle, "account_power_spikes", None) or {}
        tiers_map = spikes.get("tiers") or spikes.get("investment_tiers") or {}
        if not tier:
            tier = "trial_0_0" if preset == "trial_only" else ("owned_0_1" if preset == "standard" else "owned_2_1")
        entry = tiers_map.get(tier)
        if isinstance(entry, dict):
            return max(0.75, min(1.65, float(entry.get("combat_multiplier", entry.get("multiplier", 1.0)) or 1.0)))
        if tier == "trial_0_0":
            return 1.0
        if tier == "owned_0_0":
            return 1.04
        if tier == "owned_0_1":
            return 1.12
        if tier == "owned_2_1":
            return 1.28
        return 1.0

    def growth_item_multiplier(self, field_units: Sequence[SimUnit]) -> Tuple[float, float]:
        curves = getattr(self.bundle, "equipment_scaling_curves", None) or {}
        in_combat_cfg = curves.get("in_combat_scaling") or {}
        dps_bonus = 0.0
        ehp_bonus = 0.0
        for u in field_units:
            stacks_map = getattr(u, "item_stacks", None) or {}
            star_m = 1.0 + 0.15 * max(0, int(getattr(u, "star", 1) or 1) - 1)
            for item_name in getattr(u, "equipped_items", ()) or ():
                is_priv = item_name.endswith("·特权")
                base = item_name[:-3] if is_priv else item_name
                if base == "红烧狮子头":
                    st = float(stacks_map.get(item_name, 0.0) or 0.0)
                    if st > 0.0:
                        ehp_bonus += min(0.18, st * 0.016)
                elif base in in_combat_cfg or base in ("火力风暴潮", "反重力皮靴", "冷笑话引擎", "杀红眼", "幻造巨铠", "反螺旋舞步", "动能激发剑"):
                    priv_m = 1.45 if is_priv else 1.0
                    if base == "幻造巨铠":
                        ehp_bonus += 0.045 * star_m * priv_m
                    elif base == "杀红眼":
                        dps_bonus += 0.040 * star_m * priv_m
                        ehp_bonus += 0.020 * star_m * priv_m
                    else:
                        dps_bonus += 0.042 * star_m * priv_m
            rkey = f"__role_growth__:{getattr(u, 'role_name', '')}"
            rst = float(stacks_map.get(rkey, 0.0) or 0.0)
            if rst > 0.0:
                dps_bonus += min(0.16, rst * 0.014)
        return (1.0 + min(0.32, dps_bonus), 1.0 + min(0.24, ehp_bonus))

    def unit_linkage_multiplier(self, field_units: Sequence[SimUnit], active_bonds: Dict[str, int]) -> Tuple[float, float, List[str]]:
        if not field_units:
            return 1.0, 1.0, []
        dps_add = 0.0; ehp_add = 0.0; notes: List[str] = []
        front_units = [u for u in field_units if u.zone == "front"]
        back_units = [u for u in field_units if u.zone == "back"]
        by_name = {u.role_name: u for u in field_units}
        total_items = sum(len(getattr(u, "equipped_items", ()) or ()) for u in field_units)
        total_stars = sum(int(getattr(u, "star", 1) or 1) for u in field_units)
        # 1. 三月七·巡猎 ↔ 前台【师父】：后台强度（含星级/装备/永久层数）叠加给前台主C
        m7 = by_name.get("三月七·巡猎")
        if m7 is not None and front_units:
            m7_stacks = float((getattr(m7, "item_stacks", None) or {}).get("__role_growth__:三月七·巡猎", 0.0) or 0.0)
            m7_eq = len(getattr(m7, "equipped_items", ()) or ())
            m7_bonus = min(0.12, 0.02 * int(m7.star) + 0.015 * m7_eq + 0.008 * m7_stacks)
            dps_add += m7_bonus; notes.append(f"三月七拜师+{m7_bonus:.2f}")
        # 2. 丹恒·饮月 / 丹恒·腾荒（双龙吟）：复制装备与护盾合击
        dh_il = by_name.get("丹恒·饮月"); dh_th = by_name.get("丹恒·腾荒")
        if dh_il is not None:
            copy_slots = min(3, int(dh_il.star))
            dps_add += 0.025 * copy_slots; ehp_add += 0.04; notes.append(f"双龙吟传装({copy_slots}槽)")
        elif dh_th is not None:
            ehp_add += 0.03
        # 3. 不死途 ↔ 前台【巡海游侠】：按双方星级互相强化
        bst = by_name.get("不死途")
        if bst is not None and front_units:
            best_f = max(front_units, key=lambda u: (int(u.star), int(u.cost)))
            bst_bonus = min(0.12, 0.016 * (int(bst.star) + int(best_f.star)))
            dps_add += bst_bonus; notes.append(f"巡海游侠互强+{bst_bonus:.2f}")
        # 4. 千冶·刃 → 装备最多队员：按全场装备数强化核心
        qy = by_name.get("千冶·刃")
        if qy is not None and total_items > 0:
            qy_bonus = min(0.08, 0.008 * total_items)
            dps_add += qy_bonus; notes.append(f"千冶·刃强化+{qy_bonus:.2f}")
        # 5. 开拓者·欢愉（人气主播再放终结技）& 昔涟（激活后台终结技+真伤）
        if "开拓者·欢愉" in by_name and len(field_units) >= 2:
            dps_add += 0.035; notes.append("人气主播再放终结技")
        if "昔涟" in by_name and back_units:
            xl_bonus = min(0.06, 0.015 * len(back_units))
            dps_add += xl_bonus; notes.append(f"昔涟激活后台({len(back_units)})")
        # 6. 星期日（蒙福者拉条前台）& 大丽花（全队共舞者按总星级抗穿）
        if "星期日" in by_name and front_units:
            dps_add += 0.025
        if "大丽花" in by_name and total_stars > 0:
            dps_add += min(0.06, 0.004 * total_stars)
        # 7. 仙舟舰队等效简易装数 → 战前临时变装 & 星槎舰队等级加成
        xz_cnt = int(active_bonds.get("仙舟舰队", 0) or 0)
        if xz_cnt >= 2:
            eq_pts = 0
            for u in field_units:
                for it in getattr(u, "equipped_items", ()) or ():
                    if it.endswith("·特权"): eq_pts += 3
                    elif it in self.basic_set: eq_pts += 1
                    else: eq_pts += 2
            xz_bonus = min(0.14, 0.0025 * eq_pts + (0.04 if xz_cnt >= 6 else (0.02 if xz_cnt >= 4 else 0.005)))
            dps_add += xz_bonus; notes.append(f"仙舟星槎({eq_pts}装)")
        return (1.0 + min(0.22, dps_add), 1.0 + min(0.14, ehp_add), notes)

    def boss_counter_multiplier(self, boss_info: Dict[str, Any], field_units: Sequence[SimUnit], active_bonds: Dict[str, int]) -> Tuple[float, List[str]]:
        if not boss_info: return 1.0, []
        counters = dict(boss_info.get("counters") or {}) if isinstance(boss_info.get("counters"), dict) else {}
        boss_name = str(boss_info.get("boss_name") or "").strip()
        ssot_bc = (getattr(self.bundle, "boss_counters", None) or {}).get(boss_name)
        if isinstance(ssot_bc, dict):
            for k in ("counter_bonds", "counter_roles", "avoid_bonds", "avoid_roles", "need_healer", "need_cleanse", "equipment_advice"):
                if k not in counters or not counters.get(k):
                    if k in ssot_bc:
                        counters[k] = ssot_bc[k]
        if not counters: return 1.0, []
        notes: List[str] = []; bonus = 0.0; counter_bonds = set(counters.get("counter_bonds") or ()); counter_roles = set(counters.get("counter_roles") or ())
        avoid_bonds = set(counters.get("avoid_bonds") or ()); avoid_roles = set(counters.get("avoid_roles") or ()); field_names = {str(u.role_name) for u in field_units}
        bond_hits = sorted(b for b in counter_bonds if int(active_bonds.get(b, 0) or 0) >= 2); role_hits = sorted(r for r in counter_roles if r in field_names)
        if bond_hits: bonus += _BOSS_COUNTER_BOND_BONUS * len(bond_hits); notes.append("克制羁绊:" + "/".join(bond_hits))
        if role_hits: bonus += _BOSS_COUNTER_ROLE_BONUS * len(role_hits); notes.append("克制角色:" + "/".join(role_hits))
        bad_bonds = sorted(b for b in avoid_bonds if int(active_bonds.get(b, 0) or 0) >= 2); bad_roles = sorted(r for r in avoid_roles if r in field_names)
        if bad_bonds: bonus -= _BOSS_COUNTER_BOND_BONUS * len(bad_bonds); notes.append("被克羁绊:" + "/".join(bad_bonds))
        if bad_roles: bonus -= _BOSS_COUNTER_ROLE_BONUS * len(bad_roles); notes.append("被克角色:" + "/".join(bad_roles))
        if counters.get("need_healer"):
            has_sustain = any(character_role_flags((getattr(self.bundle, "characters", None) or {}).get(str(u.role_name)), u.role_types or (), u.effective_bonds)["is_sustain"] for u in field_units)
            if not has_sustain: bonus -= _BOSS_COUNTER_BOND_BONUS * 2.0; notes.append("机制需治疗:缺生存位")
        bonus = max(_BOSS_COUNTER_DPS_FLOOR, min(_BOSS_COUNTER_DPS_CAP, bonus)); return 1.0 + bonus, notes
    def evaluate_affix_negative_penalties(self, *, field_units: Sequence[SimUnit], active_bonds: Dict[str, int], modifiers: SimActiveModifiers, plane: int, node_type: str, bag_item_count: int =
        0) -> Tuple[float, float, float, float, float, List[str]]:
        raw_affixes = getattr(modifiers, "active_affixes", None) or ()
        if not raw_affixes or not field_units: return 1.0, 1.0, 1.0, 1.0, 0.0, []
        canon_list = [canonical_affix_name(a) for a in raw_affixes if str(a or "").strip()]
        if not canon_list: return 1.0, 1.0, 1.0, 1.0, 0.0, []
        disabled_left = 0
        if "吸星魔王" in canon_list: idx = canon_list.index("吸星魔王"); disabled_left = idx; effective_affixes = canon_list[idx + 1 :]
        else: effective_affixes = canon_list
        dps_m = 1.0; ehp_m = 1.0; enemy_hp_m = 1.0; enemy_dps_m = 1.0; cd_delta = 0.0; notes: List[str] = []
        if disabled_left > 0 and node_type == "boss":
            boss_amp = min(0.55, 0.22 * disabled_left); enemy_hp_m *= 1.0 + boss_amp; enemy_dps_m *= 1.0 + boss_amp * 0.90; notes.append(f"吸星魔王(吞{disabled_left})")
        if not effective_affixes: return (round(dps_m, 4), round(ehp_m, 4), round(enemy_hp_m, 4), round(enemy_dps_m, 4), round(cd_delta, 4), notes)
        chars = getattr(self.bundle, "characters", None) or {}; field_names = {str(u.role_name) for u in field_units}
        halo_holders = {str(h_role).strip() for _h_name, h_role in (getattr(modifiers, "selected_halos", None) or ()) if str(h_role or "").strip()}
        n_units = len(field_units); n_one_star = 0; n_three_star = 0; has_sustain = False; total_empty_slots = 0
        carry_units: List[SimUnit] = []; unit_flags: Dict[int, Dict[str, Any]] = {}
        for u in field_units:
            st = int(getattr(u, "star", 1) or 1)
            if st <= 1: n_one_star += 1
            elif st >= 3: n_three_star += 1
            slots = int(getattr(u, "equip_slots", 3) or 0); eq_cnt = len(getattr(u, "equipped_items", ()) or ())
            if slots > 0: total_empty_slots += max(0, slots - eq_cnt)
            flags = character_role_flags(chars.get(str(u.role_name)), u.role_types or (), u.effective_bonds); unit_flags[u.uid] = flags
            if flags["is_sustain"]: has_sustain = True
            if flags["is_carry"]: carry_units.append(u)
        primary_carry = self._select_primary_carry(carry_units, halo_targets=halo_holders, unit_flags=unit_flags, plane=plane)
        pc_row = ""
        if primary_carry is not None:
            pc_row = str(getattr(primary_carry, "zone", "") or getattr(primary_carry, "preferred_row", "") or "").strip()
            if pc_row not in ("front", "back"): pc_row = str(getattr(primary_carry, "preferred_row", "front") or "front").strip()
        sustain_pressure_hits = 0
        for af in effective_affixes:
            rule = AFFIX_NEGATIVE_RULES.get(af)
            if not rule: continue
            avoid_bonds = rule.get("avoid_bonds") or (); avoid_roles = rule.get("avoid_roles") or ()
            if avoid_bonds or avoid_roles:
                bond_hit_cnt = max((int(active_bonds.get(b, 0) or 0) for b in avoid_bonds), default=0); role_hit_cnt = sum(1 for r in avoid_roles if r in field_names)
                if bond_hit_cnt >= 2 or role_hit_cnt >= 2:
                    severity = 1.0 + 0.12 * max(0, bond_hit_cnt - 2)
                    if rule.get("dps_delta"): dps_m *= max(0.75, 1.0 + float(rule["dps_delta"]) * severity)
                    if rule.get("ehp_delta"): ehp_m *= max(0.78, 1.0 + float(rule["ehp_delta"]) * severity)
                    if rule.get("enemy_dps_delta"): enemy_dps_m *= 1.0 + float(rule["enemy_dps_delta"]) * severity
                    if rule.get("boss_enemy_dps_delta") and node_type in ("boss", "encounter"): enemy_dps_m *= 1.0 + float(rule["boss_enemy_dps_delta"])
                    if rule.get("countdown_delta"): cd_delta += float(rule["countdown_delta"]) * min(1.35, severity)
                    notes.append(f"词缀克制:{af}")
                else: dps_m *= 1.02
            avoid_row = rule.get("avoid_carry_row")
            if avoid_row and pc_row:
                if pc_row == avoid_row: dps_m *= 1.0 + float(rule.get("dps_delta", -0.10)); notes.append(f"站位克制:{af}")
                elif pc_row in ("front", "back"): dps_m *= 1.0 + float(rule.get("other_row_relief", 0.04))
            if rule.get("punish_low_star") and plane >= 2:
                low_ratio = n_one_star / float(max(1, n_units))
                if af == "霸凌弱者": enemy_dps_m *= 1.0 + 0.16 * low_ratio - 0.03 * (1.0 - low_ratio)
                elif af == "区别对待": three_ratio = n_three_star / float(max(1, n_units)); dps_m *= 1.0 - 0.12 * low_ratio + 0.06 * three_ratio
            if rule.get("require_full_carry_items") and plane >= 2 and primary_carry is not None:
                pc_items = len(getattr(primary_carry, "equipped_items", ()) or ())
                if pc_items < 3: dps_m *= 0.89; notes.append("软弱无力:主C缺装")
                else: dps_m *= 1.04
            if rule.get("punish_empty_slots") and plane >= 2: avg_empty = total_empty_slots / float(max(1, n_units)); ehp_m *= max(0.84, 1.0 - 0.035 * max(0.0, avg_empty - 1.2))
            if rule.get("punish_idle_bag"):
                idle = min(10, max(0, int(bag_item_count)))
                if idle > 0: enemy_dps_m *= 1.0 + 0.025 * idle; enemy_hp_m *= 1.0 + 0.030 * idle; notes.append(f"库藏生锈:闲置{idle}件")
                else: enemy_dps_m *= 0.97; enemy_hp_m *= 0.93
            if rule.get("require_carry_halo") and halo_holders and primary_carry is not None:
                if str(primary_carry.role_name) in halo_holders: dps_m *= 1.05
                else: dps_m *= 0.91; notes.append("霸占舞台:光环未给主C")
            if rule.get("need_sustain"): sustain_pressure_hits += 1
        affix_priors = getattr(self.bundle, "affix_priors", None) or {}
        equipped_all = {str(it).replace("·特权", "") for u in field_units for it in (getattr(u, "equipped_items", ()) or ())}
        for af in effective_affixes:
            ap_entry = affix_priors.get(af)
            if not isinstance(ap_entry, dict):
                continue
            ce_list = {str(x).split("（", 1)[0].strip() for x in (ap_entry.get("counter_equipment") or ())}
            if ce_list and (equipped_all & ce_list):
                dps_m *= 1.02
                ehp_m *= 1.03
        if sustain_pressure_hits > 0:
            if not has_sustain: ehp_m *= max(0.72, 1.0 - 0.13 * min(2, sustain_pressure_hits)); notes.append("高压词缀:缺生存位")
            else: ehp_m *= 1.03
        dps_m = max(0.68, min(1.12, dps_m)); ehp_m = max(0.68, min(1.12, ehp_m))
        enemy_hp_m = max(0.90, min(1.60, enemy_hp_m)); enemy_dps_m = max(0.90, min(1.60, enemy_dps_m)); cd_delta = max(-0.18, min(0.04, cd_delta))
        return (round(dps_m, 4), round(ehp_m, 4), round(enemy_hp_m, 4), round(enemy_dps_m, 4), round(cd_delta, 4), notes)
    def _resolve_node_number(self, stage_id: str, plane: int, round_index: Optional[int]) -> int:
        if round_index is not None and int(round_index) >= 0: return int(round_index) + 1
        for idx, st in enumerate(getattr(self.bundle, "stage_flow", None) or ()):
            if str(st.get("stage_id") or "") == str(stage_id): return idx + 1
        try: p, r = (int(x) for x in str(stage_id).split("-", 1))
        except (TypeError, ValueError): return max(1, (int(plane) - 1) * 8 + 1)
        return (0 if p <= 1 else (9 if p == 2 else 16)) + max(1, r)
    def resolve_battle(self, *, stage_id: str, plane: int, node_type: str, difficulty: str, field_units: Sequence[SimUnit], modifiers: SimActiveModifiers, rng: random.Random, extra_enemy_mult: float =
        1.0, bag_item_count: int = 0, round_index: Optional[int] = None, account_profile: Optional[Dict[str, Any]] = None) -> CombatReport:
        team_eval = self.evaluate_team(field_units, modifiers, stage_id=stage_id, plane=plane)
        team_dps = float(team_eval["team_dps"]); team_ehp = float(team_eval["team_ehp"]); active_bonds = team_eval["active_bonds"]
        if field_units:
            prof_mults = [self.account_profile_multiplier(u.role_name, account_profile) for u in field_units]
            avg_prof = sum(prof_mults) / float(len(prof_mults))
            g_dps, g_ehp = self.growth_item_multiplier(field_units)
            l_dps, l_ehp, l_notes = self.unit_linkage_multiplier(field_units, active_bonds)
            team_dps = max(1e-6, team_dps * avg_prof * g_dps * l_dps)
            team_ehp = max(1e-6, team_ehp * (0.5 + 0.5 * avg_prof) * g_ehp * l_ehp)
        team_power = (max(1.0, team_dps) ** 0.62) * (max(1.0, team_ehp) ** 0.38) * 1.15
        enemy_hp, enemy_dps, enemy_power = self.get_enemy_profile(stage_id=stage_id, plane=plane, node_type=node_type, difficulty=difficulty, modifiers=modifiers, extra_enemy_mult=extra_enemy_mult)
        breakdown = dict(team_eval["breakdown"]); affix_cd_delta = 0.0
        if getattr(modifiers, "active_affixes", None):
            af_dps, af_ehp, af_ehp_enemy, af_edps_enemy, affix_cd_delta, af_notes = self.evaluate_affix_negative_penalties(
                field_units=field_units, active_bonds=active_bonds, modifiers=modifiers, plane=plane, node_type=node_type, bag_item_count=bag_item_count)
            team_dps = max(1e-6, team_dps * af_dps); team_ehp = max(1e-6, team_ehp * af_ehp); enemy_hp = max(1.0, enemy_hp * af_ehp_enemy); enemy_dps = max(1.0, enemy_dps * af_edps_enemy)
            team_power = (max(1.0, team_dps) ** 0.62) * (max(1.0, team_ehp) ** 0.38) * 1.15; enemy_power = (max(1.0, enemy_hp) ** 0.62) * (max(1.0, enemy_dps) ** 0.38) * 1.15
            breakdown["affix_dps_mult"] = af_dps; breakdown["affix_ehp_mult"] = af_ehp
            if af_notes: breakdown["affix_penalty_notes"] = "|".join(af_notes)
        boss_info: Dict[str, Any] = {}
        if node_type == "boss":
            boss_info = resolve_boss_mechanic(self.bundle, stage_id, plane)
            if boss_info:
                counter_mult, counter_notes = self.boss_counter_multiplier(boss_info, field_units, active_bonds); team_dps = max(1e-6, team_dps * counter_mult)
                team_power = (max(1.0, team_dps) ** 0.62) * (max(1.0, team_ehp) ** 0.38) * 1.15; breakdown["boss_name"] = str(boss_info.get("boss_name") or "")
                breakdown["boss_hp_mult"] = round(_num(boss_info.get("hp_mult"), 1.0), 3); breakdown["boss_dps_mult"] = round(_num(boss_info.get("dps_mult"), 1.0), 3)
                breakdown["boss_counter_mult"] = round(float(counter_mult), 3); breakdown["boss_mechanic"] = str(boss_info.get("mechanic") or "")
                if counter_notes: breakdown["boss_counter_notes"] = "|".join(counter_notes)
        if team_dps <= 1e-6 or team_ehp <= 1e-6: t_clear = float("inf"); t_survive = 0.0; survival_factor = SURVIVAL_SF_FLOOR; clear_time_ratio = 3.0; win_prob = 0.0
        else:
            t_clear = enemy_hp / team_dps; t_survive = team_ehp / max(1.0, enemy_dps); survival_factor = self.survival_collapse_factor(t_clear, t_survive)
            node_cd_delta = (float(getattr(modifiers, "boss_countdown_delta_pct", 0.0) or 0.0) if node_type == "boss" else float(getattr(modifiers, "combat_countdown_delta_pct", 0.0) or 0.0))
            countdown_window = max(0.60, 1.0 + float(modifiers.countdown_delta_pct) + node_cd_delta + affix_cd_delta); clear_time_ratio = t_clear / max(0.15, countdown_window * survival_factor)
            z = max(-12.0, min(12.0, (1.0 - clear_time_ratio) / self.sigma)); win_prob = 1.0 / (1.0 + math.exp(-z))
        if t_clear != float("inf"):
            breakdown["t_clear"] = round(t_clear, 4); breakdown["t_survive"] = round(t_survive, 4)
            breakdown["survival_ratio"] = round(t_survive / max(1e-6, t_clear), 4); breakdown["survival_factor"] = round(survival_factor, 4)
            breakdown["wipe_gate_active"] = 1.0 if (t_survive / max(1e-6, t_clear)) < SURVIVAL_WIPE_GATE else 0.0
        won = rng.random() < win_prob
        if won: hp_loss = 0
        else:
            # 用户实机确认公式 (v2.2)：
            # - 基础扣血：位面 1/2 为 10，位面 3 为 15；叠加 当前节点数 * 未消灭比例
            # - 进度未达标惩罚：首领(boss)要求最低进度 33% 否则额外扣 20；遭遇(encounter)要求最低进度 25% 否则额外扣 15
            # - 第三位面未达进度惩罚翻倍（boss +40 / encounter +30）
            node_num = self._resolve_node_number(stage_id, plane, round_index)
            if t_clear == float("inf") or clear_time_ratio >= 1e6: remaining_ratio = 1.0
            else: remaining_ratio = max(0.05, min(1.0, 1.0 - 1.0 / max(1.0, clear_time_ratio)))
            battle_progress = max(0.0, min(1.0, 1.0 - remaining_ratio))
            plane_i = max(1, int(plane))
            base_loss = 15.0 if plane_i >= 3 else 10.0
            plane_penalty_mult = 2.0 if plane_i >= 3 else 1.0
            if node_type == "boss" and battle_progress < 0.33:
                low_progress_penalty = 20.0 * plane_penalty_mult
            elif node_type == "encounter" and battle_progress < 0.25:
                low_progress_penalty = 15.0 * plane_penalty_mult
            else:
                low_progress_penalty = 0.0
            breakdown["node_num"] = float(node_num); breakdown["base_hp_loss"] = base_loss
            breakdown["remaining_enemy_ratio"] = round(remaining_ratio, 4)
            breakdown["battle_progress"] = round(battle_progress, 4); breakdown["low_progress_penalty"] = low_progress_penalty
            hp_loss = int(round((base_loss + float(node_num) * remaining_ratio + low_progress_penalty) * float(modifiers.hp_loss_mult)))
            hp_loss = max(int(base_loss), min(100, hp_loss))
        return CombatReport(won=won, hp_loss=hp_loss, win_prob=round(win_prob, 4), team_dps=round(team_dps, 1), team_ehp=round(team_ehp, 1), team_power=round(team_power, 1), enemy_power=
            round(enemy_power, 1), clear_time_ratio=round(clear_time_ratio, 3), active_bonds=active_bonds, breakdown=breakdown)

CombatModel = DualAxisCombatModel
__all__ = [ "CombatModel", "DualAxisCombatModel", "BondTierBonus", "AFFIX_NEGATIVE_RULES", "AFFIX_SURVIVAL_PRESSURE_SET", "AFFIX_ECONOMY_PRESSURE_SET", "AFFIX_EQUIP_URGENCY_SET",
    "canonical_affix_name", "build_cost_stat_index", "compute_bond_tier_bonus", "resolve_boss_mechanic", "default_sim_bundle", "derive_universal_support_roles", "derive_specialist_support_rules",
    "derive_carry_late_sets", "derive_hp_drain_counter_carries", "derive_mechanism_bonds", "character_role_flags", "is_pure_carry_roles", "is_defensive_or_support_item", "is_viable_late_carry",
    "normalize_tags", "clear_role_caches", ]
