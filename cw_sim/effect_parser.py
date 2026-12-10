# -*- coding: utf-8 -*-
# cw_sim/effect_parser.py - natural-language card/affix text -> structured effect deltas (stdlib only).
from __future__ import annotations

import re; from typing import Any, Dict, List, Tuple

_RE_GOLD = re.compile(r"(\d+)\s*[枚个]?\s*金币"); _RE_EXP = re.compile(r"(\d+)\s*点?\s*经验"); _RE_FREE_REFRESH = re.compile(r"(?<!每)(\d+)\s*次免费(?:主角光环)?刷新")
_RE_REFRESH_MILESTONE = re.compile(r"(?:进行|刷新)\s*(\d+)\s*次(?:刷新)?后")
_RE_PER_NODE_GOLD = re.compile(r"(?:每回合|每节点|每次进入新节点时?|每场战斗)[^。；]{0,16}?(?:获得|额外获得|奖励)\s*(\d+)\s*[枚个]?\s*金币")
_RE_REFRESH_COST = re.compile(r"刷新(?:商店)?(?:的)?(?:基础)?(?:费用|价格|消耗|花费)[^\d]{0,8}(\d+)\s*金币"); _RE_EXP_COST_DOWN = re.compile(r"购买经验的(?:花费|消耗)减\s*(\d+)")
_RE_EXP_COST_HP = re.compile(r"购买经验值?消耗\s*(\d+)\s*点小队生命"); _RE_NAMED_EMBLEM = re.compile(r"【([^】]{1,10}?)(?:星徽|星微)】")
_RE_RANDOM_EMBLEM = re.compile(r"(?<!每)(\d+)\s*个(?:随机)?\s*【?星[徽微]】?|随机获得\s*(\d+)\s*个"); _RE_REFRESH_TIMES = re.compile(r"刷新次数\s*\+\s*(\d+)")
_RE_HP_RECOVER = re.compile(r"回复\s*(\d+)\s*点\s*(?:小队)?生命"); _RE_BRACKET = re.compile(r"【([^】]{1,12})】"); _RE_STAR_UP = re.compile(r"(?:提升|升至|提高)\s*(\d)\s*星")
_RE_BOND_COUNT = re.compile(r"提供\s*(\d+)\s*个羁绊计数"); _RE_DELAYED_GOLD = re.compile(r"(?:进入|经过)\s*(\d+)\s*个?节点后[^\d]{0,12}?(\d+)\s*金币")
_RE_HERO_COPIES = re.compile(r"获得\s*(?:一个|(\d+)\s*个)?[^。；]{0,12}?角色")

_POP_WORDS = ("人口上限", "可上阵人数", "上阵上限", "最大人口", "上阵人数", "人口+1", "团队规模上限"); _INTEREST_CAP_WORDS = ("利息上限", "利息上限提高", "最大利息提升"); _FREE_REFRESH_WORDS = ("免费刷新", "免费主角光环刷新", "免费D牌")
_DPS_WORDS = ("伤害", "攻击", "暴击", "爆伤", "击破", "连击", "追击", "终结技", "普攻", "战技", "能量", "速度增幅", "速度", "输出", "增伤", "强度", "命中", "倍率", "前锋", "主C", "幸运一击", "幸运", "行动", "额外回合", "羁绊", "效果抵抗", "易伤", "穿透", "无视防御", "真实伤害", "属性")
_EHP_WORDS = ("生命", "护盾", "治疗", "减伤", "防御", "回复", "生存", "抗性", "受击", "生命增幅", "免疫", "复活", "嘲讽"); _EHP_PHRASES = ("伤害减免", "受到的伤害降低", "受到伤害降低", "伤害降低", "受到伤害减少")
_SPECIAL_ITEMS: Dict[str, Dict[str, Any]] = {"财富宝钻": {"grant_special_item": "财富宝钻"}, "员工投影仪": {"hero_copies": 1}, "实习生投影仪": {"hero_copies": 1}, "完美投影仪": {"hero_copies": 2}, "物质分解液": {"wrench_drop": 1}, "简易武装箱": {"basic_item_drops": 1}, "星徽秘典": {"random_emblem": 1}, "冶金炉": {"advanced_item_drops": 1},
    "红钻": {"random_emblem": 1}, "蓝钻": {"random_emblem": 1}, "金垃圾袋": {"instant_gold": 1}, "好运令牌": {"instant_gold": 2}, "幸运星": {"basic_item_drops": 1}, "随便骰子": {"basic_item_drops": 1},
    "狸狸": {"instant_gold": 1}, "特权装备": {"advanced_item_drops": 1}, "特权赋予卡": {"grant_privilege_upgrade": 1}}
_AFFIX_PRESETS: Dict[str, Dict[str, Any]] = {"沉重脚步": {"enemy_speed_pct": 8.0}, "额外打击": {"team_ehp_mult": 0.95}, "复仇心切": {"enemy_atk_mult": 1.04}, "一鼓作气": {"enemy_speed_pct": 15.0},
    "霸凌弱者": {"enemy_atk_mult": 1.05}, "前台熄火": {"team_dps_mult": 0.92}, "后台熄火": {"team_dps_mult": 0.92}, "软弱无力": {"team_dps_mult": 0.93},
    "榜样激励": {"team_dps_mult": 0.97}, "冷冻冬眠": {"team_ehp_mult": 0.97}, "免死金牌": {"enemy_hp_mult": 1.05}, "丢失幸运": {"team_dps_mult": 0.95},
    "应激反应": {"enemy_speed_pct": 20.0}, "忍无可忍": {"enemy_speed_pct": 20.0}, "正当防卫": {"team_ehp_mult": 0.97}, "能量逃逸": {"team_dps_mult": 0.95},
    "重症难题": {"team_ehp_mult": 0.92}, "净化身心": {"enemy_hp_mult": 1.04}, "同步行动": {"boss_enemy_mult": 1.04}, "灼热轰炸": {"team_ehp_mult": 0.94},
    "忽快忽慢": {"team_dps_mult": 0.99}, "坠入陷阱": {"team_dps_mult": 0.94, "team_ehp_mult": 0.96}, "紧急止血": {"enemy_hp_mult": 1.06}, "成长的烦恼": {"exp_cost_delta_lv8": 1},
    "变宝为废": {"craft_fail_chance": 0.5}, "开局不利": {"initial_hp_delta": -20}, "区别对待": {"team_dps_mult": 0.98}, "库藏生锈": {"enemy_atk_mult": 1.03, "enemy_hp_mult": 1.08},
    "过热保护": {"team_ehp_mult": 0.97}, "破而后立": {"enemy_atk_mult": 1.05, "enemy_speed_pct": 10.0}, "追忆时耗": {"countdown_delta_pct": -0.05}, "笑面可惩": {"enemy_atk_mult": 1.02},
    "重复熄火": {"team_dps_mult": 0.95}, "兵临城下": {"enemy_atk_mult": 1.06}, "恶意狂化": {"enemy_hp_mult": 1.05, "enemy_atk_mult": 1.05, "enemy_speed_pct": 10.0},
    "霸占舞台": {"team_dps_mult": 0.98}, "供不应求": {"sold_out_chance": 0.10}}
_AFFIX_PREFIXES = ("侵蚀•", "侵蚀·", "狂化•", "狂化·")

def _merge(dst: Dict[str, Any], add: Dict[str, Any]) -> None:
    for key, value in add.items():
        if isinstance(value, (bool, str)): dst[key] = value
        elif key.endswith("_mult") and isinstance(value, (int, float)): dst[key] = round(float(dst.get(key, 1.0)) * float(value), 4)
        elif isinstance(value, (int, float)): dst[key] = dst.get(key, 0) + value
        elif isinstance(value, dict):
            cur = dst.setdefault(key, {})
            if isinstance(cur, dict):
                for k2, v2 in value.items(): cur[k2] = cur.get(k2, 1.0) * float(v2)
        elif isinstance(value, list): dst.setdefault(key, []).extend(value)

def _canonical_affix_name(name: str) -> str:
    clean = str(name or "").strip()
    for prefix in _AFFIX_PREFIXES:
        if clean.startswith(prefix): clean = clean[len(prefix):].strip()
    return clean

def _scan_bracket_items(txt: str) -> List[Tuple[str, int]]:
    out: List[Tuple[str, int]] = []
    for m in _RE_BRACKET.finditer(txt):
        name = m.group(1).strip()
        if not name: continue
        digits = re.findall(r"(\d+)", txt[max(0, m.start() - 6):m.start()])
        out.append((name, max(1, min(9, int(digits[-1]) if digits else 1))))
    return out

def _apply_special_items(txt: str, eff: Dict[str, Any]) -> None:
    for name, count in _scan_bracket_items(txt):
        fragment = _SPECIAL_ITEMS.get(name)
        if not fragment: continue
        scaled: Dict[str, Any] = {}
        for key, value in fragment.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                if key.endswith("_mult"): scaled[key] = round(float(value) ** count, 4) if count > 1 else value
                else: scaled[key] = value * count
            else: scaled[key] = value
        _merge(eff, scaled)

def parse_modal_effect(title: str, description: str, kind: str = "strategy") -> Dict[str, Any]:
    txt = f"{title or ''} {description or ''}"; eff: Dict[str, Any] = {}
    if not txt.strip(): return eff
    t_clean = str(title or "").strip()
    # Exact high-impact Currency Wars S2 strategy rules (no premature instant gold/exp shortcuts)
    if "藏一手" in t_clean:
        return {"fatal_guard_strategy": 1}
    if "控制规模" in t_clean:
        return {"max_level_cap": 7, "grant_special_item": "财富宝钻", "instant_gold": 32}
    if "买断制" in t_clean:
        return {"disable_interest": 1, "per_node_exp_bonus": 4}
    if "利息上调" in t_clean:
        return {"interest_cap_delta": 5}
    if "降本增效" in t_clean:
        return {"instant_gold": 10, "interest_cap_delta": 4}
    if "扩张的代价" in t_clean:
        return {"extra_pop": 2, "team_ehp_mult": 1.04, "hp_loss_mult": 2.0}
    # --- Exact S2 Investment Environment rules (0 approx fallbacks) ---
    if "提前登场" in t_clean:
        return {"halo_early_nodes": 1}
    if "敌后破坏" in t_clean:
        return {"strip_enemy_affix": 1}
    if "头彩" in t_clean:
        return {"strategy_quality_override": (0, "prismatic")}
    if "尾彩" in t_clean:
        return {"strategy_quality_override": (2, "prismatic")}
    if "彩虹时代" in t_clean:
        return {"strategy_quality_override": (-1, "prismatic")}
    if "黄金时代" in t_clean:
        return {"strategy_quality_override": (-1, "gold")}
    if "白银时代" in t_clean:
        return {"strategy_quality_override": (-1, "silver"), "no_strategy_diff_penalty": 1}
    if "联席决策" in t_clean:
        return {"extra_strategy_node": "2-6"}
    if "人才下沉" in t_clean:
        return {"shop_two_star_prob": 0.14, "shop_two_star_max_cost": 5}
    if "战争边疆" in t_clean:
        return {"plane3_all_encounter": 1}
    if "轮岗" in t_clean:
        return {"shop_rotating_cost_boost": 1}
    if "人身意外险" in t_clean:
        return {"extra_supply_before_boss": 1}
    if "过剩经费" in t_clean:
        return {"supply_extra_items": 1}
    if "人才引进" in t_clean:
        return {"grant_cost_hero": 4}
    # --- Exact S2 Investment Strategy rules (0 approx fallbacks) ---
    if "脱颖而出" in t_clean:
        return {"combat_temp_privilege_3item": 1}
    if "全都要·彩" in t_clean:
        return {"supply_all_in": 99, "supply_option_delta": -2}
    if "全都要·金" in t_clean:
        return {"supply_all_in": 2, "supply_option_delta": -2}
    if "全都要·银" in t_clean:
        return {"supply_all_in": 1, "supply_option_delta": -2}
    if "公司军火更新·彩" in t_clean:
        return {"per_node_reforge_bag": 1, "grant_privilege_upgrade": 1}
    if "星徽大使叽米" in t_clean:
        return {"random_emblem": 4}
    if "金币大使叽米" in t_clean:
        return {"instant_gold": 36}
    if "节假日礼盒" in t_clean:
        return {"instant_gold": 12, "advanced_item_drops": 1, "random_emblem": 1}
    if "采购专员·彩" in t_clean:
        return {"periodic_forced_cost_refresh": 5}
    if "采购专员·金" in t_clean:
        return {"periodic_forced_cost_refresh": 7}
    if "市场干预" in t_clean:
        return {"periodic_forced_3cost_refresh": 4, "free_refreshes": 5}
    if "孪生姵姵" in t_clean:
        return {"hero_copies": 2, "team_dps_mult": 1.05}
    if "黄金投资" in t_clean:
        return {"immediate_strategy_quality": "gold", "delayed_strategy_nodes": 3, "delayed_strategy_quality": "gold"}
    if "白银投资" in t_clean:
        return {"immediate_strategy_quality": "silver", "delayed_strategy_nodes": 3, "delayed_strategy_quality": "silver"}
    if "彩虹期货+" in t_clean:
        return {"delayed_strategy_nodes": 4, "delayed_strategy_quality": "prismatic"}
    if "彩虹期货" in t_clean:
        return {"delayed_strategy_nodes": 5, "delayed_strategy_quality": "prismatic"}
    if "黄金期货+" in t_clean:
        return {"delayed_strategy_nodes": 4, "delayed_strategy_quality": "gold"}
    if "黄金期货" in t_clean:
        return {"delayed_strategy_nodes": 5, "delayed_strategy_quality": "gold"}
    if "黄晶矿工" in t_clean:
        return {"crystal_bonus_orb_prob": 0.50, "instant_gold": 6, "basic_item_drops": 1}
    if "晋升名额" in t_clean:
        return {"buy_exp_upgrades_shop_slot": 1}
    if "市场混乱" in t_clean:
        return {"reward_node_free_refreshes": 7}
    if "星变" in t_clean:
        return {"combat_temp_1cost_3star": 1}
    if "市场活力" in t_clean:
        return {"shop_two_star_prob": 0.16, "shop_two_star_max_cost": 2}
    if "难度修改器" in t_clean:
        return {"encounter_boss_diff_delta": -4}
    if "简单模式" in t_clean:
        return {"enemy_diff_delta": -3}
    if "投资升级" in t_clean:
        return {"next_strategy_upgrade": 1}
    if "片场解散" in t_clean:
        return {"reset_and_repick_halos": 1}
    if "免费升舱" in t_clean:
        return {"encounter_reward_tier_bonus": 1}
    if "打捞人才库" in t_clean:
        return {"supply_salvage_count": 1}
    if "星魂升华" in t_clean:
        return {"front_eidolon_bonus": 1}
    # --- Exact S2 Protagonist Halo critical rules ---
    if kind == "halo":
        if "高傲巨人" in t_clean:
            return {"halo_mech": "high_pride_giant", "holder_pop_cost": 2, "holder_dmg_mult": 2.0}
        if "闭关" in t_clean:
            return {"halo_mech": "seclusion", "per_node_dps_bonus": 0.03, "per_node_ehp_bonus": 0.02}
        if "共生战衣" in t_clean:
            return {"halo_mech": "symbiotic_suit", "team_dps_mult": 1.06, "team_ehp_mult": 1.06}
        if "刀具收藏家" in t_clean:
            return {"halo_mech": "collector_knife", "undroppable_item": "碎星斩舰刀改件", "team_dps_mult": 1.08}
        if "枪炮收藏家" in t_clean:
            return {"halo_mech": "collector_gun", "undroppable_item": "天基轨道炮改件", "team_dps_mult": 1.08}
        if "靴履收藏家" in t_clean:
            return {"halo_mech": "collector_boots", "undroppable_item": "反重力皮靴改件", "team_dps_mult": 1.07}
        if "战技点奖池" in t_clean:
            return {"halo_mech": "sp_jackpot", "undroppable_item": "战技点奖券", "team_dps_mult": 1.06}
        if "富翁的梦泡" in t_clean:
            return {"halo_mech": "rich_dream_bubble", "interest_cap_override": 8}
        if "囤金勇者" in t_clean:
            return {"halo_mech": "gold_hoarder", "gold_hoarder_active": 1}
        if "炼金术" in t_clean:
            return {"halo_mech": "alchemy", "gold_cost": 20, "delayed_gold_nodes": 3, "delayed_gold_amount": 40}
        if "薪火相传" in t_clean:
            return {"halo_mech": "torch_pass", "priority_slot_1_carry": 1}
        if "意志传承" in t_clean:
            return {"halo_mech": "will_inheritance"}
        if "救世主" in t_clean:
            return {"halo_mech": "savior", "holder_dmg_mult": 1.35}
        if "命定主角" in t_clean:
            return {"halo_mech": "destined_protagonist"}
        if "替罪羊" in t_clean:
            return {"halo_mech": "scapegoat"}
        if "未来增援" in t_clean:
            return {"halo_mech": "future_reinforcement"}
        if "自我拷贝" in t_clean:
            return {"halo_mech": "self_copy"}
    if "占用2团队规模" in txt or "占用 2 团队规模" in txt: eff["extra_pop"] = -1
    elif any(k in txt for k in _POP_WORDS): eff["extra_pop"] = 1
    if any(k in txt for k in _INTEREST_CAP_WORDS): eff["interest_cap_delta"] = 2 if re.search(r"(?:\+2|提高2|增加2|2点)", txt) else 1
    m_ref = _RE_FREE_REFRESH.search(txt)
    if m_ref: eff["free_refreshes"] = min(8, max(1, int(m_ref.group(1))))
    elif any(k in txt for k in _FREE_REFRESH_WORDS): eff["free_refreshes"] = 2
    m_rc = _RE_REFRESH_COST.search(txt)
    if m_rc: eff["refresh_cost_delta"] = max(-1, int(m_rc.group(1)) - 2)
    m_ec = _RE_EXP_COST_DOWN.search(txt)
    if m_ec: eff["exp_cost_delta"] = -min(2, max(1, int(m_ec.group(1))))
    m_eh = _RE_EXP_COST_HP.search(txt)
    if m_eh: eff["exp_cost_hp"] = min(12, max(1, int(m_eh.group(1))))
    m_rm = _RE_REFRESH_MILESTONE.search(txt)
    if m_rm:
        eff["refresh_milestone_count"] = max(1, int(m_rm.group(1)))
        after_rm = txt[m_rm.end():]
        m_rm_g = _RE_GOLD.search(after_rm)
        if m_rm_g: eff["refresh_milestone_gold"] = min(45, max(1, int(m_rm_g.group(1))))
        if "只需要1金币就能刷新" in after_rm or "1金币就能刷新" in after_rm: eff["refresh_milestone_cost_delta"] = -1
        if "员工投影仪" in after_rm: eff["refresh_milestone_item"] = "员工投影仪"
    m_delay = _RE_DELAYED_GOLD.search(txt)
    if m_delay:
        eff["delayed_gold_nodes"] = max(1, int(m_delay.group(1))); eff["delayed_gold_amount"] = min(99, max(1, int(m_delay.group(2))))
    elif not m_rm:
        m_pg = _RE_PER_NODE_GOLD.search(txt)
        if m_pg:
            eff["round_gold_bonus"] = min(4, max(1, int(m_pg.group(1))))
            before_pg = txt[:m_pg.start()]
            m_ig = _RE_GOLD.search(before_pg)
            if m_ig and "的角色" not in before_pg[m_ig.end():m_ig.end() + 4]:
                eff["instant_gold"] = min(45, max(1, int(m_ig.group(1))))
        else:
            m_g = _RE_GOLD.search(txt)
            if m_g:
                val = int(m_g.group(1))
                if "的角色" in txt[m_g.end():m_g.end() + 4]: eff["supply_role_gold"] = val
                elif any(w in txt for w in ("每回合", "每节点", "每场战斗")): eff["round_gold_bonus"] = min(4, max(1, val))
                else: eff["instant_gold"] = min(45, max(1, val))
            elif "金币" in txt and any(w in txt for w in ("获得", "奖励", "额外")): eff["instant_gold"] = 4
    if "进化算法" in txt or ("进入新节点时" in txt and "前后台强度" in txt):
        eff["per_node_dps_bonus"] = 0.015; eff["per_node_ehp_bonus"] = 0.008
    elif ("战力提升" in txt or "战力飙升" in txt) or ("进入新节点时" in txt and "永久获得随机属性" in txt):
        eff["per_node_dps_bonus"] = 0.008
    if "特权赋予卡" in txt:
        eff["grant_privilege_upgrade"] = max(1, int(eff.get("grant_privilege_upgrade", 0) or 0))
    m_exp = _RE_EXP.search(txt)
    if m_exp: eff["instant_exp"] = min(30, max(2, int(m_exp.group(1))))
    elif "经验" in txt and "获得" in txt: eff["instant_exp"] = 4
    m_hp = _RE_HP_RECOVER.search(txt)
    if m_hp: eff["hp_recover"] = min(60, max(1, int(m_hp.group(1))))
    for name, count in _scan_bracket_items(txt):
        if name.endswith(("星徽", "星微")):
            bond = name[:-2].strip()
            if bond:
                eff["emblem_bond"] = bond
                if count > 1: eff["random_emblem"] = eff.get("random_emblem", 0) + (count - 1)
    m_emb = _RE_NAMED_EMBLEM.search(txt)
    if m_emb and "emblem_bond" not in eff: eff["emblem_bond"] = m_emb.group(1).strip()
    if any(k in txt for k in ("随机星徽", "【星徽】", "随机星微", "【星微】")):
        m_re = _RE_RANDOM_EMBLEM.search(txt); count = int(m_re.group(1) or m_re.group(2) or 0) if m_re else 0
        eff["random_emblem"] = eff.get("random_emblem", 0) + max(1, min(6, count or 1))
    _apply_special_items(txt, eff)
    if "拆装扳手" in txt: eff["wrench_drop"] = 1
    if any(k in txt for k in ("简易装备", "散件", "武装箱", "基础装备")): eff["basic_item_drops"] = 2 if ("2个" in txt or "2件" in txt) else 1
    elif "进阶装备" in txt or "成装" in txt: eff["advanced_item_drops"] = 1
    elif "战利品" in txt or "掉落" in txt: eff["basic_item_drops"] = 1
    m_rt = _RE_REFRESH_TIMES.search(txt)
    if m_rt and "free_refreshes" not in eff: eff["free_refreshes"] = min(8, max(1, int(m_rt.group(1))))
    m_star = _RE_STAR_UP.search(txt)
    if m_star: eff["unit_star_bonus"] = max(1, min(3, int(m_star.group(1)) - 1)) or 1
    m_bond = _RE_BOND_COUNT.search(txt)
    if m_bond: eff["bond_count_bonus"] = max(1, min(4, int(m_bond.group(1))))
    if "获得" in txt and "角色" in txt and "未选择" not in txt and "的角色" not in txt:
        m_hc = _RE_HERO_COPIES.search(txt)
        if m_hc: eff["hero_copies"] = min(3, max(1, int(m_hc.group(1) or 1)))
    bond_cands: List[str] = []
    for btxt in (m.group(1).strip() for m in _RE_BRACKET.finditer(txt)):
        clean_b = btxt[:-2].strip() if btxt.endswith(("星徽", "星微")) else btxt
        if clean_b and clean_b not in _SPECIAL_ITEMS and clean_b not in bond_cands: bond_cands.append(clean_b)
    if bond_cands and kind in ("env", "strategy"):
        eff["bond_focus"] = bond_cands[:3]
        if kind == "env" and ("角色" in txt or "概念股" in txt or "邀请" in txt):
            eff["grant_bond_hero"] = bond_cands[0]; eff["bond_power_bonus"] = 1.07
        elif kind == "strategy": eff["bond_power_bonus"] = 1.06
    scan = txt
    for phrase in _EHP_PHRASES: scan = scan.replace(phrase, " ")
    _step_mult = 1.03 if kind == "halo" else 1.04
    if any(k in scan for k in _DPS_WORDS): eff["team_dps_mult"] = round(float(eff.get("team_dps_mult", 1.0)) * _step_mult, 4)
    if any(k in txt for k in _EHP_WORDS) or any(p in txt for p in _EHP_PHRASES): eff["team_ehp_mult"] = round(float(eff.get("team_ehp_mult", 1.0)) * _step_mult, 4)
    if not eff:
        eff["generic_buff"] = 1.02; eff["approx"] = True
    return eff

def parse_affix_effect(affix_entry: Dict[str, Any]) -> Dict[str, Any]:
    name = str(affix_entry.get("name") or "").strip(); desc = str(affix_entry.get("description") or "")
    params = affix_entry.get("params") if isinstance(affix_entry.get("params"), dict) else {}
    eff: Dict[str, Any] = dict(_AFFIX_PRESETS.get(_canonical_affix_name(name), {}))
    if "refresh_cost_delta" not in eff:
        m_rc = _RE_REFRESH_COST.search(desc)
        if m_rc: eff["refresh_cost_delta"] = max(0, int(m_rc.group(1)) - 2)
        elif "融资危机" in name:
            eff["refresh_cost_delta"] = 1; eff["refresh_cost_restore_refreshes"] = 30
    if "hp_loss_mult" not in eff and ("生命刺客" in name or "永久创伤" in name): eff["hp_loss_mult"] = 1.25
    if "countdown_delta_pct" not in eff:
        if "决战在即" in name or "时间刺客" in name: eff["countdown_delta_pct"] = -0.12
        elif "战个痛快" in name:
            eff["combat_countdown_delta_pct"] = -0.15; eff["boss_countdown_delta_pct"] = 0.10
    hp_pct = float(params.get("hp_pct", 0.0) or 0.0); spd_pct = float(params.get("speed_pct", 0.0) or 0.0)
    atk_pct = float(params.get("atk_pct", 0.0) or 0.0); dmg_pct = float(params.get("dmg_pct", 0.0) or 0.0)
    if hp_pct > 0 or spd_pct > 0 or atk_pct > 0 or dmg_pct > 0:
        combined = round(1.0 + (hp_pct / 100.0) * 0.45 + (spd_pct / 100.0) * 0.20 + (atk_pct / 100.0) * 0.28, 3)
        if "第一位面" in name: eff["plane_enemy_mults"] = {1: combined}
        elif "第二位面" in name: eff["plane_enemy_mults"] = {2: combined}
        elif "第三位面" in name: eff["plane_enemy_mults"] = {3: combined}
        elif "首领" in name or "吸星魔王" in name: eff["boss_enemy_mult"] = round(float(eff.get("boss_enemy_mult", 1.0)) * combined, 3)
        elif "随从强化" in name: eff["non_boss_enemy_mult"] = round(float(eff.get("non_boss_enemy_mult", 1.0)) * combined, 3)
        else:
            if hp_pct > 0: eff["enemy_hp_mult"] = round(1.0 + (hp_pct / 100.0) * 0.50, 3)
            if atk_pct > 0 or dmg_pct > 0: eff["enemy_atk_mult"] = round(1.0 + ((atk_pct + dmg_pct) / 100.0) * 0.38, 3)
            if spd_pct > 0: eff["enemy_speed_pct"] = round(float(eff.get("enemy_speed_pct", 0.0)) + spd_pct, 3)
    if "吸星魔王" in name:
        eff["siphon_left_affixes"] = True
    if not eff:
        eff["enemy_hp_mult"] = 1.03; eff["approx"] = True
    return eff

_ADVENTURE_PRESETS: Dict[str, Dict[str, Any]] = {
    "绯绯狐": {"round_gold_bonus": 1, "team_dps_mult": 1.04},
    "泡泡狼": {"free_refreshes": 2, "team_dps_mult": 1.03, "team_ehp_mult": 1.02},
    "周天鸽": {"interest_cap_delta": 1, "team_ehp_mult": 1.04},
    "不死狼": {"team_ehp_mult": 1.05, "basic_item_drops": 1},
    "姬奇猫": {"instant_gold": 4, "team_dps_mult": 1.03},
    "汪汪丹": {"team_dps_mult": 1.05},
    "三月兔": {"free_refreshes": 2, "instant_exp": 2},
    "菇菇兔": {"hero_copies": 1, "team_ehp_mult": 1.03},
    "杨叔": {"team_dps_mult": 1.04, "team_ehp_mult": 1.03},
    "绷带猫": {"basic_item_drops": 1, "team_ehp_mult": 1.03},
    "珠珠鱼": {"hero_copies": 1, "instant_gold": 3},
}

_ADVENTURE_VARIANT_EFFECTS: Dict[str, Dict[str, Any]] = {
    "三月兔·学习星徽": {"partner_flags": {"partner_emblem_learner": True}},
    "三月兔·买经验+1": {"partner_flags": {"buy_exp_bonus_per_click": 1, "active_planes": [2, 3]}},
    "三月兔·记录复制": {"partner_flags": {"partner_roster_copy": True, "tea_break_stages": ["1-6", "2-6"]}},
    "三月兔·自动刷店买卡": {"partner_flags": {"auto_shop_assist_plane_1": True, "tea_break_stages": ["1-6"]}},
    "三月兔·叫来汪汪丹": {"partner_flags": {"tea_break_summon_wangwangdan": True, "tea_break_stages": ["2-6"], "first_loss_protection": True}},
    "汪汪丹·单次败北保底": {"partner_flags": {"first_loss_protection": True}},
    "汪汪丹·每位面败北保底": {"partner_flags": {"per_plane_first_loss_protection": True}},
    "汪汪丹·洗敌方词缀": {"strip_enemy_affix": 1, "partner_flags": {"enemy_difficulty_reduced": True}},
    "汪汪丹·减敌人难度": {"enemy_diff_delta": -4, "partner_flags": {"enemy_difficulty_reduced": True}},
    "汪汪丹·降敌人星级": {"enemy_hp_mult": 0.92, "enemy_atk_mult": 0.94, "partner_flags": {"enemy_difficulty_reduced": True}},
    "姬奇猫·品尝咖啡": {"partner_flags": {"partner_coffee_tasting": True, "tea_break_stages": ["1-6", "2-6"]}},
    "姬奇猫·特殊咖啡": {"partner_flags": {"partner_special_coffee": True, "tea_break_stages": ["1-6", "2-6"]}, "instant_gold": 3},
    "杨叔·坍缩奇点": {"partner_flags": {"partner_scaling_item": True}, "per_node_dps_bonus": 0.015},
    "杨叔·黑洞乱流格": {"partner_flags": {"bench_mutate_same_cost_slot": True}},
    "杨叔·人才黑洞(同费)": {"partner_flags": {"shop_same_cost_portal": True}},
    "杨叔·人才黑洞格(3/4/5费)": {"partner_flags": {"shop_high_cost_portal": True}},
    "杨叔·贝洛伯格机器人": {"partner_flags": {"hypercarry_action_advance": True}},
    "杨叔·常规机械支援": {"enemy_diff_delta": -3, "team_dps_mult": 1.05, "partner_flags": {"partner_mech_support": True}},
    "杨叔·高规格机械支援": {"enemy_diff_delta": -5, "team_dps_mult": 1.08, "partner_flags": {"partner_mech_support": True}},
    "周天鸽·策略提前": {"partner_flags": {"early_strategy_node": True}},
    "周天鸽·奖励节点提前": {"instant_gold": 5, "partner_flags": {"early_reward_node": True}},
    "周天鸽·补给阶段提前": {"basic_item_drops": 1, "partner_flags": {"early_supply_node": True}},
    "周天鸽·拉条失败补偿": {"instant_gold": 6, "basic_item_drops": 1, "partner_flags": {"partner_bonus_gift_drop": True}},
    "菇菇兔·商店故障每4秒刷": {"partner_flags": {"shop_auto_refresh_4s": True}},
    "菇菇兔·首次刷策略升品质": {"partner_flags": {"strategy_first_reroll_upgrade": True}},
    "泡泡狼·强力主角光环": {"partner_flags": {"boosted_protagonist_halo_pool": True}},
    "泡泡狼·狂化变弱化": {"enemy_hp_mult": 0.90, "enemy_atk_mult": 0.92, "partner_flags": {"enemy_nodes_weakened": True}},
    "泡泡狼·乱流简易装备": {"basic_item_drops": 2, "partner_flags": {"turbulent_basic_items": True}},
    "泡泡狼·敌人变扑满": {"partner_flags": {"extra_trotter_gold_income": True}},
    "泡泡狼·随机品质策略": {"partner_flags": {"partner_extra_strategy_offer": True, "tea_break_stages": ["1-6", "2-6"]}},
    "泡泡狼·改造投资策略": {"next_strategy_upgrade": 1, "partner_flags": {"partner_hacked_strategies": True}},
    "绯绯狐·一位面补给变星徽": {"partner_flags": {"supply_emblem_conversion": 1, "supply_emblem_plane": 1}},
    "绯绯狐·一位面补给变2星徽": {"partner_flags": {"supply_emblem_conversion": 2, "supply_emblem_plane": 1}},
    "绯绯狐·二位面补给变星徽": {"partner_flags": {"supply_emblem_conversion": 1, "supply_emblem_plane": 2}},
    "绯绯狐·补给变2星角色": {"partner_flags": {"supply_2star_unit_conversion": True}},
    "绯绯狐·补给变3星1费": {"partner_flags": {"supply_3star_1cost_conversion": True}},
    "绯绯狐·一位面补给全4费": {"partner_flags": {"supply_4cost_plane1": True}},
    "绯绯狐·二位面补给全5费": {"partner_flags": {"supply_5cost_plane2": True}},
    "绷带猫·首次合装返散件": {"partner_flags": {"first_craft_refund_component": True}},
    "绷带猫·简易装变武装箱": {"basic_item_drops": 1, "partner_flags": {"basic_item_to_chest": True}},
    "绷带猫·补给角色全变装备箱": {"partner_flags": {"supply_units_to_item_chests": True}},
    "珠珠鱼·3个实习生投影仪": {"hero_copies": 3, "partner_flags": {"partner_duplicator_granted": True}},
    "珠珠鱼·临摹场上获1星复制": {"partner_flags": {"partner_roster_copy": True, "tea_break_stages": ["2-6"]}},
    "珠珠鱼·2个员工投影仪": {"partner_flags": {"partner_duplicator_plane2": 2}},
    "珠珠鱼·1个完美投影仪": {"partner_flags": {"partner_duplicator_plane3": 2}},
    "珠珠鱼·珠珠鱼的宝库": {"partner_flags": {"partner_treasure_vault": True}},
    "不死狼·常规委托": {"partner_flags": {"partner_bounty_quest": "normal"}},
    "不死狼·高难委托": {"enemy_hp_mult": 1.05, "partner_flags": {"partner_bounty_quest": "hard"}},
}

def parse_adventure_effect(name: str) -> Dict[str, Any]:
    clean = str(name or "").strip()
    if clean in _ADVENTURE_VARIANT_EFFECTS:
        return dict(_ADVENTURE_VARIANT_EFFECTS[clean])
    base = clean.split("·", 1)[0].strip()
    return dict(_ADVENTURE_PRESETS.get(base, {"team_dps_mult": 1.02, "team_ehp_mult": 1.02}))
