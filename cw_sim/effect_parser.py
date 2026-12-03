# -*- coding: utf-8 -*-
"""cw_sim/effect_parser.py - 投资环境 / 投资策略 / 主角光环 / 词缀 / 奇遇文本 → 结构化效果

设计原则（零外部依赖，纯正则 + 查表）：
  1. 只做「自然语言 → 结构化数值增量」的纯函数映射，不读文件、不 import autochess；
  2. 产出的键全部是 `environment.apply_effect_delta` 认识的键，或显式标注 `approx`
     的代理键（`generic_buff` / `unit_star_bonus` / `bond_count_bonus` 等由环境侧近似折算）；
  3. 覆盖度可审计：对任何非空文本都会产出至少一个键——精确机制走专用键，
     未建模机制走 `generic_buff` 代理并打 `approx=True`，绝不静默丢弃。

产出键位表（★ = environment 直接精确执行，◇ = 环境侧近似折算）：
  ★ extra_pop / interest_cap_delta / refresh_cost_delta / free_refreshes
  ★ round_gold_bonus / instant_gold / instant_exp / hp_recover / initial_hp_delta
  ★ emblem_bond / random_emblem / basic_item_drops / advanced_item_drops / wrench_drop
  ★ team_dps_mult / team_ehp_mult / team_power_mult
  ★ enemy_hp_mult / enemy_atk_mult / enemy_speed_pct / boss_enemy_mult / hp_loss_mult
  ★ plane_enemy_mults / countdown_delta_pct
  ★ exp_cost_delta / sold_out_chance / craft_fail_chance（词缀机制开关）
  ◇ unit_star_bonus / bond_count_bonus / generic_buff / supply_role_gold
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# 正则
# ---------------------------------------------------------------------------
_RE_GOLD = re.compile(r"(\d+)\s*枚?\s*金币")
_RE_EXP = re.compile(r"(\d+)\s*点?\s*经验")
_RE_FREE_REFRESH = re.compile(r"(?<!每)(\d+)\s*次(?:免费)?(?:主角光环)?刷新")
_RE_REFRESH_COST = re.compile(r"刷新(?:商店)?(?:的)?(?:基础)?(?:费用|价格|消耗|花费)[^\d]{0,8}(\d+)\s*金币")
_RE_EXP_COST_DOWN = re.compile(r"购买经验的(?:花费|消耗)减\s*(\d+)")
_RE_EXP_COST_HP = re.compile(r"购买经验值?消耗\s*(\d+)\s*点小队生命")
_RE_NAMED_EMBLEM = re.compile(r"【([^】]{1,10}?)(?:星徽|星微)】")
_RE_RANDOM_EMBLEM = re.compile(r"(?<!每)(\d+)\s*个(?:随机)?\s*【?星[徽微]】?|随机获得\s*(\d+)\s*个")
_RE_REFRESH_TIMES = re.compile(r"刷新次数\s*\+\s*(\d+)")
_RE_HP_RECOVER = re.compile(r"回复\s*(\d+)\s*点\s*(?:小队)?生命")
_RE_BRACKET = re.compile(r"【([^】]{1,12})】")
_RE_STAR_UP = re.compile(r"(?:提升|升至|提高)\s*(\d)\s*星")
_RE_BOND_COUNT = re.compile(r"提供\s*(\d+)\s*个羁绊计数")

_RE_POP = ("人口上限", "可上阵人数", "上阵上限", "最大人口", "上阵人数", "人口+1")
_RE_INTEREST_CAP = ("利息上限", "利息上限提高")
_RE_FREE_REFRESH_FLAT = ("免费刷新", "免费主角光环刷新", "免费D牌")

# 输出 / 生存语义关键词（互为独立双轴，用于战力乘区映射）
_DPS_WORDS = (
    "伤害", "攻击", "暴击", "爆伤", "击破", "连击", "追击", "终结技",
    "普攻", "战技", "能量", "速度增幅", "输出", "增伤", "强度", "命中", "倍率", "前锋", "主C",
    "幸运一击", "幸运",
)
_EHP_WORDS = (
    "生命", "护盾", "治疗", "减伤", "防御", "回复", "生存", "抗性", "受击", "生命增幅",
)
# 出现这些短语时先剔除，避免「伤害减免」被当成输出增益
_EHP_PHRASES = ("伤害减免", "受到的伤害降低", "受到伤害降低", "伤害降低", "受到伤害减少")

# 特殊道具（来自 equipment.special_recipes / diamonds，数值为仿真代理）
_SPECIAL_ITEMS: Dict[str, Dict[str, Any]] = {
    "财富宝钻": {"instant_gold": 4, "team_dps_mult": 1.03, "team_ehp_mult": 1.03},
    "星徽秘典": {"random_emblem": 1},
    "冶金炉": {"advanced_item_drops": 1},
    "红钻": {"random_emblem": 1},
    "蓝钻": {"random_emblem": 1},
    "金垃圾袋": {"instant_gold": 1},
    "好运令牌": {"instant_gold": 2},
    "幸运星": {"basic_item_drops": 1},
    "随便骰子": {"basic_item_drops": 1},
    "狸狸": {"instant_gold": 1},
    "特权装备": {"advanced_item_drops": 1},
}


def _merge(dst: Dict[str, Any], add: Dict[str, Any]) -> None:
    """按语义合并：整型累加、乘区连乘、布尔/字符串后者覆盖。"""
    for key, value in add.items():
        if isinstance(value, bool) or isinstance(value, str):
            dst[key] = value
        elif key.endswith("_mult") and isinstance(value, (int, float)):
            dst[key] = round(float(dst.get(key, 1.0)) * float(value), 4)
        elif isinstance(value, (int, float)):
            dst[key] = dst.get(key, 0) + value
        elif isinstance(value, dict):
            cur = dst.setdefault(key, {})
            if isinstance(cur, dict):
                for k2, v2 in value.items():
                    cur[k2] = cur.get(k2, 1.0) * float(v2)
        elif isinstance(value, list):
            dst.setdefault(key, []).extend(value)


_AFFIX_PRESETS: Dict[str, Dict[str, Any]] = {}
# ---------------------------------------------------------------------------
# 词缀：53 条 BWIKI 真实词缀的显式效果表（无 params 覆盖的条目走此表）
# 数值为「相对强度代理」：敌方增益用 enemy_* 乘区，我方削弱用 team_* < 1 乘区，
# 机制开关（exp_cost_delta / sold_out_chance / craft_fail_chance）由环境侧执行。
# ---------------------------------------------------------------------------
_AFFIX_PRESETS.update({
    "沉重脚步": {"enemy_speed_pct": 8.0},
    "额外打击": {"team_ehp_mult": 0.95},
    "复仇心切": {"enemy_atk_mult": 1.04},
    "一鼓作气": {"enemy_speed_pct": 15.0},
    "霸凌弱者": {"enemy_atk_mult": 1.05},
    "前台熄火": {"team_dps_mult": 0.92},
    "后台熄火": {"team_dps_mult": 0.92},
    "软弱无力": {"team_dps_mult": 0.93},
    "榜样激励": {"team_dps_mult": 0.97},
    "冷冻冬眠": {"team_ehp_mult": 0.97},
    "免死金牌": {"enemy_hp_mult": 1.05},
    "丢失幸运": {"team_dps_mult": 0.95},
    "应激反应": {"enemy_speed_pct": 20.0},
    "忍无可忍": {"enemy_speed_pct": 20.0},
    "正当防卫": {"team_ehp_mult": 0.97},
    "能量逃逸": {"team_dps_mult": 0.95},
    "重症难题": {"team_ehp_mult": 0.92},
    "净化身心": {"enemy_hp_mult": 1.04},
    "同步行动": {"boss_enemy_mult": 1.04},
    "灼热轰炸": {"team_ehp_mult": 0.94},
    "忽快忽慢": {"team_dps_mult": 0.99},
    "坠入陷阱": {"team_dps_mult": 0.94, "team_ehp_mult": 0.96},
    "紧急止血": {"enemy_hp_mult": 1.06},
    "成长的烦恼": {"exp_cost_delta_lv8": 1},
    "变宝为废": {"craft_fail_chance": 0.5},
    # BWIKI 原文：游戏开始时小队生命值减少 20 点（此前误按 -10，已对齐）
    "开局不利": {"initial_hp_delta": -20},
    "区别对待": {"team_dps_mult": 0.98},
    # 客观审计修正：原文为敌方增伤 +3% 且减伤 4%（等效敌方更肉，而非 0.96 削血！）
    "库藏生锈": {"enemy_atk_mult": 1.03, "enemy_hp_mult": 1.08},
    "过热保护": {"team_ehp_mult": 0.97},
    "破而后立": {"enemy_atk_mult": 1.05, "enemy_speed_pct": 10.0},
    "追忆时耗": {"countdown_delta_pct": -0.05},
    "笑面可惩": {"enemy_atk_mult": 1.02},
    "重复熄火": {"team_dps_mult": 0.95},
    "兵临城下": {"enemy_atk_mult": 1.06},
    "恶意狂化": {"enemy_hp_mult": 1.05, "enemy_atk_mult": 1.05, "enemy_speed_pct": 10.0},
    "霸占舞台": {"team_dps_mult": 0.98},
    "供不应求": {"sold_out_chance": 0.10},
})

# 名称带「侵蚀•」等前缀时按核心名归一化
_AFFIX_PREFIXES = ("侵蚀•", "侵蚀·", "狂化•", "狂化·")


def _canonical_affix_name(name: str) -> str:
    clean = str(name or "").strip()
    for prefix in _AFFIX_PREFIXES:
        if clean.startswith(prefix):
            clean = clean[len(prefix):].strip()
    return clean


def _scan_bracket_items(txt: str) -> List[Tuple[str, int]]:
    """扫描「获得 N 个【X】」结构，返回 [(道具名, 数量)]。"""
    out: List[Tuple[str, int]] = []
    for m in _RE_BRACKET.finditer(txt):
        name = m.group(1).strip()
        if not name:
            continue
        head = txt[max(0, m.start() - 6):m.start()]
        digits = re.findall(r"(\d+)", head)
        count = int(digits[-1]) if digits else 1
        out.append((name, max(1, min(9, count))))
    return out


def _apply_special_items(txt: str, eff: Dict[str, Any]) -> None:
    for name, count in _scan_bracket_items(txt):
        fragment = _SPECIAL_ITEMS.get(name)
        if not fragment:
            continue
        scaled = {}
        for key, value in fragment.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                if key.endswith("_mult"):
                    scaled[key] = round(float(value) ** count, 4) if count > 1 else value
                else:
                    scaled[key] = value * count
            else:
                scaled[key] = value
        _merge(eff, scaled)


def parse_modal_effect(title: str, description: str, kind: str = "strategy") -> Dict[str, Any]:
    """解析投资环境 / 投资策略 / 主角光环 / 茶歇 / 奇美拉文本 → 可执行 EffectDelta。"""
    txt = f"{title or ''} {description or ''}"
    eff: Dict[str, Any] = {}
    if not txt.strip():
        return eff

    # 1. 人口上限
    if any(k in txt for k in _RE_POP):
        eff["extra_pop"] = 1

    # 2. 利息上限
    if any(k in txt for k in _RE_INTEREST_CAP):
        eff["interest_cap_delta"] = 2 if re.search(r"(?:\+2|提高2|增加2|2点)", txt) else 1

    # 3. 刷新相关：免费次数 / 刷新费用 / 买经验费用
    m_ref = _RE_FREE_REFRESH.search(txt)
    if m_ref:
        eff["free_refreshes"] = min(8, max(1, int(m_ref.group(1))))
    elif any(k in txt for k in _RE_FREE_REFRESH_FLAT):
        eff["free_refreshes"] = 2
    m_rc = _RE_REFRESH_COST.search(txt)
    if m_rc:
        eff["refresh_cost_delta"] = max(-1, int(m_rc.group(1)) - 2)
    m_ec = _RE_EXP_COST_DOWN.search(txt)
    if m_ec:
        eff["exp_cost_delta"] = -min(2, max(1, int(m_ec.group(1))))
    m_eh = _RE_EXP_COST_HP.search(txt)
    if m_eh:
        eff["exp_cost_hp"] = min(12, max(1, int(m_eh.group(1))))

    # 4. 金币：区分「延迟兑现（进入 N 个节点后）」、「一次性」与「每回合/每节点」；「发放 N 金币的角色」为角色价值不折现
    m_delay = re.search(r"(?:进入|经过)\s*(\d+)\s*个?节点后[^\d]{0,12}?(\d+)\s*金币", txt)
    if m_delay:
        eff["delayed_gold_nodes"] = max(1, int(m_delay.group(1)))
        eff["delayed_gold_amount"] = min(99, max(1, int(m_delay.group(2))))
    else:
        m_g = _RE_GOLD.search(txt)
        if m_g:
            val = int(m_g.group(1))
            if "的角色" in txt[m_g.end():m_g.end() + 4]:
                eff["supply_role_gold"] = val
            elif any(w in txt for w in ("每回合", "每节点", "每场战斗")):
                eff["round_gold_bonus"] = min(4, max(1, val))
            else:
                eff["instant_gold"] = min(18, max(1, val))
        elif "金币" in txt and any(w in txt for w in ("获得", "奖励", "额外")):
            eff["instant_gold"] = 4

    # 5. 经验
    m_exp = _RE_EXP.search(txt)
    if m_exp:
        eff["instant_exp"] = min(16, max(2, int(m_exp.group(1))))
    elif "经验" in txt and "获得" in txt:
        eff["instant_exp"] = 4

    # 6. 生命回复 / 生命上限
    m_hp = _RE_HP_RECOVER.search(txt)
    if m_hp:
        eff["hp_recover"] = min(60, max(1, int(m_hp.group(1))))

    # 7. 星徽（具名 / 随机）/ 装备 / 扳手 / 特殊道具
    for name, count in _scan_bracket_items(txt):
        if name.endswith(("星徽", "星微")):
            bond = name[:-2].strip()
            if bond:
                eff["emblem_bond"] = bond
                if count > 1:
                    eff["random_emblem"] = eff.get("random_emblem", 0) + (count - 1)
    m_emb = _RE_NAMED_EMBLEM.search(txt)
    if m_emb and "emblem_bond" not in eff:
        eff["emblem_bond"] = m_emb.group(1).strip()
    if "随机星徽" in txt or "【星徽】" in txt or "随机星微" in txt or "【星微】" in txt:
        m_re = _RE_RANDOM_EMBLEM.search(txt)
        count = 0
        if m_re:
            count = int(m_re.group(1) or m_re.group(2) or 0)
        eff["random_emblem"] = eff.get("random_emblem", 0) + max(1, min(6, count or 1))
    _apply_special_items(txt, eff)

    if "拆装扳手" in txt:
        eff["wrench_drop"] = 1
    if any(k in txt for k in ("简易装备", "散件", "武装箱", "基础装备")):
        eff["basic_item_drops"] = 2 if ("2个" in txt or "2件" in txt) else 1
    elif "进阶装备" in txt or "成装" in txt:
        eff["advanced_item_drops"] = 1
    elif "战利品" in txt or "掉落" in txt:
        eff["basic_item_drops"] = 1

    m_rt = _RE_REFRESH_TIMES.search(txt)
    if m_rt and "free_refreshes" not in eff:
        eff["free_refreshes"] = min(8, max(1, int(m_rt.group(1))))

    # 8. 星级 / 羁绊计数 / 角色复制（环境侧折算）
    m_star = _RE_STAR_UP.search(txt)
    if m_star:
        eff["unit_star_bonus"] = max(1, min(3, int(m_star.group(1)) - 1)) or 1
    m_bond = _RE_BOND_COUNT.search(txt)
    if m_bond:
        eff["bond_count_bonus"] = max(1, min(4, int(m_bond.group(1))))
    if "获得" in txt and "角色" in txt and "未选择" not in txt and "的角色" not in txt:
        m_hc = re.search(r"获得\s*(?:一个|(\d+)\s*个)?[^。；]{0,12}?角色", txt)
        if m_hc:
            eff["hero_copies"] = min(3, max(1, int(m_hc.group(1) or 1)))

    # 9. 战力双轴（输出 / 生存）；主角光环已在 combat_model.py 给予目标单位独立乘区，不再叠加全队重复乘区
    if kind != "halo":
        scan = txt
        for phrase in _EHP_PHRASES:
            scan = scan.replace(phrase, " ")
        dps_hit = any(k in scan for k in _DPS_WORDS)
        ehp_hit = any(k in txt for k in _EHP_WORDS) or any(p in txt for p in _EHP_PHRASES)
        tier = 1.04
        if dps_hit:
            eff["team_dps_mult"] = tier
        if ehp_hit:
            eff["team_ehp_mult"] = tier

    # 10. 代理兜底：未建模机制给通用战力代理，绝不静默丢弃
    if not eff:
        eff["generic_buff"] = 1.02
        eff["approx"] = True
    return eff


def parse_affix_effect(affix_entry: Dict[str, Any]) -> Dict[str, Any]:
    """解析 BWIKI 53 条真实敌人词缀：显式效果表 + params 数值放大。"""
    name = str(affix_entry.get("name") or "").strip()
    desc = str(affix_entry.get("description") or "")
    params = affix_entry.get("params") if isinstance(affix_entry.get("params"), dict) else {}
    canonical = _canonical_affix_name(name)
    eff: Dict[str, Any] = dict(_AFFIX_PRESETS.get(canonical, {}))

    # 描述兜底（仅当表内未给出）
    if "refresh_cost_delta" not in eff:
        m_rc = _RE_REFRESH_COST.search(desc)
        if m_rc:
            eff["refresh_cost_delta"] = max(0, int(m_rc.group(1)) - 2)
        elif "融资危机" in name:
            eff["refresh_cost_delta"] = 1
            eff["refresh_cost_restore_refreshes"] = 30
    if "hp_loss_mult" not in eff and ("生命刺客" in name or "永久创伤" in name):
        eff["hp_loss_mult"] = 1.25
    if "countdown_delta_pct" not in eff:
        if "决战在即" in name or "时间刺客" in name:
            eff["countdown_delta_pct"] = -0.12
        elif "战个痛快" in name:
            # 客观审计修正：普通战斗倒计时减少 30，仅首领节点增加 20
            eff["combat_countdown_delta_pct"] = -0.15
            eff["boss_countdown_delta_pct"] = 0.10

    # params 数值放大（BWIKI 原始 hp_pct / speed_pct / atk_pct / dmg_pct）
    hp_pct = float(params.get("hp_pct", 0.0) or 0.0)
    spd_pct = float(params.get("speed_pct", 0.0) or 0.0)
    atk_pct = float(params.get("atk_pct", 0.0) or 0.0)
    dmg_pct = float(params.get("dmg_pct", 0.0) or 0.0)
    if hp_pct > 0 or spd_pct > 0 or atk_pct > 0 or dmg_pct > 0:
        combined = round(
            1.0 + (hp_pct / 100.0) * 0.45 + (spd_pct / 100.0) * 0.20 + (atk_pct / 100.0) * 0.28,
            3,
        )
        if "第一位面" in name:
            eff["plane_enemy_mults"] = {1: combined}
        elif "第二位面" in name:
            eff["plane_enemy_mults"] = {2: combined}
        elif "第三位面" in name:
            eff["plane_enemy_mults"] = {3: combined}
        elif "首领" in name or "吸星魔王" in name:
            eff["boss_enemy_mult"] = round(float(eff.get("boss_enemy_mult", 1.0)) * combined, 3)
        elif "随从强化" in name:
            eff["non_boss_enemy_mult"] = round(float(eff.get("non_boss_enemy_mult", 1.0)) * combined, 3)
        else:
            if hp_pct > 0:
                eff["enemy_hp_mult"] = round(1.0 + (hp_pct / 100.0) * 0.50, 3)
            if atk_pct > 0 or dmg_pct > 0:
                threat = atk_pct + dmg_pct
                eff["enemy_atk_mult"] = round(1.0 + (threat / 100.0) * 0.38, 3)
            if spd_pct > 0:
                eff["enemy_speed_pct"] = round(float(eff.get("enemy_speed_pct", 0.0)) + spd_pct, 3)

    if not eff:
        eff["generic_buff"] = 1.02
        eff["approx"] = True
    return eff


def parse_adventure_effect(name: str) -> Dict[str, Any]:
    """奇遇伙伴结构化增益（基于社区高段位实局观察与 BWIKI 描述）。"""
    presets: Dict[str, Dict[str, Any]] = {
        "绯绯狐": {"round_gold_bonus": 1, "team_dps_mult": 1.04},
        "泡泡狼": {"free_refreshes": 2, "team_dps_mult": 1.03, "team_ehp_mult": 1.02},
        "周天鸽": {"interest_cap_delta": 1, "team_ehp_mult": 1.04},
        "不死狼": {"team_ehp_mult": 1.05, "basic_item_drops": 1},
        "姬奇猫": {"instant_gold": 4, "team_dps_mult": 1.03},
        "汪汪丹": {"team_dps_mult": 1.05},
        "三月兔": {"free_refreshes": 2, "instant_exp": 2},
    }
    return dict(presets.get(str(name or "").strip(), {"team_dps_mult": 1.02, "team_ehp_mult": 1.02}))

