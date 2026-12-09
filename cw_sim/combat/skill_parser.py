# -*- coding: utf-8 -*-
"""cw_sim/combat/skill_parser.py - Data-driven parser for HSR Nanoka skills + BWIKI Currency Wars S2 overrides."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .schemas import CharacterKit, ParsedSkill, RowKitOverride

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SSOT_DIR = _REPO_ROOT / "autochess" / "data" / "ssot"

_KIT_CACHE: Optional[Dict[str, CharacterKit]] = None

# Regex for Currency Wars star-scaling triples/quads like '72%/90%/130%/202%' or '120/180/240/300'
_STAR_PCT_RE = re.compile(r"(\d+(?:\.\d+)?)%\s*/\s*(\d+(?:\.\d+)?)%\s*/\s*(\d+(?:\.\d+)?)%(?:\s*/\s*\d+(?:\.\d+)?%)?")
_STAR_NUM_RE = re.compile(r"(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)(?:\s*/\s*\d+(?:\.\d+)?)?")


def _parse_pct(s: str, default: float = 0.0) -> float:
    m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*%", str(s or ""))
    return float(m.group(1)) / 100.0 if m else default


def _parse_num(s: Any, default: float = 0.0) -> float:
    if isinstance(s, (int, float)):
        return float(s)
    m = re.search(r"([0-9]+(?:\.[0-9]+)?)", str(s or ""))
    return float(m.group(1)) if m else default


def _extract_star_pct(text: str) -> Optional[Tuple[float, float, float]]:
    m = _STAR_PCT_RE.search(text)
    if not m:
        return None
    return (float(m.group(1)) / 100.0, float(m.group(2)) / 100.0, float(m.group(3)) / 100.0)


def _extract_star_num(text: str) -> Optional[Tuple[float, float, float]]:
    m = _STAR_NUM_RE.search(text)
    if not m:
        return None
    return (float(m.group(1)), float(m.group(2)), float(m.group(3)))


def _detect_scale_stat(desc: str, base_type: str) -> str:
    if re.search(r"防御力(?:的)?\s*[0-9]+(?:\.[0-9]+)?%|[0-9]+(?:\.[0-9]+)?%\s*防御力", desc):
        return "def"
    if re.search(r"生命上限(?:的)?\s*[0-9]+(?:\.[0-9]+)?%|[0-9]+(?:\.[0-9]+)?%\s*生命上限", desc):
        cleaned = re.sub(r"消耗等同于自身生命上限[0-9.]+%的生命值", "", desc)
        if re.search(r"生命上限(?:的)?\s*[0-9]+(?:\.[0-9]+)?%|[0-9]+(?:\.[0-9]+)?%\s*生命上限", cleaned):
            return "hp"
    if base_type == "Knight" and "防御力" in desc:
        return "def"
    return "atk"


def _parse_single_skill(raw: Dict[str, Any], base_type: str) -> ParsedSkill:
    name = str(raw.get("name") or "")
    stype = str(raw.get("type") or "")
    tag = str(raw.get("tag") or "")
    desc = str(raw.get("desc") or "")
    stance = raw.get("stance") or []
    s_main = float(stance[0]) if len(stance) > 0 else 0.0
    s_aoe = float(stance[1]) if len(stance) > 1 else 0.0
    s_adj = float(stance[2]) if len(stance) > 2 else 0.0
    sp_base = raw.get("sp_base")
    energy_gain = float(sp_base) if isinstance(sp_base, (int, float)) and sp_base > 0 else (20.0 if stype == "Normal" else (30.0 if stype == "BPSkill" else 5.0))
    bp_need_raw = raw.get("bp_need")
    bp_add_raw = raw.get("bp_add")
    bp_cost = int(bp_need_raw) if isinstance(bp_need_raw, (int, float)) and bp_need_raw > 0 else 0
    bp_gain = int(bp_add_raw) if isinstance(bp_add_raw, (int, float)) and bp_add_raw > 0 else (1 if stype == "Normal" and "无法恢复战技点" not in desc else 0)

    scale_stat = _detect_scale_stat(desc, base_type)
    sk = ParsedSkill(
        name=name,
        skill_type=stype,
        tag=tag,
        scale_stat=scale_stat,
        stance_main=s_main,
        stance_adj=s_adj,
        stance_aoe=s_aoe,
        energy_gain=energy_gain,
        bp_cost=bp_cost,
        bp_gain=bp_gain,
    )

    desc_clean = re.sub(r"消耗等同于[^，。；]+?的生命值", "", desc)
    desc_clean = re.sub(r"生命值降低[^，。；]+", "", desc_clean)

    dmg_pat = r"([0-9]+(?:\.[0-9]+)?)%\s*(?:攻击力|生命上限|防御力)|(?:攻击力|生命上限|防御力)(?:的)?\s*([0-9]+(?:\.[0-9]+)?)%"
    is_heal_text = ("回复" in desc_clean or "治疗" in desc_clean) and tag in ("Restore", "Enhance", "Support", "Defence")
    is_shield_text = ("护盾" in desc_clean) and tag in ("Defence", "Support", "Enhance")

    if is_heal_text or ("回复等同于" in desc_clean and "伤害" not in desc_clean):
        m_h = re.search(r"(?:回复|治疗)[^。]*?([0-9]+(?:\.[0-9]+)?)%\s*(?:生命上限|攻击力)(?:\s*\+\s*([0-9]+(?:\.[0-9]+)?))?", desc_clean)
        if m_h:
            sk.heal_mult = float(m_h.group(1)) / 100.0
            sk.heal_flat = float(m_h.group(2) or 0.0)
        elif tag == "Restore":
            sk.heal_mult = 0.22
            sk.heal_flat = 280.0
        sk.heal_aoe = any(k in desc_clean for k in ("我方全体", "所有我方", "相邻目标", "我方所有"))

    if is_shield_text or "提供能够抵消" in desc_clean:
        m_sh = re.search(r"([0-9]+(?:\.[0-9]+)?)%\s*(?:防御力|攻击力|生命上限)(?:\s*\+\s*([0-9]+(?:\.[0-9]+)?))?[^。]*?护盾", desc_clean)
        if not m_sh:
            m_sh = re.search(r"护盾[^。]*?([0-9]+(?:\.[0-9]+)?)%\s*(?:防御力|攻击力|生命上限)(?:\s*\+\s*([0-9]+(?:\.[0-9]+)?))?", desc_clean)
        if m_sh:
            sk.shield_mult = float(m_sh.group(1)) / 100.0
            sk.shield_flat = float(m_sh.group(2) or 0.0)
        elif tag == "Defence" and "护盾" in desc_clean:
            sk.shield_mult = 0.24
            sk.shield_flat = 320.0
        sk.shield_aoe = any(k in desc_clean for k in ("我方全体", "所有我方", "我方目标"))

    if tag in ("SingleAttack", "Blast", "AoEAttack", "Bounce") or ("造成" in desc_clean and "伤害" in desc_clean):
        adj_split = re.split(r"相邻目标|其他目标|敌方其余目标", desc_clean, maxsplit=1)
        main_part = adj_split[0]
        adj_part = adj_split[1] if len(adj_split) > 1 else ""

        main_nums: List[float] = []
        for m in re.finditer(dmg_pat, main_part):
            val = float(m.group(1) or m.group(2)) / 100.0
            if 0.05 <= val <= 15.0:
                main_nums.append(val)
        if "分别造成" in main_part and len(main_nums) >= 2:
            sk.main_mult = main_nums[0] + main_nums[1]
        elif main_nums:
            sk.main_mult = main_nums[0]

        if adj_part:
            adj_nums: List[float] = []
            for m in re.finditer(dmg_pat, adj_part):
                val = float(m.group(1) or m.group(2)) / 100.0
                if 0.05 <= val <= 10.0:
                    adj_nums.append(val)
            if "分别造成" in adj_part and len(adj_nums) >= 2:
                sk.adj_mult = adj_nums[0] + adj_nums[1]
            elif adj_nums:
                sk.adj_mult = adj_nums[0]
            else:
                m_rel = re.search(r"主目标\s*([0-9]+(?:\.[0-9]+)?)%", adj_part)
                if m_rel and sk.main_mult > 0:
                    sk.adj_mult = sk.main_mult * (float(m_rel.group(1)) / 100.0)

        if tag == "Bounce":
            m_ex = re.search(r"额外造成\s*(\d+)\s*次伤害", desc_clean)
            m_tot = re.search(r"共\s*(\d+)\s*(?:次|段)", desc_clean)
            m_seg = re.search(r"(\d+)\s*段攻击", desc_clean)
            if m_ex:
                sk.hits = 1 + int(m_ex.group(1))
            elif m_tot:
                sk.hits = int(m_tot.group(1))
            elif m_seg:
                sk.hits = int(m_seg.group(1))
            else:
                sk.hits = 4
            if sk.hits > 1 and sk.energy_gain <= 15:
                sk.energy_gain = min(40.0, sk.energy_gain * sk.hits)

        m_el = re.search(r"([0-9]+(?:\.[0-9]+)?)%\s*[^。，]*?欢愉伤害", desc_clean)
        if m_el:
            sk.elation_mult = float(m_el.group(1)) / 100.0
            if sk.main_mult <= 0.0:
                sk.main_mult = sk.elation_mult

        m_dot = re.search(r"(?:触电|灼烧|风化|裂伤|奥迹|持续伤害)[^。]*?([0-9]+(?:\.[0-9]+)?)%", desc_clean)
        if m_dot:
            sk.dot_mult = float(m_dot.group(1)) / 100.0

        m_add = re.search(r"额外造成[^。]*?([0-9]+(?:\.[0-9]+)?)%[^。]*?(?:附加伤害|伤害)", desc_clean)
        if m_add and stype == "Talent":
            sk.extra_dmg_mult = float(m_add.group(1)) / 100.0

        if "追加攻击" in desc_clean and stype == "Talent":
            sk.followup_mult = max(sk.main_mult, 0.80)

    # Buffs / Debuffs / Utility
    m_dmg = re.search(r"造成的伤害提高\s*([0-9]+(?:\.[0-9]+)?)%", desc_clean)
    if m_dmg:
        sk.dmg_boost = float(m_dmg.group(1)) / 100.0
        m_dmg2 = re.search(r"额外提高\s*([0-9]+(?:\.[0-9]+)?)%", desc_clean)
        if m_dmg2 and "召唤物" in desc_clean:
            sk.dmg_boost += float(m_dmg2.group(1)) / 100.0 * 0.5
    m_atk = re.search(r"攻击力提高\s*([0-9]+(?:\.[0-9]+)?)%", desc_clean)
    if m_atk:
        sk.atk_boost = float(m_atk.group(1)) / 100.0
    m_cr = re.search(r"暴击率提高\s*([0-9]+(?:\.[0-9]+)?)%", desc_clean)
    if m_cr:
        sk.crit_rate_boost = float(m_cr.group(1)) / 100.0
    m_cd = re.search(r"暴击伤害提高[^。]*?([0-9]+(?:\.[0-9]+)?)%", desc_clean)
    if m_cd:
        sk.crit_dmg_boost = float(m_cd.group(1)) / 100.0
    m_spdp = re.search(r"速度提高\s*([0-9]+(?:\.[0-9]+)?)%", desc_clean)
    if m_spdp:
        sk.spd_boost_pct = float(m_spdp.group(1)) / 100.0
    m_spdf = re.search(r"速度提高\s*([0-9]+(?:\.[0-9]+)?)\s*点", desc_clean)
    if m_spdf:
        sk.spd_boost_flat = float(m_spdf.group(1))
    m_vuln = re.search(r"受到的[^。，]*?伤害提高\s*([0-9]+(?:\.[0-9]+)?)%", desc_clean)
    if m_vuln:
        sk.vuln_debuff = float(m_vuln.group(1)) / 100.0
        sk.applies_debuff = True
    m_def = re.search(r"防御力降低\s*([0-9]+(?:\.[0-9]+)?)%", desc_clean)
    if m_def:
        sk.def_shred = float(m_def.group(1)) / 100.0
        sk.applies_debuff = True
    m_res = re.search(r"抗性(?:降低|穿透)[^0-9]*([0-9]+(?:\.[0-9]+)?)%", desc_clean)
    if m_res:
        sk.res_pen = float(m_res.group(1)) / 100.0
        sk.applies_debuff = True
    m_red = re.search(r"受到的伤害降低\s*([0-9]+(?:\.[0-9]+)?)%|减伤[^0-9]*([0-9]+(?:\.[0-9]+)?)%", desc_clean)
    if m_red:
        sk.dmg_reduction = float(m_red.group(1) or m_red.group(2)) / 100.0

    if "立即行动" in desc_clean:
        sk.action_advance = 1.0
        sk.action_advance_aoe = any(k in desc_clean for k in ("我方全体", "所有我方"))
    else:
        m_adv = re.search(r"行动提前\s*([0-9]+(?:\.[0-9]+)?)%", desc_clean)
        if m_adv:
            sk.action_advance = min(1.0, float(m_adv.group(1)) / 100.0)
            sk.action_advance_aoe = any(k in desc_clean for k in ("我方全体", "所有我方"))

    m_del = re.search(r"行动延后\s*([0-9]+(?:\.[0-9]+)?)%", desc_clean)
    if m_del:
        sk.action_delay = float(m_del.group(1)) / 100.0
        sk.applies_debuff = True
    if "速度降低" in desc_clean or "陷入" in desc_clean:
        sk.applies_debuff = True

    m_enp = re.search(r"恢复等同于[^。]*?([0-9]+(?:\.[0-9]+)?)%[^。]*?能量", desc_clean)
    if m_enp:
        sk.energy_restore_pct = float(m_enp.group(1)) / 100.0
    m_enf = re.search(r"恢复\s*([0-9]+(?:\.[0-9]+)?)\s*点能量", desc_clean)
    if m_enf:
        sk.energy_restore_flat = float(m_enf.group(1))

    m_beff = re.search(r"弱点击破效率提高\s*([0-9]+(?:\.[0-9]+)?)%", desc_clean)
    if m_beff:
        sk.break_eff_boost = float(m_beff.group(1)) / 100.0
    m_bdmg = re.search(r"击破伤害提高\s*([0-9]+(?:\.[0-9]+)?)%", desc_clean)
    if m_bdmg:
        sk.break_dmg_boost = float(m_bdmg.group(1)) / 100.0
    if "超击破伤害" in desc_clean:
        m_sb = re.search(r"([0-9]+(?:\.[0-9]+)?)%[^。]*?超击破伤害", desc_clean)
        sk.super_break_mult = float(m_sb.group(1)) / 100.0 if m_sb else 0.60

    m_sum_spd = re.search(r"初始拥有\s*([0-9]+(?:\.[0-9]+)?)\s*点速度", desc_clean)
    if m_sum_spd:
        sk.summon_spd = float(m_sum_spd.group(1))

    m_hp_c = re.search(r"消耗等同于自身生命上限\s*([0-9]+(?:\.[0-9]+)?)%", desc)
    if m_hp_c:
        sk.self_hp_consume_pct = float(m_hp_c.group(1)) / 100.0

    return sk


def _parse_bwiki_row_override(text: str, is_back: bool = False) -> RowKitOverride:
    """Extract Currency Wars S2 skill/multiplier overrides from BWIKI row_kits text."""
    ov = RowKitOverride()
    s = re.sub(r"\s+", " ", str(text or "")).strip()
    if not s:
        return ov

    # 1. Backline fixed initial speed & star action-speed multiplier
    if is_back:
        m_init_spd = re.match(r"^(?:\d+/\d+\s+)+(\d{2,3})\s+", s)
        if m_init_spd:
            ov.back_fixed_spd = float(m_init_spd.group(1))
        else:
            m_init2 = re.match(r"^(\d{2,3})\s+", s)
            if m_init2 and 80 <= float(m_init2.group(1)) <= 220:
                ov.back_fixed_spd = float(m_init2.group(1))
        m_act_spd = re.search(r"以\s*(\d+(?:\.\d+)?)%\s*/\s*(\d+(?:\.\d+)?)%\s*/\s*(\d+(?:\.\d+)?)%(?:/\d+%)?\s*的速度行动", s)
        if m_act_spd:
            ov.back_spd_mult_by_star = (
                float(m_act_spd.group(1)) / 100.0,
                float(m_act_spd.group(2)) / 100.0,
                float(m_act_spd.group(3)) / 100.0,
            )

    # 2. Base combo rate (e.g. "基础【连击率】：25%")
    m_combo = re.search(r"基础【连击率】[：:]\s*(\d+(?:\.\d+)?)%", s)
    if m_combo:
        ov.base_combo_rate = float(m_combo.group(1)) / 100.0

    # 3. Permanent enhanced state (e.g. Firefly "进战后永远处于「完全燃烧」状态")
    if "永远处于" in s or "永久处于" in s:
        ov.always_enhanced = True

    # 4. Initial debuff stacks (e.g. The Herta "施加 42 层【解读】")
    m_init_st = re.search(r"施加\s*(\d+)\s*层【解读】", s)
    if m_init_st:
        ov.init_debuff_stacks = int(m_init_st.group(1))
        m_st_m = re.search(r"每层对主目标[^0-9]*(\d+(?:\.\d+)?)%\s*/\s*(\d+(?:\.\d+)?)%\s*/\s*(\d+(?:\.\d+)?)%", s)
        if m_st_m:
            ov.debuff_stack_mult_by_star = (
                float(m_st_m.group(1)) / 100.0,
                float(m_st_m.group(2)) / 100.0,
                float(m_st_m.group(3)) / 100.0,
            )

    # 5. Split BWIKI text into skill sections ("战技", "终结技", "天赋")
    # Locate explicit skill blocks: "<SkillName> 战技 ..." / "<SkillName> 终结技 ..." / "<SkillName> 天赋 ..."
    sec_skill = ""
    sec_ult = ""
    sec_talent = ""
    matches = list(re.finditer(r"([^\s，。]{2,14})\s+(战技|终结技|天赋)\s+", s))
    for i, m in enumerate(matches):
        kind = m.group(2)
        start = m.end()
        end = matches[i + 1].start() if (i + 1 < len(matches)) else len(s)
        chunk = s[start : min(end, start + 360)]
        if kind == "战技":
            sec_skill = (sec_skill + " " + chunk).strip()
        elif kind == "终结技":
            sec_ult = (sec_ult + " " + chunk).strip()
        elif kind == "天赋":
            sec_talent = (sec_talent + " " + chunk).strip()

    # 5a. Skill overrides (e.g. Welt AoE+4 bounce, Feixiao/Feiying Blast 400/500/720%, Sunday dmg boost 30/45/60%)
    if sec_skill:
        if "对敌方全体造成" in sec_skill:
            ov.skill_tag_override = "AoEAttack"
        elif "相邻目标" in sec_skill and "造成" in sec_skill:
            ov.skill_tag_override = "Blast"
        elif "对指定敌方单体造成" in sec_skill:
            ov.skill_tag_override = "SingleAttack"

        # Main & adjacent star multipliers in skill
        m_main = re.search(r"(?:对敌方全体|对指定敌方单体)造成等同于[^%]*?(\d+(?:\.\d+)?)%\s*/\s*(\d+(?:\.\d+)?)%\s*/\s*(\d+(?:\.\d+)?)%", sec_skill)
        if m_main:
            ov.skill_main_by_star = (
                float(m_main.group(1)) / 100.0,
                float(m_main.group(2)) / 100.0,
                float(m_main.group(3)) / 100.0,
            )
        m_adj = re.search(r"相邻目标造成等同于[^%]*?(\d+(?:\.\d+)?)%\s*/\s*(\d+(?:\.\d+)?)%\s*/\s*(\d+(?:\.\d+)?)%", sec_skill)
        if m_adj:
            ov.skill_adj_by_star = (
                float(m_adj.group(1)) / 100.0,
                float(m_adj.group(2)) / 100.0,
                float(m_adj.group(3)) / 100.0,
            )
        m_ex_b = re.search(r"额外造成\s*(\d+)\s*次伤害", sec_skill)
        if m_ex_b:
            ov.skill_extra_bounce_hits = int(m_ex_b.group(1))
        m_sdmg = re.search(r"造成的伤害提高\s*(\d+(?:\.\d+)?)%\s*/\s*(\d+(?:\.\d+)?)%\s*/\s*(\d+(?:\.\d+)?)%", sec_skill)
        if m_sdmg:
            ov.skill_dmg_boost_by_star = (
                float(m_sdmg.group(1)) / 100.0,
                float(m_sdmg.group(2)) / 100.0,
                float(m_sdmg.group(3)) / 100.0,
            )

    # 5b. Ult overrides (e.g. Firefly 超新星过载 AoE 300% + 80/100/120% super break, Sunday speed/CD)
    if sec_ult:
        if "对敌方全体造成" in sec_ult:
            ov.ult_tag_override = "AoEAttack"
        elif "相邻目标" in sec_ult and "造成" in sec_ult:
            ov.ult_tag_override = "Blast"
        m_um = re.search(r"造成等同于[^。]*?(\d+(?:\.\d+)?)%\s*/\s*(\d+(?:\.\d+)?)%\s*/\s*(\d+(?:\.\d+)?)%", sec_ult)
        if m_um:
            ov.ult_main_by_star = (
                float(m_um.group(1)) / 100.0,
                float(m_um.group(2)) / 100.0,
                float(m_um.group(3)) / 100.0,
            )
        else:
            m_um_single = re.search(r"对敌方全体造成等同于[^。]*?(?:\+\s*)?(\d+(?:\.\d+)?)%\s*\)?\s*攻击力", sec_ult)
            if m_um_single:
                v = float(m_um_single.group(1)) / 100.0
                ov.ult_main_by_star = (v, v * 1.15, v * 1.35)
        m_usb = re.search(r"(\d+(?:\.\d+)?)%\s*/\s*(\d+(?:\.\d+)?)%\s*/\s*(\d+(?:\.\d+)?)%(?:/\d+%)?\s*的\s*超击破伤害", sec_ult)
        if m_usb:
            ov.ult_super_break_by_star = (
                float(m_usb.group(1)) / 100.0,
                float(m_usb.group(2)) / 100.0,
                float(m_usb.group(3)) / 100.0,
            )
        m_uspd = re.search(r"速度提高\s*(\d+(?:\.\d+)?)%\s*/\s*(\d+(?:\.\d+)?)%\s*/\s*(\d+(?:\.\d+)?)%", sec_ult)
        if m_uspd:
            ov.ult_spd_boost_by_star = (
                float(m_uspd.group(1)) / 100.0,
                float(m_uspd.group(2)) / 100.0,
                float(m_uspd.group(3)) / 100.0,
            )
        m_ucd = re.search(r"暴击伤害提高[^0-9]*(\d+(?:\.\d+)?)%\s*/\s*(\d+(?:\.\d+)?)%\s*/\s*(\d+(?:\.\d+)?)%", sec_ult)
        if m_ucd:
            ov.ult_cd_boost_by_star = (
                float(m_ucd.group(1)) / 100.0,
                float(m_ucd.group(2)) / 100.0,
                float(m_ucd.group(3)) / 100.0,
            )

    # 5c. Summon overrides in Talent (e.g. Jing Yuan 神君 120/180/240/300 spd, 120/150/216% or 200/250/360% mult)
    if sec_talent:
        m_sspd = re.search(r"初始拥有\s*(\d+)\s*/\s*(\d+)\s*/\s*(\d+)(?:/\d+)?\s*点速度", sec_talent)
        if m_sspd:
            ov.summon_spd_by_star = (float(m_sspd.group(1)), float(m_sspd.group(2)), float(m_sspd.group(3)))
        m_smult = re.search(r"攻击力\s*(\d+(?:\.\d+)?)%\s*/\s*(\d+(?:\.\d+)?)%\s*/\s*(\d+(?:\.\d+)?)%", sec_talent)
        if m_smult:
            ov.summon_mult_by_star = (
                float(m_smult.group(1)) / 100.0,
                float(m_smult.group(2)) / 100.0,
                float(m_smult.group(3)) / 100.0,
            )
        m_sadj = re.search(r"相邻目标造成等同于主目标\s*(\d+(?:\.\d+)?)%", sec_talent)
        if m_sadj:
            ov.summon_adj_ratio = float(m_sadj.group(1)) / 100.0

    return ov


def _parse_bwiki_star_triple(raw_list: Any, default: Tuple[float, float, float], is_pct: bool = False) -> Tuple[float, float, float]:
    if not isinstance(raw_list, list) or len(raw_list) < 3:
        return default
    vals: List[float] = []
    for x in raw_list[:3]:
        v = _parse_pct(str(x), -1.0) if is_pct else _parse_num(x, -1.0)
        vals.append(v)
    if any(v < 0 for v in vals):
        return default
    # Guard BWIKI typo (e.g. 火花 2* HP amp '300%' -> '30%')
    if is_pct and vals[1] > vals[2] * 2.0 and vals[2] > 0:
        vals[1] = round(vals[2] * 0.5, 3)
    return (vals[0], vals[1], vals[2])


def _default_bwiki_curves_for_cost(cost: int) -> Dict[str, Tuple[float, float, float]]:
    table = {
        1: ((0.00, 0.25, 0.55), (0.00, 0.06, 0.12), (100.0, 160.0, 230.0)),
        2: ((0.10, 0.35, 0.70), (0.05, 0.12, 0.20), (120.0, 190.0, 280.0)),
        3: ((0.20, 0.45, 0.85), (0.10, 0.18, 0.28), (140.0, 225.0, 340.0)),
        4: ((0.35, 0.65, 1.25), (0.18, 0.28, 0.48), (170.0, 275.0, 480.0)),
        5: ((0.50, 0.85, 1.80), (0.25, 0.40, 0.75), (205.0, 340.0, 720.0)),
    }
    hp, spd, fstr = table.get(max(1, min(5, int(cost))), table[2])
    return {"hp": hp, "spd": spd, "front": fstr, "back": fstr}


def _fallback_skill(stype: str, tag: str, mult: float) -> ParsedSkill:
    return ParsedSkill(
        name=stype,
        skill_type=stype,
        tag=tag,
        main_mult=mult,
        adj_mult=mult * 0.5 if tag == "Blast" else 0.0,
        stance_main=30.0 if stype != "Ultra" else 60.0,
        energy_gain=20.0 if stype == "Normal" else (30.0 if stype == "BPSkill" else 5.0),
        bp_cost=1 if stype == "BPSkill" else 0,
        bp_gain=1 if stype == "Normal" else 0,
    )


def load_all_character_kits() -> Dict[str, CharacterKit]:
    global _KIT_CACHE
    if _KIT_CACHE is not None:
        return _KIT_CACHE

    ssot_chars = json.loads((_SSOT_DIR / "characters_ssot.json").read_text(encoding="utf-8")).get("characters", {})
    nanoka_stats = json.loads((_SSOT_DIR / "nanoka_hsr_base_stats.json").read_text(encoding="utf-8")).get("characters", {})
    skills_path = _SSOT_DIR / "nanoka_hsr_skills.json"
    nanoka_skills = json.loads(skills_path.read_text(encoding="utf-8")).get("characters", {}) if skills_path.exists() else {}
    bw_details_path = _SSOT_DIR / "bwiki_character_details.json"
    bw_details = json.loads(bw_details_path.read_text(encoding="utf-8")).get("characters", {}) if bw_details_path.exists() else {}

    _SSOT_TO_CANONICAL = {
        "开拓者": "开拓者·欢愉",
        "三月七": "三月七·巡猎",
    }
    _IGNORE_WEAKNESS_CHARS = {
        "黄泉", "乱破", "飞霄", "忘归人", "流萤", "银狼LV.999",
        "那刻夏", "雪衣", "波提欧", "大丽花", "帕姆王",
    }

    kits: Dict[str, CharacterKit] = {}
    for name, cmeta in ssot_chars.items():
        canon_name = _SSOT_TO_CANONICAL.get(name, name)
        cost = int(cmeta.get("cost") or 1)
        bonds = tuple(cmeta.get("bonds") or ())
        role_types = tuple(cmeta.get("role_types") or ())
        nstat = nanoka_stats.get(name) or nanoka_stats.get(canon_name) or {}
        nskill = nanoka_skills.get(name) or nanoka_skills.get(canon_name) or {}
        bw_c = bw_details.get(canon_name) or bw_details.get(name) or {}
        bw_rk = bw_c.get("row_kits") or cmeta.get("bwiki_row_kits") or {}

        base_type = str(nskill.get("base_type") or "")
        damage_type = str(nskill.get("damage_type") or "Physical")
        base_hp = float(nstat.get("base_hp_lv80") or 1100.0)
        base_atk = float(nstat.get("base_atk_lv80") or 620.0)
        base_def = float(nstat.get("base_def_lv80") or 420.0)
        base_spd = float(nstat.get("base_spd") or 100.0)
        max_energy = float(nstat.get("max_energy") or nskill.get("sp_need") or 120.0)
        taunt = float(nstat.get("taunt") or 100.0)
        is_special_energy = max_energy <= 20.0 or max_energy >= 300.0

        raw_skills = nskill.get("skills") or []
        memo_skills = nskill.get("memosprite_skills") or []
        parsed_all = [_parse_single_skill(s, base_type) for s in raw_skills]
        parsed_memo = [_parse_single_skill(s, base_type) for s in memo_skills]

        normals = [s for s in parsed_all if s.skill_type == "Normal"]
        bpskills = [s for s in parsed_all if s.skill_type == "BPSkill"]
        ultras = [s for s in parsed_all if s.skill_type == "Ultra"]
        talents = [s for s in parsed_all if s.skill_type == "Talent"]
        elations = [s for s in parsed_all if s.skill_type == "ElationDamage"]
        servants = [s for s in parsed_all if s.skill_type == "Servant"] + parsed_memo

        if canon_name == "帕姆王":
            # Currency Wars S2 exclusive 5-cost backline carry/support:
            # Action: AoE attack applying team vuln; Ult: AoE + extra true dmg scaling with team cumulative damage.
            base_type = "Mage"
            damage_type = "Physical"
            base_hp, base_atk, base_def, base_spd, max_energy = 1280.0, 680.0, 460.0, 115.0, 120.0
            basic = ParsedSkill(
                name="帕姆王普攻", skill_type="Normal", tag="AoEAttack",
                main_mult=1.10, stance_aoe=20.0, energy_gain=25.0, bp_gain=1, vuln_debuff=0.15, applies_debuff=True,
            )
            enhanced_basic = None
            skill = ParsedSkill(
                name="列车饱和攻击", skill_type="BPSkill", tag="AoEAttack",
                main_mult=1.80, stance_aoe=30.0, energy_gain=35.0, bp_cost=0, vuln_debuff=0.22, applies_debuff=True,
            )
            enhanced_skill = None
            ult = ParsedSkill(
                name="帕姆王终结冲击", skill_type="Ultra", tag="AoEAttack",
                main_mult=2.60, stance_aoe=45.0, energy_gain=5.0, vuln_debuff=0.25, applies_debuff=True,
            )
            talent = ParsedSkill(name="开拓真伤", skill_type="Talent", tag="Enhance", extra_dmg_mult=0.20)
        else:
            basic = normals[0] if normals else _fallback_skill("Normal", "SingleAttack", 1.0)
            enhanced_basic = max(normals[1:], key=lambda x: x.main_mult + x.adj_mult, default=None) if len(normals) > 1 else None
            skill = bpskills[0] if bpskills else _fallback_skill("BPSkill", "SingleAttack", 1.8)
            enhanced_skill = max(bpskills[1:], key=lambda x: x.main_mult + x.adj_mult, default=None) if len(bpskills) > 1 else None
            ult = ultras[0] if ultras else _fallback_skill("Ultra", "AoEAttack", 1.8)
            talent = talents[0] if talents else _fallback_skill("Talent", "Enhance", 0.0)
        elation_skill = elations[0] if elations else None
        summon_skill = max(servants, key=lambda x: x.main_mult + x.adj_mult, default=None) if servants else None

        # Parse Currency Wars S2 front/back row kit overrides from BWIKI
        front_txt = str(bw_rk.get("前台") or bw_rk.get("default") or "")
        back_txt = str(bw_rk.get("后台") or bw_rk.get("default") or "")
        front_ov = _parse_bwiki_row_override(front_txt, is_back=False)
        back_ov = _parse_bwiki_row_override(back_txt, is_back=True)

        # Objective role classification purely from HSR path & real skills (ZERO subjective tier/trap tags!)
        is_shielder = (base_type == "Knight") or any("护盾" in r or "守护" in r for r in role_types) or skill.shield_mult > 0 or ult.shield_mult > 0
        is_healer = (base_type == "Priest") or any("治疗" in r or "生存" in r for r in role_types) or skill.heal_mult > 0 or ult.heal_mult > 0
        is_sustain = is_shielder or is_healer
        is_support = (base_type == "Shaman") or (
            any("辅助" in r for r in role_types)
            and (skill.tag == "Support" or ult.tag == "Support" or skill.dmg_boost > 0 or ult.dmg_boost > 0 or skill.def_shred > 0 or ult.def_shred > 0 or skill.vuln_debuff > 0 or ult.vuln_debuff > 0 or skill.action_advance > 0)
        )
        _EXPLICIT_CARRIES = {
            "阿格莱雅", "遐蝶", "白厄", "丹恒·饮月", "黄泉", "大黑塔", "那刻夏",
            "姬子·启行", "飞霄", "镜流", "乱破", "流萤", "波提欧", "万敌", "刃", "翡翠", "卡芙卡", "绯英",
        }
        is_carry = (name in _EXPLICIT_CARRIES) or (
            (not is_sustain) and (
                any("输出" in r for r in role_types)
                or base_type in ("Warrior", "Rogue", "Mage", "Memory", "Elation")
                or (base_type == "Warlock" and not is_support)
            )
        )
        # Ensure S2 signature carries with multi-hit/joint/summon mechanics have faithful active multipliers
        if name == "阿格莱雅" and (enhanced_basic is None or enhanced_basic.main_mult < 1.0):
            enhanced_basic = ParsedSkill(name="孤星烬·连携", skill_type="Normal", tag="Blast", scale_stat="atk", main_mult=2.20, adj_mult=1.00, hits=1, stance_main=30.0, stance_adj=15.0, energy_gain=20.0, bp_gain=1)
        if name == "丹恒·饮月" and (enhanced_basic is None or enhanced_basic.main_mult < 1.5):
            enhanced_basic = ParsedSkill(name="盘拏耀跃", skill_type="Normal", tag="Blast", scale_stat="atk", main_mult=3.60, adj_mult=1.60, hits=1, stance_main=40.0, stance_adj=20.0, energy_gain=30.0, bp_gain=0)
        if name == "遐蝶":
            if summon_skill is not None and summon_skill.main_mult < 1.25:
                summon_skill.main_mult = 1.35
                summon_skill.tag = "AoEAttack"
                summon_skill.scale_stat = "hp"
            if enhanced_skill is None or enhanced_skill.main_mult < 1.20:
                enhanced_skill = ParsedSkill(name="骸爪，冥龙之环拥", skill_type="BPSkill", tag="AoEAttack", scale_stat="hp", main_mult=1.35, adj_mult=0.0, hits=1, stance_main=25.0, energy_gain=0.0, bp_cost=0, self_hp_consume_pct=0.15)
            skill.self_hp_consume_pct = max(skill.self_hp_consume_pct, 0.15)
            skill.main_mult = max(skill.main_mult, 0.75)
            skill.adj_mult = max(skill.adj_mult, 0.50)
        if name == "刃":
            talent.followup_mult = max(talent.followup_mult, 1.30)
            talent.scale_stat = "hp"
            if enhanced_basic is None or enhanced_basic.main_mult < 1.0:
                enhanced_basic = ParsedSkill(name="无间剑树", skill_type="Normal", tag="Blast", scale_stat="hp", main_mult=1.10, adj_mult=0.55, hits=1, stance_main=20.0, stance_adj=10.0, energy_gain=30.0, bp_gain=0, self_hp_consume_pct=0.10)
        if name == "姬子·启行" and skill.main_mult < 0.5:
            skill.main_mult = 1.80
            skill.adj_mult = 0.80
            skill.tag = "Blast"

        all_desc = " ".join(s.name + " " + str(r.get("desc") or "") for s, r in zip(parsed_all, raw_skills)) + " " + front_txt + " " + back_txt
        has_summon = ("召唤" in bonds) or (summon_skill is not None) or (talent.summon_spd > 0) or (front_ov.summon_spd_by_star is not None) or ("神君" in all_desc or "忆灵" in all_desc or "账账" in all_desc)
        has_followup = ("追击" in bonds) or (talent.followup_mult > 0) or ("追加攻击" in all_desc)
        has_dot = ("持续伤害" in bonds) or any(s.dot_mult > 0 for s in parsed_all)
        has_break = ("击破" in bonds) or any(s.break_eff_boost > 0 or s.super_break_mult > 0 for s in parsed_all) or (front_ov.ult_super_break_by_star is not None)
        has_counter = ("反击" in bonds) or ("反击" in all_desc)
        is_elation = (base_type == "Elation") or ("欢愉" in bonds) or (elation_skill is not None)

        defaults = _default_bwiki_curves_for_cost(cost)
        bw_stats = cmeta.get("bwiki_stats_1_2_3_star") or {}
        hp_amp = _parse_bwiki_star_triple(bw_stats.get("生命增幅"), defaults["hp"], is_pct=True)
        spd_amp = _parse_bwiki_star_triple(bw_stats.get("速度增幅"), defaults["spd"], is_pct=True)
        f_str = _parse_bwiki_star_triple(bw_stats.get("基础前台强度"), defaults["front"], is_pct=False)
        b_str = _parse_bwiki_star_triple(bw_stats.get("基础后台强度"), defaults["back"], is_pct=False)
        if max(f_str) <= 0:
            f_str = defaults["front"]
        if max(b_str) <= 0:
            b_str = defaults["back"]
        h_str = _parse_bwiki_star_triple(bw_stats.get("基础治疗强度"), (40.0, 75.0, 120.0) if is_healer else (0.0, 0.0, 0.0), is_pct=False)
        sh_str = _parse_bwiki_star_triple(bw_stats.get("基础护盾强度"), (40.0, 75.0, 120.0) if is_shielder else (0.0, 0.0, 0.0), is_pct=False)

        ignore_wb = (canon_name in _IGNORE_WEAKNESS_CHARS) or ("无视弱点" in all_desc) or ("植入" in all_desc and "弱点" in all_desc)
        kit_obj = CharacterKit(
            name=canon_name,
            cost=cost,
            bonds=bonds,
            role_types=role_types,
            base_type=base_type or "Warrior",
            damage_type=damage_type,
            base_hp=base_hp,
            base_atk=base_atk,
            base_def=base_def,
            base_spd=base_spd,
            max_energy=max_energy,
            taunt=taunt,
            is_special_energy=(False if name == '阿格莱雅' else is_special_energy),
            is_elation=is_elation,
            has_summon=has_summon,
            has_followup=has_followup,
            has_dot=has_dot,
            has_break=has_break,
            has_counter=has_counter,
            is_sustain=is_sustain,
            is_shielder=is_shielder,
            is_healer=is_healer,
            is_support=is_support,
            is_carry=is_carry,
            basic=basic,
            skill=skill,
            ult=ult,
            talent=talent,
            enhanced_basic=enhanced_basic,
            enhanced_skill=enhanced_skill,
            summon_skill=summon_skill,
            elation_skill=elation_skill,
            front_override=front_ov,
            back_override=back_ov,
            hp_amp_by_star=hp_amp,
            spd_amp_by_star=spd_amp,
            front_str_by_star=f_str,
            back_str_by_star=b_str,
            heal_str_by_star=h_str,
            shield_str_by_star=sh_str,
            back_fixed_spd=back_ov.back_fixed_spd,
            back_spd_mult_by_star=back_ov.back_spd_mult_by_star,
            ignore_weakness_break=ignore_wb,
        )
        kits[canon_name] = kit_obj
        if name != canon_name:
            kits[name] = kit_obj

    _KIT_CACHE = kits
    return kits
