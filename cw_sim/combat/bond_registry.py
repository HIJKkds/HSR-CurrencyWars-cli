# -*- coding: utf-8 -*-
"""cw_sim/combat/bond_registry.py - Real Currency Wars S2 bond tier stats & mechanics."""
from __future__ import annotations

from typing import Dict, Mapping, Optional

from .schemas import BondCombatEffects


def build_bond_combat_effects(
    active_bonds: Mapping[str, int],
    bond_power_mults: Optional[Mapping[str, float]] = None,
) -> BondCombatEffects:
    """Compute real Currency Wars S2 combat effects from active bond counts.

    Every tier number directly mirrors cw_sim/data/bonds.json (Season 2).
    """
    eff = BondCombatEffects(active_bond_counts={k: int(v) for k, v in (active_bonds or {}).items() if int(v) > 0})
    bpm = bond_power_mults or {}

    def _scale(bond: str) -> float:
        return max(0.5, float(bpm.get(bond, 1.0)))

    # 1. 幻月游戏 (3/5/7/9): 20%/40%/100%/200% 前/后台强度
    c = eff.active_bond_counts.get("幻月游戏", 0)
    if c >= 3:
        s = _scale("幻月游戏")
        val = (2.00 if c >= 9 else (1.00 if c >= 7 else (0.40 if c >= 5 else 0.20))) * s
        eff.bond_member_front_str["幻月游戏"] = eff.bond_member_front_str.get("幻月游戏", 0.0) + val
        eff.bond_member_back_str["幻月游戏"] = eff.bond_member_back_str.get("幻月游戏", 0.0) + val

    # 2. 能量 (2/4/6): 激活终结技 + 25%/50%/100% 伤害增幅
    c = eff.active_bond_counts.get("能量", 0)
    if c >= 2:
        s = _scale("能量")
        if c >= 6:
            eff.energy_ult_activate_count = 99
            eff.bond_member_dmg_boost["能量"] = 1.00 * s
        elif c >= 4:
            eff.energy_ult_activate_count = 10
            eff.bond_member_dmg_boost["能量"] = 0.50 * s
        else:
            eff.energy_ult_activate_count = 2
            eff.bond_member_dmg_boost["能量"] = 0.25 * s

    # 3. 召唤 (2/4/6/8): 20%/40%/80%/160% 前/后台强度 + 1/2/3/4 召唤力
    c = eff.active_bond_counts.get("召唤", 0)
    if c >= 2:
        s = _scale("召唤")
        tier = 4 if c >= 8 else (3 if c >= 6 else (2 if c >= 4 else 1))
        val = (1.60 if tier == 4 else (0.80 if tier == 3 else (0.40 if tier == 2 else 0.20))) * s
        eff.summon_power_level = tier
        eff.bond_member_front_str["召唤"] = eff.bond_member_front_str.get("召唤", 0.0) + val
        eff.bond_member_back_str["召唤"] = eff.bond_member_back_str.get("召唤", 0.0) + val

    # 4. 反击 (2/4/6): 500%/800%/1200% 反伤 + 20%/40%/80% 挑衅易伤
    c = eff.active_bond_counts.get("反击", 0)
    if c >= 2:
        s = _scale("反击")
        if c >= 6:
            eff.counter_reflect_mult = 12.0 * s
            eff.counter_vuln = 0.80 * s
        elif c >= 4:
            eff.counter_reflect_mult = 8.0 * s
            eff.counter_vuln = 0.40 * s
        else:
            eff.counter_reflect_mult = 5.0 * s
            eff.counter_vuln = 0.20 * s

    # 5. 欢愉 (3/5/6/8): 10%/20%/30%/60% 幸运一击率 + 6%/12%/18%/30% 速度 + 阿哈时刻
    c = eff.active_bond_counts.get("欢愉", 0)
    if c >= 3:
        s = _scale("欢愉")
        tier = 4 if c >= 8 else (3 if c >= 6 else (2 if c >= 5 else 1))
        eff.elation_aha_tier = tier
        eff.team_lucky_rate += (0.60 if tier == 4 else (0.30 if tier == 3 else (0.20 if tier == 2 else 0.10))) * s
        eff.team_spd_pct += (0.30 if tier == 4 else (0.18 if tier == 3 else (0.12 if tier == 2 else 0.06))) * s

    # 6. 击破 (2/4/6/8): 20%/40%/60%/120% 击破增伤 + 10%/20%/30%/50% 速度 + 多重韧性条
    c = eff.active_bond_counts.get("击破", 0)
    if c >= 2:
        s = _scale("击破")
        if c >= 8:
            eff.bond_member_break_dmg["击破"] = 1.20 * s
            eff.bond_member_spd_pct["击破"] = 0.50 * s
            eff.break_multi_toughness_ratio = 0.36
        elif c >= 6:
            eff.bond_member_break_dmg["击破"] = 0.60 * s
            eff.bond_member_spd_pct["击破"] = 0.30 * s
            eff.break_multi_toughness_ratio = 0.44
        elif c >= 4:
            eff.bond_member_break_dmg["击破"] = 0.40 * s
            eff.bond_member_spd_pct["击破"] = 0.20 * s
            eff.break_multi_toughness_ratio = 0.52
        else:
            eff.bond_member_break_dmg["击破"] = 0.20 * s
            eff.bond_member_spd_pct["击破"] = 0.10 * s
            eff.break_multi_toughness_ratio = 0.60

    # 7. 群攻 (2/4/6/8): 15%/30%/60%/120% 伤害增幅 + 灵魂转移 15%/20%/25%/40%
    c = eff.active_bond_counts.get("群攻", 0)
    if c >= 2:
        s = _scale("群攻")
        if c >= 8:
            eff.bond_member_dmg_boost["群攻"] = 1.20 * s
            eff.aoe_soul_transfer_pct = 0.40 * s
        elif c >= 6:
            eff.bond_member_dmg_boost["群攻"] = 0.60 * s
            eff.aoe_soul_transfer_pct = 0.25 * s
        elif c >= 4:
            eff.bond_member_dmg_boost["群攻"] = 0.30 * s
            eff.aoe_soul_transfer_pct = 0.20 * s
        else:
            eff.bond_member_dmg_boost["群攻"] = 0.15 * s
            eff.aoe_soul_transfer_pct = 0.15 * s

    # 8. 持续伤害 (3/5/7/9): 20%/50%/100%/200% DoT 增伤 + 深红荆棘
    c = eff.active_bond_counts.get("持续伤害", 0)
    if c >= 3:
        s = _scale("持续伤害")
        if c >= 9:
            eff.bond_member_dot_dmg["持续伤害"] = 2.00 * s
            eff.dot_thorn_spd = 360.0
            eff.dot_thorn_extra_proc = True
        elif c >= 7:
            eff.bond_member_dot_dmg["持续伤害"] = 1.00 * s
            eff.dot_thorn_spd = 300.0
            eff.dot_thorn_extra_proc = True
        elif c >= 5:
            eff.bond_member_dot_dmg["持续伤害"] = 0.50 * s
            eff.dot_thorn_spd = 300.0
        else:
            eff.bond_member_dot_dmg["持续伤害"] = 0.20 * s
            eff.dot_thorn_spd = 150.0

    # 9. 追击 (3/5/7/10): 20%/50%/80%/180% 前/后台强度 + KO值累计
    c = eff.active_bond_counts.get("追击", 0)
    if c >= 3:
        s = _scale("追击")
        if c >= 10:
            val, ko = 1.80 * s, 0.80
        elif c >= 7:
            val, ko = 0.80 * s, 0.50
        elif c >= 5:
            val, ko = 0.50 * s, 0.30
        else:
            val, ko = 0.20 * s, 0.20
        eff.bond_member_front_str["追击"] = eff.bond_member_front_str.get("追击", 0.0) + val
        eff.bond_member_back_str["追击"] = eff.bond_member_back_str.get("追击", 0.0) + val
        eff.fua_ko_accum_pct = ko

    # 10. 连击 (2/4/6/8): 15%/30%/45%/80% 幸运一击率 + 10%/20%/30%/50% 连击率 + 真伤
    c = eff.active_bond_counts.get("连击", 0)
    if c >= 2:
        s = _scale("连击")
        if c >= 8:
            eff.team_lucky_rate += 0.80 * s
            eff.combo_extra_turn_chance = 0.50
            eff.combo_true_dmg_pct = 0.90
        elif c >= 6:
            eff.team_lucky_rate += 0.45 * s
            eff.combo_extra_turn_chance = 0.30
            eff.combo_true_dmg_pct = 0.60
        elif c >= 4:
            eff.team_lucky_rate += 0.30 * s
            eff.combo_extra_turn_chance = 0.20
            eff.combo_true_dmg_pct = 0.45
        else:
            eff.team_lucky_rate += 0.15 * s
            eff.combo_extra_turn_chance = 0.10
            eff.combo_true_dmg_pct = 0.30

    # 11. 少女乐队 (1/4): 独奏/全员大合奏
    c = eff.active_bond_counts.get("少女乐队", 0)
    if c >= 1:
        s = _scale("少女乐队")
        mult = 3.0 if c >= 4 else 1.0
        eff.team_dmg_boost += 0.10 * min(c, 4) * (mult / 2.0) * s
        eff.team_spd_pct += 0.04 * min(c, 4) * (mult / 2.0) * s

    # 12. 小小巨人 (2/3/4/5/6): 敌方易伤 12%/24%/36%/55%/80% + 敌方伤害降低 6%/12%/18%/25%/35%
    c = eff.active_bond_counts.get("小小巨人", 0)
    if c >= 2:
        s = _scale("小小巨人")
        if c >= 6:
            eff.enemy_vuln += 0.80 * s
            eff.enemy_atk_reduction += 0.35 * s
        elif c >= 5:
            eff.enemy_vuln += 0.55 * s
            eff.enemy_atk_reduction += 0.25 * s
        else:
            tier = 3 if c >= 4 else (2 if c >= 3 else 1)
            eff.enemy_vuln += 0.12 * tier * s
            eff.enemy_atk_reduction += 0.06 * tier * s

    # 13. 梦境交织 (2/3/4/5): 舞伴互赠强度和速度
    c = eff.active_bond_counts.get("梦境交织", 0)
    if c >= 2:
        s = _scale("梦境交织")
        if c >= 5:
            eff.dream_dance_share_str = 1.20 * s
            eff.dream_dance_share_spd = 0.60 * s
        elif c >= 4:
            eff.dream_dance_share_str = 0.80 * s
            eff.dream_dance_share_spd = 0.40 * s
        elif c >= 3:
            eff.dream_dance_share_str = 0.40 * s
            eff.dream_dance_share_spd = 0.20 * s
        else:
            eff.dream_dance_share_str = 0.15 * s
            eff.dream_dance_share_spd = 0.08 * s

    # 14. 星核猎手 (2/3/4): 剧本装备为装备者/小队提供增伤（4档 30%/12%，队员双倍）
    c = eff.active_bond_counts.get("星核猎手", 0)
    if c >= 2:
        s = _scale("星核猎手")
        if c >= 4:
            eff.bond_member_dmg_boost["星核猎手"] = 0.30 * s
            eff.team_dmg_boost += 0.12 * s
        elif c >= 3:
            eff.bond_member_dmg_boost["星核猎手"] = 0.20 * s
            eff.team_dmg_boost += 0.08 * s
        else:
            eff.bond_member_dmg_boost["星核猎手"] = 0.12 * s
            eff.team_dmg_boost += 0.05 * s

    # 15. 云上五骁 (2/3/4/5): 五骁连携 (200/250/300/350 速) + 10%/20%/40%/80% 全队增伤
    c = eff.active_bond_counts.get("云上五骁", 0)
    if c >= 2:
        s = _scale("云上五骁")
        if c >= 5:
            eff.quintet_spd, eff.quintet_mult = 350.0, 20.0 * s
            eff.team_dmg_boost += 0.80 * s
        elif c >= 4:
            eff.quintet_spd, eff.quintet_mult = 300.0, 12.0 * s
            eff.team_dmg_boost += 0.40 * s
        elif c >= 3:
            eff.quintet_spd, eff.quintet_mult = 250.0, 6.0 * s
            eff.team_dmg_boost += 0.20 * s
        else:
            eff.quintet_spd, eff.quintet_mult = 200.0, 3.0 * s
            eff.team_dmg_boost += 0.10 * s

    # 16. 奇兽花园 (3/5/7/10): 30%/60%/120%/240% 前/后台强度
    c = eff.active_bond_counts.get("奇兽花园", 0)
    if c >= 3:
        s = _scale("奇兽花园")
        val = (2.40 if c >= 10 else (1.20 if c >= 7 else (0.60 if c >= 5 else 0.30))) * s
        eff.bond_member_front_str["奇兽花园"] = eff.bond_member_front_str.get("奇兽花园", 0.0) + val
        eff.bond_member_back_str["奇兽花园"] = eff.bond_member_back_str.get("奇兽花园", 0.0) + val

    # 17. 仙舟舰队 (2/4/6/9)
    c = eff.active_bond_counts.get("仙舟舰队", 0)
    if c >= 2:
        s = _scale("仙舟舰队")
        if c >= 4:
            eff.xianzhou_skiff_active = True
        eff.bond_member_dmg_boost["仙舟舰队"] = (0.55 if c >= 9 else (0.25 if c >= 6 else (0.12 if c >= 4 else 0.06))) * s

    # 18. 守护 (2/3)
    c = eff.active_bond_counts.get("守护", 0)
    if c >= 2:
        eff.team_hp_pct += 0.35 if c >= 3 else 0.20
        eff.team_def_pct += 0.35 if c >= 3 else 0.20
        eff.team_dmg_reduction += 0.15 if c >= 3 else 0.08

    # 19. 治疗 (2/4/6): bonds.json 规定小队伤害减免 12% + 治疗强度/生命上限提升
    c = eff.active_bond_counts.get("治疗", 0)
    if c >= 2:
        s = _scale("治疗")
        if c >= 6:
            eff.team_dmg_reduction += 0.28 * s
            eff.team_hp_pct += 0.35 * s
        elif c >= 4:
            eff.team_dmg_reduction += 0.20 * s
            eff.team_hp_pct += 0.22 * s
        else:
            eff.team_dmg_reduction += 0.12 * s
            eff.team_hp_pct += 0.12 * s

    # 20. 巡海游侠 (1/2): 每位巡海游侠提供 12% 增伤与速度，engine.py 内按 1/2/3/4★ 乘以 1/2/4/8 倍
    c = eff.active_bond_counts.get("巡海游侠", 0)
    if c >= 1:
        eff.ranger_bonus_per_unit = 0.12 * _scale("巡海游侠")

    # 21. 盗火行者 (1): 白厄专属，召唤速度200【盗火行者】全体1000%物伤+薪火增伤
    c = eff.active_bond_counts.get("盗火行者", 0)
    if c >= 1:
        eff.flame_reaver_active = True

    # 22. 双龙吟 (1/2): 丹恒·饮月 + 丹恒·腾荒，初始8/12充能，满充能1000%虚数+1000%物理+30%护盾
    c = eff.active_bond_counts.get("双龙吟", 0)
    if c >= 1:
        eff.dual_dragon_active = True

    # 23. 机心巧匠 (1): 克拉拉强化改装史瓦罗
    c = eff.active_bond_counts.get("机心巧匠", 0)
    if c >= 1:
        eff.craftsman_bonus = 0.25 * _scale("机心巧匠")

    # 24. 星间旅人 (1..8): 随人数提高全队属性，队员双倍收益
    c = eff.active_bond_counts.get("星间旅人", 0)
    if c >= 1:
        s = _scale("星间旅人")
        base_v = min(0.75, 0.05 * c + 0.02 * max(0, c - 3)) * s
        eff.traveler_team_str = base_v
        eff.traveler_member_str = base_v * 2.0

    # 25. 千星商会 (1..6): 每位队员提供 2% 幸运一击率/伤，engine.py 按 1/2/3/4★ 乘以 1/2/4/8 倍
    c = eff.active_bond_counts.get("千星商会", 0)
    if c >= 1:
        eff.merchant_lucky_per_unit = 0.02 * _scale("千星商会")

    # 26. 开拓银轨 (2/4/6/8/10): 开拓商店与开拓力成长，强化成员前/后台强度与增伤
    c = eff.active_bond_counts.get("开拓银轨", 0)
    if c >= 2:
        s = _scale("开拓银轨")
        tier = 5 if c >= 10 else (4 if c >= 8 else (3 if c >= 6 else (2 if c >= 4 else 1)))
        eff.trailblaze_tier = tier
        str_v = (1.60 if tier == 5 else (0.90 if tier == 4 else (0.50 if tier == 3 else (0.28 if tier == 2 else 0.14)))) * s
        dmg_v = (0.65 if tier == 5 else (0.40 if tier == 4 else (0.25 if tier == 3 else (0.14 if tier == 2 else 0.07)))) * s
        eff.bond_member_front_str["开拓银轨"] = eff.bond_member_front_str.get("开拓银轨", 0.0) + str_v
        eff.bond_member_back_str["开拓银轨"] = eff.bond_member_back_str.get("开拓银轨", 0.0) + str_v
        eff.bond_member_dmg_boost["开拓银轨"] = eff.bond_member_dmg_boost.get("开拓银轨", 0.0) + dmg_v

    # 27. 黄金大饭店 (2/3/4): 餐品改件（具体星级缩放于 engine.py 内按饭店总星级动态叠加）
    c = eff.active_bond_counts.get("黄金大饭店", 0)
    if c >= 2:
        s = _scale("黄金大饭店")
        tier = 3 if c >= 4 else (2 if c >= 3 else 1)
        eff.gold_hotel_tier = tier
        val = (0.45 if tier == 3 else (0.25 if tier == 2 else 0.14)) * s
        eff.bond_member_front_str["黄金大饭店"] = eff.bond_member_front_str.get("黄金大饭店", 0.0) + val
        eff.bond_member_back_str["黄金大饭店"] = eff.bond_member_back_str.get("黄金大饭店", 0.0) + val

    # 28. 幻乐之主 (1): 星神★阿哈专属，随全队总星级升格（4→5→7费），提高全队幸运一击伤害
    c = eff.active_bond_counts.get("幻乐之主", 0)
    if c >= 1:
        eff.aha_lord_active = True
        eff.team_lucky_dmg += 0.18 * _scale("幻乐之主")

    # 29. 黑市主理人 (1): 翡翠专属，黑市招牌商品与轮换商品（随翡翠星级放大全队增伤）
    c = eff.active_bond_counts.get("黑市主理人", 0)
    if c >= 1:
        eff.black_market_active = True
        eff.team_dmg_boost += 0.12 * _scale("黑市主理人")

    return eff
