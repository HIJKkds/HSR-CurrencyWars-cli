# -*- coding: utf-8 -*-
"""
cw_sim/combat_model.py - 货币战争双轴攻防 + 倒计时行动值窗口战斗计算模型

物理建模思路（详见同目录 COMBAT_FORMULA.md）：
  货币战争战斗胜负由「倒计时行动值内能否清场」与「我方小队能否撑到清场」双重约束决定：
    1. 输出轴 Team_DPS：
       - 单体基础输出(费用 × 星级非线性倍率 × 职责系数)
       - 主 C 装备集中度乘区（满 3 成装核爆 + BiS 推荐装契合度，显著优于分散乱装）
       - 羁绊阶梯乘区（兼容深度大羁绊 4/6/8 与高段位多 2 羁绊 95 拼图）
       - 主角光环主 C 乘区 & 站位合规系数
    2. 生存续航轴 Team_EHP：
       - 前排坦度 + 生存/治疗/守护角色与羁绊 + 星级生命倍率
       - 三职责完整度（主C + 辅助 + 生存齐备有协同加成；缺主C暴跌输出，中后期缺生存暴跌续航）
    3. 对抗结算：
       - T_clear   = Enemy_HP / Team_DPS            （清场所需行动值比）
       - T_survive = Team_EHP / Enemy_DPS           （我方阵线崩溃时间比）
       - survival_ratio s = T_survive / T_clear（阵线存活比）
       - 三区间分段崩溃模型（详见 survival_collapse_factor）：
           * s >= 1.0          「阵线压制」后排安全输出，效率上限 1.06
           * 1.0 > s >= 0.55   「线性减员」DPS 随阵亡比例塌陷，sf = s**gamma
           * s <  0.55         「团灭门控」首领 AoE 一轮清场，追加 (s/gate)**exp
       - clear_time_ratio = T_clear / (countdown_window * survival_factor)
       - P(win) = sigmoid((1.0 - clear_time_ratio) / sigma)
"""
from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Sequence, Tuple

from cw_sim.data_loader import SimDataBundle
from cw_sim.guide_prior import evaluate_ally_context_compatibility
from cw_sim.schemas import CombatReport, SimActiveModifiers, SimUnit

# 单体费用基准强度（5 费与 4 费后期跃迁明显）
_COST_DPS_BASE: Dict[int, float] = {1: 10.0, 2: 15.0, 3: 22.5, 4: 34.0, 5: 50.0}
_COST_EHP_BASE: Dict[int, float] = {1: 12.0, 2: 16.5, 3: 22.0, 4: 30.0, 5: 40.0}

# 星级非线性缩放（3★ 按费用补偿低费 9 张成型强度，贴合真实那刻夏3★/瓦尔特3★通关表现）
_STAR_DPS_MULT: Dict[int, float] = {1: 1.00, 2: 1.88, 3: 3.40}
_STAR_EHP_MULT: Dict[int, float] = {1: 1.00, 2: 1.80, 3: 3.15}
_THREE_STAR_DPS_BY_COST: Dict[int, float] = {1: 4.55, 2: 4.05, 3: 3.65, 4: 3.40, 5: 3.40}
_THREE_STAR_EHP_BY_COST: Dict[int, float] = {1: 3.90, 2: 3.55, 3: 3.30, 4: 3.15, 5: 3.15}
_SUPPORT_STAR_AMP: Dict[int, float] = {1: 1.00, 2: 1.28, 3: 1.68}

# 1-1 ~ 3-7 敌方基础血量与输出曲线（结合实局 2-4/2-5 阵亡样本与 3-7 A8 SSS 样本平滑校准）
_STAGE_ENEMY_BASE: Dict[str, Tuple[float, float]] = {
    "1-1": (25.0, 15.0), "1-2": (36.0, 20.0), "1-3": (48.0, 25.0), "1-4": (64.0, 32.0),
    "1-5": (68.0, 34.0), "1-6": (86.0, 42.0), "1-7": (108.0, 52.0), "1-8": (132.0, 62.0), "1-9": (175.0, 82.0),
    "2-1": (215.0, 100.0), "2-2": (258.0, 120.0), "2-3": (258.0, 120.0), "2-4": (335.0, 158.0),
    "2-5": (395.0, 188.0), "2-6": (455.0, 215.0), "2-7": (540.0, 255.0),
    "3-1": (590.0, 298.0), "3-2": (655.0, 338.0), "3-3": (655.0, 338.0), "3-4": (725.0, 382.0),
    "3-5": (805.0, 432.0), "3-6": (885.0, 488.0), "3-7": (980.0, 560.0),
}

_DEFENSIVE_BONDS = frozenset({"治疗", "守护", "护盾", "存护"})
# 战斗机制型羁绊（真正代表输出/玩法体系一致，而非单纯的阵营/星球标签如「星间旅人」「黄金大饭店」）
_MECHANISM_BONDS = frozenset({
    "群攻", "击破", "连击", "追击", "召唤", "持续伤害", "能量", "欢愉", "反击",
    "双龙吟", "盗火行者", "巡海游侠", "机心巧匠",
})
_NON_COMBAT_SHARED_BONDS = frozenset({"奇兽花园", "治疗", "守护", "护盾", "存护"})

# 泛用全队增伤/拉条辅助（仅保留 S2 真实存在角色，清除 S1 幽灵角色阮·梅）
UNIVERSAL_SUPPORT_ROLES = frozenset({
    "星期日",
    "知更鸟",
    "知更鸟·晴歌",
    "缇宝",
    "昔涟",
    "花火",
    "寒鸦",
    "赛飞儿",
    "翡翠",
    "帕姆王",
    "开拓者·欢愉",
})


def is_pure_carry_roles(role_types: Sequence[str], bonds: Sequence[str] = ()) -> bool:
    """判定角色是否为「纯主 C」（仅承担主c/输出职责，不兼具辅助/生存职能）。"""
    rts = set(role_types or ())
    bset = set(bonds or ())
    is_c = ("主c" in rts) or ("输出" in rts)
    is_sup = "辅助" in rts
    is_sus = ("生存" in rts) or bool({"治疗", "守护"} & bset)
    return bool(is_c and not is_sup and not is_sus)


# 装备职责/站位适配集合（依据 equipment.json 36 件成装真实词条全量归类）：
#   1) 纯辅助/生存/防御成装（穿在主 C 身上几乎无输出收益，必须分流给前排坦/辅助/生存位）；
#   2) 受击/烧血特化装（仅万敌/遐蝶/刃/克拉拉/云璃等吃受击或烧血机制的角色适配，常规主 C 穿属错装）；
#   3) 前/后排站位限定装；
#   4) 星徽（Emblem）优先给辅助/挂件凑羁绊，穿在主 C 身上不计入核爆输出成装！
SUPPORT_ONLY_NON_CARRY_ITEMS = frozenset({
    "信心注入器",
    "痛觉阻断芯片",
    "掩体生成枪",
    "光能盾牌",
    "绝对热量",
    "很硬的甲",
    "生命之环",
    "胜利之旗",
    "闪光手榴弹",
    "流星飞翼",
    "武器大师",
})
HP_DRAIN_OR_COUNTER_CARRIES = frozenset({"万敌", "遐蝶", "刃", "千冶·刃", "克拉拉", "云璃"})
CONDITIONAL_TANK_ITEMS = frozenset({"幻造巨铠"})
MASK_PATH_BONDS = frozenset({"记忆", "欢愉"})
VULNERABILITY_AURA_ITEMS = frozenset({"追逐星辰", "行星钻地弹"})
BACK_ROW_ONLY_ITEMS = frozenset({"反卫星狙击枪", "天基轨道炮", "电磁弹射器"})
FRONT_ROW_ONLY_ITEMS = frozenset({"高周波电锯", "碎星斩舰刀"})


def is_defensive_or_support_item(item_name: str, role_name: str = "", role_bonds: Sequence[str] = ()) -> bool:
    """判断一件非星徽成装对目标角色是否属于防御/生存/纯辅助装（不应占主 C 输出格）。"""
    base = item_name[:-3] if item_name.endswith("·特权") else item_name
    if base == "垃圾袋":
        return True
    if base in SUPPORT_ONLY_NON_CARRY_ITEMS:
        return True
    if base in CONDITIONAL_TANK_ITEMS and role_name not in HP_DRAIN_OR_COUNTER_CARRIES:
        return True
    if base == "未唱名面具" and role_bonds and not (set(role_bonds) & MASK_PATH_BONDS):
        return True
    return False

# 专辅/体系绑定定向协同规则：
#   专辅存在适配主 C 时，对场上最强适配主 C 提供独立增伤/承伤乘区；
#   若场上没有任何适配主 C（乱上专辅），其通用辅助增幅显著衰减，还原「对配强、乱上弱」的真实特性。
SPECIALIST_SUPPORT_RULES: Dict[str, Dict[str, Any]] = {
    "刻律德菈": {
        "targets": frozenset({
            "那刻夏", "瓦尔特", "姬子·启行", "白厄", "大黑塔", "镜流",
        }),
        "carry_dps_bonus_by_star": {1: 0.28, 2: 0.40, 3: 0.56},
        "signature_bonus": {"那刻夏": 0.18, "瓦尔特": 0.14, "姬子·启行": 0.12},
        "unmatched_support_mult": 0.35,
        "unmatched_dps_mult": 0.70,
    },
    "卡芙卡": {
        "targets": frozenset({
            "黑天鹅", "海瑟音", "桂乃芬", "椒丘", "希露瓦",
        }),
        "carry_dps_bonus_by_star": {1: 0.24, 2: 0.36, 3: 0.50},
        "signature_bonus": {"黑天鹅": 0.14, "海瑟音": 0.14},
        "unmatched_support_mult": 0.50,
        "unmatched_dps_mult": 0.80,
    },
    "忘归人": {
        # 高难 A8_20 击破队受韧性锁/高韧条/敌方拉条制约，下调专辅倍率防止击破虚高
        "targets": frozenset({
            "波提欧", "流萤", "乱破", "大丽花", "雪衣",
        }),
        "carry_dps_bonus_by_star": {1: 0.12, 2: 0.18, 3: 0.25},
        "signature_bonus": {"波提欧": 0.06, "流萤": 0.06, "乱破": 0.06},
        "unmatched_support_mult": 0.42,
        "unmatched_dps_mult": 0.72,
    },
    "长夜月": {
        "targets": frozenset({
            "遐蝶", "景元", "万敌", "阿格莱雅",
        }),
        "carry_dps_bonus_by_star": {1: 0.20, 2: 0.30, 3: 0.42},
        "signature_bonus": {"遐蝶": 0.16, "万敌": 0.10},
        "unmatched_support_mult": 0.45,
        "unmatched_dps_mult": 0.72,
    },
    "黑天鹅": {
        "targets": frozenset({
            "卡芙卡", "海瑟音", "桂乃芬", "椒丘", "希露瓦",
        }),
        "carry_dps_bonus_by_star": {1: 0.20, 2: 0.32, 3: 0.44},
        "signature_bonus": {"卡芙卡": 0.14, "海瑟音": 0.12},
        "unmatched_support_mult": 0.45,
        "unmatched_dps_mult": 0.74,
    },
    "星神★阿哈": {
        "targets": frozenset({
            "银狼LV.999", "砂金·戏浪", "火花", "开拓者·欢愉",
        }),
        "carry_dps_bonus_by_star": {1: 0.22, 2: 0.32, 3: 0.44},
        "signature_bonus": {"银狼LV.999": 0.14, "砂金·戏浪": 0.10, "火花": 0.12},
        "unmatched_support_mult": 0.75,
        "unmatched_dps_mult": 0.88,
    },
    "丹恒·腾荒": {
        # 客观审计修正：丹恒·腾荒为 S2 顶级泛用后台存护（搭配饮月有额外双龙吟协同，其他体系绝不降权！）
        "targets": frozenset({
            "丹恒·饮月",
        }),
        "carry_dps_bonus_by_star": {1: 0.20, 2: 0.30, 3: 0.42},
        "signature_bonus": {"丹恒·饮月": 0.14},
        "unmatched_support_mult": 1.00,
        "unmatched_dps_mult": 1.00,
    },
}

# 1/2 费主 C 后期资格白名单 & 弱势挂名输出软约束名单：
#   S2 A8_20 高难实机生态中，1/2 费卡里仅「景元 / 那刻夏 / 瓦尔特 / 大黑塔」具备后期单核主 C 上限；
#   其余 1/2 费输出卡（托帕&账账、云璃、桂乃芬、三月七·巡猎、万敌、海瑟音、绯英、波提欧、流萤）以及
#   3 费功能向弱势输出（椒丘、大丽花）仅适合前期过渡、凑羁绊或担任副手，中后期作为主核需施加软性输出衰减。
VIABLE_LOW_COST_LATE_CARRIES = frozenset({"景元", "那刻夏", "瓦尔特", "大黑塔"})
WEAK_LATE_CARRY_ROLES = frozenset({
    "托帕&账账",
    "椒丘",
    "云璃",
    "桂乃芬",
    "三月七·巡猎",
    "万敌",
    "海瑟音",
    "绯英",
    "大丽花",
    "波提欧",
    "流萤",
})


def is_viable_late_carry(
    role_name: str,
    cost: int,
    role_types: Sequence[str],
    bonds: Sequence[str] = (),
) -> bool:
    """判断角色是否具备中后期（位面 2/3）合格核心主 C 资格。"""
    rts = set(role_types)
    if "主c" not in rts and "输出" not in rts:
        return False
    if role_name in WEAK_LATE_CARRY_ROLES:
        return False
    if int(cost) <= 2 and role_name not in VIABLE_LOW_COST_LATE_CARRIES:
        return False
    return True

# ---------------------------------------------------------------------------
# 阵线崩溃（Survival Collapse）模型常数 —— v2 分段加速崩溃
# ---------------------------------------------------------------------------
# 物理依据：若我方在倒计时窗口内就开始减员，剩余单位的 DPS 会随阵亡比例同步塌陷，
# 实际打在敌人身上的有效伤害约为 ∫_0^{T_s} DPS*(1 - t/T_s) dt = 0.5*DPS*T_s，
# 即有效输出效率 ~ (T_s / T_c)**gamma，gamma >= 1（纯 Linear-Attrition 至少 1.0 次方）。
# 在此基础上叠加「团灭门控」：高难首领 AoE 爆发下，若 T_s 不足 T_c 的 55%，一轮技能
# 就可能把脆皮主 C 连人带辅助一起清掉，属于提前团灭而非渐进减员，必须二次加速。
SURVIVAL_GAMMA_BASE = 1.35        # 基础塌陷指数（线性减员 + 阵型断层）
SURVIVAL_GAMMA_RAMP = 0.55        # 越接近团灭，指数继续上抬的斜率
SURVIVAL_WIPE_GATE = 0.55         # 团灭门控阈值：T_s/T_c 低于此值视为首领 AoE 一轮清场
SURVIVAL_WIPE_EXP = 0.80          # 门控区间的额外惩罚指数
SURVIVAL_SF_FLOOR = 0.06          # 崩溃效率下限（防 clear_time_ratio 数值爆炸）
SURVIVAL_DOMINANCE_BONUS = 0.05   # 过度续航的「阵线压制」小幅增益上限
SURVIVAL_SF_CAP = 1.06            # 压制增益硬上限


class DualAxisCombatModel:
    """可解释、可校准的货币战争双轴攻防战斗模型。"""

    def __init__(
        self,
        bundle: SimDataBundle,
        *,
        sigma: float = 0.14,
        enemy_global_scale: float = 1.0,
    ) -> None:
        self.bundle = bundle
        self.sigma = max(0.05, float(sigma))
        self.enemy_global_scale = float(enemy_global_scale)
        self.basic_set = set(bundle.basic_items)
        self.advanced_set = set(bundle.advanced_items.keys())
        self.emblem_set = set(bundle.emblems.keys())

    def compute_active_bonds(self, field_units: Sequence[SimUnit]) -> Dict[str, int]:
        """按去重角色统计场上所有羁绊人数（含星徽赋予羁绊）。"""
        seen = set()
        counts: Dict[str, int] = {}
        for u in field_units:
            if u.role_name in seen:
                continue
            seen.add(u.role_name)
            for b in u.effective_bonds:
                counts[b] = counts.get(b, 0) + 1
        return counts

    def evaluate_team(
        self,
        field_units: Sequence[SimUnit],
        modifiers: SimActiveModifiers,
        *,
        stage_id: str = "3-7",
        plane: int = 3,
    ) -> Dict[str, Any]:
        """计算我方小队的双轴指标（Team_DPS, Team_EHP, Team_Power 及可解释分项）。"""
        active_bonds = self.compute_active_bonds(field_units)
        if not field_units:
            return {
                "team_dps": 0.0,
                "team_ehp": 0.0,
                "team_power": 0.0,
                "active_bonds": active_bonds,
                "breakdown": {"empty_board": 1.0},
            }

        halo_targets = {target for _, target in modifiers.selected_halos if target}
        # 0. 识别本队「唯一核心主 C」：星级/装备/费用/光环最集中者为主核；
        #    其余同场纯主 C 会争夺战技点、行动值、装备与单拐资源，尤其是「无关纯主 C」在中后期会显著拖累体系强度。
        carry_units: List[SimUnit] = []
        for u in field_units:
            sp_u = self.bundle.characters.get(u.role_name)
            rts_u = set(u.role_types or (sp_u.role_types if sp_u else ()))
            if "主c" in rts_u or "输出" in rts_u:
                carry_units.append(u)

        primary_carry: Any = None
        if carry_units:
            def _count_fit_offensive(u: SimUnit) -> int:
                sp_u = self.bundle.characters.get(u.role_name)
                rec_u = set(sp_u.recommended_items) if sp_u else set()
                cnt = 0
                for it in u.equipped_items:
                    if not it or it in self.basic_set or it in self.emblem_set or "星徽" in it:
                        continue
                    base_it = it[:-3] if it.endswith("·特权") else it
                    in_rec = (it in rec_u) or (base_it in rec_u)
                    row_bad = (
                        (u.zone == "front" and base_it in BACK_ROW_ONLY_ITEMS)
                        or (u.zone == "back" and base_it in FRONT_ROW_ONLY_ITEMS)
                    )
                    if not in_rec and (is_defensive_or_support_item(it, u.role_name) or row_bad):
                        continue
                    cnt += 1
                return cnt

            def _carry_rank_key(u: SimUnit) -> Tuple[int, int, int, int, int, int, int]:
                sp_u = self.bundle.characters.get(u.role_name)
                rts_u = u.role_types or (sp_u.role_types if sp_u else ())
                viable_late = 1 if (plane >= 2 and is_viable_late_carry(u.role_name, u.cost, rts_u, u.effective_bonds)) else 0
                return (
                    1 if u.role_name in halo_targets else 0,
                    viable_late,
                    1 if is_pure_carry_roles(rts_u, u.effective_bonds) else 0,
                    _count_fit_offensive(u),
                    u.star,
                    u.cost,
                    len(u.equipped_items),
                )

            primary_carry = max(carry_units, key=_carry_rank_key)

        primary_combat_bonds = (
            set(primary_carry.effective_bonds) - _NON_COMBAT_SHARED_BONDS
            if primary_carry is not None
            else set()
        )
        primary_mech_bonds = (
            set(primary_carry.effective_bonds) & _MECHANISM_BONDS
            if primary_carry is not None
            else set()
        )
        primary_carry_name = primary_carry.role_name if primary_carry is not None else ""
        # 识别当前阵容主导战斗羁绊（供数据驱动的攻略熵/PMI 上下文适配评估，零硬编码）
        dominant_combat_bond = ""
        combat_bond_counts = [
            (cnt, b) for b, cnt in active_bonds.items()
            if b not in _NON_COMBAT_SHARED_BONDS and "陷阱" not in self.bundle.bond_types.get(b, ())
        ]
        if combat_bond_counts:
            dominant_combat_bond = max(
                combat_bond_counts,
                key=lambda x: (x[0], 1 if x[1] in primary_mech_bonds else 0, x[1]),
            )[1]
        elif primary_mech_bonds:
            dominant_combat_bond = sorted(primary_mech_bonds)[0]
        guide_prior = getattr(self.bundle, "guide_prior", None) or {}

        # 预计算专辅定向匹配状态：哪些专辅命中了适配主 C，以及各主 C 获得的专辅增伤乘区
        specialist_carry_bonus: Dict[int, float] = {}
        unmatched_specialists: set = set()
        specialist_synergy_hits = 0
        for sup in field_units:
            rule = SPECIALIST_SUPPORT_RULES.get(sup.role_name)
            if not rule:
                continue
            matched_carries = [u for u in field_units if u.role_name in rule["targets"] and u.uid != sup.uid]
            if not matched_carries:
                unmatched_specialists.add(sup.uid)
                continue
            # 定向辅佐场上最强的一位适配主 C（优先核心主 C，其次高星 > 装备多 > 高费）
            best_c = max(
                matched_carries,
                key=lambda u: (
                    1 if (primary_carry is not None and u.uid == primary_carry.uid) else 0,
                    u.star,
                    len(u.equipped_items),
                    u.cost,
                    u.uid,
                ),
            )
            sup_star = max(1, min(3, int(sup.star)))
            bonus = float(rule["carry_dps_bonus_by_star"].get(sup_star, 0.34))
            bonus += float((rule.get("signature_bonus") or {}).get(best_c.role_name, 0.0))
            specialist_carry_bonus[best_c.uid] = specialist_carry_bonus.get(best_c.uid, 0.0) + bonus
            specialist_synergy_hits += 1

        raw_dps = 0.0
        raw_ehp = 0.0
        support_amp_sum = 0.0
        has_carry = False
        has_support = False
        has_sustain = False
        front_count = 0
        unrelated_pure_carry_count = 0
        unrelated_heavy_carry_count = 0
        same_bond_extra_pure_carry_count = 0
        extra_hybrid_carry_count = 0
        primary_fit_offensive_adv = 0
        primary_basic_comp = 0
        primary_carry_star = 0
        primary_carry_cost = 0
        compatible_support_hits = 0
        compatible_sustain_hits = 0
        sustain_entries: List[Tuple[float, float, bool, str]] = []  # (ehp, sus_amp, compat_with_carry, kind: shield/healer)
        team_vuln_aura_active = False

        for u in field_units:
            c = max(1, min(5, int(u.cost)))
            st = max(1, min(3, int(u.star)))
            spec = self.bundle.characters.get(u.role_name)
            rtypes = set(u.role_types or (spec.role_types if spec else ()))
            rec_items = set(spec.recommended_items) if spec else set()

            is_carry = "主c" in rtypes or "输出" in rtypes
            is_support = "辅助" in rtypes
            is_sustain = "生存" in rtypes or bool({"治疗", "守护"} & set(u.effective_bonds))
            is_pure_carry = is_pure_carry_roles(tuple(rtypes), u.effective_bonds)
            if is_carry:
                has_carry = True
            if is_support:
                has_support = True
            if is_sustain:
                has_sustain = True
            if u.zone == "front":
                front_count += 1

            # 1. 单体基础输出与承伤（3★ 低费卡享 9 张成型突破倍率）
            star_dps_m = _THREE_STAR_DPS_BY_COST[c] if st >= 3 else _STAR_DPS_MULT[st]
            star_ehp_m = _THREE_STAR_EHP_BY_COST[c] if st >= 3 else _STAR_EHP_MULT[st]
            u_dps = _COST_DPS_BASE[c] * star_dps_m
            u_ehp = _COST_EHP_BASE[c] * star_ehp_m

            u_combat_bonds = set(u.effective_bonds) - _NON_COMBAT_SHARED_BONDS
            u_mech_bonds = set(u.effective_bonds) & _MECHANISM_BONDS
            shares_carry_bond = bool(primary_combat_bonds and (u_combat_bonds & primary_combat_bonds))
            shares_carry_mech = bool(primary_mech_bonds and (u_mech_bonds & primary_mech_bonds))
            is_primary_carry_unit = bool(primary_carry is not None and u.uid == primary_carry.uid)
            is_extra_pure_carry = bool(is_pure_carry and primary_carry is not None and not is_primary_carry_unit)
            is_extra_hybrid_carry = bool(is_carry and not is_pure_carry and primary_carry is not None and not is_primary_carry_unit)

            is_viable_carry_u = is_viable_late_carry(u.role_name, c, tuple(rtypes), u.effective_bonds)
            if is_primary_carry_unit:
                # 全队唯一核心主 C：仅合格中后期主 C 独享完整核爆倍率（纯主C 1.48x，高费混合副C 1.24x；弱势低费挂名主C退化为过渡出力 1.12x）
                if is_viable_carry_u:
                    u_dps *= 1.48 if is_pure_carry else 1.24
                else:
                    u_dps *= 1.12
                primary_carry_star = st
                primary_carry_cost = c
            elif is_extra_pure_carry:
                if shares_carry_mech:
                    same_bond_extra_pure_carry_count += 1
                    # 客观审计修正：同机制共生双核（如大黑塔+那刻夏、流萤+乱破、遐蝶+万敌）前后台不互抢点，保留 0.88~0.95 有效出力
                    u_dps *= 0.95 if plane == 1 else (0.92 if plane == 2 else 0.88)
                else:
                    unrelated_pure_carry_count += 1
                    # 无关纯主 C：若还抢了装备或占前排作战位则重罚；0 装备纯挂件/羁绊凑数位仅轻罚
                    u_adv_cnt = sum(1 for it in u.equipped_items if it and it not in self.basic_set and it != "垃圾袋")
                    if u_adv_cnt > 0 or (u.zone == "front" and u.role_name not in HP_DRAIN_OR_COUNTER_CARRIES):
                        unrelated_heavy_carry_count += 1
                    u_dps *= 0.72 if plane == 1 else (0.50 if plane == 2 else 0.36)
                    u_ehp *= 0.88 if plane >= 2 else 1.0
            elif is_extra_hybrid_carry:
                # 混合副 C（主c+辅助）在非唯一主核时按「副手/功能辅助」缩放，结合官方攻略熵与 PMI 评估上下文适配度（零硬编码）
                extra_hybrid_carry_count += 1
                ctx_compat = evaluate_ally_context_compatibility(
                    guide_prior,
                    u.role_name,
                    primary_carry=primary_carry_name,
                    main_bond=dominant_combat_bond,
                    shares_combat_bond=shares_carry_bond,
                    is_sustain=is_sustain,
                )
                u_dps *= 0.84 if shares_carry_bond else 0.68
                sup_amp_h = (0.045 + 0.010 * c) * _SUPPORT_STAR_AMP[st]
                if u.uid in unmatched_specialists:
                    rule = SPECIALIST_SUPPORT_RULES.get(u.role_name, {})
                    sup_amp_h *= float(rule.get("unmatched_support_mult", 0.45))
                    u_dps *= float(rule.get("unmatched_dps_mult", 0.78))
                elif ctx_compat["status"] == "mismatch":
                    # 数据自动发现的跨体系错配副C/专辅（非通辅、不共羁绊、攻略强负 PMI）
                    sup_amp_h *= 0.42
                    u_dps *= 0.76
                elif ctx_compat["status"] == "universal":
                    # 数据自动发现的高熵跨体系通辅（如缇宝/昔涟/千冶·刃等），无需羁绊重合即享完整通辅增幅
                    sup_amp_h *= 1.06
                    compatible_support_hits += 1
                elif shares_carry_bond or ctx_compat["status"] == "matched" or u.role_name in UNIVERSAL_SUPPORT_ROLES or u.role_name in SPECIALIST_SUPPORT_RULES:
                    sup_amp_h *= 1.08
                    compatible_support_hits += 1
                else:
                    sup_amp_h *= 0.58
                support_amp_sum += sup_amp_h
            elif is_carry:
                u_dps *= 1.45
            elif is_sustain:
                # 生存/治疗位核心价值在续航与护盾，自身直伤倍率受控（防止 4 费奶妈直伤反超专拐辅助）
                u_dps *= 0.40
                u_ehp *= 1.68
            elif is_support:
                u_dps *= 0.64
                # 纯辅助通过全队增伤/拉条/减防乘区放大主 C；用官方攻略香农熵+PMI 自动区分「高熵通辅」vs「体系专辅」vs「错配专辅」
                sup_amp = (0.072 + 0.014 * c) * _SUPPORT_STAR_AMP[st]
                is_specialist = u.role_name in SPECIALIST_SUPPORT_RULES
                ctx_compat = evaluate_ally_context_compatibility(
                    guide_prior,
                    u.role_name,
                    primary_carry=primary_carry_name,
                    main_bond=dominant_combat_bond,
                    shares_combat_bond=shares_carry_bond,
                    is_sustain=False,
                )
                if u.uid in unmatched_specialists:
                    rule = SPECIALIST_SUPPORT_RULES.get(u.role_name, {})
                    sup_amp *= float(rule.get("unmatched_support_mult", 0.35))
                    u_dps *= float(rule.get("unmatched_dps_mult", 0.70))
                elif primary_carry is not None:
                    if ctx_compat["status"] == "mismatch":
                        # 零硬编码识别跨体系无用专辅（如刻律德菈落入欢愉/银狼体系），显著折损无效辅助乘区
                        sup_amp *= 0.38
                        u_dps *= 0.72
                    elif is_specialist or shares_carry_bond:
                        sup_amp *= 1.14
                        compatible_support_hits += 1
                    elif ctx_compat["status"] == "matched":
                        sup_amp *= 1.08
                        compatible_support_hits += 1
                    elif ctx_compat["status"] == "universal" or u.role_name in UNIVERSAL_SUPPORT_ROLES:
                        # 零硬编码高熵通辅（千冶·刃/缇宝/昔涟/花火/开拓者·欢愉等）：跨羁绊完整生效
                        sup_amp *= 1.06
                        compatible_support_hits += 1
                    else:
                        sup_amp *= 0.65
                support_amp_sum += sup_amp

            # 专辅定向主 C 独立输出乘区（如刻律德菈辅佐那刻夏/瓦尔特/姬子·启行）
            if u.uid in specialist_carry_bonus:
                u_dps *= 1.0 + specialist_carry_bonus[u.uid]

            # 击破体系中后期韧性条膨胀/锁弱点折损（位面 1 正常过渡；位面 2/3 高难抗性显著拉低击破队上限）
            if is_carry and "击破" in u.effective_bonds:
                if plane == 2:
                    u_dps *= 0.85
                elif plane >= 3:
                    u_dps *= 0.70

            # 1/2 费非白名单卡及弱势功能输出（托帕/椒丘/云璃/桂乃芬/三月七·巡猎/万敌/海瑟音/绯英等）中后期软约束惩罚：
            #   位面 1 保留正常过渡出力；位面 2/3 显著衰减单核主 C 上限，引导模型向合格后期主 C 换核（仍保留其羁绊与辅助功能）
            if is_carry and not is_viable_carry_u:
                if plane == 1:
                    u_dps *= 0.94
                elif plane == 2:
                    u_dps *= 0.72 if is_primary_carry_unit else 0.85
                else:
                    u_dps *= 0.46 if is_primary_carry_unit else 0.68

            # 2. 站位合规修正
            if u.preferred_row != "both" and u.zone in ("front", "back") and u.zone != u.preferred_row:
                u_dps *= 0.86
                u_ehp *= 0.88
            elif u.zone == "front":
                u_ehp *= 1.15

            # 3. 装备乘区：
            #    - 星徽（Emblem）只贡献羁绊人数，穿在主 C 身上不计入输出成装（绝不允许星徽+肉甲冒充 3 神装）；
            #    - 仅唯一核心主 C 享受 3 满输出成装核爆叠乘，副 C/辅助穿输出装为线性副手收益；
            #    - 主 C 穿戴防装/纯辅装/错排装几乎无输出增益且白占核心槽位！
            adv_cnt = 0
            fit_adv_cnt = 0
            mismatch_adv_cnt = 0
            emblem_cnt = 0
            sup_fit_cnt = 0
            bis_cnt = 0
            comp_cnt = 0
            for it in u.equipped_items:
                if not it or it == "垃圾袋":
                    continue
                if it in self.basic_set:
                    comp_cnt += 1
                else:
                    if it in self.emblem_set or "星徽" in it:
                        emblem_cnt += 1
                        continue
                    adv_cnt += 1
                    base_it = it[:-3] if it.endswith("·特权") else it
                    if base_it in VULNERABILITY_AURA_ITEMS:
                        # 客观审计修正：追逐星辰 / 行星钻地弹挂团队唯一【脆弱】易伤，同名不叠加！
                        if not team_vuln_aura_active:
                            team_vuln_aura_active = True
                            support_amp_sum += 0.12
                        continue
                    in_rec = (it in rec_items) or (base_it in rec_items)
                    if in_rec:
                        bis_cnt += 1
                    row_mismatch = (
                        (u.zone == "front" and base_it in BACK_ROW_ONLY_ITEMS)
                        or (u.zone == "back" and base_it in FRONT_ROW_ONLY_ITEMS)
                    )
                    if is_carry and not in_rec and (is_defensive_or_support_item(it, u.role_name, u.effective_bonds) or row_mismatch):
                        mismatch_adv_cnt += 1
                    else:
                        fit_adv_cnt += 1
                        if is_defensive_or_support_item(it, u.role_name, u.effective_bonds):
                            sup_fit_cnt += 1

            if is_primary_carry_unit:
                primary_fit_offensive_adv = fit_adv_cnt
                primary_basic_comp = comp_cnt
                # 核心主 C 适配输出成装超线性成长（1件 +38%, 2件 +100%, 3件 +186%）；
                # 错装仅 +4%，星徽 0% 输出，杜绝肉甲/星徽冒充输出装
                equip_dps_mult = (
                    1.0
                    + 0.38 * fit_adv_cnt
                    + 0.12 * fit_adv_cnt * max(0, fit_adv_cnt - 1)
                    + 0.04 * mismatch_adv_cnt
                    + 0.09 * bis_cnt
                    + 0.07 * comp_cnt
                )
                equip_ehp_mult = 1.0 + 0.08 * adv_cnt + 0.05 * emblem_cnt + 0.03 * comp_cnt
            elif is_carry:
                # 非核心副 C 仅享温和线性装备收益（不可与核心主 C 并驾齐驱触发双核爆）
                equip_dps_mult = (
                    1.0
                    + 0.22 * fit_adv_cnt
                    + 0.04 * mismatch_adv_cnt
                    + 0.05 * bis_cnt
                    + 0.05 * comp_cnt
                )
                equip_ehp_mult = 1.0 + 0.10 * adv_cnt + 0.05 * emblem_cnt + 0.04 * comp_cnt
            elif is_sustain:
                equip_dps_mult = 1.0 + 0.08 * adv_cnt + 0.03 * comp_cnt
                equip_ehp_mult = 1.0 + 0.28 * adv_cnt + 0.08 * sup_fit_cnt + 0.08 * bis_cnt + 0.06 * emblem_cnt + 0.07 * comp_cnt
            else:
                equip_dps_mult = 1.0 + 0.14 * adv_cnt + 0.05 * comp_cnt
                equip_ehp_mult = 1.0 + 0.14 * adv_cnt + 0.06 * emblem_cnt + 0.04 * comp_cnt
                if adv_cnt > 0:
                    support_amp_sum += 0.045 * adv_cnt + 0.035 * sup_fit_cnt

            u_dps *= equip_dps_mult
            u_ehp *= equip_ehp_mult

            # 4. 主角光环绑定加成
            if u.role_name in halo_targets:
                u_dps *= 1.24 if is_carry else 1.12
                u_ehp *= 1.16

            if is_sustain:
                is_sus_compat = bool(
                    primary_carry is not None
                    and (
                        shares_carry_bond
                        or (
                            u.role_name in SPECIALIST_SUPPORT_RULES
                            and primary_carry.role_name in SPECIALIST_SUPPORT_RULES[u.role_name]["targets"]
                        )
                    )
                )
                if is_sus_compat:
                    compatible_sustain_hits += 1
                sus_amp = 0.0
                if is_support:
                    sus_amp = (0.042 + 0.009 * c) * _SUPPORT_STAR_AMP[st]
                    if u.uid in unmatched_specialists:
                        rule = SPECIALIST_SUPPORT_RULES.get(u.role_name, {})
                        sus_amp *= float(rule.get("unmatched_support_mult", 0.75))
                sus_kind = "shield" if ({"守护", "护盾", "存护"} & set(u.effective_bonds)) else "healer"
                sustain_entries.append((u_ehp, sus_amp, is_sus_compat, sus_kind))
                raw_dps += u_dps
            else:
                raw_dps += u_dps
                raw_ehp += u_ehp

        # 4B. 生存位互补模型（客观审计修正：A8_20 高难「1 盾 + 1 奶」双生存完全合理，取消 2 生存全队 -12% DPS 硬罚！）
        sustain_count = len(sustain_entries)
        sustain_overstack_dps_mult = 1.0
        if sustain_entries:
            sustain_entries.sort(key=lambda x: (1 if x[2] else 0, x[0]), reverse=True)
            first_kind = sustain_entries[0][3]
            for s_idx, (s_ehp, s_amp, _s_compat, s_kind) in enumerate(sustain_entries):
                if s_idx == 0:
                    raw_ehp += s_ehp
                    support_amp_sum += s_amp
                elif s_idx == 1:
                    # 异质盾+奶互补给 0.84 收益，同质双奶给 0.68 收益
                    hetero = (s_kind != first_kind)
                    raw_ehp += s_ehp * (0.84 if hetero else 0.68)
                    support_amp_sum += s_amp * (0.75 if hetero else 0.55)
                else:
                    raw_ehp += s_ehp * 0.36
                    support_amp_sum += s_amp * 0.15
            if sustain_count >= 3 and plane >= 2:
                # 仅 3 个及以上生存位才触发温和输出占用折损
                sustain_overstack_dps_mult = max(0.78, 0.92 - 0.06 * (sustain_count - 3))

        # 5. 辅助全队增伤乘区（柔和饱和，避免纯 10 辅助无主 C 爆炸）
        support_amp_mult = 1.0 + min(0.75, support_amp_sum) if has_carry else (1.0 + min(0.22, support_amp_sum * 0.4))

        # 5B. 单核纯净度 + 杂牌纯主 C 惩罚（抢资源/占前排的无关纯主 C 重罚，0装后排凑羁绊挂件轻罚；同机制共生双核不额外扣全队）
        carry_crowding_mult = 1.0
        if unrelated_heavy_carry_count > 0:
            per_heavy = 0.95 if plane == 1 else (0.89 if plane == 2 else 0.84)
            carry_crowding_mult *= per_heavy ** unrelated_heavy_carry_count
        light_unrel = max(0, unrelated_pure_carry_count - unrelated_heavy_carry_count)
        if light_unrel > 0:
            per_light = 0.99 if plane == 1 else (0.96 if plane == 2 else 0.93)
            carry_crowding_mult *= per_light ** light_unrel
        if extra_hybrid_carry_count >= 4 and plane >= 2:
            # 仅防止 4+ 名混合副 C 无脑堆砌拼盘
            carry_crowding_mult *= (0.94 if plane == 2 else 0.90) ** (extra_hybrid_carry_count - 3)

        # 核心主 C 装备成型度门槛（温和校正，避免与 equip_dps_mult 叠乘过度）
        carry_gear_readiness_mult = 1.0
        if primary_carry is not None:
            eff_off = primary_fit_offensive_adv + 0.35 * primary_basic_comp
            if plane == 2:
                if eff_off < 1.0:
                    carry_gear_readiness_mult *= 0.90
                elif primary_fit_offensive_adv >= 2:
                    carry_gear_readiness_mult *= 1.03
            elif plane >= 3:
                if primary_fit_offensive_adv == 0:
                    carry_gear_readiness_mult *= 0.74
                elif primary_fit_offensive_adv == 1:
                    carry_gear_readiness_mult *= 0.88
                elif primary_fit_offensive_adv >= 3:
                    carry_gear_readiness_mult *= 1.05
                if primary_carry_star <= 1:
                    carry_gear_readiness_mult *= 0.84
                elif primary_carry_cost <= 2 and primary_carry_star < 3 and primary_fit_offensive_adv < 2:
                    carry_gear_readiness_mult *= 0.88

        triad_compat_dps_mult = 1.0
        triad_compat_ehp_mult = 1.0
        if primary_carry is not None:
            if compatible_support_hits > 0:
                triad_compat_dps_mult *= 1.0 + min(0.08, 0.025 * compatible_support_hits)
            if compatible_sustain_hits > 0:
                triad_compat_ehp_mult *= 1.0 + min(0.09, 0.07 * compatible_sustain_hits)
                triad_compat_dps_mult *= 1.0 + min(0.04, 0.03 * compatible_sustain_hits)

        # 6. 羁绊阶梯乘区（客观审计 P0-6 修复：按进度比例归一化消除密阶白嫖 + 陷阱羁绊封顶 + 少女乐队 1/4 专属 + 千星商会仅计 3★）
        bond_dps_bonus = 0.0
        bond_ehp_bonus = 0.0
        active_bond_tiers = 0
        three_star_qianshang = sum(
            1 for u in field_units if u.star >= 3 and "千星商会" in u.effective_bonds
        )
        for bname, cnt in active_bonds.items():
            eff_cnt = cnt
            if bname == "少女乐队":
                if cnt not in (1, 4):
                    continue
            elif bname == "千星商会":
                eff_cnt = three_star_qianshang
                if eff_cnt <= 0:
                    continue

            tiers = self.bundle.bond_tiers.get(bname) or [2, 4, 6]
            reached = [t for t in tiers if eff_cnt >= t]
            if not reached:
                continue
            tier_idx = len(reached)
            total_tiers = max(1, len(tiers))
            prog = tier_idx / float(total_tiers)  # 0..1 归一化深度，防止 [1..8] 密阶羁绊虚高
            highest = reached[-1]
            active_bond_tiers += 1

            btypes = set(self.bundle.bond_types.get(bname, ()))
            if "陷阱" in btypes:
                # 陷阱羁绊（如云上五骁）严格封顶，绝不成为高输出捷径
                bond_dps_bonus += min(0.05, 0.02 * prog)
                bond_ehp_bonus += min(0.04, 0.02 * prog)
            elif bname == "击破":
                # 击破羁绊中后期受高难韧性条与非直伤乘区限制，显著下调输出倍率防止虚高
                break_scale = 0.85 if plane == 1 else (0.58 if plane == 2 else 0.44)
                bond_dps_bonus += (0.44 * prog + 0.032 * highest) * break_scale
                bond_ehp_bonus += 0.05 * prog
            elif bname in _DEFENSIVE_BONDS or "生存" in btypes:
                bond_ehp_bonus += 0.34 * prog + 0.036 * highest
                bond_dps_bonus += 0.06 * prog
            elif bname in _MECHANISM_BONDS or "输出" in btypes or "进攻" in btypes:
                bond_dps_bonus += 0.50 * prog + 0.042 * highest
                bond_ehp_bonus += 0.08 * prog
            else:
                # 阵营/经济/功能型多阶羁绊（如星间旅人/黄金大饭店等）按归一化深度温和缩放，严格低于核心主攻机制羁绊
                bond_dps_bonus += 0.30 * prog + 0.026 * highest
                bond_ehp_bonus += 0.10 * prog

        # 7. 三职责完整度修正（核心领域先验：缺主C打不死怪，中后期缺生存/前排扛不住高难首领爆发）
        triad_dps_mult = 1.0
        triad_ehp_mult = 1.0
        if has_carry and has_support and has_sustain:
            triad_dps_mult = 1.08
            triad_ehp_mult = 1.12
        else:
            if not has_carry:
                triad_dps_mult *= 0.60
            if not has_sustain and plane >= 3:
                triad_ehp_mult *= 0.36
                triad_dps_mult *= 0.72
            elif not has_sustain and plane == 2:
                triad_ehp_mult *= 0.55
                triad_dps_mult *= 0.85
            elif not has_sustain and plane == 1:
                triad_ehp_mult *= 0.85
            if front_count == 0 and plane >= 2:
                triad_ehp_mult *= 0.72

        # 8. 投资环境 / 投资策略数量带来的中后期隐性成长
        meta_mult = 1.0 + 0.045 * len(modifiers.selected_strategies) + (0.035 if modifiers.selected_env else 0.0)

        team_dps = (
            raw_dps
            * support_amp_mult
            * carry_crowding_mult
            * carry_gear_readiness_mult
            * triad_compat_dps_mult
            * sustain_overstack_dps_mult
            * (1.0 + bond_dps_bonus)
            * triad_dps_mult
            * meta_mult
            * float(modifiers.team_dps_mult)
            * float(modifiers.team_power_mult)
        )
        team_ehp = (
            raw_ehp
            * triad_compat_ehp_mult
            * (1.0 + bond_ehp_bonus)
            * triad_ehp_mult
            * meta_mult
            * float(modifiers.team_ehp_mult)
            * float(modifiers.team_power_mult)
        )
        # 综合战力为双轴几何加权（输出 0.62 + 生存 0.38）
        team_power = (max(1.0, team_dps) ** 0.62) * (max(1.0, team_ehp) ** 0.38) * 1.15

        return {
            "team_dps": team_dps,
            "team_ehp": team_ehp,
            "team_power": team_power,
            "active_bonds": active_bonds,
            "breakdown": {
                "raw_dps": round(raw_dps, 1),
                "raw_ehp": round(raw_ehp, 1),
                "support_amp_mult": round(support_amp_mult, 3),
                "carry_crowding_mult": round(carry_crowding_mult, 3),
                "carry_gear_readiness_mult": round(carry_gear_readiness_mult, 3),
                "primary_fit_offensive_adv": float(primary_fit_offensive_adv),
                "triad_compat_dps_mult": round(triad_compat_dps_mult, 3),
                "triad_compat_ehp_mult": round(triad_compat_ehp_mult, 3),
                "sustain_overstack_dps_mult": round(sustain_overstack_dps_mult, 3),
                "bond_dps_mult": round(1.0 + bond_dps_bonus, 3),
                "bond_ehp_mult": round(1.0 + bond_ehp_bonus, 3),
                "triad_dps_mult": round(triad_dps_mult, 3),
                "triad_ehp_mult": round(triad_ehp_mult, 3),
                "active_bond_tiers": float(active_bond_tiers),
                "specialist_synergy_hits": float(specialist_synergy_hits),
                "unrelated_pure_carry_count": float(unrelated_pure_carry_count),
                "extra_hybrid_carry_count": float(extra_hybrid_carry_count),
                "sustain_count": float(sustain_count),
            },
        }

    def get_enemy_profile(
        self,
        *,
        stage_id: str,
        plane: int,
        node_type: str,
        difficulty: str,
        modifiers: SimActiveModifiers,
        extra_enemy_mult: float = 1.0,
    ) -> Tuple[float, float, float]:
        """返回 (enemy_hp, enemy_dps, enemy_power)。"""
        base_hp, base_dps = _STAGE_ENEMY_BASE.get(stage_id, (60.0 * plane, 30.0 * plane))
        diff_map = self.bundle.combat_benchmark.get("difficulty_map") or {}
        d_cfg = diff_map.get(difficulty) or diff_map.get("A8_20") or {"enemy_hp_mult": 1.0, "enemy_atk_mult": 1.0, "enemy_speed_pct": 0.0}

        # BWIKI 三维敌方系数经平滑指数映射到宏观尺度（避免与我方成长曲线脱节）
        hp_diff = float(d_cfg.get("enemy_hp_mult", 1.0)) ** 0.55
        atk_diff = float(d_cfg.get("enemy_atk_mult", 1.0)) ** 0.50
        spd_mult = 1.0 + (float(d_cfg.get("enemy_speed_pct", 0.0)) + float(modifiers.enemy_speed_pct)) / 250.0

        plane_mult = float(modifiers.plane_enemy_mults.get(plane, 1.0))
        boss_mult = float(modifiers.boss_enemy_mult) if node_type == "boss" else float(getattr(modifiers, "non_boss_enemy_mult", 1.0) or 1.0)
        raw_soft_ehp = max(1.0, float(getattr(modifiers, "enemy_ehp_soft_mult", 1.0) or 1.0))
        # 自动战斗缺陷在前期小队影响温和、中后期多核/大招/拉条/集火体系中完全显现（位面 1: 45% / 位面 2: 80% / 位面 3: 100% 满额 +50%~+100%）
        plane_soft_scale = 0.45 if plane <= 1 else (0.80 if plane == 2 else 1.0)
        soft_ehp_mult = 1.0 + (raw_soft_ehp - 1.0) * plane_soft_scale

        enemy_hp = base_hp * hp_diff * float(modifiers.enemy_hp_mult) * soft_ehp_mult * plane_mult * boss_mult * extra_enemy_mult * self.enemy_global_scale
        enemy_dps = base_dps * atk_diff * spd_mult * float(modifiers.enemy_atk_mult) * plane_mult * boss_mult * extra_enemy_mult * self.enemy_global_scale
        enemy_power = (max(1.0, enemy_hp) ** 0.62) * (max(1.0, enemy_dps) ** 0.38) * 1.15
        return enemy_hp, enemy_dps, enemy_power

    def survival_collapse_factor(self, t_clear: float, t_survive: float) -> float:
        """阵线崩溃因子 S ∈ [0.06, 1.06]：把「存活时间/清场时间」映射为有效输出效率。

        三个物理区间（连续可导，在 s=1.0 与 s=SURVIVAL_WIPE_GATE 处均无跳变）：
          1. s >= 1.0（阵线撑到清场）：S = 1 + 0.05*tanh(0.9*(s-1))，即过度续航让后排
             获得安全输出环境，效率最高 +6%，但绝不无上限膨胀；
          2. 1.0 > s >= 0.55（线性减员期）：单位陆续阵亡，DPS 与剩余 EHP 同比例衰减，
             S = s ** gamma，gamma = 1.35 + 0.55*(1-s)，随崩溃深度加速上抬；
          3. s < 0.55（团灭门控区）：首领 AoE 一轮即可能清掉脆皮主 C，追加
             (s/0.55) ** 0.8 的二次塌陷，最终夹在 0.06 的地板上。
        """
        tc = max(1e-6, float(t_clear))
        ts = max(0.0, float(t_survive))
        s = ts / tc
        if s >= 1.0:
            sf = 1.0 + SURVIVAL_DOMINANCE_BONUS * math.tanh(0.9 * (s - 1.0))
            return min(SURVIVAL_SF_CAP, sf)
        gamma = SURVIVAL_GAMMA_BASE + SURVIVAL_GAMMA_RAMP * (1.0 - s)
        sf = s ** gamma
        if s < SURVIVAL_WIPE_GATE:
            sf *= (s / SURVIVAL_WIPE_GATE) ** SURVIVAL_WIPE_EXP
        return max(SURVIVAL_SF_FLOOR, sf)

    def resolve_battle(
        self,
        *,
        stage_id: str,
        plane: int,
        node_type: str,
        difficulty: str,
        field_units: Sequence[SimUnit],
        modifiers: SimActiveModifiers,
        rng: random.Random,
        extra_enemy_mult: float = 1.0,
    ) -> CombatReport:
        """执行双轴攻防 + 倒计时清场比战斗结算。"""
        team_eval = self.evaluate_team(field_units, modifiers, stage_id=stage_id, plane=plane)
        team_dps = float(team_eval["team_dps"])
        team_ehp = float(team_eval["team_ehp"])
        team_power = float(team_eval["team_power"])
        active_bonds = team_eval["active_bonds"]

        enemy_hp, enemy_dps, enemy_power = self.get_enemy_profile(
            stage_id=stage_id,
            plane=plane,
            node_type=node_type,
            difficulty=difficulty,
            modifiers=modifiers,
            extra_enemy_mult=extra_enemy_mult,
        )

        breakdown = dict(team_eval["breakdown"])
        if team_dps <= 1e-6 or team_ehp <= 1e-6:
            t_clear = float("inf")
            t_survive = 0.0
            survival_factor = SURVIVAL_SF_FLOOR
            clear_time_ratio = 3.0
            win_prob = 0.0
        else:
            # T_clear < 1.0 表示输出足够在 1 个基准倒计时窗口内清场
            t_clear = enemy_hp / team_dps
            # T_survive 表示我方阵线能支撑的时间窗口
            t_survive = team_ehp / max(1.0, enemy_dps)
            # 阵线在清场前崩盘时，按分段加速崩溃模型折损有效输出
            survival_factor = self.survival_collapse_factor(t_clear, t_survive)
            node_cd_delta = (
                float(getattr(modifiers, "boss_countdown_delta_pct", 0.0) or 0.0)
                if node_type == "boss"
                else float(getattr(modifiers, "combat_countdown_delta_pct", 0.0) or 0.0)
            )
            countdown_window = max(0.65, 1.0 + float(modifiers.countdown_delta_pct) + node_cd_delta)
            clear_time_ratio = t_clear / max(0.15, countdown_window * survival_factor)

            z = max(-12.0, min(12.0, (1.0 - clear_time_ratio) / self.sigma))
            win_prob = 1.0 / (1.0 + math.exp(-z))

        if t_clear != float("inf"):
            breakdown["t_clear"] = round(t_clear, 4)
            breakdown["t_survive"] = round(t_survive, 4)
            breakdown["survival_ratio"] = round(t_survive / max(1e-6, t_clear), 4)
            breakdown["survival_factor"] = round(survival_factor, 4)
            breakdown["wipe_gate_active"] = 1.0 if (t_survive / max(1e-6, t_clear)) < SURVIVAL_WIPE_GATE else 0.0

        won = rng.random() < win_prob
        if won:
            hp_loss = 0
        else:
            hp_rules = self.bundle.combat_benchmark.get("hp_loss_rules") or {}
            base_map = hp_rules.get("base_loss_by_plane") or hp_rules.get("base_by_plane") or {"1": 6, "2": 10, "3": 15}
            base_loss = float(base_map.get(f"plane{plane}", base_map.get(str(plane), 8)))
            if node_type == "boss":
                base_loss *= float(hp_rules.get("boss_extra_mult", 1.5) or 1.5)
            deficit = max(0.0, min(2.0, clear_time_ratio - 0.85))
            diff_map = self.bundle.combat_benchmark.get("difficulty_map") or {}
            d_hp_mult = float((diff_map.get(difficulty) or {}).get("hp_loss_mult", 1.0))
            hp_loss = int(round(base_loss * (1.0 + 0.65 * deficit) * d_hp_mult * float(modifiers.hp_loss_mult)))
            hp_loss = max(1, min(35, hp_loss))

        return CombatReport(
            won=won,
            hp_loss=hp_loss,
            win_prob=round(win_prob, 4),
            team_dps=round(team_dps, 1),
            team_ehp=round(team_ehp, 1),
            team_power=round(team_power, 1),
            enemy_power=round(enemy_power, 1),
            clear_time_ratio=round(clear_time_ratio, 3),
            active_bonds=active_bonds,
            breakdown=breakdown,
        )
