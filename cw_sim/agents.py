# -*- coding: utf-8 -*-
"""
cw_sim/agents.py - 高速自博弈智能体与可进化 DNA 参数模型（零外部重依赖）

提供：
1. `HeuristicSelfPlayAgent(dna)`: 纯 Python 毫秒级策略智能体，全流程由可进化 DNA 字典驱动，
   支持「主C↔绑定搭档」「高费通用辅助」「三职责补缺」「主C装备集中与拆装扳手转移」；
2. `RandomBaselineAgent`: 随机基线，用于校验策略是否具备真实正收益。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from cw_sim.combat_model import (
    _MECHANISM_BONDS,
    BACK_ROW_ONLY_ITEMS,
    FRONT_ROW_ONLY_ITEMS,
    SPECIALIST_SUPPORT_RULES,
    SUPPORT_ONLY_NON_CARRY_ITEMS,
    is_defensive_or_support_item,
    is_pure_carry_roles,
    is_viable_late_carry,
)
from cw_sim.guide_prior import evaluate_ally_context_compatibility
from cw_sim.schemas import CharacterSpec, SimUnit

_NON_COMBAT_SHARED_BONDS = frozenset({"奇兽花园", "治疗", "守护", "护盾", "存护"})

DEFAULT_POLICY_DNA: Dict[str, float] = {
    "buy_threshold": 115.0,
    "main_bond_bonus": 42.0,
    "secondary_bond_bonus": 22.0,
    "carry_role_bonus": 26.0,
    "missing_role_bonus": 34.0,
    "pair_upgrade_bonus": 38.0,
    "high_cost_late_bonus": 28.0,
    "partner_binding_bonus": 48.0,
    "partner_prior_weight": 0.65,
    "unrelated_carry_penalty": 58.0,
    "triad_compat_bonus": 24.0,
    "extra_sustain_penalty": 18.0,
    "interest_floor_early": 30.0,
    "interest_floor_mid": 50.0,
    "panic_hp_threshold": 35.0,
    "exp_aggressiveness": 0.65,
    "roll_aggressiveness": 0.55,
    "modal_refresh_threshold": 62.0,
    "encounter_high_risk_hp": 65.0,
}

# 默认高费泛用辅助与典型主C搭档先验（已清除 S1 幽灵角色阮·梅/佩拉，加入 S2 泛用存护丹恒·腾荒与开拓者·欢愉）
DEFAULT_EXCELLENT_SUPPORTS: Tuple[str, ...] = (
    "昔涟", "风堇", "星期日", "知更鸟", "知更鸟·晴歌", "缇宝", "藿藿", "花火", "寒鸦", "丹恒·腾荒", "开拓者·欢愉",
)
DEFAULT_CARRY_PARTNERS: Dict[str, Tuple[str, ...]] = {
    "遐蝶": ("风堇", "长夜月", "缇宝", "昔涟"),
    "阿格莱雅": ("星期日", "知更鸟", "知更鸟·晴歌", "藿藿"),
    "万敌": ("风堇", "符玄", "星期日", "藿藿", "缇宝"),
    "黄泉": ("赛飞儿", "花火", "椒丘", "灵砂"),
    # 战技输出主 C ↔ 刻律德菈专辅体系
    "那刻夏": ("刻律德菈", "星期日", "寒鸦", "花火", "风堇", "藿藿"),
    "瓦尔特": ("刻律德菈", "星期日", "寒鸦", "花火", "灵砂", "风堇"),
    "姬子·启行": ("刻律德菈", "星期日", "藿藿", "知更鸟", "缇宝"),
    "白厄": ("刻律德菈", "星期日", "知更鸟", "藿藿"),
    "大黑塔": ("刻律德菈", "缇宝", "星期日", "灵砂", "风堇"),
    "镜流": ("刻律德菈", "星期日", "白露", "知更鸟", "风堇"),
    # 欢愉 / 巡海 / 双龙吟 / 持续伤害 / 击破 / 追击
    "银狼LV.999": ("星神★阿哈", "真珠", "爻光", "火花", "风堇"),
    "砂金·戏浪": ("星神★阿哈", "真珠", "爻光", "火花", "缇宝"),
    "不死途": ("千冶·刃", "缇宝", "昔涟", "花火", "知更鸟"),
    "丹恒·饮月": ("丹恒·腾荒", "白露", "风堇", "知更鸟·晴歌", "花火"),
    "波提欧": ("忘归人", "大丽花", "雪衣", "灵砂"),
    "流萤": ("忘归人", "大丽花", "雪衣", "灵砂"),
    "乱破": ("忘归人", "大丽花", "雪衣", "灵砂"),
    "飞霄": ("知更鸟", "托帕&账账", "砂金", "缇宝"),
    "海瑟音": ("卡芙卡", "黑天鹅", "藿藿", "风堇"),
    "桂乃芬": ("卡芙卡", "黑天鹅", "椒丘", "藿藿"),
}

# 条件专辅门控（已移除泛用存护丹恒·腾荒，避免非饮月队误罚）
DEFAULT_CONDITIONAL_SUPPORTS: Dict[str, Tuple[str, ...]] = {
    "刻律德菈": ("那刻夏", "瓦尔特", "姬子·启行", "白厄", "大黑塔", "镜流"),
    "卡芙卡": ("黑天鹅", "海瑟音", "桂乃芬", "椒丘", "希露瓦"),
    "忘归人": ("波提欧", "流萤", "乱破", "大丽花", "雪衣"),
    "长夜月": ("遐蝶", "景元", "万敌", "阿格莱雅"),
    "黑天鹅": ("卡芙卡", "海瑟音", "桂乃芬", "椒丘", "希露瓦"),
    "星神★阿哈": ("银狼LV.999", "砂金·戏浪", "火花", "开拓者·欢愉"),
}


class HeuristicSelfPlayAgent:
    """纯 Python 极速自博弈智能体（单局 < 5ms，用于大规模自我迭代与 A/B 实验）。"""

    def __init__(
        self,
        dna: Optional[Dict[str, float]] = None,
        *,
        carry_partners: Optional[Dict[str, Sequence[str]]] = None,
        excellent_supports: Optional[Sequence[str]] = None,
        learned_model: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.dna: Dict[str, float] = dict(DEFAULT_POLICY_DNA)
        if dna:
            for k, v in dna.items():
                self.dna[str(k)] = float(v)
        # 确定性硬化：把 set 固化成 sorted tuple。
        # set 只用于成员判定虽不直接产生随机性，但一旦将来被拿去遍历/抽样/平分排序，
        # 就会随 PYTHONHASHSEED 变化；此处提前消除该隐患（成员判定语义不变）。
        self.carry_partners: Dict[str, Tuple[str, ...]] = {
            k: tuple(sorted({str(x) for x in v}))
            for k, v in (carry_partners or DEFAULT_CARRY_PARTNERS).items()
        }
        self.conditional_supports: Dict[str, Tuple[str, ...]] = {
            k: tuple(sorted({str(x) for x in v}))
            for k, v in DEFAULT_CONDITIONAL_SUPPORTS.items()
        }
        self.excellent_supports: Tuple[str, ...] = tuple(
            sorted({str(x) for x in (excellent_supports or DEFAULT_EXCELLENT_SUPPORTS)})
        )
        # 自博弈迭代学习权重（支持 role_bias / bond_bias / synergy_bias / combo_bias 及主动探索 UCB 偏置）
        lm = learned_model or {}
        self.role_bias: Dict[str, float] = {
            str(k): float(v) for k, v in (lm.get("role_bias") or {}).items()
        }
        self.bond_bias: Dict[str, float] = {
            str(k): float(v) for k, v in (lm.get("bond_bias") or {}).items()
        }
        self.synergy_bias: Dict[str, float] = {
            str(k): float(v) for k, v in (lm.get("synergy_bias") or {}).items()
        }
        self.combo_bias: Dict[Tuple[str, ...], float] = {}
        for ck, cv in (lm.get("combo_bias") or {}).items():
            members = tuple(sorted(x.strip() for x in str(ck).split("+") if x.strip()))
            if len(members) >= 2:
                self.combo_bias[members] = float(cv)
        self.explore_role_bonus: Dict[str, float] = {
            str(k): float(v) for k, v in (lm.get("explore_role_bonus") or {}).items()
        }
        self.explore_bond_bonus: Dict[str, float] = {
            str(k): float(v) for k, v in (lm.get("explore_bond_bonus") or {}).items()
        }
        self.main_bond: str = ""
        self.locked_carry: str = ""
        self._excluded_equip_roles: Dict[str, Set[str]] = {}  # item_name -> forbidden source roles

    def on_match_start(self, env: Any) -> None:
        self.main_bond = ""
        self.locked_carry = ""
        self._excluded_equip_roles = {}

    # ------------------------------------------------------------------
    # 弹窗决策
    # ------------------------------------------------------------------
    def should_refresh_modal(self, modal_kind: str, options: List[Dict[str, Any]], env: Any) -> bool:
        if not options:
            return False
        best_w = max(float(o.get("weight", 50.0) or 50.0) for o in options)
        thresh = self.dna["modal_refresh_threshold"]
        if modal_kind == "protagonist_halo":
            return env.gold >= 15 and best_w < thresh + 10.0
        return best_w < thresh

    def choose_modal_card(self, modal_kind: str, options: List[Dict[str, Any]], env: Any) -> Dict[str, Any]:
        if not options:
            return {}
        if modal_kind == "encounter":
            # 血量健康选高危遭遇拿双倍奖励，低血稳妥选普通遭遇
            want_high = env.hp >= self.dna["encounter_high_risk_hp"]
            for opt in options:
                if (want_high and opt.get("risk") == "high") or (not want_high and opt.get("risk") == "low"):
                    return opt
        if modal_kind == "supply":
            return max(
                options,
                key=lambda o: (
                    self._score_role(str(o.get("hero") or ""), env, plane=2)
                    + (35.0 if str(o.get("item") or "") in env.bundle.emblems else 10.0)
                ),
            )
        return max(options, key=lambda o: float(o.get("weight", 50.0) or 50.0))

    def choose_halo_target(self, env: Any, halo_card: Dict[str, Any]) -> str:
        if not env.field_units:
            return ""
        # 优先给场上主 C 定位且星级/费用最高的角色
        best = max(
            env.field_units,
            key=lambda u: (
                1 if ("主c" in u.role_types or "输出" in u.role_types) else 0,
                u.star,
                u.cost,
                len(u.equipped_items),
            ),
        )
        return best.role_name

    # ------------------------------------------------------------------
    # 角色动态评分（含主羁绊、绑定搭档、泛用高费辅助、三职责补缺与对子升星）
    # ------------------------------------------------------------------
    def _update_main_bond(self, env: Any) -> None:
        all_u = env.field_units + env.bench_units
        if not all_u:
            return
        counts: Dict[str, float] = {}
        for u in all_u:
            w = (1.2 if u.zone != "bench" else 0.7) * (1.0 + 0.35 * (u.star - 1)) * (1.0 + 0.12 * u.cost)
            for b in u.effective_bonds:
                if b == "奇兽花园":
                    continue  # 已从主羁绊池移除
                if "陷阱" in env.bundle.bond_types.get(b, ()):
                    continue  # 跳过手工标定的陷阱羁绊（如云上五骁）
                counts[b] = counts.get(b, 0.0) + w
        if counts:
            # 仅在尚未定型或前期 1-6 之前允许切主羁绊，中后期保持定力
            if not self.main_bond or env.round_index <= 4:
                self.main_bond = max(
                    counts.items(),
                    key=lambda kv: (
                        kv[1]
                        + self.bond_bias.get(kv[0], 0.0) * 0.08
                        + self.explore_bond_bonus.get(kv[0], 0.0) * 0.12
                    ),
                )[0]

    def _missing_role_types(self, env: Any) -> Set[str]:
        present: Set[str] = set()
        for u in env.field_units + env.bench_units:
            for rt in u.role_types:
                present.add(rt)
            if "治疗" in u.effective_bonds or "守护" in u.effective_bonds:
                present.add("生存")
        return {"主c", "辅助", "生存"} - present

    def _get_primary_carry_unit(self, env: Any, *, plane: int) -> Optional[SimUnit]:
        """识别并锁定当前唯一核心主 C（优先光环/主羁绊/高星/高装备/纯主C，中后期保持定力避免多核互抢）。"""
        all_u = list(env.field_units) + list(env.bench_units)
        carries = [u for u in all_u if ("主c" in u.role_types or "输出" in u.role_types)]
        if not carries:
            self.locked_carry = ""
            return None

        halo_targets = {t for _, t in env.modifiers.selected_halos if t}
        basic_set = set(env.bundle.basic_items)

        def _rank(u: SimUnit) -> Tuple[int, int, int, int, int, int, int, int, int]:
            adv_eq = sum(1 for it in u.equipped_items if it and it not in basic_set)
            in_main = 1 if (self.main_bond and self.main_bond in u.effective_bonds) else 0
            is_locked_same = 1 if (self.locked_carry and u.role_name == self.locked_carry) else 0
            viable_late = 1 if is_viable_late_carry(u.role_name, u.cost, u.role_types, u.effective_bonds) else 0
            # 主动探索期允许高 UCB 目标主 C（尤其是 3~5 费中后期大 C）接管核心主 C 位，避免低费打工卡永久锁死探索
            ucb_pri = 1 if (viable_late and self.explore_role_bonus.get(u.role_name, 0.0) >= 14.0 and u.cost >= 3) else 0
            # 仅对合格中后期主 C 给予黏性保护；弱势 1~2 费打工卡/椒丘绝不锁死主核位置，随时让位给合格后期主 C
            sticky = 1 if (viable_late and is_locked_same and not ucb_pri and (plane >= 2 or u.star >= 2 or adv_eq >= 1)) else 0
            return (
                1 if u.role_name in halo_targets else 0,
                viable_late,
                ucb_pri,
                sticky,
                in_main,
                u.star,
                adv_eq,
                1 if is_pure_carry_roles(u.role_types, u.effective_bonds) else 0,
                u.cost,
            )

        best = max(carries, key=_rank)
        best_viable = is_viable_late_carry(best.role_name, best.cost, best.role_types, best.effective_bonds)
        # 仅当识别到的主 C 具备后期主核资格时才锁定；弱势低费过渡卡不锁核，便于中后期平滑换核
        if best_viable:
            if plane >= 2 or best.star >= 2 or any(it not in basic_set for it in best.equipped_items) or best.role_name in halo_targets:
                self.locked_carry = best.role_name
            elif not self.locked_carry:
                self.locked_carry = best.role_name
        else:
            self.locked_carry = ""
        return best

    def _is_ally_compatible_with_carry(self, role_name: str, spec: CharacterSpec, primary_carry: Optional[SimUnit], env: Any) -> bool:
        """判断辅助/生存位是否与当前核心主 C 存在真实机制或羁绊适配性。"""
        if primary_carry is None or role_name == primary_carry.role_name:
            return False
        pc_name = primary_carry.role_name
        if role_name in self.carry_partners.get(pc_name, ()):
            return True
        spec_rule = SPECIALIST_SUPPORT_RULES.get(role_name)
        if spec_rule and pc_name in spec_rule["targets"]:
            return True
        pc_bonds = set(primary_carry.effective_bonds) - _NON_COMBAT_SHARED_BONDS
        c_bonds = set(spec.bonds) - _NON_COMBAT_SHARED_BONDS
        return bool(pc_bonds & c_bonds)

    def _is_unrelated_pure_carry(self, role_name: str, spec: CharacterSpec, primary_carry: Optional[SimUnit]) -> bool:
        """判断候选角色是否为与当前核心主 C 无机制关联的纯主 C（仅同阵营标签如星间旅人不算机制关联）。"""
        if primary_carry is None or role_name == primary_carry.role_name:
            return False
        if not is_pure_carry_roles(spec.role_types, spec.bonds):
            return False
        pc_name = primary_carry.role_name
        if role_name in self.carry_partners.get(pc_name, ()) or pc_name in self.carry_partners.get(role_name, ()):
            return False
        pc_mech = set(primary_carry.effective_bonds) & _MECHANISM_BONDS
        c_mech = set(spec.bonds) & _MECHANISM_BONDS
        return not bool(pc_mech & c_mech)

    def _score_role(self, role_name: str, env: Any, *, plane: int) -> float:
        spec: Optional[CharacterSpec] = env.bundle.characters.get(role_name)
        if spec is None:
            return 0.0

        score = 80.0 + spec.cost * (4.0 if plane == 1 else (7.0 if plane == 2 else 10.0))
        active_bonds = env.combat_model.compute_active_bonds(env.field_units)
        all_owned = env.field_units + env.bench_units
        owned_names = {u.role_name for u in all_owned}
        owned_copies = sum(u.copies_consumed for u in all_owned if u.role_name == role_name)
        primary_carry = self._get_primary_carry_unit(env, plane=plane)
        pc_name = primary_carry.role_name if primary_carry is not None else ""

        is_carry = "主c" in spec.role_types or "输出" in spec.role_types
        is_pure_carry = is_pure_carry_roles(spec.role_types, spec.bonds)
        is_viable_carry = is_viable_late_carry(role_name, spec.cost, spec.role_types, spec.bonds)
        pc_viable = (
            is_viable_late_carry(
                primary_carry.role_name,
                primary_carry.cost,
                primary_carry.role_types,
                primary_carry.effective_bonds,
            )
            if primary_carry is not None
            else False
        )
        is_support = "辅助" in spec.role_types
        is_sustain = "生存" in spec.role_types or bool({"治疗", "守护"} & set(spec.bonds))

        # 1. 主/副羁绊加权
        if self.main_bond and self.main_bond in spec.bonds:
            score += self.dna["main_bond_bonus"]
        elif any(active_bonds.get(b, 0) >= 1 for b in spec.bonds):
            score += self.dna["secondary_bond_bonus"]

        # 2. 单核主 C 排他、低费软约束惩罚与三职责补缺：
        #    - 无合格主 C 或命中当前合格唯一主 C 时给予主 C 加权；
        #    - 1/2 费非白名单输出卡（除景元/那刻夏/瓦尔特/大黑塔外）及椒丘等弱势功能副 C 施加软约束惩罚：
        #      位面 1 保留过渡价值，位面 2/3 不再当作单核主 C 追买，而是引导向合格后期主 C 平滑换核；
        #    - 若当前场上只有弱势打工主 C，放行所有合格中后期主 C 在位面 1~3 接管主核。
        if is_carry:
            if not is_viable_carry:
                # 弱势低费/功能型挂名输出软约束：保留前期过渡与同体系羁绊辅助价值，抑制后期当主 C 追星；
                # 若同时属于与当前合格主 C 无关的纯主 C（如已有大黑塔时刷出流萤/波提欧），仍叠加完整的无关纯主 C 排斥惩罚。
                if pc_viable and self._is_unrelated_pure_carry(role_name, spec, primary_carry):
                    unrel_pen = float(self.dna.get("unrelated_carry_penalty", 58.0))
                    if plane == 1:
                        score -= unrel_pen * (0.75 if primary_carry.star >= 2 else 0.35) + 6.0
                    elif plane == 2:
                        score -= unrel_pen + 16.0
                    else:
                        score -= unrel_pen * 1.35 + 24.0
                elif plane == 1:
                    score += self.dna["carry_role_bonus"] * 0.45 - 6.0
                elif pc_viable and self._is_ally_compatible_with_carry(role_name, spec, primary_carry, env):
                    score -= 6.0 if plane == 2 else 10.0
                else:
                    score -= 16.0 if plane == 2 else 28.0
            elif primary_carry is None or role_name == pc_name:
                score += self.dna["carry_role_bonus"]
                if role_name == pc_name and plane >= 2:
                    score += 14.0
            elif not pc_viable:
                # 当前场上仅有弱势过渡主 C：立刻放行合格后期主 C（景元/那刻夏/瓦尔特/大黑塔 或 3~5 费大 C）接管！
                score += self.dna["carry_role_bonus"] * (1.05 if is_pure_carry else 0.70)
            elif self._is_unrelated_pure_carry(role_name, spec, primary_carry):
                unrel_pen = float(self.dna.get("unrelated_carry_penalty", 58.0))
                # 探索期高 UCB 目标 3~5 费大 C 或低星低费过渡时刷出高费纯主 C，放行换核
                is_high_cost_pivot = (
                    primary_carry.cost <= 2
                    and primary_carry.star <= 2
                    and spec.cost >= 3
                    and (
                        self.explore_role_bonus.get(role_name, 0.0) >= 12.0
                        or (primary_carry.star == 1 and spec.cost >= primary_carry.cost + 2)
                        or (plane >= 2 and spec.cost == 5 and is_pure_carry and self.role_bias.get(role_name, 0.0) >= 2.0)
                    )
                )
                if is_high_cost_pivot:
                    score += self.dna["carry_role_bonus"] * 0.85
                elif plane == 1:
                    score -= unrel_pen * (0.75 if primary_carry.star >= 2 else 0.35)
                elif plane == 2:
                    score -= unrel_pen
                else:
                    score -= unrel_pen * 1.35
            elif is_pure_carry and plane >= 2:
                # 同机制共生双核（如大黑塔+那刻夏、遐蝶+万敌）放行
                if primary_carry.star == 1 and spec.cost >= primary_carry.cost + 2 and plane == 2:
                    score += self.dna["carry_role_bonus"] * 0.55
                else:
                    score += self.dna["carry_role_bonus"] * 0.20
            elif not is_pure_carry:
                # 4~5 费兼具辅助词条的副 C（如缇宝/希露瓦/卡芙卡/姬子·启行）作为功能副手小幅加分
                score += self.dna["carry_role_bonus"] * 0.35

        missing = self._missing_role_types(env)
        if missing & set(spec.role_types):
            score += self.dna["missing_role_bonus"]
        elif "生存" in missing and ({"治疗", "守护"} & set(spec.bonds)):
            score += self.dna["missing_role_bonus"]

        # 3. 辅助/生存 ↔ 核心主 C 真实适配性加权（降低静态先验占比，让模型发掘出的高胜率组合能反超先验）
        triad_bonus = float(self.dna.get("triad_compat_bonus", 24.0))
        prior_w = max(0.15, min(1.2, float(self.dna.get("partner_prior_weight", 0.65))))
        partner_matched = False
        if pc_name and role_name in self.carry_partners.get(pc_name, ()):
            score += self.dna["partner_binding_bonus"] * prior_w
            partner_matched = True
        elif primary_carry is None:
            for carry_name, partners in self.carry_partners.items():
                if carry_name in owned_names and role_name in partners:
                    score += self.dna["partner_binding_bonus"] * 0.65 * prior_w
                    partner_matched = True
                    break

        if (is_support or is_sustain) and not partner_matched and self._is_ally_compatible_with_carry(role_name, spec, primary_carry, env):
            score += triad_bonus

        if role_name in self.conditional_supports:
            targets = self.conditional_supports[role_name]
            # 专辅只看是否适配核心主 C（或前期尚未锁核时场上任意适配主 C），杜绝乱上
            if pc_name:
                if pc_name not in targets:
                    score -= 36.0
            elif not any(t in owned_names for t in targets):
                score -= 32.0
        elif not partner_matched and is_carry and (primary_carry is None or role_name == pc_name):
            # 反向成体系引导：若已持有专辅（如刻律德菈）且尚未锁其它主 C，其适配主 C 获得联动加权
            for sup_name, targets in self.conditional_supports.items():
                if sup_name in owned_names and role_name in targets:
                    score += self.dna["partner_binding_bonus"] * 0.60 * prior_w
                    break

        # 生存位互补策略（客观审计 P1-1 修复：A8_20 高难鼓励「1 盾 + 1 奶」双生存，仅抑制第 3+ 个或同质无羁绊冗余奶）
        if is_sustain and role_name not in owned_names:
            owned_sustains = [
                u for u in all_owned
                if ("生存" in u.role_types or bool({"治疗", "守护"} & set(u.effective_bonds)))
            ]
            if owned_sustains:
                best_sus = max(owned_sustains, key=lambda u: (u.star, u.cost))
                cand_is_shield = bool({"守护", "护盾", "存护"} & set(spec.bonds))
                owned_has_shield = any(bool({"守护", "护盾", "存护"} & set(u.effective_bonds)) for u in owned_sustains)
                owned_has_healer = any(not bool({"守护", "护盾", "存护"} & set(u.effective_bonds)) for u in owned_sustains)
                is_hetero_complement = (len(owned_sustains) == 1) and (
                    (cand_is_shield and not owned_has_shield) or ((not cand_is_shield) and not owned_has_healer)
                )
                cand_compat = self._is_ally_compatible_with_carry(role_name, spec, primary_carry, env)
                if is_hetero_complement and plane >= 2:
                    # 位面 2+ 补齐「盾 + 奶」互补双生存，给予正向鼓励
                    score += 12.0
                elif len(owned_sustains) == 1 and cand_compat:
                    pass
                else:
                    best_sus_spec = env.bundle.characters.get(best_sus.role_name)
                    best_compat = (
                        self._is_ally_compatible_with_carry(best_sus.role_name, best_sus_spec, primary_carry, env)
                        if best_sus_spec is not None
                        else False
                    )
                    is_clear_upgrade = (
                        (spec.cost >= best_sus.cost + 2 and best_sus.star <= 1)
                        or (cand_compat and not best_compat and spec.cost >= best_sus.cost)
                    )
                    if not is_clear_upgrade:
                        pen_mult = 0.55 if len(owned_sustains) == 1 else 1.5
                        score -= float(self.dna.get("extra_sustain_penalty", 18.0)) * pen_mult

        # 4. 零硬编码官方攻略结构先验（香农熵通辅 + 经验贝叶斯条件 PMI）：
        #    - 自动识别跨羁绊高熵通辅（如缇宝/昔涟/千冶·刃/风堇/藿藿/花火/符玄/开拓者·欢愉/丹恒·腾荒），无需在主羁绊内也享有完整辅助地位；
        #    - 自动识别跨体系无用专辅错配（如刻律德菈落入欢愉/银狼体系），施加平滑错配惩罚并切断全局 role_bias 泄漏！
        guide_prior = getattr(env.bundle, "guide_prior", None) or {}
        shares_pc_bond = bool(
            primary_carry is not None
            and ((set(primary_carry.effective_bonds) - _NON_COMBAT_SHARED_BONDS) & (set(spec.bonds) - _NON_COMBAT_SHARED_BONDS))
        )
        ally_ctx_compat: Optional[Dict[str, Any]] = None
        if (is_support or is_sustain) and not is_pure_carry and role_name != pc_name:
            ally_ctx_compat = evaluate_ally_context_compatibility(
                guide_prior,
                role_name,
                primary_carry=pc_name,
                main_bond=self.main_bond,
                shares_combat_bond=shares_pc_bond,
                is_sustain=is_sustain,
            )
            if ally_ctx_compat["status"] == "universal":
                # 数据自动发现的跨体系通辅/通生存：中后期（Lv6+ / 位面2+）作为核心「辅助/生存」拼图加分
                if plane >= 2 or env.level >= 6:
                    score += self.dna["high_cost_late_bonus"] * (0.65 + 0.45 * ally_ctx_compat["compat_score"])
            elif ally_ctx_compat["status"] == "matched" and not partner_matched:
                score += triad_bonus * (0.55 + 0.45 * ally_ctx_compat["compat_score"])
            elif ally_ctx_compat["status"] == "mismatch" and not partner_matched:
                # 跨体系无用专辅软惩罚（防止过拟合乱买，如欢愉队乱抓刻律德菈）
                score += ally_ctx_compat["compat_score"] * (34.0 if plane >= 2 else 14.0)
        elif (plane >= 2 or env.level >= 6) and role_name in self.excellent_supports:
            score += self.dna["high_cost_late_bonus"]

        # 5. 已持有对子/升星加权（无关纯主 C 绝不追星；弱势低费/功能输出在位面 2+ 不盲目追 3★ 浪费经济）
        is_unrel_pure = self._is_unrelated_pure_carry(role_name, spec, primary_carry)
        weak_chase_mult = 0.35 if (is_carry and not is_viable_carry and plane >= 2 and owned_copies >= 3) else 1.0
        if not is_unrel_pure and owned_copies >= 2 and role_name not in env.get_three_star_roles():
            score += self.dna["pair_upgrade_bonus"] * weak_chase_mult
        elif not is_unrel_pure and owned_copies == 1:
            score += self.dna["pair_upgrade_bonus"] * 0.45 * weak_chase_mult

        # 6. 自博弈迭代学习偏置（核心防过拟合改进：对非通辅的全局正向 role_bias 施加攻略上下文门控 bias_gate，
        #    杜绝某专辅在 A 体系的高胜率泄漏到完全不适配的 B 体系！）
        if self.role_bias:
            rb_val = self.role_bias.get(role_name, 0.0)
            if rb_val > 0.0 and ally_ctx_compat is not None and (pc_name or self.main_bond):
                rb_val *= float(ally_ctx_compat.get("bias_gate", 1.0))
            score += rb_val
        if self.bond_bias and spec.bonds:
            score += max((self.bond_bias.get(b, 0.0) for b in spec.bonds), default=0.0) * 0.65
        if self.synergy_bias and pc_name and role_name != pc_name:
            if (is_support or is_sustain) and not is_pure_carry:
                pair_key = f"{role_name}|{pc_name}" if role_name < pc_name else f"{pc_name}|{role_name}"
                score += self.synergy_bias.get(pair_key, 0.0)
            elif is_carry and primary_carry is None:
                # 尚未有主 C 时，参考场上已持有辅助/生存位与候选主 C 的残差适配度
                syn_gain = 0.0
                for u in all_owned:
                    if u.role_name == role_name:
                        continue
                    u_is_ally = ("辅助" in u.role_types) or ("生存" in u.role_types) or bool({"治疗", "守护"} & set(u.effective_bonds))
                    if not u_is_ally:
                        continue
                    pair_key = f"{role_name}|{u.role_name}" if role_name < u.role_name else f"{u.role_name}|{role_name}"
                    w = self.synergy_bias.get(pair_key, 0.0)
                    if abs(w) > abs(syn_gain):
                        syn_gain = w
                score += syn_gain

        # 7. 发掘出的高胜率 2~3 人核心组合激励（主动引导模型凑齐经过验证的高胜率核心拼图）
        if self.combo_bias and owned_names:
            best_combo_gain = 0.0
            for members, c_val in self.combo_bias.items():
                if role_name not in members:
                    continue
                others = [m for m in members if m != role_name]
                matched_others = sum(1 for m in others if m in owned_names)
                if matched_others == len(others):
                    gain = c_val
                elif matched_others >= 1:
                    gain = c_val * (0.45 * matched_others / max(1, len(others)))
                else:
                    continue
                if abs(gain) > abs(best_combo_gain):
                    best_combo_gain = gain
            score += best_combo_gain

        # 8. 主动探索 UCB 偏置（仅在训练探索阶段非空，引导模型跳出局部舒适区尝试更多主C/羁绊）
        if self.explore_role_bonus and (primary_carry is None or role_name == pc_name or not is_unrel_pure):
            score += self.explore_role_bonus.get(role_name, 0.0)
        if self.explore_bond_bonus and spec.bonds:
            score += max((self.explore_bond_bonus.get(b, 0.0) for b in spec.bonds), default=0.0) * 0.70

        return score

    def _score_unit(self, unit: SimUnit, env: Any, *, plane: int) -> float:
        spec = env.bundle.characters.get(unit.role_name)
        primary_carry = self._get_primary_carry_unit(env, plane=plane)
        base = self._score_role(unit.role_name, env, plane=plane)
        # 若该单位是前期过渡留下的「无关纯主 C」：中后期强制剥离星级留场红利并额外扣分，促使其被立刻换下
        if spec is not None and self._is_unrelated_pure_carry(unit.role_name, spec, primary_carry):
            if plane >= 2:
                return base + (unit.star - 1) * 14.0 + len(unit.equipped_items) * 8.0 - (48.0 if plane == 2 else 82.0)
            return base + (unit.star - 1) * 32.0 + len(unit.equipped_items) * 12.0 - 15.0
        return (
            base
            + (unit.star - 1) * 52.0
            + len(unit.equipped_items) * 20.0
        )

    # ------------------------------------------------------------------
    # 整备主循环（商店买/卖/升人口/D牌 + 上阵替换 + 主 C 装备集中）
    # ------------------------------------------------------------------
    def _optimize_board(self, env: Any, plane: int) -> List[str]:
        acts: List[str] = []
        attempts = 0
        max_attempts = max(4, len(env.bench_units) + 2)
        while env.current_pop < env.max_pop and env.bench_units and attempts < max_attempts:
            if getattr(env, "prep_budget_exhausted", False):
                break
            attempts += 1
            field_names = {u.role_name for u in env.field_units}
            if not getattr(env.config, "allow_duplicate_deploy", False):
                cands = [u for u in env.bench_units if u.role_name not in field_names]
            else:
                cands = list(env.bench_units)
            if not cands:
                break
            best = max(
                cands,
                key=lambda u: self._score_unit(u, env, plane=plane) - (40.0 if u.role_name in field_names else 0.0),
            )
            if env.deploy_unit(best.uid):
                acts.append(f"deploy:{best.role_name}")
            elif getattr(env, "prep_budget_exhausted", False):
                break

        for _ in range(4):
            if not env.bench_units or not env.field_units or getattr(env, "prep_budget_exhausted", False):
                break
            field_names = {u.role_name for u in env.field_units}
            cands = [u for u in env.bench_units if u.role_name not in field_names]
            if not cands:
                break
            best_b = max(cands, key=lambda u: self._score_unit(u, env, plane=plane))
            worst_f = min(env.field_units, key=lambda u: self._score_unit(u, env, plane=plane))
            if self._score_unit(best_b, env, plane=plane) >= self._score_unit(worst_f, env, plane=plane) + 15.0:
                if env.replace_field_unit(best_b.uid, worst_f.uid):
                    acts.append(f"replace:{worst_f.role_name}->{best_b.role_name}")
                    continue
            break
        return acts

    @staticmethod
    def _is_emblem_item(item_name: str, env: Any) -> bool:
        return bool(item_name and (item_name in env.bundle.emblems or "星徽" in item_name))

    @staticmethod
    def _is_item_unsuitable_for_unit(item_name: str, unit: SimUnit, env: Any) -> bool:
        """判断成装穿在目标单位上是否属于不适配错装（如大黑塔穿信心注入器、姬子穿肉甲、前排穿后排限定装）。"""
        base = item_name[:-3] if item_name.endswith("·特权") else item_name
        spec = env.bundle.characters.get(unit.role_name)
        rec_items = set(spec.recommended_items) if spec else set()
        if item_name in rec_items or base in rec_items:
            return False
        is_carry = "主c" in unit.role_types or "输出" in unit.role_types
        if is_carry and is_defensive_or_support_item(item_name, unit.role_name, unit.effective_bonds):
            return True
        if unit.zone == "front" and base in BACK_ROW_ONLY_ITEMS:
            return True
        if unit.zone == "back" and base in FRONT_ROW_ONLY_ITEMS:
            return True
        return False

    def _manage_equipment(self, env: Any, plane: int) -> List[str]:
        acts: List[str] = []
        if not env.field_units or getattr(env, "prep_budget_exhausted", False):
            return acts

        # 确定全队唯一核心主 C（优先锁定主C / 纯主C / 光环 / 高星 / 高费，绝不让 1 费过渡挂件抢占装备序列）
        pc_all = self._get_primary_carry_unit(env, plane=plane)
        locked_pc_name = pc_all.role_name if pc_all is not None else self.locked_carry
        halo_targets = {t for _, t in env.modifiers.selected_halos if t}
        ordered = sorted(
            env.field_units,
            key=lambda u: (
                1 if (locked_pc_name and u.role_name == locked_pc_name) else 0,
                1 if u.role_name in halo_targets else 0,
                1 if is_pure_carry_roles(u.role_types, u.effective_bonds) else 0,
                1 if ("主c" in u.role_types or "输出" in u.role_types) else 0,
                u.star,
                u.cost,
                self._score_unit(u, env, plane=plane),
            ),
            reverse=True,
        )
        primary_carry = ordered[0]
        basic_set = set(env.bundle.basic_items)
        support_order = sorted(
            [u for u in ordered if u is not primary_carry],
            key=lambda u: (
                1 if ("生存" in u.role_types or bool({"治疗", "守护"} & set(u.effective_bonds))) else 0,
                1 if "辅助" in u.role_types else 0,
                u.star,
                u.cost,
            ),
            reverse=True,
        )

        def _is_fit_offensive_adv(it_name: str, unit: SimUnit) -> bool:
            if not it_name or it_name in basic_set or self._is_emblem_item(it_name, env):
                return False
            return not self._is_item_unsuitable_for_unit(it_name, unit, env)

        # 1A. 若核心主 C 自身穿了不适配错装（肉甲/信心注入器/错排装）或被星徽占格，且持有拆装扳手：
        #     直接拆主 C，把错装/星徽禁回穿并分流给辅助/前排，所有输出装立刻回穿主 C！
        if env.wrench_count > 0 and primary_carry.equipped_items:
            bad_on_carry = [
                it for it in primary_carry.equipped_items
                if it not in basic_set
                and (
                    self._is_item_unsuitable_for_unit(it, primary_carry, env)
                    or self._is_emblem_item(it, env)
                )
            ]
            has_bag_carry_fit = any(_is_fit_offensive_adv(it, primary_carry) for it in env.bag_items)
            has_open_ally = any(len(u.equipped_items) < 3 for u in support_order)
            if bad_on_carry and (has_bag_carry_fit or has_open_ally):
                detached = env.use_wrench_detach(primary_carry.uid)
                if detached:
                    for bad_it in bad_on_carry:
                        self._excluded_equip_roles.setdefault(bad_it, set()).add(primary_carry.role_name)
                    acts.append(f"wrench_clean:{primary_carry.role_name}({','.join(bad_on_carry)})")

        # 1B. 若有拆装扳手且核心主 C 有效输出成装不足 3 件：
        #     在位面 2+ 从其它低优先级单位（如前期过渡卡）剥离输出成装集中转移给核心主 C！
        pc_off_cnt = sum(1 for it in primary_carry.equipped_items if _is_fit_offensive_adv(it, primary_carry))
        if env.wrench_count > 0 and pc_off_cnt < 3 and len(primary_carry.equipped_items) < 3 and plane >= 2:
            donor = next(
                (
                    u for u in reversed(ordered[1:])
                    if any(_is_fit_offensive_adv(it, primary_carry) for it in u.equipped_items)
                    and (u.cost <= 3 or len(u.equipped_items) >= 2)
                ),
                None,
            )
            if donor is not None:
                detached = env.use_wrench_detach(donor.uid)
                if detached:
                    for it in detached:
                        self._excluded_equip_roles.setdefault(it, set()).add(donor.role_name)
                    acts.append(f"wrench:{donor.role_name}({len(detached)})->{primary_carry.role_name}")

        # 2. 背包三类装备严格分流：
        #    (A) 星徽 -> 优先给辅助/前排凑羁绊，绝不轻易占用核心主 C 输出槽；
        #    (B) 防御/生存/纯辅助成装 -> 严格分流给前排生存/辅助位；
        #    (C) 输出成装 & 输出散件 -> 100% 优先灌给核心主 C 直到满 3 输出成装！
        for _ in range(18):
            if not env.bag_items or getattr(env, "prep_budget_exhausted", False):
                break
            progressed = False
            bag_near_full = len(env.bag_items) >= env.config.max_bag_items - 1
            pc_has_open_slot = len(primary_carry.equipped_items) < 3

            for b_idx, item_name in enumerate(list(env.bag_items)):
                forbidden = self._excluded_equip_roles.get(item_name, set())
                chosen: Optional[SimUnit] = None
                is_emblem = self._is_emblem_item(item_name, env)

                if is_emblem:
                    # 星徽优先给辅助/挂件位凑羁绊，绝不抢占主 C 珍贵输出格
                    for h in support_order:
                        if h.role_name not in forbidden and len(h.equipped_items) < 3:
                            chosen = h
                            break
                    if chosen is None and bag_near_full and primary_carry.role_name not in forbidden and pc_has_open_slot:
                        chosen = primary_carry
                elif item_name in basic_set:
                    # 优先给核心主 C 合成「适配输出成装」；主 C 未满 3 格且能合成好装时绝不被辅助截胡
                    for h in ordered:
                        if h.role_name in forbidden:
                            continue
                        if h is not primary_carry and pc_has_open_slot and not bag_near_full:
                            # 主 C 身上已有散件可等合成时，先保护散件不随便丢给辅助
                            if any(ex in basic_set for ex in primary_carry.equipped_items):
                                continue
                        can_good_synth = False
                        for ex in h.equipped_items:
                            if ex in basic_set:
                                adv = env.bundle.synthesis_recipes.get(tuple(sorted((item_name, ex))))
                                if adv and not self._is_item_unsuitable_for_unit(adv, h, env):
                                    can_good_synth = True
                                    break
                        if can_good_synth:
                            chosen = h
                            break
                    if chosen is None and (len(env.bag_items) >= 2 or plane >= 2):
                        # 无立即可合成配方时：输出向散件优先挂主 C 等合成；肉/防向散件（量产型装甲/生命之花）优先给前排生存
                        is_def_basic = item_name in ("量产型装甲", "生命之花")
                        pref_b = (support_order + [primary_carry]) if is_def_basic else ([primary_carry] + support_order)
                        for h in pref_b:
                            if h.role_name in forbidden or len(h.equipped_items) >= 3:
                                continue
                            # 主 C 身上已经有散件时不要再硬塞防御散件，避免合出肉甲
                            if h is primary_carry and is_def_basic and any(ex in basic_set for ex in h.equipped_items):
                                continue
                            chosen = h
                            break
                else:
                    # 非星徽成装：防装/纯辅装严格分流给辅助/生存位；输出成装 100% 优先给核心主 C！
                    is_def_sup = is_defensive_or_support_item(item_name, primary_carry.role_name)
                    if is_def_sup:
                        for h in support_order:
                            if h.role_name in forbidden or len(h.equipped_items) >= 3:
                                continue
                            if self._is_item_unsuitable_for_unit(item_name, h, env):
                                continue
                            chosen = h
                            break
                    else:
                        # 输出成装：核心主 C 只要适配且未满 3 格，必须第一顺位拿到！
                        if (
                            primary_carry.role_name not in forbidden
                            and pc_has_open_slot
                            and not self._is_item_unsuitable_for_unit(item_name, primary_carry, env)
                        ):
                            chosen = primary_carry
                        else:
                            for h in ordered[1:]:
                                if h.role_name in forbidden or len(h.equipped_items) >= 3:
                                    continue
                                if self._is_item_unsuitable_for_unit(item_name, h, env):
                                    continue
                                chosen = h
                                break
                    # 背包快溢出时的最后兜底
                    if chosen is None and bag_near_full:
                        fallback_order = (support_order + [primary_carry]) if is_def_sup else ordered
                        for h in fallback_order:
                            if h.role_name not in forbidden and len(h.equipped_items) < 3:
                                chosen = h
                                break

                if chosen is not None and env.equip_bag_item(b_idx, chosen.uid):
                    acts.append(f"equip:{item_name}->{chosen.role_name}")
                    progressed = True
                    break
            if not progressed:
                break
        return acts

    def act_prep(self, env: Any, *, stage_id: str, plane: int, node_type: str) -> List[str]:
        acts: List[str] = []
        self._excluded_equip_roles.clear()
        acts.extend(self._optimize_board(env, plane))
        self._update_main_bond(env)

        buy_thresh = self.dna["buy_threshold"]
        panic = env.hp <= self.dna["panic_hp_threshold"] or (plane == 3 and env.round_index >= len(env.bundle.stage_flow) - 3)
        gold_floor = 0 if panic else int(self.dna["interest_floor_early"] if plane == 1 else self.dna["interest_floor_mid"])

        for _ in range(env.config.max_shop_steps_per_round):
            if getattr(env, "prep_budget_exhausted", False):
                break
            self._update_main_bond(env)
            # 1. 商店买牌（评分达标、或场上同名升星、或人口不足补人；跳过 OCR 漏识别槽位；允许满席直合升星！）
            bought_any = False
            field_names = {u.role_name for u in env.field_units}
            avail_slots = [
                s for s in env.shop_slots
                if not s.purchased and not getattr(s, "ocr_missed", False) and s.cost <= env.gold
            ]
            avail_slots.sort(key=lambda s: self._score_role(s.role_name, env, plane=plane), reverse=True)

            for slot in avail_slots:
                if getattr(env, "prep_budget_exhausted", False):
                    break
                if slot.cost > env.gold:
                    continue
                sc = self._score_role(slot.role_name, env, plane=plane)
                need_pop = env.current_pop + len(env.bench_units) < env.max_pop
                should_buy = (
                    sc >= buy_thresh
                    or (slot.role_name in field_names and sc >= buy_thresh - 20.0)
                    or need_pop
                )
                if not should_buy:
                    continue

                # 备战席满时：若能直接 3 合 1 则无需腾位；否则卖掉最弱备战席角色腾位
                if len(env.bench_units) >= env.config.bench_size and not env.can_immediate_merge(slot.role_name):
                    worst_b = min(env.bench_units, key=lambda u: self._score_unit(u, env, plane=plane))
                    if sc > self._score_unit(worst_b, env, plane=plane) + 12.0:
                        env.sell_unit(worst_b.uid)
                        acts.append(f"sell:{worst_b.role_name}")
                    else:
                        continue

                if env.buy_shop_slot(slot.slot_idx):
                    acts.append(f"buy:{slot.role_name}")
                    bought_any = True
                    acts.extend(self._optimize_board(env, plane))

            if bought_any:
                continue

            # 2. 满息余钱或危机时：升人口 vs 刷商店分流
            exp_cost = int(env.bundle.economy.get("buy_exp_cost", 4))
            ref_cost = env.refresh_cost
            want_exp = (
                env.level < env.max_level
                and env.gold - exp_cost >= gold_floor
                and (env.level < 8 or (plane == 3 and env.level < 9))
                and (env.rng.random() < self.dna["exp_aggressiveness"] or env.level < 6)
            )
            if want_exp and env.buy_exp():
                acts.append(f"buy_exp:Lv{env.level}")
                acts.extend(self._optimize_board(env, plane))
                continue

            can_roll = (
                env.modifiers.free_refreshes_banked > 0
                or (env.gold - ref_cost >= gold_floor and (panic or env.level >= 7 or env.rng.random() < self.dna["roll_aggressiveness"]))
            )
            if can_roll and env.refresh_shop(free=False):
                acts.append("refresh")
                continue

            break

        acts.extend(self._optimize_board(env, plane))
        # 位面 2+ 主动清退备战席上滞留的「无关纯主 C」（前期过渡换下后直接变现吃息、释放席位）
        if plane >= 2 and env.bench_units and not getattr(env, "prep_budget_exhausted", False):
            primary_carry = self._get_primary_carry_unit(env, plane=plane)
            if primary_carry is not None:
                for bu in list(env.bench_units):
                    if getattr(env, "prep_budget_exhausted", False):
                        break
                    sp_b = env.bundle.characters.get(bu.role_name)
                    if sp_b is not None and not bu.equipped_items and self._is_unrelated_pure_carry(bu.role_name, sp_b, primary_carry):
                        if env.sell_unit(bu.uid):
                            acts.append(f"sell_unrel_carry:{bu.role_name}")
        acts.extend(self._manage_equipment(env, plane))
        return acts


class RandomBaselineAgent:
    """随机基线智能体（用于验证进化策略与启发式策略显著优于随机操作）。"""

    main_bond: str = ""

    def choose_modal_card(self, modal_kind: str, options: List[Dict[str, Any]], env: Any) -> Dict[str, Any]:
        return env.rng.choice(options) if options else {}

    def choose_halo_target(self, env: Any, halo_card: Dict[str, Any]) -> str:
        return env.rng.choice(env.field_units).role_name if env.field_units else ""

    def act_prep(self, env: Any, *, stage_id: str, plane: int, node_type: str) -> List[str]:
        acts: List[str] = []
        for s in list(env.shop_slots):
            if getattr(env, "prep_budget_exhausted", False):
                break
            if not s.purchased and not getattr(s, "ocr_missed", False) and s.cost <= env.gold and env.rng.random() < 0.45:
                if env.buy_shop_slot(s.slot_idx):
                    acts.append(f"buy:{s.role_name}")
        for _ in range(max(1, len(env.bench_units))):
            if env.current_pop >= env.max_pop or not env.bench_units or getattr(env, "prep_budget_exhausted", False):
                break
            field_names = {u.role_name for u in env.field_units}
            cands = (
                [u for u in env.bench_units if u.role_name not in field_names]
                if not getattr(env.config, "allow_duplicate_deploy", False)
                else list(env.bench_units)
            )
            if not cands:
                break
            u = env.rng.choice(cands)
            env.deploy_unit(u.uid)
        if env.bag_items and env.field_units and not getattr(env, "prep_budget_exhausted", False):
            env.equip_bag_item(0, env.rng.choice(env.field_units).uid)
        return acts
