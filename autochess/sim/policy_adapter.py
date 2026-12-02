# -*- coding: utf-8 -*-
"""
autochess/sim/policy_adapter.py - 真实 CurrencyWarPolicyEngine 仿真桥接适配器

零逻辑复写：直接驱动生产级 `CurrencyWarPolicyEngine.plan_shop_decision()` 与
`CurrencyWarPolicyEngine.evaluate_personalized_role_score()` / 权重表完成整局决策，
支持任意 `policy_overrides`（如 `buy_score_threshold`、`tempo_mode`、`enable_lineup_model`）
的离线 A/B 对比实验。
"""
from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

from core.decision.currency_war_policy import CurrencyWarPolicyEngine
from core.settings import GLOBAL_SETTINGS
from sim.environment import CurrencyWarSimEnv
from sim.schemas import SimUnit

logger = logging.getLogger("SimPolicyAdapter")


class _SimPerceptionContext:
    """轻量级 PerceptionContext 鸭子类型，供真实 PolicyEngine 读取阶段/血量/金币/人口/装备状态。"""

    def __init__(self, env: CurrencyWarSimEnv, stage_id: str) -> None:
        self.stage = stage_id
        self.hp = env.hp
        self.gold = env.gold
        self.current_pop = env.current_pop
        self.max_pop = env.max_pop
        self.extra_info: Dict[str, Any] = {
            "stage": stage_id,
            "hp": env.hp,
            "gold": env.gold,
            "current_pop": env.current_pop,
            "max_pop": env.max_pop,
            "level": env.level,
            "win_streak": env.win_streak,
        }


class RealPolicySimAgent:
    """直接调用生产 CurrencyWarPolicyEngine 的仿真智能体。"""

    def __init__(
        self,
        *,
        policy_overrides: Optional[Dict[str, Any]] = None,
        enable_lineup_model: bool = True,
    ) -> None:
        self.policy_overrides = dict(policy_overrides or {})
        self.enable_lineup_model = bool(enable_lineup_model)
        self.policy_engine = CurrencyWarPolicyEngine()
        if not self.enable_lineup_model:
            self.policy_engine.lineup_model_scorer = None
        self._saved_settings: Dict[str, Any] = {}

    def on_match_start(self, env: CurrencyWarSimEnv) -> None:
        self.policy_engine.reset_for_new_match()
        if not self.enable_lineup_model:
            self.policy_engine.lineup_model_scorer = None
        tempo = self.policy_overrides.get("tempo_mode")
        if tempo:
            self.policy_engine.set_tempo_mode(str(tempo))
        main_bond = self.policy_overrides.get("main_bond")
        if main_bond:
            self.policy_engine.main_bond = str(main_bond)

    def _apply_temporary_setting_overrides(self) -> None:
        self._saved_settings = {}
        if "buy_score_threshold" in self.policy_overrides:
            self._saved_settings["buy_score_threshold"] = GLOBAL_SETTINGS.shop.buy_score_threshold
            object.__setattr__(
                GLOBAL_SETTINGS.shop,
                "buy_score_threshold",
                float(self.policy_overrides["buy_score_threshold"]),
            )

    def _restore_temporary_setting_overrides(self) -> None:
        if "buy_score_threshold" in self._saved_settings:
            object.__setattr__(
                GLOBAL_SETTINGS.shop,
                "buy_score_threshold",
                self._saved_settings["buy_score_threshold"],
            )
        self._saved_settings = {}

    # ------------------------------------------------------------------
    # 弹窗决策（投资环境 / 投资策略 / 补给 / 茶歇 / 奇美拉 / 主角光环 / 遭遇）
    # ------------------------------------------------------------------
    def handle_modal(
        self,
        env: CurrencyWarSimEnv,
        modal_kind: str,
        *,
        stage_id: str,
        plane: int,
    ) -> Optional[str]:
        rng = env.rng
        if modal_kind == "env_select" and env.bundle.env_weights:
            titles = list(env.bundle.env_weights.keys())
            choices = rng.sample(titles, k=min(3, len(titles)))
            best = max(choices, key=lambda t: float(env.bundle.env_weights[t].get("weight", 50.0)))
            env.modifiers.selected_env = best
            self._apply_modal_heuristic_effect(env, best, env.bundle.env_weights[best].get("description", ""))
            return f"env:{best}"

        if modal_kind == "strategy_select" and env.bundle.strategy_weights:
            titles = [t for t in env.bundle.strategy_weights.keys() if t not in env.modifiers.selected_strategies]
            if not titles:
                return None
            choices = rng.sample(titles, k=min(3, len(titles)))
            best = max(choices, key=lambda t: float(env.bundle.strategy_weights[t].get("weight", 50.0)))
            env.modifiers.selected_strategies.append(best)
            self._apply_modal_heuristic_effect(env, best, env.bundle.strategy_weights[best].get("description", ""))
            return f"strategy:{best}"

        if modal_kind == "supply":
            # 补给节点：模拟 4 选 1（附带 1 件散件 + 1 张高匹配英雄）
            env.add_random_basic_item()
            hero = env.trigger_crystal_hero_drop()
            return f"supply:{hero or 'item'}"

        if modal_kind == "tea_break":
            # 幕间茶歇：按 tea_break_weights 选最高收益（金币/经验/装备）
            env.gold += 3
            env.total_gold_earned += 3
            return "tea_break:+3G"

        if modal_kind == "chimera_garden":
            # 奇美拉花园：避开低权重的奇美拉投影仪，给金币或装备
            env.add_random_basic_item()
            return "chimera_garden:+1item"

        if modal_kind == "protagonist_halo":
            # 主角光环：绑定给场上评分最高的核心输出角色
            if env.field_units and env.bundle.halo_weights:
                carry = max(
                    env.field_units,
                    key=lambda u: self._unit_score(u, stage_id),
                )
                halo_titles = list(env.bundle.halo_weights.keys())
                chosen = max(
                    rng.sample(halo_titles, k=min(3, len(halo_titles))),
                    key=lambda t: float(env.bundle.halo_weights[t].get("weight", 50.0)),
                )
                env.modifiers.selected_halos.append((chosen, carry.role_name))
                return f"halo:{chosen}->{carry.role_name}"

        if modal_kind == "encounter":
            env.gold += 2
            env.total_gold_earned += 2
            return "encounter:+2G"

        return None

    def _apply_modal_heuristic_effect(self, env: CurrencyWarSimEnv, title: str, desc: str) -> None:
        """从环境/策略描述提取最核心的宏观经济/人口收益用于仿真反馈。"""
        txt = f"{title} {desc}"
        if "人口上限" in txt or "可上阵" in txt:
            env.modifiers.extra_pop = min(2, env.modifiers.extra_pop + 1)
        elif "利息上限" in txt:
            env.modifiers.interest_cap_delta = min(3, env.modifiers.interest_cap_delta + 1)
        elif "免费刷新" in txt:
            env.modifiers.free_refreshes_banked += 3
        elif "金币" in txt and any(w in txt for w in ("立即获得", "获得")):
            env.gold += 4
            env.total_gold_earned += 4
        elif "经验" in txt:
            env.add_exp(4)

    # ------------------------------------------------------------------
    # 备战与商店整备阶段（直连真实 CurrencyWarPolicyEngine）
    # ------------------------------------------------------------------
    def _unit_score(self, unit: SimUnit, stage_id: str) -> float:
        stage_bucket = "early" if stage_id.startswith("1-") else ("late" if stage_id.startswith("3-") else "mid")
        base = float(self.policy_engine.evaluate_personalized_role_score(unit.role_name, stage=stage_bucket))
        star_bonus = (unit.star - 1) * 45.0
        item_bonus = len(unit.equipped_items) * 18.0
        return base + star_bonus + item_bonus

    def _sync_synergy_state(self, env: CurrencyWarSimEnv) -> None:
        field_dicts = [u.to_policy_dict() for u in env.field_units]
        bench_dicts = [u.to_policy_dict() for u in env.bench_units]
        active_bonds = env.combat.compute_active_bonds(env.field_units)
        self.policy_engine.sync_active_synergies(active_bonds)
        if not self.policy_engine.main_bond and (field_dicts or bench_dicts):
            self.policy_engine.derive_main_bond(field_dicts, bench_dicts)
        if self.policy_engine.main_bond:
            self.policy_engine.derive_support_bonds(field_dicts, bench_dicts, auto_commit=True)

    def _auto_deploy_and_optimize_board(self, env: CurrencyWarSimEnv, stage_id: str) -> List[str]:
        """根据 PolicyEngine 评分自动上满人口并做备战席优胜劣汰替换。"""
        actions: List[str] = []

        # 1. 有空人口时，把最高分且不与场上重复（优先羁绊/高星）的备战席角色上场
        while env.current_pop < env.max_pop and env.bench_units:
            field_names = {u.role_name for u in env.field_units}
            best_b = max(
                env.bench_units,
                key=lambda u: self._unit_score(u, stage_id) - (35.0 if u.role_name in field_names else 0.0),
            )
            if env.deploy_unit(best_b.uid):
                actions.append(f"deploy:{best_b.role_name}")
            else:
                break

        # 2. 人口满时，检查备战席是否存在明显更高分且不重名的替换项
        for _ in range(4):
            if not env.bench_units or not env.field_units:
                break
            field_names = {u.role_name for u in env.field_units}
            cand_bench = [u for u in env.bench_units if u.role_name not in field_names]
            if not cand_bench:
                break
            best_b = max(cand_bench, key=lambda u: self._unit_score(u, stage_id))
            worst_f = min(env.field_units, key=lambda u: self._unit_score(u, stage_id))
            if self._unit_score(best_b, stage_id) >= self._unit_score(worst_f, stage_id) + 18.0:
                if env.replace_field_unit(best_b.uid, worst_f.uid):
                    actions.append(f"replace:{worst_f.role_name}->{best_b.role_name}")
                    continue
            break

        return actions

    def _auto_equip_bag_items(self, env: CurrencyWarSimEnv, stage_id: str) -> List[str]:
        """将背包中的装备/散件优先分配给核心主 C 与高分主力（自动合成进阶装备）。"""
        actions: List[str] = []
        if not env.field_units or not env.bag_items:
            return actions

        basic_set = set(env.bundle.basic_items)
        ordered_heroes = sorted(
            env.field_units,
            key=lambda u: (
                1 if self.policy_engine.is_main_bond_carry(u.role_name) else 0,
                self._unit_score(u, stage_id),
            ),
            reverse=True,
        )

        # 优先尝试在背包内与主力已有散件凑成进阶装备，或直接穿戴成装
        safety = 0
        while env.bag_items and safety < 16:
            safety += 1
            equipped_this_pass = False
            for b_idx, item_name in enumerate(list(env.bag_items)):
                # 找能直接合成成装的英雄
                chosen_hero: Optional[SimUnit] = None
                if item_name in basic_set:
                    for h in ordered_heroes:
                        if any(
                            tuple(sorted((item_name, ex))) in env.bundle.synthesis_recipes
                            for ex in h.equipped_items
                            if ex in basic_set
                        ):
                            chosen_hero = h
                            break
                # 否则给高优且有空装备槽的主力（散件留 1 件观察，成装直接穿）
                if chosen_hero is None and (item_name not in basic_set or len(env.bag_items) >= 2):
                    for h in ordered_heroes:
                        if len(h.equipped_items) < 3:
                            chosen_hero = h
                            break
                if chosen_hero is not None and env.equip_bag_item(b_idx, chosen_hero.uid):
                    actions.append(f"equip:{item_name}->{chosen_hero.role_name}")
                    equipped_this_pass = True
                    break
            if not equipped_this_pass:
                break
        return actions

    def act_prep_phase(
        self,
        env: CurrencyWarSimEnv,
        *,
        stage_id: str,
        plane: int,
        node_type: str,
    ) -> List[str]:
        """执行一整轮商店 + 棋盘整备操作，全程直连真实 `CurrencyWarPolicyEngine`。"""
        actions: List[str] = []
        self._apply_temporary_setting_overrides()
        try:
            # 先把晶矿掉落的角色上场，避免空场误判
            actions.extend(self._auto_deploy_and_optimize_board(env, stage_id))
            self._sync_synergy_state(env)

            # 商店决策循环：严格按 CurrencyWarPolicyEngine.plan_shop_decision 执行
            for _ in range(env.config.max_shop_steps_per_round):
                ctx = _SimPerceptionContext(env, stage_id)
                bench_dicts = [u.to_policy_dict() for u in env.bench_units]
                field_dicts = [u.to_policy_dict() for u in env.field_units]
                shop_dicts = [s.to_policy_dict() for s in env.shop_slots if not s.purchased]

                plan = self.policy_engine.plan_shop_decision(
                    bench_units=bench_dicts,
                    gold=env.gold,
                    shop_cards=shop_dicts,
                    field_units=field_dicts,
                    current_gold=env.gold,
                    current_pop=env.current_pop,
                    max_pop=env.max_pop,
                    ctx=ctx,
                    round_num=env.round_index + 1,
                )
                planned_acts = plan.get("actions") or []
                if not planned_acts:
                    break

                progressed = False
                for act in planned_acts:
                    atype = str(act.get("action_type") or "")
                    if atype == "buy":
                        s_idx = int(act.get("shop_index", -1))
                        # shop_dicts 过滤了已购买槽位，按列表索引映射回真实 slot_idx
                        real_slot_idx = (
                            shop_dicts[s_idx]["slot_idx"]
                            if 0 <= s_idx < len(shop_dicts)
                            else s_idx
                        )
                        if env.buy_shop_slot(real_slot_idx):
                            actions.append(f"buy:{act.get('role_name', '')}")
                            progressed = True
                            self._sync_synergy_state(env)
                    elif atype in ("bench_cleanup_sell", "unit_sell"):
                        rname = str(act.get("role_name") or "")
                        std_target = self.policy_engine.resolve_role_name(rname) or rname
                        # 优先卖匹配名称的最靠右备战席角色，否则卖评分最低备战席角色
                        cands = [
                            u for u in env.bench_units
                            if (self.policy_engine.resolve_role_name(u.role_name) or u.role_name) == std_target
                        ]
                        victim = (
                            max(cands, key=lambda u: u.slot_idx)
                            if cands
                            else (min(env.bench_units, key=lambda u: self._unit_score(u, stage_id)) if env.bench_units else None)
                        )
                        if victim is not None:
                            env.sell_unit(victim.uid)
                            actions.append(f"sell:{victim.role_name}")
                            progressed = True
                            break
                    elif atype == "buy_exp":
                        if env.buy_exp():
                            actions.append(f"buy_exp:Lv{env.level}")
                            progressed = True
                            actions.extend(self._auto_deploy_and_optimize_board(env, stage_id))
                            break
                    elif atype == "refresh_shop":
                        if env.refresh_shop(free=False):
                            actions.append("refresh_shop")
                            progressed = True
                            break
                    elif atype == "shop_close":
                        progressed = False
                        break

                if not progressed:
                    break

            # 商店结束后：最终部署优化 + 装备穿戴/合成 + 同步羁绊
            actions.extend(self._auto_deploy_and_optimize_board(env, stage_id))
            actions.extend(self._auto_equip_bag_items(env, stage_id))
            self._sync_synergy_state(env)
        finally:
            self._restore_temporary_setting_overrides()

        return actions
