# -*- coding: utf-8 -*-
"""
autochess/sim/card_pool.py - 货币战争公共卡池、商店刷新与晶矿异步掉落器

关键机制（严格对齐实机规则）：
1. 默认每张角色卡池上限为 9 张（`default_copies_per_card = 9`）。
2. 商店刷新时才根据当前等级的费用概率矩阵从公共卡池抽牌，并跳过「刷新瞬间已经 3★」的角色；
   未购买的旧商店卡牌在刷新时归还公共卡池。
3. **晶矿掉落与未刷新商店异步独立**：
   - 晶矿掉落角色直接从角色分布抽取，**不会**清除/替换当前尚未刷新的商店槽位；
   - 因此完全允许出现：晶矿掉落先让某角色合成 3★，但当前未刷新的商店里仍保留该角色；
     或者商店已刷出该角色但未购买时，晶矿仍可掉落该角色助其 3★。
"""
from __future__ import annotations

import random
from typing import Dict, Iterable, List, Optional, Sequence, Set

from sim.data_loader import CharacterSpec, SimDataBundle
from sim.schemas import SimShopSlot


class SharedCardPool:
    """公共卡池与异步晶矿掉落管理器。"""

    def __init__(self, bundle: SimDataBundle) -> None:
        self.bundle = bundle
        self.copies_per_card: int = int(bundle.shop_odds.get("default_copies_per_card", 9) or 9)
        self.shop_slots: int = int(bundle.shop_odds.get("shop_slots", 5) or 5)
        self.crystal_drop_independent_of_shop: bool = bool(
            bundle.shop_odds.get("crystal_drop_independent_of_shop", True)
        )
        self.level_cost_odds: Dict[int, Dict[int, float]] = {}
        raw_odds = bundle.shop_odds.get("level_cost_odds", {})
        for lv_str, cost_map in raw_odds.items():
            try:
                lv = int(lv_str)
            except (TypeError, ValueError):
                continue
            if isinstance(cost_map, dict):
                self.level_cost_odds[lv] = {
                    int(c): float(p) for c, p in cost_map.items() if float(p) > 0
                }

        self.chars_by_cost: Dict[int, List[CharacterSpec]] = {c: [] for c in range(1, 6)}
        for spec in bundle.characters.values():
            c = max(1, min(5, int(spec.cost)))
            self.chars_by_cost[c].append(spec)
        for c in self.chars_by_cost:
            self.chars_by_cost[c].sort(key=lambda s: s.name)

        self.remaining: Dict[str, int] = {}
        self.reset()

    def reset(self) -> None:
        self.remaining = {name: self.copies_per_card for name in self.bundle.characters}

    def get_odds_for_level(self, level: int) -> Dict[int, float]:
        lv = max(1, min(10, int(level)))
        if lv in self.level_cost_odds:
            return self.level_cost_odds[lv]
        nearest = min(self.level_cost_odds.keys(), key=lambda k: abs(k - lv)) if self.level_cost_odds else 3
        return self.level_cost_odds.get(nearest, {1: 100.0})

    def _pick_cost(self, level: int, rng: random.Random, exclude_costs: Optional[Set[int]] = None) -> int:
        odds = self.get_odds_for_level(level)
        items = [
            (c, w)
            for c, w in odds.items()
            if w > 0 and self.chars_by_cost.get(c) and (not exclude_costs or c not in exclude_costs)
        ]
        if not items:
            non_empty = [c for c in range(1, 6) if self.chars_by_cost.get(c)]
            return rng.choice(non_empty) if non_empty else 1
        total = sum(w for _, w in items)
        r = rng.random() * total
        acc = 0.0
        for c, w in items:
            acc += w
            if r <= acc:
                return c
        return items[-1][0]

    def return_unpurchased_shop(self, current_shop: Sequence[SimShopSlot]) -> None:
        """刷新商店前，把旧商店中未购买且从公共卡池扣减过的卡牌归还池中。"""
        for slot in current_shop:
            if not slot.purchased and slot.drawn_from_pool and slot.role_name in self.remaining:
                self.remaining[slot.role_name] = min(
                    self.copies_per_card, self.remaining[slot.role_name] + 1
                )

    def return_sold_unit(self, role_name: str, copies: int = 1) -> None:
        """出售棋盘/备战席角色时将消耗张数归还公共卡池（不超过单卡上限）。"""
        if role_name in self.remaining:
            self.remaining[role_name] = min(
                self.copies_per_card, self.remaining[role_name] + max(1, int(copies))
            )

    def roll_shop(
        self,
        level: int,
        rng: random.Random,
        *,
        current_shop: Sequence[SimShopSlot] = (),
        three_star_roles: Optional[Set[str]] = None,
        slot_count: Optional[int] = None,
    ) -> List[SimShopSlot]:
        """刷新商店：归还旧槽位 -> 跳过已 3★ 与池空角色 -> 按等级概率抽新商店。"""
        self.return_unpurchased_shop(current_shop)
        blocked = set(three_star_roles or ())
        n_slots = int(slot_count or self.shop_slots)
        result: List[SimShopSlot] = []

        for idx in range(n_slots):
            picked: Optional[CharacterSpec] = None
            tried_costs: Set[int] = set()
            for _ in range(5):
                cost = self._pick_cost(level, rng, exclude_costs=tried_costs)
                tried_costs.add(cost)
                candidates = [
                    spec
                    for spec in self.chars_by_cost.get(cost, ())
                    if spec.name not in blocked and self.remaining.get(spec.name, 0) > 0
                ]
                if not candidates:
                    continue
                weights = [self.remaining[s.name] for s in candidates]
                picked = rng.choices(candidates, weights=weights, k=1)[0]
                break

            if picked is None:
                # 兜底：从任意仍有余量且未 3★ 的角色中抽取
                any_cands = [
                    spec
                    for spec in self.bundle.characters.values()
                    if spec.name not in blocked and self.remaining.get(spec.name, 0) > 0
                ]
                if not any_cands:
                    continue
                picked = rng.choice(any_cands)

            self.remaining[picked.name] = max(0, self.remaining.get(picked.name, 0) - 1)
            result.append(
                SimShopSlot(
                    slot_idx=idx,
                    role_name=picked.name,
                    cost=picked.cost,
                    bonds=picked.bonds,
                    purchased=False,
                    drawn_from_pool=True,
                )
            )
        return result

    def draw_crystal_drop_hero(
        self,
        level: int,
        rng: random.Random,
        *,
        preferred_cost: Optional[int] = None,
        three_star_roles: Optional[Set[str]] = None,
    ) -> Optional[CharacterSpec]:
        """晶矿掉落角色：与当前未刷新的商店槽位**异步独立**，绝不修改未刷新商店内容。"""
        cost = preferred_cost if preferred_cost in self.chars_by_cost and self.chars_by_cost[preferred_cost] else self._pick_cost(level, rng)
        candidates = list(self.chars_by_cost.get(cost, ()))
        if not candidates:
            candidates = list(self.bundle.characters.values())
        if not candidates:
            return None

        # 若规则为异步独立，则不因当前未刷新商店占用了最后 1 张而阻断晶矿掉落；
        # 优先在未 3★ 的候选中按权重抽取（若全已 3★ 仍允许回退抽卡折算金币）
        blocked = set(three_star_roles or ())
        non_max = [s for s in candidates if s.name not in blocked]
        pool = non_max if non_max else candidates

        if self.crystal_drop_independent_of_shop:
            # 独立于未刷新商店：即使剩余池量为 0（被未刷新商店暂占），仍给予基础保底权重
            weights = [max(1, self.remaining.get(s.name, 0)) for s in pool]
            picked = rng.choices(pool, weights=weights, k=1)[0]
            if self.remaining.get(picked.name, 0) > 0:
                self.remaining[picked.name] -= 1
            return picked

        # 同步模式（仅作对照实验开关）
        avail = [s for s in pool if self.remaining.get(s.name, 0) > 0]
        if not avail:
            return None
        weights = [self.remaining[s.name] for s in avail]
        picked = rng.choices(avail, weights=weights, k=1)[0]
        self.remaining[picked.name] -= 1
        return picked
