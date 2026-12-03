# -*- coding: utf-8 -*-
"""cw_sim/card_pool.py - 公共 9 张卡池、BWIKI Lv1~Lv10 刷新概率与晶矿异步掉落器

硬性规则（用户确认，运行期强制）：
  1. 分费卡池（客观审计 P0/P1 校准）：1/2/3/4/5 费 = 24/20/16/11/9 张，5 费严格等于
     SSOT 的 default_copies_per_card=9；商店每刷出一张扣 1，未购买的原样退回，
     卖出按星级折算退回（1★=1 / 2★=3 / 3★=9）；
  2. 晶矿（角色球）掉落是一条**独立于未刷新商店**的补充流：它既不检查、也不修改
     商店中的槽位，因此『晶矿先凑 3★ 而未刷新商店仍有该卡』与『未刷新商店有该卡
     但晶矿仍掉出该角色』两个方向都必须成立；
  3. 3★ 角色不再进入商店池，也不会被晶矿重复掉出（three_star_roles 屏蔽）。
"""
from __future__ import annotations

import random
from typing import Dict, List, Optional, Sequence, Set

from cw_sim.data_loader import SimDataBundle
from cw_sim.schemas import CharacterSpec, SimShopSlot


class SharedCardPool:
    """公共卡池管理器（分费卡池 24/20/16/11/9，晶矿掉落与未刷新商店异步独立）。"""

    # 分费卡池（客观审计 P0/P1 校准）：低费卡池更深，5 费严格保持 SSOT 的 9 张。
    # 数据包若显式提供 copies_by_cost，则按数据覆盖（数据优先），5 费仍强制回到 default_copies_per_card。
    DEFAULT_COPIES_BY_COST: Dict[int, int] = {1: 24, 2: 20, 3: 16, 4: 11, 5: 9}

    def __init__(self, bundle: SimDataBundle) -> None:
        self.bundle = bundle
        self.copies_per_card: int = int(bundle.shop_odds.get("default_copies_per_card", 9) or 9)
        raw_by_cost = bundle.shop_odds.get("copies_by_cost")
        self.copies_by_cost: Dict[int, int] = dict(self.DEFAULT_COPIES_BY_COST)
        if isinstance(raw_by_cost, dict):
            for ck, cv in raw_by_cost.items():
                try:
                    self.copies_by_cost[int(ck)] = max(9, int(cv))
                except (TypeError, ValueError):
                    pass
        # 5 费严格保持 default_copies_per_card 张（NGA 概率实锤，hard_rule:copies_per_card_must_be_9）
        self.copies_by_cost[5] = int(self.copies_per_card)
        self.shop_slots: int = int(bundle.shop_odds.get("shop_slots", 5) or 5)
        self.crystal_drop_independent_of_shop: bool = bool(
            bundle.shop_odds.get("crystal_drop_independent_of_shop", True)
        )

        self.level_cost_odds: Dict[int, Dict[int, float]] = {}
        for lv_str, cost_map in (bundle.shop_odds.get("level_cost_odds") or {}).items():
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
        # 晶矿独立流命中「池内已被商店占满」的次数（仅审计，不阻塞掉落）
        self.crystal_drops_beyond_pool: int = 0
        self.reset()

    # ------------------------------------------------------------------
    # 池状态
    # ------------------------------------------------------------------
    def copies_for_role(self, role_name: str) -> int:
        spec = self.bundle.characters.get(role_name)
        if spec is None:
            return self.copies_per_card
        return int(self.copies_by_cost.get(max(1, min(5, int(spec.cost))), self.copies_per_card))

    def reset(self) -> None:
        self.remaining = {name: self.copies_for_role(name) for name in self.bundle.characters}
        self.crystal_drops_beyond_pool = 0

    def remaining_total(self) -> int:
        return int(sum(max(0, int(v)) for v in self.remaining.values()))

    def copies_left(self, role_name: str) -> int:
        return int(max(0, self.remaining.get(role_name, 0)))

    def shop_occupancy(self, shop_slots: Sequence[SimShopSlot]) -> Dict[str, int]:
        """统计仍被未购买商店槽位占用的张数（用于审计 商店 + 池 ≤ 9）。"""
        out: Dict[str, int] = {}
        for slot in shop_slots:
            if slot.purchased or not slot.drawn_from_pool:
                continue
            out[slot.role_name] = out.get(slot.role_name, 0) + 1
        return out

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

    # ------------------------------------------------------------------
    # 退货与刷新
    # ------------------------------------------------------------------
    def return_unpurchased_shop(self, current_shop: Sequence[SimShopSlot]) -> None:
        for slot in current_shop:
            if not slot.purchased and slot.drawn_from_pool and slot.role_name in self.remaining:
                cap = self.copies_for_role(slot.role_name)
                self.remaining[slot.role_name] = min(cap, self.remaining[slot.role_name] + 1)

    def return_sold_unit(self, role_name: str, copies: int = 1) -> None:
        if role_name in self.remaining:
            cap = self.copies_for_role(role_name)
            self.remaining[role_name] = min(cap, self.remaining[role_name] + max(1, int(copies)))

    def roll_shop(
        self,
        level: int,
        rng: random.Random,
        *,
        current_shop: Sequence[SimShopSlot] = (),
        three_star_roles: Optional[Set[str]] = None,
        slot_count: Optional[int] = None,
    ) -> List[SimShopSlot]:
        """刷新商店：先退回未购买槽位，再按等级概率表抽取（晶矿掉落在另一条独立流）。"""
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
                # 按名字排序：避免 dict 遍历序参与 rng 抽样（跨 PYTHONHASHSEED 可复现）
                any_cands = [
                    spec
                    for spec in sorted(self.bundle.characters.values(), key=lambda s: s.name)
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

    # ------------------------------------------------------------------
    # 晶矿（角色球）掉落：与未刷新商店异步独立
    # ------------------------------------------------------------------
    def draw_crystal_hero(
        self,
        level: int,
        rng: random.Random,
        *,
        preferred_cost: Optional[int] = None,
        three_star_roles: Optional[Set[str]] = None,
        respect_pool: Optional[bool] = None,
    ) -> Optional[CharacterSpec]:
        """晶矿掉落角色：与当前未刷新商店异步独立，不会清除/修改未刷新商店中的槽位。

        - respect_pool=False（默认，对应数据 hard_rule crystal_drop_independent_of_shop）：
          即便该角色在池内已被未刷新商店占满，晶矿仍可掉出，故『未刷新商店有该卡但
          晶矿仍掉出使其 3★』成立；命中池内已空时累计 crystal_drops_beyond_pool 供审计。
        - respect_pool=True：严格只从剩余张数 > 0 的角色中抽取。
        """
        cost = (
            preferred_cost
            if preferred_cost in self.chars_by_cost and self.chars_by_cost[preferred_cost]
            else self._pick_cost(level, rng)
        )
        candidates = list(self.chars_by_cost.get(cost, ())) or sorted(
            self.bundle.characters.values(), key=lambda s: s.name
        )
        if not candidates:
            return None

        blocked = set(three_star_roles or ())
        non_max = [s for s in candidates if s.name not in blocked]
        pool = non_max if non_max else candidates

        independent = self.crystal_drop_independent_of_shop if respect_pool is None else not respect_pool
        if independent:
            weights = [max(1, self.remaining.get(s.name, 0)) for s in pool]
            picked = rng.choices(pool, weights=weights, k=1)[0]
            if self.remaining.get(picked.name, 0) > 0:
                self.remaining[picked.name] -= 1
            else:
                self.crystal_drops_beyond_pool += 1
            return picked

        avail = [s for s in pool if self.remaining.get(s.name, 0) > 0]
        if not avail:
            return None
        weights = [self.remaining[s.name] for s in avail]
        picked = rng.choices(avail, weights=weights, k=1)[0]
        self.remaining[picked.name] -= 1
        return picked

