# -*- coding: utf-8 -*-
from __future__ import annotations
import random
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
from cw_sim.data_loader import SimDataBundle
from cw_sim.schemas import (DEFAULT_EQUIP_SLOTS, ZERO_EQUIP_SLOT_ROLES, CharacterSpec, SimShopSlot, equip_slot_capacity, is_zero_equip_slot_role, normalize_source_key)
__all__ = ["SharedCardPool", "normalize_source_key", "is_zero_equip_slot_role", "equip_slot_capacity", "DEFAULT_EQUIP_SLOTS", "ZERO_EQUIP_SLOT_ROLES"]

class SharedCardPool:
    DEFAULT_COPIES_BY_COST: Dict[int, int] = {1: 30, 2: 25, 3: 18, 4: 10, 5: 9}
    DEFAULT_NON_SHOP_ROLES: Tuple[str, ...] = ("帕姆王", "丹恒·腾荒")

    def __init__(self, bundle: SimDataBundle) -> None:
        self.bundle = bundle; mechanics = getattr(bundle, "mechanics", {}) or {}
        self.copies_per_card = int(bundle.shop_odds.get("default_copies_per_card", 9) or 9)
        raw_by_cost = mechanics.get("copies_by_cost")
        if not isinstance(raw_by_cost, dict): raw_by_cost = bundle.shop_odds.get("copies_by_cost")
        self.copies_by_cost: Dict[int, int] = dict(self.DEFAULT_COPIES_BY_COST)
        if isinstance(raw_by_cost, dict):
            for ck, cv in raw_by_cost.items():
                try: self.copies_by_cost[int(ck)] = max(9, int(cv))
                except (TypeError, ValueError): pass
        self.copies_by_cost[5] = int(self.copies_by_cost.get(5, self.copies_per_card))
        raw_non_shop = bundle.shop_odds.get("non_shop_roles")
        self.non_shop_roles: Set[str] = set(str(r).strip() for r in (raw_non_shop if isinstance(raw_non_shop, (list, tuple)) else self.DEFAULT_NON_SHOP_ROLES) if str(r).strip())
        self.shop_slots = int(bundle.shop_odds.get("shop_slots", 5) or 5)
        self.crystal_drop_independent_of_shop = bool(bundle.shop_odds.get("crystal_drop_independent_of_shop", True))
        raw_zero_roles = mechanics.get("zero_equip_slot_roles")
        self.zero_equip_slot_roles: Tuple[str, ...] = tuple(str(r) for r in (raw_zero_roles or ZERO_EQUIP_SLOT_ROLES) if str(r).strip())
        raw_stems = mechanics.get("dual_form_exclusive_stems")
        self.exclusive_stems: Tuple[str, ...] = tuple(str(s) for s in raw_stems if str(s).strip()) if isinstance(raw_stems, (list, tuple)) else ()
        self.level_cost_odds: Dict[int, Dict[int, float]] = {}
        for lv_str, cost_map in (bundle.shop_odds.get("level_cost_odds") or {}).items():
            try: lv = int(lv_str)
            except (TypeError, ValueError): continue
            if isinstance(cost_map, dict): self.level_cost_odds[lv] = {int(c): float(p) for c, p in cost_map.items() if float(p) > 0}
        self.chars_by_cost: Dict[int, List[CharacterSpec]] = {c: [] for c in range(1, 6)}
        for spec in bundle.characters.values(): self.chars_by_cost[max(1, min(5, int(spec.cost)))].append(spec)
        for c in self.chars_by_cost: self.chars_by_cost[c].sort(key=lambda s: s.name)
        self.source_keys: Dict[str, str] = {name: normalize_source_key(name, self.exclusive_stems) for name in sorted(bundle.characters)}
        self.source_groups: Dict[str, List[str]] = {}
        for name in sorted(self.source_keys): self.source_groups.setdefault(self.source_keys[name], []).append(name)
        self._members_cache: Dict[str, Tuple[str, ...]] = {}
        for members in self.source_groups.values():
            tup = tuple(members)
            for name in members: self._members_cache[name] = tup
        self._single_members: Dict[str, Tuple[str, ...]] = {name: (name,) for name, tup in self._members_cache.items() if len(tup) == 1}
        self.remaining: Dict[str, int] = {}; self.crystal_drops_beyond_pool: int = 0; self._initial_total: int = 0
        self.reset()

    def source_key(self, role_name: str) -> str:
        name = str(role_name or ""); cached = self.source_keys.get(name)
        return cached if cached is not None else normalize_source_key(name, self.exclusive_stems)

    def group_members(self, role_name: str) -> Tuple[str, ...]:
        cached = self._members_cache.get(str(role_name or ""))
        if cached is not None: return cached
        members = self.source_groups.get(self.source_key(role_name))
        return tuple(members) if members else (str(role_name),)

    def shares_source(self, name_a: str, name_b: str) -> bool:
        if not str(name_a or "").strip() or not str(name_b or "").strip(): return False
        return self.source_key(name_a) == self.source_key(name_b)

    def _known_role(self, role_name: str) -> bool: return any(n in self.bundle.characters for n in self.group_members(role_name))

    def _copies_cap_for_name(self, role_name: str) -> int:
        spec = self.bundle.characters.get(role_name)
        return self.copies_per_card if spec is None else int(self.copies_by_cost.get(max(1, min(5, int(spec.cost))), self.copies_per_card))

    def copies_for_role(self, role_name: str) -> int:
        caps = [self._copies_cap_for_name(n) for n in self.group_members(role_name)]
        return int(max(caps)) if caps else int(self.copies_per_card)

    def reset(self) -> None:
        self.remaining = {}
        for key in sorted(self.source_groups):
            members = self.source_groups[key]
            self.remaining[members[0]] = int(max(self._copies_cap_for_name(n) for n in members))
            for extra in members[1:]: self.remaining[extra] = 0
        self._initial_total = int(sum(max(0, int(v)) for v in self.remaining.values())); self.crystal_drops_beyond_pool = 0

    def initial_total(self) -> int: return int(getattr(self, "_initial_total", 0) or 0)

    def remaining_total(self) -> int: return int(sum(max(0, int(v)) for v in self.remaining.values()))

    def copies_left(self, role_name: str) -> int:
        name = str(role_name or ""); remaining = self.remaining
        if name in self._single_members:
            value = remaining.get(name, 0)
            return int(value) if value > 0 else 0
        total = 0
        for member in self.group_members(name):
            value = remaining.get(member, 0)
            if value > 0: total += int(value)
        return total

    def _add_to_group(self, role_name: str, copies: int = 1) -> int:
        names = self.group_members(role_name)
        if not names or not self._known_role(role_name): return 0
        try: want = max(0, int(copies))
        except (TypeError, ValueError): return 0
        if want <= 0: return 0
        add = min(want, self.copies_for_role(role_name) - self.copies_left(role_name))
        if add <= 0: return 0
        host = next((n for n in names if int(self.remaining.get(n, 0)) > 0), names[0])
        self.remaining[host] = int(self.remaining.get(host, 0)) + add
        return int(add)

    def _take_from_group(self, role_name: str, copies: int = 1) -> int:
        names = self.group_members(role_name)
        try: need = max(0, int(copies))
        except (TypeError, ValueError): return 0
        taken = 0
        for name in names:
            if taken >= need: break
            avail = max(0, int(self.remaining.get(name, 0))); take = min(avail, need - taken)
            if take > 0: self.remaining[name] = avail - take; taken += take
        return int(taken)

    def consume_copy(self, role_name: str, copies: int = 1) -> int: return self._take_from_group(role_name, copies)

    def equip_slots_for(self, role_name: str, traits: Any = ()) -> int: return equip_slot_capacity(role_name, traits, self.zero_equip_slot_roles)

    def shop_occupancy(self, shop_slots: Sequence[SimShopSlot]) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for slot in shop_slots:
            if not slot.purchased and slot.drawn_from_pool: out[slot.role_name] = out.get(slot.role_name, 0) + 1
        return out

    def get_odds_for_level(self, level: int) -> Dict[int, float]:
        lv = max(1, min(10, int(level)))
        if lv in self.level_cost_odds: return self.level_cost_odds[lv]
        nearest = min(self.level_cost_odds.keys(), key=lambda k: abs(k - lv)) if self.level_cost_odds else 3
        return self.level_cost_odds.get(nearest, {1: 100.0})

    def _pick_cost(self, level: int, rng: random.Random, exclude_costs: Optional[Set[int]] = None, boosted_cost: int = 0) -> int:
        items = [(c, w * (2.0 if boosted_cost and c == boosted_cost else 1.0)) for c, w in self.get_odds_for_level(level).items() if w > 0 and self.chars_by_cost.get(c) and (not exclude_costs or c not in exclude_costs)]
        if not items:
            non_empty = [c for c in range(1, 6) if self.chars_by_cost.get(c)]
            return rng.choice(non_empty) if non_empty else 1
        r = rng.random() * sum(w for _, w in items); acc = 0.0
        for c, w in items:
            acc += w
            if r <= acc: return c
        return items[-1][0]

    def return_unpurchased_shop(self, current_shop: Sequence[SimShopSlot]) -> None:
        for slot in current_shop:
            if not slot.purchased and slot.drawn_from_pool: self._add_to_group(slot.role_name, 1)

    def return_sold_unit(self, role_name: str, copies: int = 1) -> None: self._add_to_group(role_name, max(1, int(copies)))

    def roll_shop(self, level: int, rng: random.Random, *, current_shop: Sequence[SimShopSlot] = (),
                  three_star_roles: Optional[Set[str]] = None, slot_count: Optional[int] = None,
                  bond_boosts: Optional[Set[str]] = None, boosted_cost: int = 0,
                  forced_cost: Optional[int] = None, portal_cost: Optional[int] = None,
                  two_star_prob: float = 0.0, two_star_max_cost: int = 5, two_star_role: str = "") -> List[SimShopSlot]:
        self.return_unpurchased_shop(current_shop); blocked = set(three_star_roles or ()) | self.non_shop_roles; result: List[SimShopSlot] = []
        rem = self.remaining; singles = self._single_members; copies_left = self.copies_left; chars_by_cost = self.chars_by_cost
        b_boost = set(bond_boosts or ()); n_slots = int(slot_count or self.shop_slots)
        for idx in range(n_slots):
            picked: Optional[CharacterSpec] = None; tried_costs: Set[int] = set()
            slot_forced = forced_cost if forced_cost in chars_by_cost else (portal_cost if (idx == n_slots - 1 and portal_cost in chars_by_cost) else None)
            for attempt in range(5):
                cost = slot_forced if (attempt == 0 and slot_forced is not None) else self._pick_cost(level, rng, exclude_costs=tried_costs, boosted_cost=boosted_cost)
                tried_costs.add(cost)
                candidates = []; weights = []
                for s in chars_by_cost.get(cost, ()):
                    nm = s.name
                    if nm in blocked: continue
                    cnt = rem.get(nm, 0) if nm in singles else copies_left(nm)
                    if cnt > 0:
                        w = float(cnt)
                        if b_boost and any(b in b_boost for b in s.bonds): w *= 1.6
                        candidates.append(s); weights.append(w)
                if candidates:
                    picked = rng.choices(candidates, weights=weights, k=1)[0]; break
            if picked is None:
                any_cands = [s for s in sorted(self.bundle.characters.values(), key=lambda s: s.name) if s.name not in blocked and self.copies_left(s.name) > 0]
                if not any_cands: continue
                picked = rng.choice(any_cands)
            if self._take_from_group(picked.name, 1) <= 0: continue
            slot_star = 1
            if two_star_role and picked.name == two_star_role and rng.random() < 0.18:
                slot_star = 2
            elif two_star_prob > 0.0 and picked.cost <= two_star_max_cost and rng.random() < two_star_prob:
                slot_star = 2
            result.append(SimShopSlot(slot_idx=idx, role_name=picked.name, cost=picked.cost, bonds=picked.bonds, purchased=False, drawn_from_pool=True, star=slot_star))
        return result

    def draw_crystal_hero_tracked(self, level: int, rng: random.Random, *, preferred_cost: Optional[int] = None,
                                  three_star_roles: Optional[Set[str]] = None, respect_pool: Optional[bool] = None) -> Tuple[Optional[CharacterSpec], bool]:
        cost = (preferred_cost if preferred_cost in self.chars_by_cost and self.chars_by_cost[preferred_cost] else self._pick_cost(level, rng))
        candidates = list(self.chars_by_cost.get(cost, ())) or sorted(self.bundle.characters.values(), key=lambda s: s.name)
        if not candidates: return None, False
        blocked = set(three_star_roles or ()) | self.non_shop_roles; non_max = [s for s in candidates if s.name not in blocked]; pool = non_max if non_max else [s for s in candidates if s.name not in self.non_shop_roles] or candidates
        independent = self.crystal_drop_independent_of_shop if respect_pool is None else not respect_pool
        if independent:
            weights = [max(1, self.copies_left(s.name)) for s in pool]; picked = rng.choices(pool, weights=weights, k=1)[0]
            if self._take_from_group(picked.name, 1) <= 0:
                self.crystal_drops_beyond_pool += 1
                return picked, False
            return picked, True
        avail = [s for s in pool if self.copies_left(s.name) > 0]
        if not avail: return None, False
        picked = rng.choices(avail, weights=[max(1, self.copies_left(s.name)) for s in avail], k=1)[0]
        taken = self._take_from_group(picked.name, 1) > 0
        return picked, taken

    def draw_crystal_hero(self, level: int, rng: random.Random, *, preferred_cost: Optional[int] = None,
                          three_star_roles: Optional[Set[str]] = None, respect_pool: Optional[bool] = None) -> Optional[CharacterSpec]:
        spec, _ = self.draw_crystal_hero_tracked(level, rng, preferred_cost=preferred_cost, three_star_roles=three_star_roles, respect_pool=respect_pool)
        return spec
