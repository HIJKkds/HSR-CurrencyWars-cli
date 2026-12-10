# -*- coding: utf-8 -*-
"""cw_sim/agents.py - Clean baseline agents (ZERO subjective role tier/trap/guide scoring)."""
from __future__ import annotations

import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

DEFAULT_POLICY_DNA: Dict[str, float] = {
    "target_interest_gold": 30.0,
    "refresh_budget_ratio": 0.35,
    "exp_buy_priority": 0.45,
    "buy_threshold": 46.0,
    "panic_hp_threshold": 42.0,
    "interest_floor_early": 20.0,
    "interest_floor_mid": 30.0,
}

_SUSTAIN_TAGS = ("生存", "治疗", "守护")


def _is_sustain_role_types(rtypes: Sequence[str]) -> bool:
    return any(any(tag in str(rt) for tag in _SUSTAIN_TAGS) for rt in (rtypes or ()))


class RandomBaselineAgent:
    """Uniform random legal-action baseline agent for simulator smoke & stress testing."""

    def __init__(self, seed: int = 42) -> None:
        self.rng = random.Random(int(seed))

    def choose_modal_option(self, env: Any, kind: str, options: Sequence[Dict[str, Any]]) -> int:
        if not options:
            return 0
        return self.rng.randrange(len(options))

    def act_prep_phase(self, env: Any) -> None:
        for idx, slot in enumerate(list(env.shop_slots or ())):
            if slot and not slot.purchased and env.gold >= slot.cost:
                env.buy_shop_slot(idx)
        for u in list(env.bench_units):
            if env.current_pop < env.max_pop:
                env.deploy_unit(u.uid)
        for bi in range(len(env.bag_items) - 1, -1, -1):
            if env.field_units:
                env.equip_bag_item(bi, env.field_units[0].uid)


class HeuristicSelfPlayAgent:
    """Objective baseline agent using ONLY cost, star, bond tier breakpoints, and parsed card effects.

    All subjective role ranking and heuristic guide priors have been removed.
    """

    def __init__(self, dna: Optional[Dict[str, float]] = None, seed: int = 42) -> None:
        self.dna = dict(DEFAULT_POLICY_DNA)
        if dna:
            self.dna.update(dna)
        self.rng = random.Random(int(seed))
        self.main_bond: str = ""

    def on_match_start(self, env: Any) -> None:
        self.main_bond = ""

    def _bond_tiers_map(self, env: Any) -> Dict[str, List[int]]:
        bt = getattr(env.bundle, "bond_tiers", None)
        return bt if isinstance(bt, dict) else {}

    def _update_main_bond(self, env: Any) -> str:
        bt_map = self._bond_tiers_map(env)
        scores: Dict[str, float] = {}
        seen_field: Dict[str, set] = {}
        for u in list(getattr(env, "field_units", ()) or ()):
            for b in getattr(u, "effective_bonds", ()) or ():
                if not b:
                    continue
                seen_field.setdefault(b, set()).add(u.role_name)
                scores[b] = scores.get(b, 0.0) + 3.0 + int(getattr(u, "star", 1) or 1) * 0.6
        for u in list(getattr(env, "bench_units", ()) or ()):
            for b in getattr(u, "effective_bonds", ()) or ():
                if b:
                    scores[b] = scores.get(b, 0.0) + 1.0
        # Held emblems strongly anchor vertical bond commitment
        emblems = getattr(env.bundle, "emblems", None) or {}
        for it in list(getattr(env, "bag_items", ()) or ()):
            eb = str(emblems.get(str(it), "") or "")
            if eb:
                scores[eb] = scores.get(eb, 0.0) + 5.0
        # Prefer multi-tier vertical bonds (max_tier >= 4) as main_bond
        best_b = ""
        best_sc = -1.0
        for b, sc in scores.items():
            tiers = bt_map.get(b) or []
            max_t = max(tiers) if tiers else 1
            if max_t <= 2:
                sc *= 0.45
            elif max_t >= 6:
                sc *= 1.20
            if sc > best_sc or (sc == best_sc and b > best_b):
                best_sc = sc
                best_b = b
        self.main_bond = best_b
        return self.main_bond

    def _build_env_state(self, env: Any, plane: int = 1) -> Dict[str, Any]:
        field_units = list(getattr(env, "field_units", ()) or ())
        bench_units = list(getattr(env, "bench_units", ()) or ())
        owned_counts: Dict[str, int] = {}
        for u in field_units + bench_units:
            copies = int(getattr(u, "copies_consumed", 0) or (1 if u.star <= 1 else (3 if u.star == 2 else 9)))
            owned_counts[u.role_name] = owned_counts.get(u.role_name, 0) + copies
        if hasattr(env, "combat_model") and hasattr(env.combat_model, "compute_active_bonds"):
            bond_counts = dict(env.combat_model.compute_active_bonds(field_units))
        else:
            bond_counts = {}
            seen_roles = set()
            for u in field_units:
                if u.role_name in seen_roles:
                    continue
                seen_roles.add(u.role_name)
                for b in getattr(u, "effective_bonds", ()) or ():
                    if b:
                        bond_counts[b] = bond_counts.get(b, 0) + 1
        sustain_count = sum(1 for u in field_units if _is_sustain_role_types(getattr(u, "role_types", ()) or ()))
        return {
            "plane": int(plane or 1),
            "field_names": {u.role_name for u in field_units},
            "owned_counts": owned_counts,
            "bond_counts": bond_counts,
            "main_bond": self.main_bond,
            "sustain_count": sustain_count,
            "has_sustain": sustain_count > 0,
        }

    def _bond_breakpoint_bonus(
        self,
        bonds: Sequence[str],
        already_on_field: bool,
        bond_counts: Dict[str, int],
        bt_map: Dict[str, List[int]],
    ) -> float:
        bonus = 0.0
        for b in bonds:
            if not b:
                continue
            cur = int(bond_counts.get(b, 0))
            tiers = sorted(int(t) for t in (bt_map.get(b) or ()))
            max_t = tiers[-1] if tiers else 1
            eff_cnt = cur if already_on_field else (cur + 1)
            # Monotonic vertical-bond valuation (prevents retract/deploy oscillation)
            if b == self.main_bond:
                bonus += 26.0 if eff_cnt <= max_t else 10.0
            elif cur >= 2:
                bonus += 12.0
            elif cur >= 1:
                bonus += 7.0
            if tiers and eff_cnt in tiers:
                if eff_cnt >= 8:
                    bonus += 36.0
                elif eff_cnt >= 6:
                    bonus += 26.0
                elif eff_cnt >= 4:
                    bonus += 16.0
                elif eff_cnt >= 2:
                    bonus += 8.0
                else:
                    bonus += 8.0
        return bonus

    def _score_role(
        self,
        role_name: str,
        env: Any,
        plane: int = 1,
        _state: Optional[Dict[str, Any]] = None,
    ) -> float:
        st = _state if _state is not None else self._build_env_state(env, plane)
        sp = (getattr(env.bundle, "characters", None) or {}).get(role_name)
        if sp is None:
            return 0.0
        cost = int(getattr(sp, "cost", 1) or 1)
        bonds = tuple(getattr(sp, "bonds", ()) or ())
        rtypes = tuple(getattr(sp, "role_types", ()) or ())
        bt_map = self._bond_tiers_map(env)
        already_on_field = role_name in st["field_names"]

        score = cost * 6.5
        if plane >= 2 and cost >= 4:
            score += 7.0
        if plane >= 3 and cost >= 5:
            score += 10.0

        owned = int(st["owned_counts"].get(role_name, 0))
        in_main = bool(self.main_bond and self.main_bond in bonds)
        if owned == 1:
            score += 18.0 if (in_main or cost >= 3 or plane == 1) else 8.0
        elif owned == 2:
            score += 42.0
        elif owned == 3:
            # Already 2★: only chase 3★ for primary vertical-bond carries or 4c/5c units
            score += 18.0 if (in_main and already_on_field) else (12.0 if cost >= 4 else -10.0)
        elif owned in (4, 5):
            score += 26.0 if (in_main or cost >= 4) else -4.0
        elif owned in (6, 7):
            score += 44.0
        elif owned == 8:
            score += 72.0
        elif owned >= 9:
            score -= 40.0
        elif plane >= 3 and cost <= 1 and not in_main:
            score -= 16.0

        score += self._bond_breakpoint_bonus(bonds, already_on_field, st["bond_counts"], bt_map)

        sustain_cnt = int(st.get("sustain_count", 0))
        if _is_sustain_role_types(rtypes):
            if sustain_cnt == 0:
                score += 24.0
            elif sustain_cnt == 1 and plane >= 2:
                score += 10.0
        return float(score)

    def _score_unit(
        self,
        u: Any,
        env: Any,
        plane: int = 1,
        _state: Optional[Dict[str, Any]] = None,
    ) -> float:
        base = self._score_role(u.role_name, env, plane=plane, _state=_state)
        star = int(getattr(u, "star", 1) or 1)
        star_bonus = 0.0 if star <= 1 else (34.0 if star == 2 else (86.0 if star == 3 else 130.0))
        item_bonus = len(getattr(u, "equipped_items", ()) or ()) * 16.0
        emblem_bonus = len(getattr(u, "emblem_bonds", ()) or ()) * 18.0
        incumbent = 14.0 if getattr(u, "zone", "bench") != "bench" else 0.0
        return float(base + star_bonus + item_bonus + emblem_bonus + incumbent)

    def _resolve_primary_carry(
        self,
        env: Any,
        plane: int = 1,
        state: Optional[Dict[str, Any]] = None,
    ) -> Optional[Any]:
        field_units = list(getattr(env, "field_units", ()) or ())
        if not field_units:
            return None

        def _carry_key(u: Any) -> Tuple[int, int, int, int, int]:
            rtypes = tuple(getattr(u, "role_types", ()) or ())
            is_sustain = _is_sustain_role_types(rtypes)
            in_main = 1 if (self.main_bond and self.main_bond in (getattr(u, "effective_bonds", ()) or ())) else 0
            return (
                0 if is_sustain else 1,
                int(getattr(u, "star", 1) or 1),
                int(getattr(u, "cost", 1) or 1),
                in_main,
                len(getattr(u, "equipped_items", ()) or ()),
            )

        return max(field_units, key=_carry_key)

    def _get_primary_carry_unit(self, env: Any, plane: int = 1) -> Optional[Any]:
        return self._resolve_primary_carry(env, plane=plane, state=None)

    def _is_emblem_item(self, it: str, env: Any) -> bool:
        s = str(it or "")
        emblems = getattr(env.bundle, "emblems", None) or {}
        return (s in emblems) or ("徽章" in s) or ("纹章" in s)

    def _is_item_unsuitable_for_unit(self, it: str, u: Any, env: Any) -> bool:
        max_slots = int(env.equip_slots_for(u)) if hasattr(env, "equip_slots_for") else 3
        if len(getattr(u, "equipped_items", ()) or ()) >= max_slots:
            return True
        if self._is_emblem_item(it, env):
            emblems = getattr(env.bundle, "emblems", None) or {}
            ebond = str(emblems.get(str(it), "") or "")
            if ebond and ebond in (getattr(u, "effective_bonds", ()) or ()):
                return True
        return False

    def _is_unrelated_pure_carry(self, role_name: str, sp: Any, primary_carry: Any) -> bool:
        if primary_carry is None or role_name == primary_carry.role_name:
            return False
        cost = int(getattr(sp, "cost", 1) or 1)
        if cost > 2:
            return False
        rtypes = tuple(getattr(sp, "role_types", ()) or ())
        if _is_sustain_role_types(rtypes):
            return False
        sp_bonds = set(getattr(sp, "bonds", ()) or ())
        pc_bonds = set(getattr(primary_carry, "effective_bonds", ()) or ())
        return sp_bonds.isdisjoint(pc_bonds)

    def _score_effect_dict(self, eff: Dict[str, Any], env: Any) -> float:
        if not isinstance(eff, dict):
            return 0.0
        sc = 0.0
        sc += float(eff.get("max_pop_delta", 0) or eff.get("pop_delta", 0) or 0) * 44.0
        sc += float(eff.get("dmg_amp", 0) or eff.get("team_dmg_pct", 0) or 0) * 140.0
        sc += float(eff.get("atk_pct", 0) or 0) * 100.0
        sc += float(eff.get("hp_pct", 0) or eff.get("dr_pct", 0) or 0) * 85.0
        sc += float(eff.get("spd_pct", 0) or 0) * 90.0
        sc += float(eff.get("gold", 0) or eff.get("immediate_gold", 0) or 0) * 1.5
        sc += float(eff.get("gold_per_round", 0) or 0) * 8.0
        sc += float(eff.get("interest_cap_delta", 0) or 0) * 12.0
        sc += float(eff.get("free_refreshes", 0) or 0) * 3.0
        sc += float(eff.get("free_refreshes_per_round", 0) or 0) * 9.0
        sc += float(eff.get("heal_hp", 0) or 0) * (1.2 if int(getattr(env, "hp", 100) or 100) < 60 else 0.3)
        sc += float(eff.get("exp_delta", 0) or 0) * 1.1
        if eff.get("grant_emblem") or eff.get("emblem"):
            emb = str(eff.get("grant_emblem") or eff.get("emblem") or "")
            sc += 48.0 if (self.main_bond and self.main_bond in emb) else 26.0
        if eff.get("grant_advanced_items") or eff.get("advanced_items"):
            sc += 24.0
        if eff.get("grant_basic_items") or eff.get("basic_items"):
            sc += 12.0
        # Penalize self-inflicted enemy difficulty spikes on high A8 tiers
        diff_pen = float(eff.get("enemy_diff_delta", 0) or eff.get("difficulty_delta", 0) or 0)
        if diff_pen > 0:
            sc -= diff_pen * 3.5
        return sc

    def _score_modal_option(self, kind: str, opt: Any, env: Any) -> float:
        plane = int(getattr(env, "plane", 1) or 1)
        if isinstance(opt, dict):
            okind = str(opt.get("kind") or kind or "")
            if okind == "supply" or kind == "supply":
                sh = str(opt.get("supply_hero") or opt.get("role_name") or opt.get("name") or "")
                sc = self._score_role(sh, env, plane=plane) if sh in (getattr(env.bundle, "characters", None) or {}) else 0.0
                sit = str(opt.get("supply_item") or "")
                if sit:
                    if self._is_emblem_item(sit, env):
                        emblems = getattr(env.bundle, "emblems", None) or {}
                        eb = str(emblems.get(sit, "") or "")
                        sc += 42.0 if (eb and eb == self.main_bond) else 22.0
                    elif sit in (getattr(env.bundle, "advanced_items", None) or {}):
                        sc += 18.0
                    else:
                        sc += 8.0
                return sc
            if okind == "encounter" or kind == "encounter":
                e_mult = float(opt.get("enemy_mult", 1.0) or 1.0)
                e_gold = float(opt.get("encounter_gold", 0) or 0)
                e_items = float(opt.get("encounter_items", 0) or 0)
                hp = int(getattr(env, "hp", 100) or 100)
                risk_pen = max(0.0, e_mult - 1.0) * (120.0 if hp < 55 else 55.0)
                return e_gold * 1.4 + e_items * 12.0 - risk_pen

            name = str(opt.get("label") or opt.get("name") or opt.get("title") or "")
            desc = str(opt.get("description") or opt.get("desc") or "")
            tier = str(opt.get("tier") or opt.get("rarity") or "").lower()
            sc = 18.0 if ("prismatic" in tier or "彩" in tier) else (10.0 if ("gold" in tier or "金" in tier) else 4.0)
            if isinstance(opt.get("effect"), dict):
                sc += self._score_effect_dict(opt["effect"], env)
            if self.main_bond and (self.main_bond in name or self.main_bond in desc):
                sc += 28.0
            if "人口" in desc or "编队规模" in desc:
                sc += 24.0
            if "徽章" in desc or "纹章" in desc:
                sc += 16.0
            if "星" in desc and ("升星" in desc or "复制" in desc):
                sc += 16.0
            if "伤害" in desc or "增伤" in desc or "攻击" in desc:
                sc += 10.0
            if "金币" in desc or "利息" in desc:
                sc += 8.0
            return sc

        name = str(opt or "")
        if kind == "supply" and name in (getattr(env.bundle, "characters", None) or {}):
            return self._score_role(name, env, plane=plane)
        return 12.0 if (self.main_bond and self.main_bond in name) else 1.0

    def should_refresh_modal(self, kind: str, opts: Sequence[Any], env: Any) -> bool:
        if not opts or kind not in ("strategy", "strategy_select", "protagonist_halo"):
            return False
        best = max(self._score_modal_option(kind, o, env) for o in opts)
        return best < 22.0

    def choose_modal_card(self, kind: str, opts: Sequence[Any], env: Any) -> Any:
        if not opts:
            return None
        return max(opts, key=lambda o: self._score_modal_option(kind, o, env))

    def choose_modal_option(self, env: Any, kind: str, options: Sequence[Dict[str, Any]]) -> int:
        if not options:
            return 0
        best_i = 0
        best_sc = -1e9
        for i, opt in enumerate(options):
            sc = self._score_modal_option(kind, opt, env)
            if sc > best_sc:
                best_sc = sc
                best_i = i
        return best_i

    def act_prep_phase(self, env: Any) -> None:
        plane = int(getattr(env, "plane", 1) or 1)
        self._update_main_bond(env)
        st = self._build_env_state(env, plane)

        for idx, slot in enumerate(list(env.shop_slots or ())):
            if not slot or slot.purchased or env.gold < slot.cost:
                continue
            sc = self._score_role(slot.role_name, env, plane=plane, _state=st)
            if sc >= float(self.dna.get("buy_threshold", 46.0)) or env.current_pop < env.max_pop:
                if env.buy_shop_slot(idx):
                    self._update_main_bond(env)
                    st = self._build_env_state(env, plane)

        while env.current_pop < env.max_pop and env.bench_units:
            best_u = max(env.bench_units, key=lambda u: self._score_unit(u, env, plane=plane, _state=st))
            if not env.deploy_unit(best_u.uid):
                break
            st = self._build_env_state(env, plane)

        if env.field_units:
            carry_u = self._resolve_primary_carry(env, plane=plane, state=st) or env.field_units[0]
            for bi in range(len(env.bag_items) - 1, -1, -1):
                if not env.equip_bag_item(bi, carry_u.uid):
                    for fu in env.field_units:
                        if env.equip_bag_item(bi, fu.uid):
                            break

        floor_gold = int(self.dna.get("target_interest_gold", 30.0))
        while env.level < env.max_level and env.gold >= floor_gold + 4:
            if not env.buy_exp():
                break
