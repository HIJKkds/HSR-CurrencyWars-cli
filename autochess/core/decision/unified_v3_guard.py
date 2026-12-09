# -*- coding: utf-8 -*-
"""core/decision/unified_v3_guard.py - 3.0 统一策略底层硬护栏、解绑开关与合法性掩码生成器。

遵循 docs/RETRAIN_HANDOFF_V3_UNIFIED_POLICY.md 第 4 节三分法契约：
- 当 unified_policy.enabled=True 时，剥离 MatchRuleBus / SpecialOverrides / boss_counter 的主观打法覆写；
- 强制保留不可绕过的底层物理合法性掩码与安全熔断护栏（金币/人口/满备战/特殊实体锁/防溢出扳手保护/前排全空兜底）。
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Sequence, Set, Tuple

MAX_FIELD_SLOTS = 10
MAX_BENCH_SLOTS = 9
MAX_SHOP_SLOTS = 5
MAX_BAG_SLOTS = 10
MAX_MODAL_SLOTS = 4
TOTAL_ENTITY_TOKENS = MAX_FIELD_SLOTS + MAX_BENCH_SLOTS + MAX_SHOP_SLOTS + MAX_BAG_SLOTS + MAX_MODAL_SLOTS  # 38

MACRO_ACTION_NAMES: Tuple[str, ...] = (
    "buy_exp",
    "refresh_shop",
    "toggle_shop_lock",
    "modal_refresh",
    "end_prep",
    "confirm_advance",
)
NUM_MACRO_ACTIONS = len(MACRO_ACTION_NAMES)  # 6

# Flat unified action index offsets (total = 173)
OFF_MACRO = 0
OFF_BUY_SLOT = OFF_MACRO + NUM_MACRO_ACTIONS                     # 6..10   (5)
OFF_SELL_FIELD = OFF_BUY_SLOT + MAX_SHOP_SLOTS                   # 11..20  (10)
OFF_SELL_BENCH = OFF_SELL_FIELD + MAX_FIELD_SLOTS                # 21..29  (9)
OFF_DEPLOY = OFF_SELL_BENCH + MAX_BENCH_SLOTS                    # 30..38  (9)
OFF_RETRACT = OFF_DEPLOY + MAX_BENCH_SLOTS                       # 39..48  (10)
OFF_SWAP_ZONE = OFF_RETRACT + MAX_FIELD_SLOTS                    # 49..58  (10)
OFF_WRENCH_DETACH = OFF_SWAP_ZONE + MAX_FIELD_SLOTS              # 59..68  (10)
OFF_MODAL_PICK = OFF_WRENCH_DETACH + MAX_FIELD_SLOTS             # 69..72  (4)
OFF_EQUIP_PAIR = OFF_MODAL_PICK + MAX_MODAL_SLOTS                # 73..172 (10 * 10 = 100)
UNIFIED_ACTION_DIM = OFF_EQUIP_PAIR + (MAX_BAG_SLOTS * MAX_FIELD_SLOTS)  # 173

@lru_cache(maxsize=1)
def _load_special_entity_flags() -> Dict[str, Dict[str, bool]]:
    """Load per-attribute physical lock flags from SSOT prior JSON (zero hardcoded names)."""
    p_json = Path(__file__).resolve().parents[2] / "data" / "ml" / "priors" / "special_entities_and_modals.json"
    if not p_json.is_file():
        return {}
    try:
        raw = json.loads(p_json.read_text(encoding="utf-8"))
        ents = raw.get("special_entities") or {}
        if isinstance(ents, Mapping):
            return {
                str(name).strip(): {
                    "unmovable": bool(cfg.get("unmovable", False)),
                    "equipment_locked": bool(cfg.get("equipment_locked", False)),
                    "unsellable": bool(cfg.get("unsellable", False)),
                }
                for name, cfg in ents.items()
                if isinstance(cfg, Mapping) and str(name).strip()
            }
    except Exception:
        pass
    return {}


SPECIAL_ENTITY_FLAGS: Dict[str, Dict[str, bool]] = _load_special_entity_flags()
SPECIAL_LOCKED_ENTITIES: FrozenSet[str] = frozenset(
    k for k, v in SPECIAL_ENTITY_FLAGS.items() if v["unmovable"] or v["equipment_locked"] or v["unsellable"]
)


def _unit_flag(u: Mapping[str, Any], flag_name: str) -> bool:
    if bool(u.get(flag_name, False)):
        return True
    rname = str(u.get("role_name") or "").strip()
    return bool(SPECIAL_ENTITY_FLAGS.get(rname, {}).get(flag_name, False))


def is_unified_v3_active(settings: Any = None) -> bool:
    """检查 3.0 统一序列化策略模式是否已启用。"""
    if settings is None:
        try:
            from core.settings import GLOBAL_SETTINGS
            settings = GLOBAL_SETTINGS
        except Exception:
            return False
    up = getattr(settings, "unified_policy", None)
    return bool(getattr(up, "enabled", False)) if up is not None else False


def sanitize_active_rules(rules: Any, settings: Any = None) -> Any:
    """当 3.0 启用且 disable_subjective_overrides=True 时，剥离主观打法覆写，仅保留客观法则改写。"""
    if rules is None:
        return rules
    if settings is None:
        try:
            from core.settings import GLOBAL_SETTINGS
            settings = GLOBAL_SETTINGS
        except Exception:
            return rules
    up = getattr(settings, "unified_policy", None)
    if up is not None and bool(getattr(up, "enabled", False)) and bool(getattr(up, "disable_subjective_overrides", True)):
        strip_fn = getattr(rules, "strip_subjective_overrides", None)
        if callable(strip_fn):
            return strip_fn()
    return rules


def needs_frontline_fallback(field_units: Sequence[Mapping[str, Any]]) -> bool:
    """前排全空兜底检测：场上非空、前排为 0、且存在至少 1 个可移动单位时返回 True。"""
    if not field_units:
        return False
    has_front = any(str(u.get("zone") or "") == "front" for u in field_units)
    if has_front:
        return False
    return any(
        not _unit_flag(u, "unmovable")
        for u in field_units
    )


def decode_unified_action(action_idx: int) -> Dict[str, Any]:
    """将统一平铺动作索引 (0..172) 解码为 cw_sim / 实机执行器通用的结构化动作字典。"""
    idx = int(action_idx)
    if OFF_MACRO <= idx < OFF_BUY_SLOT:
        return {"type": MACRO_ACTION_NAMES[idx - OFF_MACRO]}
    if OFF_BUY_SLOT <= idx < OFF_SELL_FIELD:
        return {"type": "buy_slot", "slot_idx": idx - OFF_BUY_SLOT}
    if OFF_SELL_FIELD <= idx < OFF_SELL_BENCH:
        return {"type": "sell_field", "index": idx - OFF_SELL_FIELD}
    if OFF_SELL_BENCH <= idx < OFF_DEPLOY:
        return {"type": "sell_bench", "index": idx - OFF_SELL_BENCH}
    if OFF_DEPLOY <= idx < OFF_RETRACT:
        return {"type": "deploy", "index": idx - OFF_DEPLOY}
    if OFF_RETRACT <= idx < OFF_SWAP_ZONE:
        return {"type": "retract", "index": idx - OFF_RETRACT}
    if OFF_SWAP_ZONE <= idx < OFF_WRENCH_DETACH:
        return {"type": "swap_zone", "index": idx - OFF_SWAP_ZONE}
    if OFF_WRENCH_DETACH <= idx < OFF_MODAL_PICK:
        return {"type": "wrench_detach", "unit_idx": idx - OFF_WRENCH_DETACH}
    if OFF_MODAL_PICK <= idx < OFF_EQUIP_PAIR:
        return {"type": "modal_pick", "index": idx - OFF_MODAL_PICK}
    if OFF_EQUIP_PAIR <= idx < UNIFIED_ACTION_DIM:
        rel = idx - OFF_EQUIP_PAIR
        return {"type": "equip", "bag_idx": rel // MAX_FIELD_SLOTS, "unit_idx": rel % MAX_FIELD_SLOTS}
    return {"type": "end_prep"}


def build_unified_affordance_mask(
    obs: Mapping[str, Any],
    *,
    forbidden_roles: Optional[Set[str]] = None,
    max_bag_slots: int = MAX_BAG_SLOTS,
    enforce_hard_guardrails: bool = True,
) -> List[float]:
    """从观测（cw_sim.get_observation() 或实机桥接快照）构建 173 维严格合法性掩码 (1.0=合法, 0.0=屏蔽)。

    硬护栏：
    1. 弹窗互斥：card_modal_pick 仅放行 modal_pick / modal_refresh，屏蔽全部商店与棋盘动作；
    2. 特殊实体锁：SSOT（special_entities_and_modals.json）及标记 unmovable/equipment_locked/unsellable 的单位禁止拖拽/卖卡/卸装；
    3. 禁买名单：forbidden_roles 屏蔽对应商店格 buy_slot；
    4. 防溢出护栏：free_bag_slots < 2 时屏蔽 wrench_detach；
    5. 前排全空兜底：场上非空且前排全空、且有可移动后排单位时，屏蔽 end_prep 强制先调位。
    """
    mask = [0.0] * UNIFIED_ACTION_DIM
    raw_mask = obs.get("affordance_mask") if isinstance(obs.get("affordance_mask"), Mapping) else {}
    aff = str(obs.get("affordance") or raw_mask.get("affordance") or "board_prep")
    field_units = list(obs.get("field_units") or ())
    bench_units = list(obs.get("bench_units") or ())
    shop_slots = list(obs.get("shop_slots") or ())
    bag_items = list(obs.get("bag_items") or ())
    forb = forbidden_roles or set()

    if aff == "card_modal_pick":
        mp = list(raw_mask.get("modal_pick") or ())
        for i in range(min(MAX_MODAL_SLOTS, len(mp))):
            if mp[i]:
                mask[OFF_MODAL_PICK + i] = 1.0
        if raw_mask.get("modal_refresh"):
            mask[OFF_MACRO + 3] = 1.0
        # 兜底：若弹窗阶段无任何合法选项，放行 confirm_advance 防止死锁
        if not any(mask):
            mask[OFF_MACRO + 5] = 1.0
        return mask

    if aff == "confirm_advance":
        mask[OFF_MACRO + 5] = 1.0
        return mask

    # board_prep 阶段
    if raw_mask.get("buy_exp"):
        mask[OFF_MACRO + 0] = 1.0
    if raw_mask.get("refresh_shop"):
        mask[OFF_MACRO + 1] = 1.0
    if raw_mask.get("toggle_shop_lock"):
        mask[OFF_MACRO + 2] = 1.0
    if raw_mask.get("end_prep", True):
        mask[OFF_MACRO + 4] = 1.0

    # 商店买卡（叠加 forbidden_roles 禁买过滤）
    bs = list(raw_mask.get("buy_slot") or ())
    for i in range(min(MAX_SHOP_SLOTS, len(bs))):
        if not bs[i]:
            continue
        if enforce_hard_guardrails and i < len(shop_slots):
            rname = str(shop_slots[i].get("role_name") or "")
            if rname and rname in forb:
                continue
        mask[OFF_BUY_SLOT + i] = 1.0

    # 场上卖卡 / 下阵 / 换排（叠加特殊实体锁保护）
    sf = list(raw_mask.get("sell_field") or ())
    rt = list(raw_mask.get("retract") or ())
    sz = list(raw_mask.get("swap_zone") or ())
    for i in range(min(MAX_FIELD_SLOTS, len(field_units))):
        u = field_units[i]
        unmovable = _unit_flag(u, "unmovable")
        unsellable = _unit_flag(u, "unsellable")
        if i < len(sf) and sf[i] and (not enforce_hard_guardrails or not unsellable):
            mask[OFF_SELL_FIELD + i] = 1.0
        if i < len(rt) and rt[i] and (not enforce_hard_guardrails or not unmovable):
            mask[OFF_RETRACT + i] = 1.0
        if i < len(sz) and sz[i] and (not enforce_hard_guardrails or not unmovable):
            mask[OFF_SWAP_ZONE + i] = 1.0

    # 备战席卖卡 / 上阵
    sb = list(raw_mask.get("sell_bench") or ())
    dp = list(raw_mask.get("deploy") or ())
    for i in range(min(MAX_BENCH_SLOTS, len(bench_units))):
        u = bench_units[i]
        unsellable = _unit_flag(u, "unsellable")
        if i < len(sb) and sb[i] and (not enforce_hard_guardrails or not unsellable):
            mask[OFF_SELL_BENCH + i] = 1.0
        if i < len(dp) and dp[i]:
            mask[OFF_DEPLOY + i] = 1.0

    # 扳手卸装（硬护栏：free_bag_slots < 2 禁止卸装防溢出 + equipment_locked 禁止卸装）
    free_bag_slots = max(0, int(max_bag_slots) - len(bag_items))
    wd = list(raw_mask.get("wrench_detach") or ())
    if (not enforce_hard_guardrails) or free_bag_slots >= 2:
        for i in range(min(MAX_FIELD_SLOTS, len(field_units), len(wd))):
            u = field_units[i]
            eq_locked = _unit_flag(u, "equipment_locked")
            if wd[i] and (not enforce_hard_guardrails or not eq_locked):
                mask[OFF_WRENCH_DETACH + i] = 1.0

    # 装备穿戴对 (bag_idx × field_idx)
    eq_rows = list(raw_mask.get("equip") or ())
    for bi in range(min(MAX_BAG_SLOTS, len(eq_rows))):
        row = eq_rows[bi] if isinstance(eq_rows[bi], Sequence) else ()
        for ui in range(min(MAX_FIELD_SLOTS, len(field_units), len(row))):
            if not row[ui]:
                continue
            u = field_units[ui]
            eq_locked = _unit_flag(u, "equipment_locked")
            if enforce_hard_guardrails and eq_locked:
                continue
            mask[OFF_EQUIP_PAIR + bi * MAX_FIELD_SLOTS + ui] = 1.0

    # Anti-oscillation & failed-noop physical guardrails within current prep round
    if enforce_hard_guardrails:
        recent_acts = obs.get("action_history") or obs.get("recent_actions") or ()
        retract_cnt = 0
        swap_cnt = 0
        sell_field_cnt = 0
        failed_equip_cnt = 0
        for rec in reversed(recent_acts):
            if not isinstance(rec, Mapping):
                continue
            atype = str(rec.get("type") or "").strip().lower()
            if atype in ("end_prep", "modal_pick", "confirm_advance"):
                break
            if atype == "retract":
                retract_cnt += 1
            elif atype == "swap_zone":
                swap_cnt += 1
            elif atype == "sell_field":
                sell_field_cnt += 1
            elif atype == "equip" and not bool(rec.get("valid", True)):
                failed_equip_cnt += 1
        if retract_cnt >= 2:
            for i in range(MAX_FIELD_SLOTS):
                mask[OFF_RETRACT + i] = 0.0
        max_pop_val = int(obs.get("max_pop", 0) or 0)
        cur_pop_val = int(obs.get("cur_pop", 0) or 0)
        over_pop = max_pop_val > 0 and (cur_pop_val > max_pop_val or len(field_units) > max_pop_val)
        if (sell_field_cnt >= 1 and not over_pop) or (len(field_units) <= 1 and not over_pop):
            for i in range(MAX_FIELD_SLOTS):
                mask[OFF_SELL_FIELD + i] = 0.0
        if swap_cnt >= 3 and not needs_frontline_fallback(field_units):
            for i in range(MAX_FIELD_SLOTS):
                mask[OFF_SWAP_ZONE + i] = 0.0
        if failed_equip_cnt >= 2:
            for bi in range(MAX_BAG_SLOTS):
                for ui in range(MAX_FIELD_SLOTS):
                    mask[OFF_EQUIP_PAIR + bi * MAX_FIELD_SLOTS + ui] = 0.0

    # 前排全空硬护栏：若场上全在后排且存在可调位单位，屏蔽 end_prep 强制先调位
    if enforce_hard_guardrails and needs_frontline_fallback(field_units):
        has_legal_swap = any(mask[OFF_SWAP_ZONE + i] > 0.5 for i in range(MAX_FIELD_SLOTS))
        if has_legal_swap:
            mask[OFF_MACRO + 4] = 0.0

    # 极端兜底：保证至少有 1 个合法动作防止 softmax 全 -inf -> NaN
    if not any(mask):
        mask[OFF_MACRO + 4] = 1.0
    return mask


__all__ = [
    "MAX_FIELD_SLOTS", "MAX_BENCH_SLOTS", "MAX_SHOP_SLOTS", "MAX_BAG_SLOTS", "MAX_MODAL_SLOTS",
    "TOTAL_ENTITY_TOKENS", "MACRO_ACTION_NAMES", "NUM_MACRO_ACTIONS", "UNIFIED_ACTION_DIM",
    "OFF_MACRO", "OFF_BUY_SLOT", "OFF_SELL_FIELD", "OFF_SELL_BENCH", "OFF_DEPLOY",
    "OFF_RETRACT", "OFF_SWAP_ZONE", "OFF_WRENCH_DETACH", "OFF_MODAL_PICK", "OFF_EQUIP_PAIR",
    "SPECIAL_LOCKED_ENTITIES", "is_unified_v3_active", "sanitize_active_rules",
    "needs_frontline_fallback", "decode_unified_action", "build_unified_affordance_mask",
]
