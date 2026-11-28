# -*- coding: utf-8 -*-
"""
core/state_machine/nodes/modals/train_shop.py - 列车商店/特惠购卡弹窗插件
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from core.infra.action import ActionExecutor
from core.state_machine.base import ActionResult
from core.state_machine.context import PerceptionContext
from core.state_machine.flows import BudgetPurchaseLoopFlow, BudgetSnapshot
from core.state_machine.nodes.modals.base import (
    SpecialModalContext,
    click_safe_exit,
    det_center,
    fuzzy_match_score,
)
from core.state_machine.nodes.shared_helpers import _extract_slot_ocr_if_needed, _get_card_ocr_text
from core.state_machine.subtasks import click_target, extract_detection_ocr_text

_RE_INT = re.compile(r"\d+")
_TRAIN_SHOP_BOND_NAMES: Tuple[str, ...] = ("开拓银轨", "星穹列车")
_TRAIN_SHOP_EMBLEM_NAMES: Tuple[str, ...] = ("开拓银轨星徽", "星穹列车星徽")
_TRAIN_SHOP_FALLBACK_MEMBERS: Tuple[str, ...] = (
    "帕姆王",
    "丹恒·饮月",
    "姬子·启行",
    "开拓者",
    "星期日",
    "三月七",
    "瓦尔特",
)
_DEFAULT_PRICE_KEYWORDS: Tuple[str, ...] = ("消耗", "售价", "价格", "开拓力", "点")


def _load_train_bond_members_and_min_bp() -> Tuple[set[str], int]:
    """从 data/bonds.json 动态读取「开拓银轨」(列车商店对应羁绊)成员集与最低激活档位。"""
    members: set[str] = set(_TRAIN_SHOP_FALLBACK_MEMBERS)
    min_bp = 2
    try:
        from core.season.repository import get_data_repository

        bonds = get_data_repository().get_json("bonds.json", default=[])
        if isinstance(bonds, list):
            for entry in bonds:
                if not isinstance(entry, dict):
                    continue
                bname = str(entry.get("name") or "").strip()
                if bname in _TRAIN_SHOP_BOND_NAMES:
                    bps = [int(x) for x in (entry.get("breakpoints") or ()) if isinstance(x, (int, float)) and int(x) > 0]
                    if bps:
                        min_bp = min(bps)
                    parsed_members = {
                        str(ch.get("name") or "").strip()
                        for ch in (entry.get("characters") or ())
                        if isinstance(ch, dict) and str(ch.get("name") or "").strip()
                    }
                    if parsed_members:
                        members = parsed_members
                    break
    except Exception:
        pass
    return members, min_bp


def _is_syn_entry_active(val: Any, min_bp: int) -> bool:
    if isinstance(val, (int, float)):
        return int(val) >= min_bp
    if isinstance(val, dict):
        if int(val.get("active_tier", 0) or 0) > 0:
            return True
        if int(val.get("count", 0) or 0) >= min_bp:
            return True
        return False
    active_tier = getattr(val, "active_tier", None)
    if isinstance(active_tier, (int, float)) and int(active_tier) > 0:
        return True
    cnt = getattr(val, "count", None)
    if isinstance(cnt, (int, float)) and int(cnt) >= min_bp:
        return True
    return False


def is_train_shop_bond_active(
    *,
    ctx: Optional[PerceptionContext] = None,
    board_ledger: Optional[Any] = None,
    policy_engine: Optional[Any] = None,
    match_state: Optional[Any] = None,
) -> bool:
    """判定列车商店对应羁绊（开拓银轨 / 星穹列车）当前是否已在场上激活。"""
    members, min_bp = _load_train_bond_members_and_min_bp()

    def _resolve(name: str) -> str:
        s = str(name or "").strip()
        if not s:
            return ""
        if policy_engine is not None and hasattr(policy_engine, "resolve_role_name"):
            try:
                return str(policy_engine.resolve_role_name(s) or s).strip()
            except Exception:
                pass
        return s

    # 1. 优先检查 PolicyEngine 实时羁绊态
    pe_syns = getattr(policy_engine, "_active_synergies", None) if policy_engine is not None else None
    if isinstance(pe_syns, dict):
        for bname in _TRAIN_SHOP_BOND_NAMES:
            if bname in pe_syns and _is_syn_entry_active(pe_syns[bname], min_bp):
                return True

    # 2. 检查 GLOBAL_MATCH_STATE 实时羁绊与场上角色
    ms = match_state
    if ms is None:
        try:
            from core.state_machine.match_state import GLOBAL_MATCH_STATE

            ms = GLOBAL_MATCH_STATE
        except Exception:
            ms = None
    if ms is not None:
        ms_syns = getattr(ms, "active_synergies", None)
        if isinstance(ms_syns, dict) or hasattr(ms_syns, "items"):
            for bname in _TRAIN_SHOP_BOND_NAMES:
                if bname in ms_syns and _is_syn_entry_active(ms_syns[bname], min_bp):
                    return True
        ms_fields = getattr(ms, "field_units", ()) or ()
        if ms_fields:
            ms_roles: set[str] = set()
            ms_emblem_count = 0
            for u in ms_fields:
                rn = _resolve(getattr(u, "role_name", ""))
                if rn in members:
                    ms_roles.add(rn)
                for eq in (getattr(u, "equipments", ()) or ()) + (getattr(u, "emblems", ()) or ()):
                    if str(eq or "").strip() in _TRAIN_SHOP_EMBLEM_NAMES:
                        ms_emblem_count += 1
            if len(ms_roles) + ms_emblem_count >= min_bp:
                return True

    # 3. 检查 BoardLedger 当前场上槽位（含临时赋能羁绊与佩戴星徽）
    if board_ledger is not None:
        bl_roles: set[str] = set()
        emblem_bonus = 0
        emp_roles: set[str] = set()
        if hasattr(board_ledger, "get_temporary_bond_roles"):
            for bname in _TRAIN_SHOP_BOND_NAMES:
                try:
                    emp_roles.update(_resolve(r) for r in board_ledger.get_temporary_bond_roles(bname))
                except Exception:
                    pass
        for f in getattr(board_ledger, "field_slots", ()) or ():
            if not getattr(f, "is_occupied", False) or getattr(f, "is_placeholder", False):
                continue
            rn = _resolve(getattr(f, "role_name", ""))
            if not rn:
                continue
            has_bond = rn in members or rn in emp_roles
            if not has_bond and policy_engine is not None and hasattr(policy_engine, "_get_effective_role_bonds"):
                try:
                    eb = policy_engine._get_effective_role_bonds(rn, raw_input=getattr(f, "role_name", ""))
                    has_bond = any(b in _TRAIN_SHOP_BOND_NAMES for b in eb)
                except Exception:
                    pass
            if has_bond:
                bl_roles.add(rn)
            for eq in getattr(f, "equipped_items", ()) or ():
                if str(eq or "").strip() in _TRAIN_SHOP_EMBLEM_NAMES:
                    emblem_bonus += 1
        if len(bl_roles) + emblem_bonus >= min_bp:
            return True

    # 4. 兜底检查当前帧 slot_front 实时检测框
    if ctx is not None:
        from core.settings import extract_slot_role_name

        ctx_roles: set[str] = set()
        for d in getattr(ctx, "detections", ()) or ():
            if isinstance(d, dict) and d.get("class_name") == "slot_front" and not d.get("is_empty", False):
                rn = _resolve(extract_slot_role_name(d))
                if rn in members:
                    ctx_roles.add(rn)
        if len(ctx_roles) >= min_bp:
            return True

    return False
_DEFAULT_TRAIN_KEYWORDS: Tuple[str, ...] = (
    "星穹列车",
    "列车",
    "瓦尔特",
    "三月七",
    "星期日",
    "姬子启行",
    "姬子",
    "丹恒",
    "帕姆",
    "启行",
    "开拓",
)


def extract_dynamic_price_from_ocr(
    ocr_text: str,
    price_keywords: Optional[Sequence[str]] = None,
) -> Optional[int]:
    """当列车商店商品价格不定时，尝试从当前商品卡 OCR 文本中动态解析价格数字。"""
    txt = str(ocr_text or "").strip()
    if not txt:
        return None
    kws = [re.escape(str(k).strip()) for k in (price_keywords or _DEFAULT_PRICE_KEYWORDS) if str(k).strip()]
    if kws:
        pat = rf"(?:{'|'.join(kws)})\s*[:：]?\s*(\d{{1,2}})|(\d{{1,2}})\s*(?:{'|'.join(kws)})"
        m_ctx = re.search(pat, txt)
        if m_ctx:
            val = int(m_ctx.group(1) or m_ctx.group(2))
            if 1 <= val <= 30:
                return val
    nums = [int(n) for n in _RE_INT.findall(txt) if 1 <= int(n) <= 20]
    if len(nums) == 1:
        return nums[0]
    return None


def read_trailblaze_power(ctx: PerceptionContext) -> Optional[int]:
    """通过 slot_special_shop OCR 读取列车商店专属货币（开拓力）数值。"""
    dets = getattr(ctx, "detections", []) or []
    special_slots = [d for d in dets if d.get("class_name") == "slot_special_shop"]
    if special_slots:
        _extract_slot_ocr_if_needed(special_slots, ctx)
        for s in special_slots:
            txt = extract_detection_ocr_text(s, ctx) or _get_card_ocr_text(s, ctx)
            m = _RE_INT.search(str(txt or ""))
            if m:
                try:
                    return int(m.group(0))
                except ValueError:
                    pass
            val = s.get("currency") if "currency" in s else s.get("value")
            if val is not None:
                try:
                    return int(val)
                except (TypeError, ValueError):
                    pass
    extra = getattr(ctx, "extra_info", None) or {}
    if extra.get("trailblaze_power") is not None:
        try:
            return int(extra["trailblaze_power"])
        except (TypeError, ValueError):
            pass
    return None


class TrainShopHandler:
    """列车商店插件：4~5 个 slot_shop，按开拓力预算与配置权重购卡，买不起/空库安全退出。"""

    name = "train_shop"
    priority = 30

    def match(self, modal_ctx: SpecialModalContext) -> Optional[Dict[str, Any]]:
        # 列车商店仅当对应羁绊（开拓银轨）已在场上激活时才检查与触发
        node = modal_ctx.node
        if not is_train_shop_bond_active(
            ctx=modal_ctx.ctx,
            board_ledger=getattr(node, "board_ledger", None),
            policy_engine=getattr(node, "policy_engine", None),
        ):
            return None
        if not (4 <= len(modal_ctx.shop_cards) <= 5):
            return None
        train_cfg = modal_ctx.special_cfg.get("train_shop") or {}
        kw_section = modal_ctx.ui_keywords.get("train_shop") or {}
        train_kws = list(
            train_cfg.get("trigger_keywords")
            or kw_section.get("trigger_keywords")
            or _DEFAULT_TRAIN_KEYWORDS
        )
        train_titles = list((train_cfg.get("by_title") or {}).keys())
        train_hit = any(
            fuzzy_match_score(kw, modal_ctx.all_card_text) >= 0.65 for kw in train_kws if kw
        ) or any(
            fuzzy_match_score(t, modal_ctx.all_card_text) >= 0.65 for t in train_titles if t
        )
        return train_cfg if train_hit else None

    def execute(
        self,
        modal_ctx: SpecialModalContext,
        matched: Dict[str, Any],
        executor: ActionExecutor,
    ) -> ActionResult:
        ctx = modal_ctx.ctx
        train_cfg = matched or {}
        power = read_trailblaze_power(ctx)

        raw_by_title = dict(train_cfg.get("by_title") or {})
        ov_train_weights = modal_ctx.special_prefs.get("train_shop_item_weights")
        if isinstance(ov_train_weights, dict):
            for k, v in ov_train_weights.items():
                tk = str(k or "").strip()
                if not tk:
                    continue
                if tk in raw_by_title and isinstance(raw_by_title[tk], dict):
                    merged_meta = dict(raw_by_title[tk])
                    if isinstance(v, dict):
                        merged_meta.update(v)
                    else:
                        try:
                            merged_meta["weight"] = float(v)
                        except (TypeError, ValueError):
                            pass
                    raw_by_title[tk] = merged_meta
                elif isinstance(v, dict):
                    raw_by_title[tk] = dict(v)
                else:
                    try:
                        raw_by_title[tk] = {"weight": float(v), "price": 1}
                    except (TypeError, ValueError):
                        pass
        by_title = raw_by_title

        if power is None or power <= 0 or not by_title:
            click_safe_exit(executor, ctx)
            return ActionResult(
                success=True,
                action_type="special_train_shop_exit",
                message=f"列车商店开拓力不足或商品表为空(power={power}, db_count={len(by_title)})，点击安全空位退出",
            )

        price_kws = (modal_ctx.ui_keywords.get("train_shop") or {}).get("price_keywords") or _DEFAULT_PRICE_KEYWORDS
        winner_holder: Dict[str, Any] = {}

        def _budget_reader(_c: PerceptionContext) -> BudgetSnapshot:
            return BudgetSnapshot(gold=int(power), metadata={"power": int(power)})

        def _scanner(_c: PerceptionContext) -> Sequence[Dict[str, Any]]:
            affordable: List[Dict[str, Any]] = []
            for idx, (card, ocr_txt) in enumerate(modal_ctx.cards_with_ocr):
                clean = "".join(ocr_txt.split())
                if not clean:
                    continue
                matched_title = None
                matched_meta = None
                best_sim = 0.0
                for title, meta in by_title.items():
                    aliases = [title] + list((meta.get("aliases") or []) if isinstance(meta, dict) else [])
                    sim = max((fuzzy_match_score(str(a), clean) for a in aliases if str(a).strip()), default=0.0)
                    if sim >= 0.62 and sim > best_sim:
                        best_sim = sim
                        matched_title = title
                        matched_meta = meta if isinstance(meta, dict) else {"weight": float(meta), "price": 0}
                if matched_title is None or matched_meta is None:
                    continue
                cfg_price = int(matched_meta.get("price", 0) or 0)
                ocr_price = extract_dynamic_price_from_ocr(ocr_txt, price_keywords=price_kws)
                effective_price = ocr_price if ocr_price is not None else (cfg_price if cfg_price > 0 else None)
                weight = float(matched_meta.get("weight", 0.0) or 0.0)
                if effective_price is None or effective_price <= power:
                    affordable.append({
                        "card": card,
                        "title": matched_title,
                        "price": effective_price if effective_price is not None else 0,
                        "weight": weight,
                        "match_sim": round(best_sim, 3),
                        "idx": idx,
                        "x": det_center(card)[0],
                    })
            return affordable

        def _planner(
            _budget: BudgetSnapshot,
            candidates: Sequence[Dict[str, Any]],
            _c: PerceptionContext,
        ) -> Optional[Dict[str, Any]]:
            if not candidates:
                return {"stop": True, "reason": "no_affordable_items"}
            ranked = sorted(
                candidates,
                key=lambda x: (x["weight"], x["price"], -x["x"]),
                reverse=True,
            )
            winner = ranked[0]
            winner_holder["winner"] = winner
            return {
                "action_type": "buy_train_item",
                "target": winner["card"],
                "cost": int(winner["price"]),
                "continue_loop": False,
                "reason": winner["title"],
            }

        def _runner(plan: Dict[str, Any], cur_ctx: PerceptionContext, exe: ActionExecutor) -> bool:
            return bool(click_target(exe, plan.get("target"), ctx=cur_ctx))

        flow = BudgetPurchaseLoopFlow(
            budget_reader=_budget_reader,
            scanner=_scanner,
            planner=_planner,
            action_runner=_runner,
            max_iterations=1,
            stop_on_insufficient_budget=True,
            idle_action_type="special_train_shop_exit",
            done_action_type="special_train_shop_bought",
            failed_action_type="special_train_shop_click_failed",
        )
        res = flow.run_detailed(ctx, executor)
        if not res.success:
            winner = winner_holder.get("winner") or {}
            return ActionResult(
                success=False,
                action_type="special_train_shop_click_failed",
                message=f"列车商店商品【{winner.get('title', '未知商品')}】点击失败",
            )
        if res.purchases_count <= 0:
            click_safe_exit(executor, ctx)
            return ActionResult(
                success=True,
                action_type="special_train_shop_exit",
                message=f"列车商店当前开拓力({power})无法购买任何可识别商品，点击安全空位退出",
            )
        winner = winner_holder["winner"]
        return ActionResult(
            success=True,
            action_type="special_train_shop_bought",
            message=f"列车商店购买【{winner['title']}】(开拓力={power}, 定价={winner['price']}, 权重={winner['weight']})",
        )


__all__ = [
    "TrainShopHandler",
    "extract_dynamic_price_from_ocr",
    "is_train_shop_bond_active",
    "read_trailblaze_power",
]
