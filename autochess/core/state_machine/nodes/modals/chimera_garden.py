# -*- coding: utf-8 -*-
"""
core/state_machine/nodes/modals/chimera_garden.py - 奇兽花园（奇美拉花园）弹窗插件

全声明式配置驱动（读取 data/chimera_garden_weights.json 与 data/ui_keywords.yaml）：
- 实机 14 只奇美拉 + 「打工赚金币 / 奇美拉投影仪」权重已全量录入，仅保留 TODO_ 前缀过滤兜底；
- 支持「奇兽花园 / 选择奇美拉 / 奇美拉」与全部已录入奇美拉/打工选项名联合识别；
- 支持 `prototype_role` + `prototype_on_field_bonus`（原型角色在场额外协同加权）；
- 支持 `avoid_from_stage` + `avoid_score`（例如画饼王 1-7 及以后禁选）；
- 支持 `swap_hp_gold_rule`（例如严酷恶魔高金币禁选、低血量远低于金币时保命加权或开局特判）；
- 支持阶段权重 `stage_weights` 与「确认选择」btn_battle 点击及已选奇美拉登记；
- 支持低优先兜底项（如 `fallback_only: true` 的「奇美拉投影仪」）：权重显著低于常规奇美拉，
  仅当界面无更优奇美拉或其余候选全为避雷项时兜底选择，常规情况下绝不盖过正常奇美拉。
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Set, Tuple

from core.infra.action import ActionExecutor
from core.state_machine.base import ActionResult
from core.state_machine.context import PerceptionContext
from core.state_machine.flows import PickTopKAndConfirmFlow
from core.state_machine.nodes.modals.base import (
    SpecialModalContext,
    clean_option_text,
    det_center,
    find_modal_confirm_button,
)
from core.state_machine.subtasks import click_target, extract_detection_ocr_text

_DEFAULT_TODO_PREFIX = "TODO_"
_DEFAULT_TRIGGER_KWS = ("奇兽花园", "选择奇美拉", "奇美拉", "奇美拉花园")
_STRICT_MODAL_TRIGGERS = ("选择奇美拉", "奇美拉花园", "奇美拉")
_DEFAULT_CONFIRM_KWS = ("确认选择",)
_STAGE_RE = re.compile(r"(\d+)\s*[-－—_]\s*(\d+)")


def _is_normal_hero_shop_without_confirm(
    ctx: Optional[PerceptionContext],
    ui_keywords: Optional[Dict[str, Any]] = None,
    shop_cards: Optional[List[Dict[str, Any]]] = None,
) -> bool:
    """判定当前是否为常规金币角色商店（无「确认选择」按钮），严禁因角色卡含「奇兽花园」羁绊字样误劫持正常商店。"""
    if ctx is None:
        return False
    try:
        from core.state_machine.nodes.modals.train_shop import is_regular_hero_shop_with_hud

        if is_regular_hero_shop_with_hud(
            ctx,
            extra=getattr(ctx, "extra_info", None),
            shop_cards=shop_cards,
        ):
            return True
    except Exception:
        pass

    dets = getattr(ctx, "detections", None) or []
    has_refresh = any(isinstance(d, dict) and d.get("class_name") == "btn_refresh" for d in dets)
    has_buy_exp = any(isinstance(d, dict) and d.get("class_name") == "btn_buy_exp" for d in dets)
    if has_refresh and has_buy_exp and find_confirm_selection_btn(ctx, ui_keywords=ui_keywords) is None:
        return True
    return False


def _parse_stage_tuple(stage_str: str) -> Optional[Tuple[int, int]]:
    m = _STAGE_RE.search(str(stage_str or ""))
    if not m:
        return None
    try:
        return int(m.group(1)), int(m.group(2))
    except (TypeError, ValueError):
        return None


def _collect_field_hero_names(ctx: PerceptionContext, match_state: Optional[Any]) -> Set[str]:
    """收集当前己方在场/已知阵容角色名称，用于奇美拉原型角色协同加权。"""
    names: Set[str] = set()
    dets = getattr(ctx, "detections", None) or []
    for det in dets:
        if not isinstance(det, dict):
            continue
        cls = str(det.get("class_name") or "")
        if cls in ("slot_front", "slot_back", "slot_field", "slot_hero"):
            nm = str(det.get("character_name") or det.get("role_name") or det.get("name") or "").strip()
            if nm:
                names.add(nm)
    if match_state is not None:
        for attr in ("field_heroes", "board_heroes", "active_heroes", "current_heroes"):
            val = getattr(match_state, attr, None)
            if isinstance(val, (list, tuple, set)):
                for item in val:
                    s = str(item or "").strip()
                    if s:
                        names.add(s)
            elif isinstance(val, dict):
                for k, v in val.items():
                    if k and (v is None or bool(v)):
                        names.add(str(k).strip())
        # 兼容从 last_board_roles / protagonist 等字段读取
        for attr in ("protagonist_role", "selected_protagonist"):
            v = str(getattr(match_state, attr, "") or "").strip()
            if v:
                names.add(v)
    return names


def _resolve_hp_gold(
    ctx: PerceptionContext,
    match_state: Optional[Any],
) -> Tuple[Optional[int], Optional[int]]:
    hp: Optional[int] = None
    gold: Optional[int] = None
    for src in (match_state, ctx):
        if src is None:
            continue
        if hp is None:
            for attr in ("hp", "current_hp", "player_hp"):
                raw = getattr(src, attr, None)
                if raw is not None:
                    try:
                        hp = int(raw)
                        break
                    except (TypeError, ValueError):
                        pass
        if gold is None:
            for attr in ("gold", "current_gold"):
                raw = getattr(src, attr, None)
                if raw is not None:
                    try:
                        gold = int(raw)
                        break
                    except (TypeError, ValueError):
                        pass
    return hp, gold


def score_chimera_candidate(
    cname: str,
    chimera_cfg: Dict[str, Any],
    *,
    stage_str: str = "",
    hp: Optional[int] = None,
    gold: Optional[int] = None,
    field_heroes: Optional[Set[str]] = None,
    ov_weights: Optional[Dict[str, Any]] = None,
) -> float:
    """按声明式配置对单个奇美拉/打工选项进行动态打分。"""
    ov_map = ov_weights if isinstance(ov_weights, dict) else {}
    if cname in ov_map:
        try:
            return float(ov_map[cname])
        except (TypeError, ValueError):
            pass

    by_name = chimera_cfg.get("by_name") if isinstance(chimera_cfg.get("by_name"), dict) else {}
    default_w = float(chimera_cfg.get("default_weight", 60.0) or 60.0)
    entry = by_name.get(cname)
    if isinstance(entry, (int, float)):
        return float(entry)
    if not isinstance(entry, dict):
        return default_w

    cur_stage = _parse_stage_tuple(stage_str)

    # 1. 硬性阶段避雷规则（如 avoid_from_stage: "1-7"）
    avoid_from = _parse_stage_tuple(str(entry.get("avoid_from_stage") or ""))
    if cur_stage is not None and avoid_from is not None and cur_stage >= avoid_from:
        return float(entry.get("avoid_score", 5.0))

    # 2. 血量/金币交换特判规则（如 swap_hp_gold_rule）
    swap_rule = entry.get("swap_hp_gold_rule")
    if isinstance(swap_rule, dict):
        avoid_gold_gte = swap_rule.get("avoid_when_gold_gte")
        rescue_max_hp = swap_rule.get("low_hp_rescue_max_hp")
        rescue_min_gap = swap_rule.get("low_hp_rescue_min_gold_gap", 15)
        opening_max_stage = _parse_stage_tuple(str(swap_rule.get("opening_max_stage") or ""))
        opening_max_gold = swap_rule.get("opening_max_gold")

        # 2a. 血量明显低于金币（保命救援优先级高于普通高金禁选）
        if (
            hp is not None
            and gold is not None
            and rescue_max_hp is not None
            and hp <= int(rescue_max_hp)
            and (gold - hp) >= int(rescue_min_gap)
        ):
            return float(swap_rule.get("low_hp_rescue_score", 85.0))

        # 2b. 金币过多时禁止交换（避免把高经济换崩）
        if gold is not None and avoid_gold_gte is not None and gold >= int(avoid_gold_gte):
            return float(swap_rule.get("avoid_score", 5.0))

        # 2c. 开局早期且金币较少时可考虑用高血量换大量启动资金
        if (
            cur_stage is not None
            and opening_max_stage is not None
            and cur_stage <= opening_max_stage
            and (gold is None or opening_max_gold is None or gold <= int(opening_max_gold))
        ):
            return float(swap_rule.get("opening_score", 78.0))

    # 3. 常规基础分 + 阶段分
    score = float(entry.get("weight", default_w) or default_w)
    stage_map = entry.get("stage_weights")
    if isinstance(stage_map, dict) and stage_str:
        if stage_str in stage_map:
            score = float(stage_map[stage_str])
        else:
            plane_prefix = stage_str.split("-")[0] + "-" if "-" in stage_str else stage_str
            if plane_prefix in stage_map:
                score = float(stage_map[plane_prefix])
            else:
                plane_num = stage_str.split("-")[0]
                if plane_num in stage_map:
                    score = float(stage_map[plane_num])

    # 4. 原型角色在场协同加权
    proto_role = str(entry.get("prototype_role") or "").strip()
    if proto_role and field_heroes:
        proto_bonus = float(entry.get("prototype_on_field_bonus", 20.0) or 0.0)
        if proto_bonus != 0.0 and any(proto_role in h or h in proto_role for h in field_heroes if h):
            score += proto_bonus

    # 5. 低优先兜底项封顶：`fallback_only`（如「奇美拉投影仪」）即便被配置了阶段/原型加成，
    #    也绝不允许盖过常规奇美拉；仅当其分数高于纯避雷项时才作为最后兜底被选中。
    if bool(entry.get("fallback_only")):
        cap = float(chimera_cfg.get("fallback_only_score_cap", 15.0) or 15.0)
        score = min(score, cap)

    return round(score, 2)


def find_confirm_selection_btn(
    ctx: PerceptionContext,
    ui_keywords: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """优先寻找 OCR 文本含「确认选择」的 btn_battle/btn_confirm，找不到再回退通用弹窗确认键。"""
    ch_kw = (ui_keywords or {}).get("chimera_garden") or {}
    confirm_kws = [
        str(k).strip()
        for k in (ch_kw.get("confirm_button_keywords") or _DEFAULT_CONFIRM_KWS)
        if str(k).strip()
    ]
    dets = getattr(ctx, "detections", []) or []
    exclude_kws = tuple((ui_keywords or {}).get("bg_battle_exclude_keywords") or ()) + (
        "出战",
        "主角选择",
        "选择主角",
        "返回备战界面",
        "行动中",
    )
    for det in dets:
        if det.get("class_name") not in ("btn_battle", "btn_confirm"):
            continue
        txt = "".join(str(extract_detection_ocr_text(det, ctx) or "").split())
        if any(ex in txt for ex in exclude_kws if ex):
            continue
        if any(kw in txt for kw in confirm_kws):
            return det
    return find_modal_confirm_button(ctx)


def match_chimera_garden_cards(
    cards_with_ocr: List[Tuple[Dict[str, Any], str]],
    chimera_cfg: Dict[str, Any],
    full_ocr_text: str,
    ui_keywords: Optional[Dict[str, Any]] = None,
    *,
    has_confirm_btn: Optional[bool] = None,
) -> List[Tuple[Dict[str, Any], str]]:
    """匹配奇兽花园（奇美拉花园）子状态：自动跳过 TODO_ 占位项，并融合触发词与奇美拉名称表。"""
    ch_kw = (ui_keywords or {}).get("chimera_garden") or {}
    todo_prefix = str(ch_kw.get("todo_prefix") or _DEFAULT_TODO_PREFIX)
    by_name = chimera_cfg.get("by_name") if isinstance(chimera_cfg.get("by_name"), dict) else {}
    raw_triggers = list(chimera_cfg.get("trigger_keywords") or ()) + list(ch_kw.get("trigger_keywords") or ())
    if not raw_triggers:
        raw_triggers = list(_DEFAULT_TRIGGER_KWS)
    trigger_kws: List[str] = []
    seen_tk: Set[str] = set()
    for tk in raw_triggers:
        s = str(tk or "").strip()
        if s and s not in seen_tk:
            seen_tk.add(s)
            trigger_kws.append(s)

    kw_pairs: List[Tuple[str, str]] = []
    for cname, entry in by_name.items():
        cn = str(cname or "").strip()
        if not cn or cn.startswith(todo_prefix):
            continue
        kw_pairs.append((cn, cn))
        if isinstance(entry, dict):
            for alias in entry.get("aliases") or ():
                al = str(alias or "").strip()
                if al and not al.startswith(todo_prefix):
                    kw_pairs.append((al, cn))

    clean_full = "".join(str(full_ocr_text or "").split())
    clean_cards_joined = "".join("".join(str(t or "").split()) for _, t in cards_with_ocr)
    trigger_hit = any(tk in clean_full for tk in trigger_kws)
    strict_trigger_hit = any(
        tk in clean_full or tk in clean_cards_joined for tk in _STRICT_MODAL_TRIGGERS
    )
    allow_zero_name_fallback = strict_trigger_hit or (trigger_hit and has_confirm_btn is True)

    def _fallback_name(raw_text: str, ordinal: int) -> str:
        """兜底选项名：仅保留卡内语义串，去掉评分碎片，绝不复用背景羁绊栏长串。"""
        cleaned = clean_option_text(raw_text)[:16]
        return cleaned or f"option_{ordinal + 1}"

    if not kw_pairs:
        if cards_with_ocr and allow_zero_name_fallback:
            ordered = sorted(cards_with_ocr, key=lambda pair: det_center(pair[0])[0])
            return [(c, _fallback_name(t, i)) for i, (c, t) in enumerate(ordered)]
        return []

    kw_pairs.sort(key=lambda pair: len(pair[0]), reverse=True)
    matched: List[Tuple[Dict[str, Any], str]] = []
    seen_cards: Set[int] = set()
    for idx, (card, txt) in enumerate(cards_with_ocr):
        clean_txt = clean_option_text(txt)
        if not clean_txt:
            continue
        for kw, canonical in kw_pairs:
            if kw in clean_txt and idx not in seen_cards:
                matched.append((card, canonical))
                seen_cards.add(idx)
                break

    if len(matched) >= 2:
        return matched
    if len(matched) == 1 and trigger_hit:
        return matched
    # 零奇美拉名兜底必须具备明确弹窗强词（选择奇美拉/奇美拉花园）或弹窗「确认选择」按钮，
    # 杜绝常规商店中角色羁绊栏出现「奇兽花园」字样时误判为奇美拉弹窗
    if not matched and cards_with_ocr and allow_zero_name_fallback:
        ordered = sorted(cards_with_ocr, key=lambda pair: det_center(pair[0])[0])
        return [(c, _fallback_name(t, i)) for i, (c, t) in enumerate(ordered)]
    return []


class ChimeraGardenHandler:
    """奇兽花园（奇美拉花园）弹窗插件：声明式原型加成、阶段避雷、血金交换与「确认选择」btn_battle。"""

    name = "chimera_garden"
    priority = 50

    def match(self, modal_ctx: SpecialModalContext) -> Optional[List[Tuple[Dict[str, Any], str]]]:
        if _is_normal_hero_shop_without_confirm(
            modal_ctx.ctx,
            ui_keywords=modal_ctx.ui_keywords,
            shop_cards=modal_ctx.shop_cards,
        ):
            return None
        has_confirm = find_confirm_selection_btn(
            modal_ctx.ctx,
            ui_keywords=modal_ctx.ui_keywords,
        ) is not None
        matched = match_chimera_garden_cards(
            modal_ctx.cards_with_ocr,
            modal_ctx.chimera_cfg,
            modal_ctx.full_ocr_text,
            ui_keywords=modal_ctx.ui_keywords,
            has_confirm_btn=has_confirm,
        )
        return matched if matched else None

    def execute(
        self,
        modal_ctx: SpecialModalContext,
        matched: List[Tuple[Dict[str, Any], str]],
        executor: ActionExecutor,
    ) -> ActionResult:
        ctx = modal_ctx.ctx
        chimera_cfg = modal_ctx.chimera_cfg or {}
        ov_weights = (
            modal_ctx.special_prefs.get("chimera_weights")
            if isinstance(modal_ctx.special_prefs.get("chimera_weights"), dict)
            else {}
        )

        match_state = None
        stage_str = ""
        try:
            from core.state_machine.match_state import GLOBAL_MATCH_STATE

            match_state = GLOBAL_MATCH_STATE
            stage_str = str(getattr(GLOBAL_MATCH_STATE, "stage", "") or "").strip()
        except Exception:
            stage_str = ""
        if not stage_str:
            stage_str = str(getattr(ctx, "stage_code", "") or "").strip()

        hp, gold = _resolve_hp_gold(ctx, match_state)
        field_heroes = _collect_field_hero_names(ctx, match_state)

        def _score_chimera(cname: str) -> float:
            return score_chimera_candidate(
                cname,
                chimera_cfg,
                stage_str=stage_str,
                hp=hp,
                gold=gold,
                field_heroes=field_heroes,
                ov_weights=ov_weights,
            )

        ranked = sorted(
            matched,
            key=lambda pair: (_score_chimera(pair[1]), -det_center(pair[0])[0]),
            reverse=True,
        )
        winner_card, winner_name = ranked[0]
        winner_score = _score_chimera(winner_name)

        confirm_btn = find_confirm_selection_btn(ctx, ui_keywords=modal_ctx.ui_keywords)
        if confirm_btn is None:
            if not click_target(executor, winner_card, ctx=ctx):
                return ActionResult(
                    success=False,
                    action_type="special_chimera_click_failed",
                    message=f"奇美拉花园点击【{winner_name}】失败",
                )
            return ActionResult(
                success=False,
                action_type="special_chimera_confirm_missing",
                message=f"奇美拉花园已选定【{winner_name}】，但未找到 OCR 为「确认选择」的 btn_battle",
            )

        name_by_id = {id(card): cname for card, cname in matched}
        flow = PickTopKAndConfirmFlow(
            scanner=lambda _c: [card for card, _ in matched],
            scorer=lambda card, _c: _score_chimera(name_by_id.get(id(card), "")),
            top_k=1,
            confirm_locator=lambda _c: confirm_btn,
            click_delay_s=0.15,
            dedup_same_button=False,
            picked_action_type="special_chimera_garden_picked",
            failed_action_type="special_chimera_click_failed",
        )
        res = flow.run_detailed(ctx, executor)
        if not res.success:
            return ActionResult(
                success=False,
                action_type="special_chimera_confirm_failed",
                message=f"奇美拉花园点击或「确认选择」失败（目标=【{winner_name}】）",
            )

        picked_name = (
            name_by_id.get(id(res.selected_candidates[0]), winner_name)
            if getattr(res, "selected_candidates", None)
            else winner_name
        )
        try:
            if match_state is not None:
                match_state.add_selected_chimera(picked_name)
        except Exception:
            pass

        return ActionResult(
            success=True,
            action_type="special_chimera_garden_picked",
            message=(
                f"奇美拉花园已选定【{picked_name}】"
                f"(节点={stage_str or '未知'}, 评分={winner_score:.1f}) 并点击「确认选择」"
            ),
        )


__all__ = [
    "ChimeraGardenHandler",
    "find_confirm_selection_btn",
    "match_chimera_garden_cards",
    "score_chimera_candidate",
]
