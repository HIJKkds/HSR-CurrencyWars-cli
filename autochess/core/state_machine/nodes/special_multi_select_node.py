# -*- coding: utf-8 -*-
"""
core/state_machine/nodes/special_multi_select_node.py - 特殊多选状态节点兼容门面 (StateID.SPECIAL_MULTI_SELECT)

内部子状态已插件化拆分至 `core/state_machine/nodes/modals/`，本文件保留
`SpecialMultiSelectStateNode`、`find_modal_confirm_button` 及所有既有方法签名 100% 向后兼容。
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from core.decision.board_ledger import BoardLedger
from core.decision.currency_war_policy import CurrencyWarPolicyEngine
from core.decision.equipment_engine import EquipmentManager
from core.infra.action import ActionExecutor
from core.state_machine.base import ActionResult, BaseStateNode, StateID
from core.state_machine.context import PerceptionContext
from core.state_machine.nodes.modals import (
    ChimeraGardenHandler,
    resolve_card_option_text,
    DanhengBondSelectHandler,
    DreamweaveHandler,
    GalaxyRangerHandler,
    SpecialModalContext,
    SpecialModalHandler,
    SpecialModalRegistry,
    TrainShopHandler,
    build_default_modal_registry,
    click_safe_exit as _click_safe_exit_impl,
    collect_dreamweave_roles_and_weights as _collect_dreamweave_impl,
    det_center as _det_center,
    extract_dynamic_price_from_ocr as _extract_dynamic_price_from_ocr,
    extract_equipment_from_ocr as _extract_equipment_impl,
    extract_role_from_ocr as _extract_role_impl,
    find_confirm_selection_btn as _find_confirm_selection_btn_impl,
    find_modal_confirm_button,
    fuzzy_match_score as _fuzzy_match_score,
    get_special_modal_ui_keywords,
    load_modal_config,
    match_chimera_garden_cards as _match_chimera_impl,
    match_danheng_bond_cards as _match_danheng_impl,
    read_trailblaze_power as _read_trailblaze_power_impl,
    resolve_role_name as _resolve_role_name_impl,
    save_unknown_modal_sample as _save_unknown_modal_sample_impl,
    score_equipment_option as _score_equipment_impl,
)
from core.state_machine.nodes.shared_helpers import (
    _extract_slot_ocr_if_needed,
    _get_card_ocr_text,
    _get_ocr_engine,
)
from core.state_machine.nodes.modals.unknown_modal import pick_leftmost_special_card

logger = logging.getLogger("StateNodes.SpecialMultiSelect")


class SpecialMultiSelectStateNode(BaseStateNode):
    """状态 4B：特殊多选弹窗节点 (StateID.SPECIAL_MULTI_SELECT) — 插件注册表调度门面"""

    state_id = StateID.SPECIAL_MULTI_SELECT

    def __init__(
        self,
        policy_engine: Optional[CurrencyWarPolicyEngine] = None,
        board_ledger: Optional[BoardLedger] = None,
        equipment_mgr: Optional[EquipmentManager] = None,
        special_db_path: Optional[Path] = None,
        dreamweave_db_path: Optional[Path] = None,
        chimera_db_path: Optional[Path] = None,
        modal_registry: Optional[SpecialModalRegistry] = None,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.policy_engine = policy_engine or CurrencyWarPolicyEngine()
        self.board_ledger = board_ledger or BoardLedger()
        self.equipment_mgr = equipment_mgr or EquipmentManager()
        self._special_db_path: Optional[Path] = Path(special_db_path) if special_db_path else None
        self._dreamweave_db_path: Optional[Path] = Path(dreamweave_db_path) if dreamweave_db_path else None
        self._chimera_db_path: Optional[Path] = Path(chimera_db_path) if chimera_db_path else None
        self._last_badcase_save_ts: float = 0.0
        self.modal_registry: SpecialModalRegistry = modal_registry or build_default_modal_registry()

    def register_modal_handler(self, handler: SpecialModalHandler) -> None:
        """动态注册自定义特殊多选弹窗插件"""
        self.modal_registry.register(handler)

    def _save_unknown_modal_sample(
        self, ctx: PerceptionContext, cards_with_ocr: List[Tuple[Dict[str, Any], str]]
    ) -> None:
        _save_unknown_modal_sample_impl(self, ctx, cards_with_ocr)

    def _load_json_safe(self, path: Optional[Path], weight_key: str = "special_multi_select") -> Dict[str, Any]:
        return load_modal_config(path, weight_key)

    def _click_safe_exit(self, executor: ActionExecutor, ctx: PerceptionContext) -> bool:
        return _click_safe_exit_impl(executor, ctx)

    def _get_special_prefs(self) -> Dict[str, Any]:
        ov = getattr(self.policy_engine, "special_overrides", None) if self.policy_engine else None
        prefs = getattr(ov, "special_multi_select_preferences", None) if ov is not None else None
        return prefs if isinstance(prefs, dict) else {}

    def _collect_dreamweave_roles_and_weights(
        self, dw_cfg: Dict[str, Any]
    ) -> Tuple[Set[str], Dict[str, float], float]:
        return _collect_dreamweave_impl(
            dw_cfg,
            ui_keywords=get_special_modal_ui_keywords(),
            special_prefs=self._get_special_prefs(),
            policy_engine=self.policy_engine,
            board_ledger=self.board_ledger,
            equipment_mgr=self.equipment_mgr,
        )

    def _resolve_role_name(self, raw_name: str) -> str:
        return _resolve_role_name_impl(self.policy_engine, raw_name)

    def _extract_role_from_ocr(self, text: str, candidate_pool: Sequence[str]) -> Optional[str]:
        return _extract_role_impl(text, candidate_pool)

    def _extract_equipment_from_ocr(self, text: str, eq_overrides: Dict[str, Any]) -> Optional[str]:
        return _extract_equipment_impl(text, eq_overrides, equipment_mgr=self.equipment_mgr)

    def _read_trailblaze_power(self, ctx: PerceptionContext) -> Optional[int]:
        return _read_trailblaze_power_impl(ctx)

    def _score_equipment_option(self, std_name: str, eq_overrides: Dict[str, Any]) -> float:
        return _score_equipment_impl(
            std_name,
            eq_overrides,
            policy_engine=self.policy_engine,
            board_ledger=self.board_ledger,
            equipment_mgr=self.equipment_mgr,
        )

    @staticmethod
    def _extract_modal_header_ocr(
        shop_cards: List[Dict[str, Any]],
        ctx: PerceptionContext,
    ) -> str:
        """提取位于 slot_shop 卡片上方的弹窗标题栏文字（如「翡翠黑市」「列车商店」），防止标题不在卡框内导致误判。"""
        extra = getattr(ctx, "extra_info", None)
        if isinstance(extra, dict) and "_special_header_ocr" in extra:
            return str(extra.get("_special_header_ocr") or "")
        frame = getattr(ctx, "frame", None)
        if frame is None or getattr(frame, "size", 0) == 0 or not shop_cards:
            return ""
        boxes = [c.get("box") for c in shop_cards if isinstance(c.get("box"), (list, tuple)) and len(c["box"]) >= 4]
        if not boxes:
            return ""
        ocr_eng = (extra.get("ocr_engine") if isinstance(extra, dict) else None) or _get_ocr_engine()
        if not ocr_eng:
            return ""
        fh, fw = frame.shape[:2]
        min_x = min(int(round(float(b[0]))) for b in boxes)
        max_x = max(int(round(float(b[2]))) for b in boxes)
        min_y = min(int(round(float(b[1]))) for b in boxes)
        if min_y <= 16:
            return ""
        hx1 = max(0, min_x - 120)
        hx2 = min(fw, max_x + 120)
        hy1 = max(0, min_y - int(round(fh * 0.28)))
        hy2 = min(fh, max(hy1 + 1, min_y + 12))
        if hx2 <= hx1 or hy2 <= hy1:
            return ""
        header_txt = ""
        try:
            try:
                res = ocr_eng.recognize_roi(frame, box=[hx1, hy1, hx2, hy2], skip_detection=False)
            except TypeError:
                res = ocr_eng.recognize_roi(frame, box=[hx1, hy1, hx2, hy2])
            if isinstance(res, (tuple, list)) and res:
                header_txt = str(res[0] or "").strip()
            elif res:
                header_txt = str(res).strip()
        except Exception as exc:
            logger.debug("特殊多选弹窗标题栏 OCR 提取异常: %s", exc)
        if isinstance(extra, dict):
            extra["_special_header_ocr"] = header_txt
        return header_txt

    def _build_modal_context(
        self,
        ctx: PerceptionContext,
        cards_with_ocr: Optional[List[Tuple[Dict[str, Any], str]]] = None,
        modal_confirm_btn: Optional[Dict[str, Any]] = None,
    ) -> SpecialModalContext:
        dets = getattr(ctx, "detections", []) or []
        shop_cards = [d for d in dets if d.get("class_name") == "slot_shop"]
        if cards_with_ocr is None:
            _extract_slot_ocr_if_needed(shop_cards, ctx, force_full_det=True)
            cards_with_ocr = [
                (c, resolve_card_option_text(c, ctx) or _get_card_ocr_text(c, ctx)) for c in shop_cards
            ]
        header_ocr = self._extract_modal_header_ocr(shop_cards, ctx)
        all_card_text = "".join("".join(t.split()) for _, t in cards_with_ocr)
        full_ocr = (
            all_card_text
            + "".join(header_ocr.split())
            + "".join(str(getattr(ctx, "all_ocr_text", "") or "").split())
        )
        return SpecialModalContext(
            node=self,
            ctx=ctx,
            shop_cards=shop_cards,
            cards_with_ocr=cards_with_ocr,
            all_card_text=all_card_text,
            full_ocr_text=full_ocr,
            modal_confirm_btn=modal_confirm_btn if modal_confirm_btn is not None else find_modal_confirm_button(ctx),
            special_cfg=load_modal_config(self._special_db_path, "special_multi_select"),
            dreamweave_cfg=load_modal_config(self._dreamweave_db_path, "dreamweave"),
            chimera_cfg=load_modal_config(self._chimera_db_path, "chimera_garden"),
            ui_keywords=get_special_modal_ui_keywords(),
            special_prefs=self._get_special_prefs(),
        )

    def _step_train_shop(
        self,
        ctx: PerceptionContext,
        executor: ActionExecutor,
        cards_with_ocr: List[Tuple[Dict[str, Any], str]],
        train_cfg: Dict[str, Any],
    ) -> ActionResult:
        mctx = self._build_modal_context(ctx, cards_with_ocr=cards_with_ocr)
        return TrainShopHandler().execute(mctx, train_cfg, executor)

    def _step_dreamweave(
        self,
        ctx: PerceptionContext,
        executor: ActionExecutor,
        matched_cards: List[Tuple[Dict[str, Any], str]],
        weights_map: Dict[str, float],
        default_w: float,
        modal_confirm_btn: Optional[Dict[str, Any]],
    ) -> ActionResult:
        mctx = self._build_modal_context(ctx, cards_with_ocr=matched_cards, modal_confirm_btn=modal_confirm_btn)
        return DreamweaveHandler().execute(
            mctx,
            {"matched": matched_cards, "weights": weights_map, "default_w": default_w},
            executor,
        )

    def _step_galaxy_ranger(
        self,
        ctx: PerceptionContext,
        executor: ActionExecutor,
        matched_cards: List[Tuple[Dict[str, Any], str]],
        modal_confirm_btn: Dict[str, Any],
    ) -> ActionResult:
        mctx = self._build_modal_context(ctx, cards_with_ocr=matched_cards, modal_confirm_btn=modal_confirm_btn)
        return GalaxyRangerHandler().execute(mctx, matched_cards, executor)

    def _match_danheng_bond_cards(
        self,
        cards_with_ocr: List[Tuple[Dict[str, Any], str]],
        dh_cfg: Dict[str, Any],
    ) -> List[Tuple[Dict[str, Any], str]]:
        ui_kw = get_special_modal_ui_keywords()
        todo_prefix = str((ui_kw.get("danheng_bond_select") or {}).get("todo_prefix") or "TODO_")
        return _match_danheng_impl(cards_with_ocr, dh_cfg, todo_prefix=todo_prefix)

    def _step_danheng_bond_select(
        self,
        ctx: PerceptionContext,
        executor: ActionExecutor,
        matched_cards: List[Tuple[Dict[str, Any], str]],
        dh_cfg: Dict[str, Any],
        modal_confirm_btn: Optional[Dict[str, Any]],
    ) -> ActionResult:
        mctx = self._build_modal_context(ctx, cards_with_ocr=matched_cards, modal_confirm_btn=modal_confirm_btn)
        mctx.special_cfg["danheng_bond_select"] = dh_cfg
        return DanhengBondSelectHandler().execute(mctx, matched_cards, executor)

    @staticmethod
    def _find_confirm_selection_btn(ctx: PerceptionContext) -> Optional[Dict[str, Any]]:
        return _find_confirm_selection_btn_impl(ctx, ui_keywords=get_special_modal_ui_keywords())

    def _match_chimera_garden_cards(
        self,
        cards_with_ocr: List[Tuple[Dict[str, Any], str]],
        chimera_cfg: Dict[str, Any],
        full_ocr_text: str,
    ) -> List[Tuple[Dict[str, Any], str]]:
        return _match_chimera_impl(
            cards_with_ocr,
            chimera_cfg,
            full_ocr_text,
            ui_keywords=get_special_modal_ui_keywords(),
        )

    def _step_chimera_garden(
        self,
        ctx: PerceptionContext,
        executor: ActionExecutor,
        matched_cards: List[Tuple[Dict[str, Any], str]],
        chimera_cfg: Dict[str, Any],
    ) -> ActionResult:
        mctx = self._build_modal_context(ctx, cards_with_ocr=matched_cards)
        mctx.chimera_cfg = chimera_cfg
        return ChimeraGardenHandler().execute(mctx, matched_cards, executor)

    def step(self, ctx: PerceptionContext, executor: ActionExecutor) -> ActionResult:
        dets = getattr(ctx, "detections", []) or []
        shop_cards = [d for d in dets if d.get("class_name") == "slot_shop"]
        if not shop_cards:
            # 列车商店弹窗把卡面全部遮挡/漏检时，仍必须走弹窗专用关闭（ESC/右上角叉号），
            # 绝不能只点安全空位原地空转（实机 2026-12-02 日志即为此类死循环）。
            try:
                from core.state_machine.nodes.modals.train_shop import (
                    SHOP_SURFACE_TRAIN,
                    classify_shop_surface,
                    close_train_shop_popup,
                )

                if (
                    classify_shop_surface(
                        ctx,
                        extra=getattr(ctx, "extra_info", None),
                        shop_cards=[],
                        board_ledger=self.board_ledger,
                        policy_engine=self.policy_engine,
                    )
                    == SHOP_SURFACE_TRAIN
                ):
                    ok_exit, strategy = close_train_shop_popup(
                        executor,
                        ctx,
                        node=self,
                        board_ledger=self.board_ledger,
                        reason="列车商店无可识别卡面",
                    )
                    return ActionResult(
                        success=ok_exit,
                        action_type="special_train_shop_exit",
                        message=f"列车商店无 slot_shop 卡面，弹窗专用关闭[{strategy}]退出",
                    )
            except Exception:
                pass
            self._click_safe_exit(executor, ctx)
            return ActionResult(
                success=True,
                action_type="special_exit_empty",
                message="特殊多选未检出 slot_shop，点击安全空位退出",
            )

        modal_ctx = self._build_modal_context(ctx)
        res = self.modal_registry.dispatch(modal_ctx, executor)
        if res is not None:
            return res

        self._save_unknown_modal_sample(ctx, modal_ctx.cards_with_ocr)
        return pick_leftmost_special_card(modal_ctx, executor)


__all__ = [
    "SpecialMultiSelectStateNode",
    "SpecialModalContext",
    "SpecialModalHandler",
    "SpecialModalRegistry",
    "find_modal_confirm_button",
    "_fuzzy_match_score",
    "_extract_dynamic_price_from_ocr",
    "_det_center",
]
