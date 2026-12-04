from __future__ import annotations
from typing import Optional
from core.state_machine.nodes.modals.base import (SpecialModalContext, SpecialModalHandler, SpecialModalRegistry, clean_option_text, click_safe_exit, det_center, extract_card_internal_text, extract_equipment_from_ocr, extract_role_from_ocr, find_modal_confirm_button, fuzzy_match_score, get_special_modal_ui_keywords, load_modal_config, resolve_card_option_text, resolve_role_name, score_equipment_option,)
from core.state_machine.nodes.modals.chimera_garden import (ChimeraGardenHandler, find_confirm_selection_btn, match_chimera_garden_cards,)
from core.state_machine.nodes.modals.danheng_bond_select import (DanhengBondSelectHandler, match_danheng_bond_cards, resolve_present_twin_targets,)
from core.state_machine.nodes.modals.dreamweave import (DreamweaveHandler, collect_dreamweave_roles_and_weights,)
from core.state_machine.nodes.modals.equipment_choice import EquipmentChoiceHandler
from core.state_machine.nodes.modals.galaxy_ranger import GalaxyRangerHandler
from core.state_machine.nodes.modals.train_shop import (SHOP_SURFACE_REGULAR, SHOP_SURFACE_TRAIN, SHOP_SURFACE_UNKNOWN, TrainShopHandler, classify_shop_surface, close_train_shop_popup, extract_dynamic_price_from_ocr, find_train_shop_close_button, is_train_shop_bond_active, read_trailblaze_power, reset_train_shop_close_streak,)
from core.state_machine.nodes.modals.unknown_modal import (ForceExitHandler, IgnoredPanelHandler, UnknownModalHandler, save_unknown_modal_sample,)
_DEFAULT_MODAL_REGISTRY: Optional[SpecialModalRegistry] = None
def build_default_modal_registry() -> SpecialModalRegistry:
    global _DEFAULT_MODAL_REGISTRY
    if _DEFAULT_MODAL_REGISTRY is None:
        reg = SpecialModalRegistry(); reg.register(ForceExitHandler())
        reg.register(IgnoredPanelHandler()); reg.register(TrainShopHandler())
        reg.register(DanhengBondSelectHandler()); reg.register(ChimeraGardenHandler())
        reg.register(DreamweaveHandler()); reg.register(GalaxyRangerHandler())
        reg.register(EquipmentChoiceHandler()); reg.register(UnknownModalHandler())
        _DEFAULT_MODAL_REGISTRY = reg
    return _DEFAULT_MODAL_REGISTRY
def reset_default_modal_registry() -> None: global _DEFAULT_MODAL_REGISTRY; _DEFAULT_MODAL_REGISTRY = None
__all__ = [
    "SpecialModalContext",
    "reset_default_modal_registry",
    "SpecialModalHandler",
    "SpecialModalRegistry",
    "build_default_modal_registry",
    "ForceExitHandler",
    "IgnoredPanelHandler",
    "TrainShopHandler",
    "SHOP_SURFACE_REGULAR",
    "SHOP_SURFACE_TRAIN",
    "SHOP_SURFACE_UNKNOWN",
    "classify_shop_surface",
    "close_train_shop_popup",
    "find_train_shop_close_button",
    "reset_train_shop_close_streak",
    "DanhengBondSelectHandler",
    "ChimeraGardenHandler",
    "DreamweaveHandler",
    "GalaxyRangerHandler",
    "EquipmentChoiceHandler",
    "UnknownModalHandler",
    "clean_option_text",
    "click_safe_exit",
    "collect_dreamweave_roles_and_weights",
    "det_center",
    "extract_card_internal_text",
    "resolve_card_option_text",
    "extract_dynamic_price_from_ocr",
    "is_train_shop_bond_active",
    "extract_equipment_from_ocr",
    "extract_role_from_ocr",
    "find_confirm_selection_btn",
    "find_modal_confirm_button",
    "fuzzy_match_score",
    "get_special_modal_ui_keywords",
    "load_modal_config",
    "match_chimera_garden_cards",
    "match_danheng_bond_cards",
    "read_trailblaze_power",
    "resolve_present_twin_targets",
    "resolve_role_name",
    "save_unknown_modal_sample",
    "score_equipment_option",
]
