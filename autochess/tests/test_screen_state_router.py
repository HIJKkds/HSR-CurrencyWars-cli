from __future__ import annotations

import numpy as np
import pytest

from core.state_machine.base import StateID
from core.state_machine.context import PerceptionContext
from core.state_machine.scene_features import (
    AFFORDANCE_LABELS,
    OCR_BLOCK_SLICE,
    SCENE_FEATURE_DIM,
    STATE_LABELS,
    extract_scene_features,
    infer_affordance_from_agent_action,
    state_to_affordance,
)
from core.state_machine.screen_router import ScreenStateRouter, default_router_model_path


def _make_prep_ctx(*, with_frame: bool = True) -> PerceptionContext:
    dets = []
    for i in range(8):
        dets.append({"class_name": "slot_front", "conf": 0.9, "box": [400 + i * 100, 420, 480 + i * 100, 520]})
    for i in range(9):
        dets.append({"class_name": "slot_bench", "conf": 0.9, "box": [320 + i * 100, 740, 400 + i * 100, 840]})
    dets.append({"class_name": "btn_battle", "conf": 0.92, "box": [1620, 830, 1840, 920]})
    dets.append({"class_name": "num_gold", "conf": 0.9, "box": [1260, 950, 1340, 995]})
    dets.append({"class_name": "num_pop", "conf": 0.9, "box": [920, 650, 980, 690]})
    dets.append({"class_name": "num_stage", "conf": 0.9, "box": [840, 30, 920, 70]})
    frame = np.full((1080, 1920, 3), 120, dtype=np.uint8) if with_frame else None
    return PerceptionContext(
        frame=frame,
        resolution=(1920, 1080),
        detections=dets,
        ocr_tokens=[
            {"text": "1-1", "box": [840, 30, 920, 70], "center": [880, 50]},
            {"text": "i0/3", "box": [920, 650, 980, 690], "center": [950, 670]},
            {"text": "出战", "box": [1620, 830, 1840, 920], "center": [1730, 875]},
        ],
        all_ocr_text="1-1 i0/3 3 80 出战",
    )


def test_scene_features_contract_and_strict_equip_matching() -> None:
    ctx_vis = _make_prep_ctx(with_frame=True)
    ctx_novis = _make_prep_ctx(with_frame=False)

    f1 = extract_scene_features(ctx_vis, include_visual=True)
    f2 = extract_scene_features(ctx_novis, include_visual=True)

    assert f1.shape == (SCENE_FEATURE_DIM,)
    assert f1.dtype == np.float32
    assert np.all(np.isfinite(f1))
    assert float(np.min(f1)) >= 0.0
    assert float(np.max(f1)) <= 1.0
    # Strict known equipment cue (OCR index 19) must NOT fire on HUD noise "i0/3" / "出战"
    assert float(f1[OCR_BLOCK_SLICE.start + 19]) == 0.0
    # Non-visual blocks must remain identical whether frame is present or omitted
    assert np.allclose(f1[: OCR_BLOCK_SLICE.stop], f2[: OCR_BLOCK_SLICE.stop])


def test_affordance_mappings() -> None:
    assert state_to_affordance(StateID.COMBAT) == "board_prep"
    assert state_to_affordance(StateID.COMBAT, in_action=True) == "combat_wait"
    assert state_to_affordance(StateID.STRATEGY_SELECT) == "card_modal_pick"
    assert state_to_affordance(StateID.SETTLEMENT) == "confirm_advance"
    assert state_to_affordance(StateID.UNKNOWN) == "abstain_unknown"
    assert infer_affordance_from_agent_action("buy") == "board_prep"
    assert infer_affordance_from_agent_action("toggle_shop") == "board_prep"
    assert infer_affordance_from_agent_action("retract") == "board_prep"
    assert infer_affordance_from_agent_action("click_item") == "board_prep"
    assert infer_affordance_from_agent_action("open_train_shop") == "board_prep"
    assert infer_affordance_from_agent_action("pick_card") == "card_modal_pick"
    assert infer_affordance_from_agent_action("set_protagonist") == "card_modal_pick"
    assert infer_affordance_from_agent_action("click", {"target": "card:1"}) == "card_modal_pick"
    assert infer_affordance_from_agent_action("confirm") == "confirm_advance"
    assert infer_affordance_from_agent_action("wait_until", {"until": "combat_end"}) == "combat_wait"


def test_trained_router_onnx_inference_and_prep_classification() -> None:
    pytest.importorskip("onnxruntime")
    model_path = default_router_model_path()
    if not model_path.exists():
        pytest.skip("screen_state_router.onnx not built yet")

    router = ScreenStateRouter(model_path=model_path)
    assert router.is_available

    ctx = _make_prep_ctx(with_frame=True)
    pred = router.predict(ctx)
    assert pred is not None
    assert pred.raw_top_state.value in STATE_LABELS
    assert pred.affordance in AFFORDANCE_LABELS
    assert pred.latency_ms < 25.0
    assert pred.raw_top_state != StateID.SPECIAL_MULTI_SELECT
    assert pred.affordance == "board_prep"

    strict_router = ScreenStateRouter(model_path=model_path, abstain_confidence=0.99999)
    strict_pred = strict_router.predict(ctx)
    assert strict_pred is not None
    assert strict_pred.abstained is True
    assert strict_pred.state_id == StateID.UNKNOWN
