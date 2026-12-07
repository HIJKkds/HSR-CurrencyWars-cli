# Screen State & Affordance Router Architecture (Phase 1 -> Phase 3)

> **Status**: Phase 1 Active (Shadow Mode + Agent-to-Local Distillation)  
> **Updated**: 2026-12-06  
> **Scope**: Dual-mode architecture (`Local Engine` + `External Agent`)

---

## 1. Why This Evolution Exists

The repository supports two operating modes over the same vision & action base:

1. **External Agent Mode** (`autochess/core/agent_bridge/`): Understands arbitrary screens holistically from structured detections, OCR, and `unknown_fallback` image/OCR inspection.
2. **Local Autonomous Mode** (`autochess/core/state_machine/` + `autochess/core/decision/`):
   - **Strategy & Economy layer** has already evolved from hardcoded heuristics to a learned dual-head ONNX model (`autochess/data/ml/models/lineup_ranker.onnx`, v2.2, 58-dim, ~0.34 ms CPU).
   - **Screen / State Understanding layer** was still driven by ~560 lines of competing hardcoded `if/else` scoring overrides in `autochess/core/state_machine/_scorer/state_rules.py`. Any single OCR noise token or edge-case patch could hijack another state with high fake confidence (e.g., `special_multi_select = 0.955` overriding a 1-1 prep board).

**Core Direction**: Evolve the local screen-understanding layer from hardcoded state rules into a **learned multimodal Screen State & Affordance Router (`screen_state_router.onnx`)**, using the **Agent mode as a built-in zero-extra-effort teacher** via passive distillation.

---

## 2. Architecture Overview

```mermaid
flowchart LR
    Frame["Game Frame + YOLO + OCR"] --> Feat["SceneFeatureExtractor (148-dim, <0.3ms)"]
    Feat --> Router["screen_state_router.onnx (Dual-Head ResMLP, <0.5ms CPU)"]
    Router --> H1["Head 1: 14-class State Probs + Calibrated Entropy"]
    Router --> H2["Head 2: 5-class Universal Affordance"]
    H1 --> Shadow["Phase 1: Shadow Compare & Disagreement Logger"]
    H2 --> Shadow
    Rules["Legacy state_rules.py + Hard Safety Guardrails"] --> Shadow
    Agent["Agent Mode (observe + execute + unknown_fallback)"] --> Distill["screen_state_distill.jsonl"]
    Shadow --> Distill
    Distill --> Retrain["train_screen_state_router.py (<15s)"]
    Retrain --> Router
```

### 2.1 Unified 148-Dim Scene Feature Vector (`scene_features.py`)

Zero new heavy runtime models required; reuses perception outputs already in memory:

| Block | Dims | Content | Runtime Cost |
| :--- | :---: | :--- | :---: |
| **A. YOLO Spatial Layout** | 90 | 15 canonical UI classes × 6 stats (`count_norm`, `max_conf`, `mean_cx`, `mean_cy`, `mean_area`, `spread_x`) | `< 0.05 ms` |
| **B. Structural & Geometry Priors** | 14 | Non-boss shop count, boss preview count, large left partner, board structure flags, mid-band vs bottom-band shop card ratio, battle button position/aspect, stage plane/round | `< 0.05 ms` |
| **C. Data-Driven OCR Cues** | 22 | Normalized signals loaded strictly from `autochess/data/ui_keywords.yaml` + strict `EquipmentCatalog.match_known_equipment` hit count + stage/pop regexes (0 CJK literals in Python) | `< 0.10 ms` |
| **D. Whole-Frame Visual Summary** | 22 | 3×3 grid luma mean/std (18) + global brightness, saturation, center-vs-border contrast (modal dimming cue), extreme flash indicator (computed on 64×36 thumb) | `< 0.15 ms` |

**Modality Dropout**: During training, Block C (OCR) and Block D (Visual) are randomly dropped so the router remains robust when OCR is sparse/noisy or when `frame` is omitted (e.g., fast ticks / unit tests).

### 2.2 Dual-Head Output (`screen_router.py`)

1. **Head 1 — State Distribution (14 classes)**:
   `lobby`, `boss_preview`, `env_select`, `strategy_select`, `supply`, `encounter`, `protagonist_select`, `armament_box`, `combat`, `settlement`, `tea_break`, `shop_decision`, `special_multi_select`, `unknown`.
   - Applies temperature-calibrated softmax and computes normalized Shannon entropy $H \in [0, 1]$.
   - **Safe Abstention**: If `max_prob < abstain_confidence` or `entropy > max_entropy`, predicts `unknown` instead of blindly hijacking with a fake high score.
2. **Head 2 — Universal Interaction Affordance (5 classes)**:
   - `board_prep`: Interactive prep / shop / armament board (`combat` prep, `shop_decision`, `armament_box`).
   - `combat_wait`: Active battle / transition / action-in-progress (do not click).
   - `card_modal_pick`: Multi-option overlay (`env_select`, `strategy_select`, `protagonist_select`, `encounter`, `supply`, `special_multi_select`).
   - `confirm_advance`: Single-button / linear confirmation screens (`lobby`, `boss_preview`, `tea_break`, `settlement`).
   - `abstain_unknown`: Unrecognized / ambiguous / unstable screen.

> **Why Affordances Matter**: Even if a future season adds a brand-new modal title not yet enumerated in `StateID`, the local model can still recognize its affordance as `card_modal_pick` or `confirm_advance` and handle it generically instead of getting stuck.

---

## 3. Agent-to-Local Distillation Flywheel (`distill_recorder.py`)

- **Seed Dataset** (`scripts/build_screen_router_dataset.py`): Bootstrapped from existing on-disk assets (deduplicated by image hash to prevent train/val leakage):
  - `YOLO/my_dataset_v16_retrain` (938 unique annotated screenshots with ground-truth YOLO boxes)
  - `autochess/captures/coach_milestones` (73 milestone-labeled screenshots)
  - `autochess/data/ml/live_match_logs` (63 modal & settlement screenshots)
  - `autochess/captures/bad_cases` (hard-case regression screenshots, with verified corrections)
- **Live Passive Collection** (`autochess/data/ml/screen_state_distill.jsonl`):
  - **Agent Mode (`AgentBridge`)**: Whenever Agent executes an action (`buy`/`deploy`/`battle`/`select_card`/`confirm`/`click`) after `observe()`, records `(features, rule_state, router_shadow, agent_action, inferred_affordance, unknown_fallback_resolved)`.
  - **Local Mode (`StarStateMachine` Shadow)**: Only logs throttled disagreement frames (`rule_state != router_state`) or high-entropy uncertain frames (`entropy > 0.55`) to keep disk growth tiny.
- **One-Command Retrain**: `scripts/train_screen_state_router.py` reads the seed dataset + accumulated `screen_state_distill.jsonl`, trains with stratified split & modality dropout, verifies ONNX numerical parity, and atomically updates `autochess/data/ml/models/screen_state_router.onnx` + `.meta.json`.

---

## 4. Phased Rollout Plan

| Phase | Mode | What Changes | Exit Gate |
| :--- | :--- | :--- | :--- |
| **Phase 1 (Current)** | **Shadow + Recorder** | Feature extractor, v1 ONNX router, shadow telemetry in `StarStateMachine` & `AgentBridge`, passive distillation recorder, unit/parity tests. Zero behavior risk to existing execution. | ONNX parity `< 1e-5`, CPU latency `< 1 ms`, bad-case 1-1 prep correctly classified as `combat` / `board_prep`, AST guard + tests green. |
| **Phase 2** | **Router Primary + Minimal Guardrails** | Switch `StarStateMachine` primary scoring to `screen_state_router.onnx` (with configurable fallback); retain only physical safety guardrails (`in_action`, flash/motion gate, confirm-dialog danger check); retire brittle overrides in `state_rules.py`. | Shadow agreement `>= 98%` across >= 5 live matches + 100% hard-case regression pass. |
| **Phase 3** | **Affordance-Unified Execution + Hybrid Escalation** | Collapse redundant modal nodes into affordance-driven handlers; allow optional single-frame escalation to Agent/VLM when router abstains (`abstain_unknown`), feeding the resolution right back into `screen_state_distill.jsonl`. | Unseen seasonal modal handled cleanly without adding new hardcoded `StateID` rules. |

---

## 5. Measured Cost & v1 Baseline (Phase 1 Actuals)

| Cost Dimension | Measured / Expected Cost | Notes |
| :--- | :--- | :--- |
| **Runtime CPU Latency** | **~0.25–0.35 ms / frame** (`0.031 ms` ONNX + ~0.25 ms feature extraction) | Zero PyTorch import at runtime; < 0.3% of existing ~100–150 ms YOLO+OCR frame time. |
| **Model & Disk Footprint** | **`349.6 KB` ONNX** (`88,595` params) + `9.2 KB` meta + `780 KB` seed JSONL | Distillation log (`screen_state_distill.jsonl`) is deduplicated, throttled, and soft-capped at 50 MB. |
| **Agent Token Cost** | **0 extra tokens** | Shadow predictions stay internal (`ctx.extra_info["router_shadow"]`) and are never injected into compact `cw_observe` payloads. |
| **Incremental Retrain Cost** | **`~7.8 s`** on local CUDA GPU (`< 25 s` on CPU) | Seed dataset rebuild (`~6.5 min` CPU OCR) is a one-time bootstrap; ongoing Agent runs append ready-made 148-dim feature vectors directly (no re-OCR needed). |
| **Engineering / Risk Cost** | **Low in Phase 1 (zero live-behavior risk)**; moderate in Phase 2–3 | Phase 1 runs strictly in Shadow mode. Main ongoing discipline: keep `SCENE_FEATURE_SCHEMA_VERSION` versioned when features change, audit rare-class coverage (e.g. `lobby`, `combat_wait`, new-season modals), and never drop hard physical safety guardrails (`in_action`, flash/motion gate, confirm-dialog danger check). |

### v1 Validation Snapshot (`775` unique deduplicated screenshots: `620` train / `155` val)
- **State accuracy**: `97.42%` (`macro_f1 = 95.66%`, calibrated `ECE = 0.0166`, `T = 0.65`)
- **Affordance accuracy**: `97.42%` (`96.13%` even with whole-frame visual block dropped)
- **ONNX numerical parity**: `max_abs_diff = 1.91e-06`
- **Hard-case 1-1 prep regression (`"1-1 i0/3 3 80 出战"`)**: `combat` (`conf=0.8256`, `affordance=board_prep`, zero hijack by `special_multi_select`).

