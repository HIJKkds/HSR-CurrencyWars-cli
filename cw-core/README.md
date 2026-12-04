# cw_core — 货币战争 Rust 核心引擎（平台 I/O、命名管道数据面与 ONNX 推理）

> **当前形态说明**：本 crate 已在精简重构后收敛为纯原生数据面（`src/pipe_service.rs` + `src/bin/cw_native_svc.rs`，通过 Windows 命名管道 `\\.\pipe\StarRailAutoChessNativeDataPlane` 提供 NDJSON 接口）；下文原 Phase 2 的 `axum` HTTP 18766 守护进程章节仅作历史设计参考。

`cw_core` 是《崩坏：星穹铁道》货币战争自动化项目的 Rust 侧核心引擎。
Phase 1 交付「平台 I/O + 协议契约基座」：坐标几何、窗口探测、截屏与三缓冲、拟人输入注入、
以及冻结的 v1 JSON 协议。设计与既有 Python 实现 **逐像素、逐字段等价**，并由 Python 生成的
金标准向量逐条断言（误差 0）。

- 语言/工具链：Rust 2021，实测 `rustc 1.100.0 / cargo 1.100.0`
- 依赖：`serde` / `serde_json` / `thiserror` / `tracing` / `rand` / `windows 0.62`（与 `src-tauri` 同版本）
- 状态：`cargo test` 全绿（64 单元 + 8 对拍 + 3 文档测试 = 75）

---

## 1. 目录结构

```
cw-core/
├── Cargo.toml
├── README.md
├── src/
│   ├── lib.rs           # crate 文档、模块声明与统一 re-export（prelude）
│   ├── geometry.rs      # 16:9 有效区 / 锚点 / 三坐标系变换 / IoU / 聚类容差（801 行）
│   ├── game_window.rs   # Win32 窗口枚举与匹配 / 客户区几何 / DPI / 前台判定 / 受控置前（718 行）
│   ├── capture.rs       # FrameBuffer / FrameSource / 无锁三缓冲 / BitBlt·PrintWindow（1426 行）
│   ├── action.rs        # InputDriver / WindMouse / 高精度睡眠 / SendInput 封装（1647 行）
│   └── protocol.rs      # v1 JSON 协议 + Phase 2/3 trait 接缝（1169 行）
├── tests/
│   ├── geometry_vectors.rs      # Python ↔ Rust 0px 对拍（8 个用例组）
│   └── data/geometry_vectors.json  # 561 条金标准向量（Python 参考实现生成）
└── tools/
    └── gen_geometry_vectors.py  # 向量生成器（只读导入 autochess/... 生成 JSON）
```

## 2. 模块边界与核心设计

### 2.1 `geometry` —— 坐标系中枢

与 `autochess/core/infra/geometry.py` 1:1 等价：

| Rust | Python 对应 | 语义 |
|---|---|---|
| `compute_content_rect(w, h)` | `UILayoutAnchors.get_content_viewport` | 16:9 有效区 + 黑边补偿 |
| `get_anchor_pos(anchor, w, h)` | `get_anchor_pos` | 归一化锚点 → 帧像素 |
| `normalized_box_to_pixels(nb, w, h)` | `normalized_box_to_pixels` | 归一化框 → 像素框 |
| `WindowGeometry::to_screen` | `CoordinateTransformer._to_screen` | 帧坐标 → 屏幕绝对坐标 |
| `WindowGeometry::to_client` | `CoordinateTransformer.capture_to_client` | 帧坐标 → 客户区坐标 |
| `WindowGeometry::client_to_screen` | `CoordinateTransformer.client_to_screen` | 客户区 → 屏幕 |
| `box_iou` / `box_center` / `Rect::foot_anchor` | `_box_iou_xyxy` / `round_center` / `get_slot_foot_anchor` | 检测框度量 |
| `GridClusterer` / `within_cluster_tolerance` | `placement_engine` 槽位聚类 | 60px × `screen_h / 1080` 容差 |
| `gaussian_roi_point` | `get_gaussian_roi_point` | 框内高斯抖动点击点 |

**0px 的关键**：Python `int(round(x))` 采用银行家舍入（round-half-to-even），Rust 侧统一使用
`f64::round_ties_even()`；比例计算全程 `f64` 直译、不做中间取整，保证 IEEE-754 双精度路径逐位一致。

### 2.2 `game_window` —— 窗口探测

- `find_game_window(&MatchConfig)`：`EnumWindows` 枚举 + 三级优先级匹配
  （环境变量 `SR_GAME_WINDOW_TITLE` / `SR_GAME_WINDOW_CLASS` → 原生 `UnityWndClass` → 《云·星穹铁道》客户端），
  与 Python `game_window.py` 的标题集、类名白名单、排除类名一致。
- `probe_game_window`：`hwnd / title / pid / minimized / is_foreground / client_w·h / client_x·y / win_x·y·w·h`。
- `window_geometry(hwnd)`：`GetWindowRect` + `GetClientRect` + `ClientToScreen` + `GetDpiForWindow`。
- `is_game_foreground`：**纯被动**判定（`GetForegroundWindow` 比对 + 最小化检测），绝不抢焦点。
- `focus_game_window(hwnd)`：仅在调用方显式请求时使用；最小化先 `SW_RESTORE`，再 `BringWindowToTop` + `SetForegroundWindow` 并校验。

### 2.3 `capture` —— 帧管道

- `FrameBuffer`：`BGRA` 字节 + `width/height/stride/frame_id/timestamp_ms`，
  提供 `row_mean` / `mean_brightness` / `is_blank` / `frame_diff_mean`（行均值绝对差，O(height)）/
  `pixel_diff_mean` / `dhash`（9×8 梯度 64bit）/ `delta`（`unchanged` 去重判定）。
- `FrameSource` trait：`capture_into(&mut FrameBuffer) -> FrameInfo`（零拷贝复用缓冲）、`capture() -> FrameBuffer`（默认实现）、`backend()`、`hwnd()`、`describe()`；内置 `MockFrameSource`（确定性合成帧，可 `fail_once` 注入故障）。
- `TripleBuffer<T>`：**无锁三缓冲**。三槽 `back / ready / front` 打包进单个 `AtomicUsize`，
  生产者与消费者各以 CAS 交换，热路径无互斥量；`split()` 产出 `TripleProducer` / `TripleConsumer`
  由借用检查器保证「单生产者 + 单消费者」，`ReadGuard` 保证读取期间槽位不被覆写（等价 Python pinning）。
  并发压测见 `triple_buffer_concurrent_stress`（20 万帧跨线程、帧号单调、零撕裂）。
- `Win32Capture`：`PrintWindow(PW_CLIENTONLY|PW_RENDERFULLCONTENT)` 优先，近黑屏自动回退
  `BitBlt(SRCCOPY|CAPTUREBLT)`；DC/HBITMAP 全部 RAII（`MemDc` / `Bitmap` / `Restore`），无句柄泄漏；
  `CaptureBackend::{Auto, Wgc, PrintWindow, BitBlt, Mock}` 支持显式指定与自动回退。
- WGC（`Windows.Graphics.Capture`）以 `WGC_AVAILABLE == false` 显式标记为 Phase 2 接缝。

### 2.4 `action` —— 拟人输入

- `InputDriver` trait：`config_mut` / `focus` / `move_to(Point)` / `click(Point, ClickButton)` /
  `click_rect(Rect, ClickButton)` / `drag(from, to)` / `press_key(vk)` / `scroll(delta)`；
  实现有二：`Win32InputDriver`（真实注入）与 `DryRunInputDriver`（`DryRunRecorder` 全量记录、永不注入，
  支持 `count_of("click")` 断言）。
- `WindMouse`：重力 + 风力随机扰动 + 抵达半径内重力/风力/限速三重衰减 + 尾部子步细分，
  **终点像素级精确收敛**；`with_seed` 可完全复现轨迹。
- `precise_sleep` + `TimerResolution`：`timeBeginPeriod(1)` 引用计数 + 混合「sleep + 自旋」，尾部 1.5ms 自旋收敛。
- `Win32InputDriver`：类型安全 `SendInput` 封装（`INPUT`/`MOUSEINPUT`/`KEYBDINPUT` 构造集中封装，
  键盘走 `KEYEVENTF_SCANCODE` 扫描码路径，扩展键自动置 `KEYEVENTF_EXTENDEDKEY`），
  屏幕坐标按虚拟桌面归一到 `0..65535`；**强制前台安全守护**：
  `require_foreground && !dry_run` 时，窗口不可用 → `WindowNotFound`，非前台 → `WindowNotForeground`，一律拒绝注入；
  另有 `Pause/Break`、`Shift+ESC`、光标极左上角三路紧急熔断。
- `ActionConfig` 默认值与 Python `TimingSettings/MouseSettings` 对齐（55~95ms 按压、10ms sigma、
  0.22s 拖拽、0.04s 按键、种子可选）。

### 2.5 `protocol` —— 冻结协议

- `ObservationSnapshot`（`schema_version=1.0.0`）：`frame_id/timestamp/source/resolution/state/hud/board/
  bench/shop/bag/minerals/buttons/modal/ocr_summary/latency_ms` + 可选 `annotated_image/hints/diagnostics`；
  `None` 字段不出现（等价 Python `to_dict()` 剔除）。
- `ActionRequest`：`action`（兼容 `action_type`）+ `params`（`params` 缺失时扁平化回退）+ `dry_run`。
- `ActionResponse`：`ok/action/message/dry_run/skipped` 恒出现；`reason`/`detail` 为空时省略；
  `observation/results/completed/total` 为 `Option`。
- `project_snapshot`：点路径投影，始终保留 `ok/frame_id/unchanged` 与 `diagnostics`；缺失路径静默跳过，
  末段可命中整棵子树（`state` / `bench`）。
- `round_box` / `round_center` / `normalize_box_center` / `py_truthy`：与 Python 取整与真值语义逐行对齐。
- `routes::{HEALTH,STATUS,OBSERVE,ACT,QUERY,RESET}` 与 `DaemonEndpoint{host,port}.url(...)`：Phase 2 路由契约；
  `ObservationSnapshot::from_frame(&FrameBuffer)` 可直接由采集帧构造快照。

## 3. 如何被 `autochess/desktop/src-tauri` 依赖

在 `autochess/desktop/src-tauri/Cargo.toml` 增加 path 依赖（本次 Phase 1 不改动该文件）：

```toml
[dependencies]
cw_core = { path = "../../../cw-core" }
```

随后在 `src/lib.rs` 或 `src/backend.rs` 中直接使用：

```rust
use cw_core::capture::{FrameSource, Win32Capture, Win32CaptureConfig};
use cw_core::game_window::{find_game_window, probe_game_window, MatchConfig};

let game = find_game_window(&MatchConfig::default()).ok_or("游戏窗口未找到")?;
let probe = probe_game_window(&MatchConfig::default());
let mut capture = Win32Capture::new(game.hwnd, Win32CaptureConfig::default())?;
let frame = capture.capture()?;      // BGRA 单帧
let backend = capture.backend();     // 实际生效后端（PrintWindow / BitBlt）
```

依赖收敛：本 crate 固定 `windows = "0.62"`，与 `src-tauri` 的传递依赖同版本，合并后仅一份 windows 绑定，
不会出现 `HWND` 类型不兼容的双 crate 分裂。

## 4. Phase 2（axum HTTP 18766）接入点

已就绪的契约：

- `DEFAULT_DAEMON_HOST = "127.0.0.1"`、`DEFAULT_DAEMON_PORT = 18766`、`DaemonEndpoint`（URL 拼装）；
- `ObservationProvider`（`GET /observe` 数据源）与 `ActionDispatcher`（`POST /act` 后端）两个 trait；
- `BridgeService<O, A>`：把二者拼装为 `observe(lite) -> Value` 与 `act(&ActionRequest, observe_after) -> ActionResponse`，
  直接对应 `cw_observe` / `cw_act(observe_after=true)` 的回执形态。

Phase 2 需要做的只是新增 `daemon.rs`：`axum::Router::new().route("/observe", get(...)).route("/act", post(...))`，
把 `BridgeService` 挂进 `State`，并将 `Win32Capture` + `ActionExecutor` 包进具体 Provider/Dispatcher。
本次未引入 `axum`/`tokio` 依赖，避免 Phase 1 依赖膨胀。

## 5. Phase 3（`ort` ONNX）接入点

- `VisionBackend` trait：`name()` / `warmup()` / `infer(&FrameBuffer, &VisionRequest) -> VisionOutput`；
- `VisionRequest`（`imgsz=1280`、`conf=0.25`、`iou=0.45`、类别过滤、是否标注）与
  `VisionOutput`（`detections/latency_ms/backend/annotated_image`）已冻结；
- `Detection` 的 `box_rect/center` 直接喂给 `geometry::get_anchor_pos` 与 `action::ActionExecutor`；
- 现网用 `NullVisionBackend` 占位（空检测集），Phase 3 实现 `OrtVisionBackend` 后只需一行替换。

## 6. 验证

```
cargo check --all-targets        # 0 error / 0 warning
cargo test
# test result: ok. 74 passed     (lib：geometry / capture / action / protocol / daemon / vision)
# test result: ok.  7 passed     (tests/daemon_http.rs：6 条 HTTP 路由 + 投影 + dry-run + 真实 TCP)
# test result: ok.  8 passed     (tests/geometry_vectors.rs：Python ↔ Rust 0px 对拍)
# test result: ok.  7 passed     (tests/vision_onnx_parity.rs：实模型 onnxruntime 对拍 + Gallery)
# test result: ok.  3 passed     (doc-tests)
# 合计 99 项，0 failed
```

### 6.1 Python ↔ Rust 0px 对拍

向量由 `tools/gen_geometry_vectors.py` 只读导入 `autochess/core/infra/geometry.py` 与
`core/agent_bridge/protocol.py` 生成，覆盖边界分辨率与全部坐标变换：

| 用例组 | 向量数 | 覆盖内容 |
|---|---|---|
| `viewports` | 15 | 1920×1080 / 2560×1440 / 2560×1080 / 3440×1440 / 3840×1080 / 1920×1200 / 2562×1479 / 1280×961 / 1024×768 / 1×1 … |
| `anchors` | 165 | 11 个锚点 × 15 分辨率（含 0/1 边界、卖出区、停靠点） |
| `norm_boxes` | 75 | 归一化框 → 像素框 |
| `capture_to_client` | 144 | 6 个窗口几何 × 3 种帧尺寸 × 8 个采样点 |
| `capture_to_screen` | 144 | 同上（含 `win_height > cli_height + 10` 分支） |
| `box_iou` | 7 | 自交、部分重叠、相离、退化框 |
| `box_center` / `round_box` | 5 | 银行家舍入与框中心回退 |
| `geometries` | 6 | 窗口矩形 / 客户区 / 边框与标题栏推导（win_rect、cli、origin、desktop） |
| **合计** | **561** | 断言口径：误差 `0` 像素 / `0.0` 浮点差 |

### 6.2 并发与安全测试（摘要）

- `triple_buffer_concurrent_stress`：20 万帧跨线程生产/消费，断言帧号单调不减、不越界、无撕裂；
- `triple_buffer_drops_stale_frames_without_tearing`：中间帧被安全丢弃，读者永不看到半帧；
- `windmouse_reaches_exact_endpoint` / `windmouse_step_is_bounded` / `windmouse_is_deterministic_for_same_seed`；
- `foreground_guard_is_skipped_in_dry_run` / `dry_run_driver_records_without_injection`：真实注入的守护边界；
- `projection_keeps_meta_and_skips_missing` / `snapshot_defaults_match_python`：协议省略语义。

## 7. 已知限制与边界（更新到 Phase 3）

1. **WGC**：`GraphicsCaptureItem` + D3D11 staging 链路需要 WinRT/DXGI 一整套 feature 与
   真实游戏窗口才能验证（当前为无头环境），本构建保留完整 `WgcFrameSource` 接缝
   （`FrameSource` 形状 + `WGC_AVAILABLE == false`），`Auto` 模式无缝回退
   `PrintWindow(PW_CLIENTONLY|PW_RENDERFULLCONTENT)` → `BitBlt(SRCCOPY|CAPTUREBLT)`，
   Phase 1 的 0 编译警告/全测通过不变；
2. **OCR**：Rust 侧未接 PaddleOCR，`/observe` 恒返回 `hud.ocr = false`（语义字段留给 OCR 阶段填充）；
3. **SSOT 查询**：`/query` 覆盖 `summary`/`role`/`bond`/`item`，未实现 Python 侧的
   装备合成树/官方攻略库检索（`recipe`/`guides` 返回 `ok=false` 并列出支持类型）；
4. **ArcFace 预处理**：纯 f32 面积平均与 `cv2.INTER_AREA` 最大偏差约 8.8e-3（归一化域，
   ≈0.5 灰阶，源于 OpenCV 定点整数系数），logits 最大偏差 6.9e-2（scale=32，cos 偏差 2e-3），
   embedding 余弦 ≥ 0.9999；
5. **YOLO 性能**：`best_cpu.onnx`（960×544 静态输入）单帧 release 32.8ms / debug 139ms，
   瓶颈在纯 Rust 双线性 resize（OpenCV 走 SIMD），后续可用 `std::arch` 或半精度张量优化；
6. **未提交**：本阶段所有改动仅落在 `cw-core/`，未执行任何 `git commit` / `git push`。

## 8. Phase 2：常驻守护进程（`src/daemon.rs` + `src/bin/cw_daemon.rs`）

### 8.1 结构

```
FrameSource ──capture_into──┐
                            ▼
            采集线程（独占 TripleBuffer<FrameBuffer> 生产/消费两端）
                            │ publish（back → ready）+ try_acquire（front）
                            ▼
                     FrameStore（Arc<Mutex<{latest, delta, info, published}>>）
                            │
                            ▼
   BridgeEngine（SnapshotBuilder + InputDriver + QueryProvider）◄── axum handler
```

* **冻结 v1 路由**（与 `autochess/core/agent_bridge/daemon.py` 对齐）：

| 路由 | 方法 | 说明 |
|---|---|---|
| `/health` | GET | `ok/status/schema_version/version/pid/uptime_s/dry_run/daemon.running` |
| `/status` | GET | 窗口探测 + 采集后端/帧数/错误 + 引擎计数（`?lite=1` 仅窗口与采集摘要） |
| `/observe` | POST | `lite`/`fields` 投影、`frame_id` 增量 `unchanged`、`image_path` 离线、`diagnostics` |
| `/act` | POST | `focus/move_to/click/click_rect/drag/press_key/scroll/wait_until` + `observe_after` |
| `/query` | POST | `summary/role/bond/item`（`SsotQueryProvider` 只读 `autochess/data/*.json`） |
| `/reset` | POST | 清空观测缓存/计数（可选 `clear_frames`） |

* **`unchanged` 快路径**：同帧内容（dHash 相同）直接复用上次快照，只更新 `frame_id/timestamp`，
  跳过全部推理；客户端回传相同 `frame_id` 同样命中；
* **`wait_until`**：在进程内消费 `FrameDelta.unchanged` 本地轮询（默认 80ms），支持
  `ready/frame_change/state_change/in_action_false/in_action_true/modal/shop_open/stable`，
  超时/未知条件返回结构化 `reason` 而不是 500；
* **可注入**：`DaemonBuilder::with_source/with_input/with_snapshot_builder/with_query_provider`
  支持 `MockFrameSource`、`DryRunInputDriver`、mock 快照与自定义 SSOT，全部无头可测；
* **`dry_run`**：动作只进 `DryRunRecorder`，回执 `dry_run=true`、`detail.records` 递增，
  `/status.engine` 可查；
* **CLI**：`cargo run --bin cw_daemon -- --dry-run --mock`（或 `--yolo-model`/`--data-dir`/
  `--ort-dylib/--port/--host/--capture-interval-ms/--capture-backend`），Ctrl+C 优雅退出。

### 8.2 HTTP 集成测试（`tests/daemon_http.rs`，7 项）

覆盖 6 条路由 + `lite`/`fields` 投影 + `unchanged` 双路径 + dry-run 动作记录 +
扁平参数回退 + 非法 JSON 400 + `wait_until` 三类条件 + 真实 `TcpListener` 手写 HTTP 客户端。

## 9. Phase 3：`ort` ONNX 热路径推理（`src/vision.rs`）

### 9.1 组件

| 组件 | 对应 Python | 关键实现 |
|---|---|---|
| `YoloOnnxDetector` | `direct_onnx_yolo.py` | 双线性 letterbox（静态输入直接用模型 960×544）、BGR→RGB NCHW `[0,1]`、按类分档 conf/IoU、类别感知 NMS（等价 `cv2.dnn.NMSBoxesBatched`）、坐标反映射 + `slot_item` 畸变框过滤 |
| `ArcFaceOnnxClassifier` | `arcface_onnx.py` | 192×192 裁剪缩放（`min>size` 走面积平均，等价 `INTER_AREA`）、ImageNet 归一化、masked softmax、cos/gap/校准三级决策 |
| `EmptySlotHeadOnnx` | 同上 | 64×64 空槽头，`P(empty)` 与阈值门禁 |
| `LineupRankerOnnx` | `lineup_model_scorer.py` | `features [N,40] -> scores [N]`，维度从模型输入自动校验 |
| `GalleryIndex` | `metric_engine.py` 检索 | 扁平 JSON + `.bin` f32 行主序，载入时 L2 归一化，暴力余弦 Top-K（无 FAISS/pickle） |
| `OrtVisionBackend` | 插件推理通路 | 实现 `protocol::VisionBackend`，直接挂 `daemon::VisionSnapshotBuilder` → `/observe` 返回 `front:i/bench:i/shop:i/bag:i/mineral:i` 语义句柄 |

### 9.2 ONNX Runtime 加载

`ort = { features = ["load-dynamic"] }`：**链接期零依赖**（`cargo build/test` 不需要
`onnxruntime.lib`），运行时按 `--ort-dylib` / `CW_ORT_DYLIB` / `ORT_DYLIB_PATH` /
`YOLO/.venv/Lib/site-packages/onnxruntime/capi/onnxruntime.dll` / `PATH` 顺序解析，
`OnceLock + catch_unwind` 保证幂等且加载失败优雅降级（不 panic）。

### 9.3 实模型对拍（`tests/vision_onnx_parity.rs`，7 项）

| 模型 | 参考 | 实测 |
|---|---|---|
| `best_cpu.onnx` | `yolo_parity.json`（3 张真实截图 × 22 框） | **逐框 IoU = 1.0000**、类别 100% 一致、置信度偏差 < 5e-3 |
| `lineup_ranker.onnx` | `lineup_ranker_parity.json`（10 组） | **最大误差 0.0e0**（bit-exact） |
| `arcface_slot_classifier.onnx` | `arcface_parity.json`（5 例） | 预处理 8.75e-3、logits 6.86e-2、embedding 余弦 0.999906、掩码 Top-1 一致 |
| `empty_slot_head.onnx` | 同上 `empty_head` | `P(empty)` 误差 4.99e-4、空槽判定 5/5 一致 |

* 纯 `f32` 推理耗时（`best_cpu.onnx`, 1922×1119 输入）：**release min 32.8ms / median 34.8ms**，
  debug 140ms（Python `direct_onnx_yolo.py` golden 记录 64ms/帧）；
* Gallery 端到端：`tools/export_gallery_f32.py`（只读扫描 `YOLO/deep_metric/gallery/`，
  ArcFace embedding 导出）→ `GalleryIndex::load` 载入 `tests/data/gallery_f32`（24 条 / 256 维），
  自检索 Top-1 余弦 = 1.0000。
