# cw_core — 货币战争 Rust 核心引擎（Phase 1：平台 I/O 与冻结协议层）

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
cargo test
# test result: ok. 64 passed; 0 failed                  (单元测试)
# test result: ok.  8 passed; 0 failed                  (Python ↔ Rust 对拍)
# test result: ok.  3 passed; 0 failed                  (doc-tests)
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

## 7. 已知限制（Phase 1 边界）

1. WGC 后端仅预留（`WGC_AVAILABLE == false`，自动回退 PrintWindow → BitBlt）；
2. 未引入 `axum`/`tokio`（Phase 2）与 `ort`（Phase 3），仅提供 trait 接缝；
3. Win32 路径只在 Windows 上编译，但 `geometry` / `protocol` / `TripleBuffer` 为纯 Rust，
   可在任意平台跑单测与对拍（便于 CI）。
