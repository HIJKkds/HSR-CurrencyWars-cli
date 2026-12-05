# `cw_core` —— 货币战争 Rust 原生数据面核心

`cw_core` 是项目底层的 Rust 平台引擎，负责**高频、低延迟、强安全边界**的系统级能力：Win32 窗口探测、16:9 零误差坐标换算、无锁三缓冲截屏、拟人键鼠注入、ONNX 热路径推理，以及对外暴露的 Windows 命名管道数据面服务 `cw_native_svc`。

它不承载业务玩法决策——业务编排留在 Python（`autochess/`），`cw_core` 只做稳定可靠的原生加速层（同时也被 `autochess/desktop/src-tauri` 直接作为库依赖复用窗口探测）。

---

## 1. 模块一览

```text
cw-core/
├── Cargo.toml
├── src/
│   ├── lib.rs                 # crate 入口、PerMonitorV2 DPI 初始化与 prelude 导出
│   ├── geometry.rs            # 16:9 黑边补偿、银行家舍入、帧/客户区/屏幕三空间映射、IoU、槽位聚类
│   ├── game_window.rs         # Win32 窗口枚举（环境变量 > 原生客户端 > 云客户端）、DPI 与前台判定
│   ├── capture.rs             # FrameBuffer、dHash 帧去重、SPSC 无锁三缓冲、FrameHub、PrintWindow→BitBlt 回退
│   ├── action.rs              # WindMouse 拟人轨迹、混合高精度睡眠、SendInput 封装、三路急停与 ActionActor
│   ├── vision.rs              # ONNX 热路径（YOLO / ArcFace / 空槽头 / 40 维阵容排序）+ 纯 f32 Gallery 检索
│   ├── protocol.rs            # v1 观测快照、动作请求/回执与点路径投影
│   ├── pipe_service.rs        # Windows 命名管道 NDJSON 协议、FUSED 急停状态机、单调 dry_run 与 SDDL ACL
│   ├── sim/                   # 离线仿真内核（types 编译期 bundle / combat 双轴结算 / env 回合 / agent 策略 / rng）
│   └── bin/
│       ├── cw_native_svc.rs   # 命名管道常驻服务可执行体（缓存采集器与视觉管线）
│       └── cw_sim_fast.rs     # 离线仿真 CLI + `--serve` 常驻 NDJSON worker
└── tests/
    ├── geometry_vectors.rs    # Python ↔ Rust 561 条金标准向量 0px 对拍
    ├── native_pipe_contract.rs# 命名管道分帧、版本号、FUSED、dry_run 单调性与 SDDL 防注入测试
    └── vision_onnx_parity.rs  # YOLO / ArcFace / 空槽头 / 阵容排序器 / Gallery 实模型数值对拍
```

---

## 2. 核心设计要点

### 2.1 零像素偏移几何（`geometry.rs`）
- 与 `autochess/core/infra/geometry.py` 逐像素等价：全程 `f64` 运算 + `f64::round_ties_even()`（对齐 Python `int(round(x))` 银行家舍入），经 561 条跨分辨率金标准向量验证 **0px 偏差**。
- 自动补偿超宽屏（pillarbox）与高屏（letterbox）的 16:9 有效区黑边。

### 2.2 无锁三缓冲与截屏回退（`capture.rs`）
- **`TripleBuffer<T>`**：将 `back` / `ready` / `fresh` 打包进单个 `AtomicUsize`，单生产者独占 `back`、单消费者独占 `front`，热路径零互斥锁、`ReadGuard` 借用期防覆写。
- **`Win32Capture`**：`Auto` 模式下优先 `PrintWindow(PW_CLIENTONLY | PW_RENDERFULLCONTENT)`，检测到黑屏或失败自动回退 `BitBlt(SRCCOPY | CAPTUREBLT)`；每帧通过行均值差 + 9×8 `dHash` 支持 `unchanged` 快路径去重。

### 2.3 拟人输入与安全守护（`action.rs`）
- **`WindMouse`**：基于重力、风扰与抵达半径三重衰减生成自然轨迹，尾部线性细分并精确落点；默认使用系统熵源 `StdRng::from_os_rng()`（测试可用 `with_seed` 复现）。
- **串行执行线程（`ActionActor`）**：所有真实键鼠注入收敛在单一 OS 线程，不阻塞调用方。
- **多层安全护栏**：
  - 前台守护：点击、移动、拖拽每一步都校验游戏窗口处于前台，失焦即停；
  - 四路急停：支持外部 `FUSED` 原子标志、`Pause/Break`、`Shift + Esc` 与光标极左上角（`<= 2px`）；
  - 安全松键：拖拽中途触发急停或失焦时，只发原地 `MOUSEEVENTF_LEFTUP` 松键，绝不瞬移到终点。

### 2.4 ONNX 热路径推理（`vision.rs`）
- 使用 `ort`（`load-dynamic`），编译期不强绑 `onnxruntime.lib`，运行期按 `CW_ORT_DYLIB` / `ORT_DYLIB_PATH` / `YOLO/.venv/...` 顺序动态加载并捕获异常实现优雅降级。
- 统一管线 `VisionPipeline`：Letterbox（静态尺寸直接用模型输入）→ YOLO 推理 → 类别感知 NMS → 坐标反映射与空框同步过滤 → 批量裁剪（缩小走面积平均、放大走双线性）→ ArcFace 分类/嵌入（支持槽位掩码、开集校准与空槽头）→ 纯 f32 Gallery 余弦 Top-K 检索。

### 2.5 命名管道数据面（`pipe_service.rs` + `cw_native_svc`）
- **管道地址**：默认 `\\.\pipe\StarRailAutoChessNativeDataPlane`，NDJSON 逐行帧，单行上限 **32 MB**（覆盖 1080p/1440p 原始 BGRA Base64 帧）。
- **权限与并发**：SDDL 仅授权 `SYSTEM` + 当前用户 SID，拒绝远程客户端；首次创建使用 `FILE_FLAG_FIRST_PIPE_INSTANCE` 防抢注；每连接独立工作线程处理，避免长耗时操作阻塞 `emergency_stop`；支持 `ERROR_PIPE_BUSY` 退避重试与完整写回刷新。
- **9 个原生操作**：`ping`、`health`、`window_info`、`capture_frame`、`mouse_click`、`mouse_drag`、`vision_infer`、`emergency_stop`、`reset_abort`。
- **零拷贝帧通道（`bgra8_shm`）**：`capture_frame` 返回 `encoding: "bgra8_shm"` 时，帧直接写入命名共享内存
  `Local\cw_native_shm_{pid}_s{slot}_g{generation}`（4 槽轮转环形映射）（容量 ≥ 16 MiB，1440p 无需重分配），省掉大帧的 Base64 编解码；
  头部为 32 字节小端结构 `[magic "CWSHMFRM"][seqlock][width][height][stride][byte_len]`，Python 侧读取前后各校验一次
  seqlock，不一致即拒绝（撕裂帧检测），`bgra8_base64` 仍作为兼容回退。
- **状态机规则**：
  - `emergency_stop` 锁存 `FUSED`，拦截一切业务操作并同步通知 `ActionActor` 中止在途动作；
  - `dry_run` 只紧不松（`false → true`），放宽必须走 `reset_abort(relax_dry_run=true)`；
  - `v` 版本字段严格校验为非负整数 `1`。

### 2.6 离线仿真原生后端（`cw_sim_fast`）
- `src/sim/` 是 `cw_sim` 纯 Python 仿真器的 Rust 对等实现：`types.rs` 编译期 `CompiledBundle` / `BatchJob`，
  `combat.rs` 双轴战斗结算，`env.rs` 回合与商店，`agent.rs` 策略，`rng.rs` 可复现随机。
  羁绊/角色成员用 `u64` 位图存放，因此单个 bundle 最多承载 **64 条羁绊 / 64 名角色**。
- `bin/cw_sim_fast.rs` 提供两种模式：
  - **一次性**：stdin（或 `--request <path>`）读一个 `BatchRequest`，stdout 输出单行 `BatchResponse`；
  - **`--serve` 常驻 worker**：第 1 行读 `CompiledBundle` 并常驻内存，之后每行读一个 `BatchJob`、写一行
    `BatchResponse`，消除逐批次的进程启动与 bundle 解析开销（100x+ 离线吞吐的来源）。
- Python 侧由 `cw_sim` 接入：`self_play.run_batch` 读取 `CW_SIM_BACKEND=auto|rust|python` 选择后端，
  `cw_sim/rust_bridge.py` 负责常驻 worker 桥接，`CW_SIM_FAST_BIN` 覆盖二进制路径、
  `CW_SIM_FAST_TIMEOUT_S` 设定单次往返（写请求 + 读响应）超时；
  worker 的 stderr 由 daemon 线程持续排空（只保留 4 KB 尾部）——避免 Windows 4 KB 管道写满死锁，
  超过管道缓冲区的请求帧同样走带超时的后台写线程（小帧内联），失败时把 stderr 尾部拼进 `RuntimeError`。
- 构建（无需任何默认特性，不拉 ONNX/Win32 依赖）：
  ```bash
  cargo build --release --bin cw_sim_fast --no-default-features   # 产物 target/release/cw_sim_fast[.exe]
  ```

---

## 3. 启动、编译与测试

### 启动命名管道服务（Windows）
```powershell
cargo run --release --bin cw_native_svc -- --dry-run
# 实机模式（去掉 --dry-run），Python 侧设置 CW_USE_NATIVE_DATAPLANE=1 自动接入
```

### 运行全量测试
```bash
cd cw-core

# 编译检查
cargo check --all-targets

# 单元测试 + 几何 0px 对拍 + 命名管道契约 + ONNX 实模型对拍
# （Linux 下如 libonnxruntime.so 不在默认路径，可通过 CW_ORT_DYLIB 指定）
cargo test

# Linux 环境下交叉校验全部 #[cfg(windows)] Win32 代码
cargo check --all-targets --target x86_64-pc-windows-gnu
```

### 作为库被 Tauri 桌面端引用
`autochess/desktop/src-tauri/Cargo.toml` 已通过 path 依赖引入 `cw_core`（`default-features = false`），并与桌面端固定同一 `windows = "0.62"` 版本避免重复绑定：

```toml
cw_core = { path = "../../../cw-core", default-features = false }
```
