//! # cw_core — 《崩坏：星穹铁道》货币战争 Rust 核心引擎（Phase 1）
//!
//! 本 crate 是 Python 端 `autochess/core/infra/*` + `autochess/core/agent_bridge/protocol.py`
//! 的 Rust 生产级重写基座，严格对齐既有语义（几何换算为 0 像素误差），并面向
//! `autochess/desktop/src-tauri` 以 path dependency 方式直接复用：
//!
//! ```toml
//! [dependencies]
//! cw_core = { path = "../../cw-core" }
//! ```
//!
//! ## 模块边界
//!
//! | 模块 | 职责 | Python 对应 |
//! |------|------|-------------|
//! | [`geometry`] | 16:9 内容区/黑边补偿、归一化↔客户区↔屏幕坐标、`Rect`/`Point`/IoU/聚类 | `core/infra/geometry.py` |
//! | [`game_window`] | 窗口枚举与标题/类名匹配、客户区几何、DPI、前台判定、受控置前 | `core/infra/game_window.py` |
//! | [`capture`] | `FrameBuffer`/`FrameSource`、无锁三缓冲、Win32 `PrintWindow`/`BitBlt` 后端 | `core/infra/capture.py`、`high_performance_capture.py` |
//! | [`action`] | WindMouse 拟人轨迹、高精度混合睡眠、`SendInput` 类型安全封装与前台守护 | `core/infra/action.py`、`async_action_executor.py` |
//! | [`protocol`] | v1 JSON 协议结构体（observation/action request/response）与 `VisionBackend` 骨架 | `core/agent_bridge/protocol.py` |
//!
//! ## 设计约束
//!
//! * **不修改任何 Python / Tauri 源码**：本 crate 只读复用其语义，独立编译；
//! * **零像素漂移**：Python `int(round(x))` 为银行家舍入，Rust 侧统一 `f64::round_ties_even`；
//! * **安全第一**：真实输入注入前强制校验游戏窗口前台状态，`dry_run` 下仅记录不注入；
//! * **无锁热路径**：采集帧通过三缓冲原子索引轮转跨线程传递，互斥锁不进入帧通路；
//! * **跨平台可编译**：Win32 相关实现以 `cfg(windows)` 分区，非 Windows 提供桩实现，
//!   保证 CI/Linux 容器内 `cargo test` 仍可全绿。
//!
//! ## Phase 2 / Phase 3 接入点
//!
//! * Phase 2（`axum` HTTP 18766）：见 [`protocol::DaemonEndpoint`]、[`protocol::routes`]、
//!   [`protocol::ObservationProvider`]、[`protocol::ActionDispatcher`]、[`protocol::BridgeService`]；
//! * Phase 3（`ort` ONNX）：实现 [`protocol::VisionBackend`]，把 [`capture::FrameBuffer`] 送入推理。

#![deny(unsafe_op_in_unsafe_fn)]
#![warn(missing_docs)]
#![warn(missing_debug_implementations)]

pub mod action;
pub mod capture;
pub mod daemon;
pub mod game_window;
pub mod geometry;
pub mod protocol;
pub mod vision;

/// crate 语义版本（编译期注入）。
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// 取回版本号（供 daemon `/health` 与日志使用）。
pub const fn version() -> &'static str {
    VERSION
}

/// 常用类型与 trait 的统一前置导入。
///
/// ```rust
/// use cw_core::prelude::*;
/// let p = Point::new(960, 540);
/// assert_eq!(p.x, 960);
/// ```
pub mod prelude {
    pub use crate::action::{
        ensure_foreground, precise_sleep, ActionConfig, ActionError, ActionRecord, ClickButton,
        ClickMode, DryRunInputDriver, DryRunRecorder, InputDriver, WindMouse, WindMouseConfig,
    };
    pub use crate::capture::{
        CaptureBackend, CaptureError, FrameBuffer, FrameDelta, FrameInfo, FrameSource,
        MockFrameSource, TripleBuffer, TripleBufferStats, TripleConsumer, TripleProducer,
    };
    pub use crate::game_window::{GameWindow, MatchConfig, WindowProbe};
    pub use crate::geometry::{
        box_center, box_iou, compute_content_rect, get_anchor_pos, normalized_box_to_pixels,
        ContentViewport, Point, Rect, WindowGeometry,
    };
    pub use crate::daemon::{DaemonConfig, DaemonState, SsotQueryProvider};
    pub use crate::vision::{GalleryIndex, OrtVisionBackend, YoloOnnxDetector, YoloOptions};
    pub use crate::protocol::{
        project_snapshot, ActionRequest, ActionResponse, Detection, ObservationSnapshot,
        VisionBackend, BRIDGE_SCHEMA_VERSION, DEFAULT_DAEMON_HOST, DEFAULT_DAEMON_PORT,
    };
    pub use crate::VERSION;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn version_is_semver_like() {
        assert_eq!(VERSION.split('.').count(), 3);
        assert_eq!(version(), VERSION);
    }

    #[test]
    fn prelude_is_importable() {
        use crate::prelude::*;
        assert_eq!(Point::new(1, 2).offset(1, 1), Point::new(2, 3));
    }

    #[test]
    fn end_to_end_capture_geometry_action_pipeline() {
        use crate::action::{ActionConfig, ClickButton, InputDriver};
        use crate::capture::{FrameSource, MockFrameSource};
        use crate::geometry::{Point, Rect, WindowGeometry};
        use crate::protocol::ObservationSnapshot;

        let mut source = MockFrameSource::new(1920, 1080);
        let frame = source.capture().expect("合成帧");
        assert_eq!(frame.frame_id, 1);

        // 捕获帧坐标 -> 屏幕坐标（走真实几何换算）
        let geom = WindowGeometry::new(
            1,
            Rect::new(100, 50, 2020, 1130),
            Rect::new(0, 0, 1920, 1080),
            Point::new(100, 50),
            (1920, 1080),
        );
        let screen = geom.to_screen(960.0, 918.0, Some((1920, 1080)));
        assert_eq!(screen, Point::new(1060, 968));

        // 演练驱动：记录但不注入
        let mut driver =
            crate::action::DryRunInputDriver::new(ActionConfig::dry_run()).with_seed(1);
        driver.click(screen, ClickButton::Left).expect("演练点击");
        assert_eq!(driver.recorder().count_of("click"), 1);

        // 协议快照
        let mut snapshot = ObservationSnapshot::from_frame(&frame);
        snapshot.state.insert("id".into(), "prep".into());
        let value = snapshot.to_value();
        assert_eq!(value["state"]["id"], "prep");
        assert_eq!(value["resolution"], serde_json::json!([1920, 1080]));
    }
}