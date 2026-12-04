//! cw_core — Honkai: Star Rail / Currency Wars Rust core.
//!
//! Platform layer only: 16:9 geometry, Win32 window probing, lock-free capture, human-like input
//! injection, ONNX vision and the named-pipe data plane.
#![deny(unsafe_op_in_unsafe_fn)]
pub mod action;
pub mod capture;
pub mod game_window;
pub mod geometry;
#[cfg(feature = "pipe-service")]
pub mod pipe_service;
pub mod protocol;
pub mod sim;
#[cfg(feature = "vision")]
pub mod vision;
/// Compile-time crate version.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
/// Crate version (logs / handshake).
pub const fn version() -> &'static str { VERSION }
/// One-shot process init: PerMonitorV2 DPI awareness with read-back verification.
pub fn ensure_process_initialized() -> game_window::DpiAwareness {
    static INIT: std::sync::OnceLock<game_window::DpiAwareness> = std::sync::OnceLock::new();
    *INIT.get_or_init(game_window::init_process_dpi_awareness)
}
/// Common re-exports.
pub mod prelude {
    pub use crate::action::{ensure_foreground, precise_sleep, ActionActor, ActionCommand, ActionConfig,
        ActionError, ActionRecord, ClickButton, ClickMode, DryRunInputDriver, DryRunRecorder, InputDriver,
        WindMouse, WindMouseConfig};
    pub use crate::capture::{CaptureBackend, CaptureError, FrameBuffer, FrameDelta, FrameInfo,
        FrameSnapshot, FrameSource, FrameStamp, MockFrameSource, SharedFrame,
        TripleBuffer, TripleBufferStats, TripleConsumer, TripleProducer};
    #[cfg(feature = "pipe-service")]
    pub use crate::capture::{FrameHub, FrameSubscription};
    pub use crate::game_window::{init_process_dpi_awareness, process_dpi_awareness, DpiAwareness,
        GameWindow, MatchConfig, WindowProbe};
    pub use crate::geometry::{box_center, box_iou, compute_content_rect, get_anchor_pos,
        normalized_box_to_pixels, ContentViewport, Point, Rect, WindowGeometry};
    #[cfg(feature = "pipe-service")]
    pub use crate::pipe_service::{DataPlaneOps, DataPlaneState, NativeOp, NativeRequest, NativeResponse,
        PipeAcl, PipeServiceConfig, DEFAULT_PIPE_NAME, PROTOCOL_VERSION};
    pub use crate::protocol::{project_snapshot, ActionRequest, ActionResponse, Detection,
        ObservationSnapshot, VisionBackend, BRIDGE_SCHEMA_VERSION};
    #[cfg(feature = "vision")]
    pub use crate::vision::{GalleryIndex, OrtRuntime, OrtVisionBackend, SnapshotInference, VisionPipeline,
        YoloOnnxDetector, YoloOptions};
    pub use crate::VERSION;
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn version_is_semver_like_and_prelude_importable() {
        use crate::prelude::*;
        assert_eq!(VERSION.split('.').count(), 3);
        assert_eq!(version(), VERSION);
        assert_eq!(Point::new(1, 2).offset(1, 1), Point::new(2, 3));
    }
    #[test]
    fn end_to_end_capture_geometry_action_pipeline() {
        use crate::action::{ActionConfig, ClickButton, InputDriver};
        use crate::capture::{FrameSource, MockFrameSource};
        use crate::geometry::{Point, Rect, WindowGeometry};
        use crate::protocol::ObservationSnapshot;
        let mut source = MockFrameSource::new(1920, 1080);
        let frame = source.capture().expect("synthetic frame");
        assert_eq!(frame.frame_id, 1);
        let geom = WindowGeometry::new(1, Rect::new(100, 50, 2020, 1130), Rect::new(0, 0, 1920, 1080),
                                       Point::new(100, 50), (1920, 1080));
        let screen = geom.to_screen(960.0, 918.0, Some((1920, 1080)));
        assert_eq!(screen, Point::new(1060, 968));
        let mut driver = crate::action::DryRunInputDriver::new(ActionConfig::dry_run()).with_seed(1);
        driver.click(screen, ClickButton::Left).expect("dry-run click");
        assert_eq!(driver.recorder().count_of("click"), 1);
        let mut snapshot = ObservationSnapshot::from_frame(&frame);
        snapshot.state.insert("id".into(), "prep".into());
        let value = snapshot.to_value();
        assert_eq!(value["state"]["id"], "prep");
        assert_eq!(value["resolution"], serde_json::json!([1920, 1080]));
    }
}
