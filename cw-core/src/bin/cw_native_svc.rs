//! `cw_native_svc` — native data-plane named-pipe server (window, capture, input, vision, estop).
use std::sync::Arc;
use cw_core::action::ActionActor;
use cw_core::pipe_service::{serve, DataPlaneOps, DataPlaneState, NativeOp, PipeServiceConfig};
use cw_core::protocol::VisionBackend;
use serde_json::{json, Value};
/// Win32 bodies only compile on Windows; elsewhere they degrade to an error.
#[cfg(windows)]
macro_rules! platform { ($body:block) => { $body } }
#[cfg(not(windows))]
macro_rules! platform { ($body:block) => { Err("当前平台不支持 Win32".to_string()) } }
/// Minimal base64 encoder (one pure function, no extra dependency).
fn base64_encode(bytes: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = Vec::with_capacity(bytes.len().div_ceil(3) * 4);
    let mut chunks = bytes.chunks_exact(3);
    for c in &mut chunks {
        let n = (u32::from(c[0]) << 16) | (u32::from(c[1]) << 8) | u32::from(c[2]);
        out.extend_from_slice(&[
            T[((n >> 18) & 0x3f) as usize],
            T[((n >> 12) & 0x3f) as usize],
            T[((n >> 6) & 0x3f) as usize],
            T[(n & 0x3f) as usize],
        ]);
    }
    let rem = chunks.remainder();
    if rem.len() == 1 {
        let n = u32::from(rem[0]) << 16;
        out.extend_from_slice(&[T[((n >> 18) & 0x3f) as usize], T[((n >> 12) & 0x3f) as usize], b'=', b'=']);
    } else if rem.len() == 2 {
        let n = (u32::from(rem[0]) << 16) | (u32::from(rem[1]) << 8);
        out.extend_from_slice(&[
            T[((n >> 18) & 0x3f) as usize],
            T[((n >> 12) & 0x3f) as usize],
            T[((n >> 6) & 0x3f) as usize],
            b'=',
        ]);
    }
    // SAFETY: All bytes pushed come from ASCII table `T` or `b'='`.
    unsafe { String::from_utf8_unchecked(out) }
}
struct NativeOps {
    actor: std::sync::Mutex<ActionActor>,
    #[cfg(windows)]
    capture_cache: std::sync::Mutex<Option<(isize, cw_core::capture::Win32Capture, cw_core::capture::FrameBuffer)>>,
    vision_cache: std::sync::Mutex<Option<(String, Arc<cw_core::vision::VisionPipeline>)>>,
}
impl NativeOps {
    fn new(dry_run: bool, abort_flag: Arc<std::sync::atomic::AtomicBool>) -> Self {
        let mut cfg = cw_core::action::ActionConfig::default();
        cfg.dry_run = dry_run;
        Self {
            actor: std::sync::Mutex::new(ActionActor::spawn_with_abort(cfg, Some(abort_flag))),
            #[cfg(windows)]
            capture_cache: std::sync::Mutex::new(None),
            vision_cache: std::sync::Mutex::new(None),
        }
    }
    fn actor(&self) -> Result<std::sync::MutexGuard<'_, ActionActor>, String> {
        self.actor.lock().map_err(|_| "动作执行器锁中毒".to_string())
    }
    fn get_or_load_pipeline(&self, model_path: &str) -> Result<Arc<cw_core::vision::VisionPipeline>, String> {
        let mut guard = self.vision_cache.lock().map_err(|_| "视觉缓存锁中毒".to_string())?;
        if let Some((cached_path, pipeline)) = guard.as_ref() {
            if cached_path == model_path { return Ok(Arc::clone(pipeline)); }
        }
        let detector = cw_core::vision::YoloOnnxDetector::load(model_path, cw_core::vision::YoloOptions::default()).map_err(|e| e.to_string())?;
        let pipeline = Arc::new(cw_core::vision::VisionPipeline::new(detector));
        *guard = Some((model_path.to_string(), Arc::clone(&pipeline)));
        Ok(pipeline)
    }
}
fn probe_window() -> cw_core::game_window::WindowProbe {
    cw_core::game_window::probe_game_window(&cw_core::game_window::MatchConfig::default())
}
/// Resolve click point: normalized coordinates use 16:9 content viewport + client origin (no inverted DPI scaling).
fn resolve_click_point(x: f64, y: f64, normalized: bool, probe: &cw_core::game_window::WindowProbe) -> cw_core::geometry::Point {
    if normalized {
        let anchor = cw_core::geometry::get_anchor_pos((x, y), probe.w, probe.h);
        cw_core::geometry::Point::new(probe.client_x + anchor.x, probe.client_y + anchor.y)
    } else {
        cw_core::geometry::Point::new(cw_core::geometry::round_even(x), cw_core::geometry::round_even(y))
    }
}
/// Parse drag endpoints accepting legacy (`x1_x`/`x1_y`/`x2_x`/`x2_y`), short (`x1`/`y1`/`x2`/`y2`), and `from_x`/`to_x` keys.
fn parse_drag_points(params: &Value) -> Result<(cw_core::geometry::Point, cw_core::geometry::Point), String> {
    let pick = |keys: &[&str]| -> f64 {
        keys.iter().find_map(|k| params.get(*k).and_then(Value::as_f64)).unwrap_or(f64::NAN)
    };
    let (x1, y1) = (pick(&["x1_x", "x1", "from_x"]), pick(&["x1_y", "y1", "from_y"]));
    let (x2, y2) = (pick(&["x2_x", "x2", "to_x"]), pick(&["x2_y", "y2", "to_y"]));
    if !x1.is_finite() || !y1.is_finite() || !x2.is_finite() || !y2.is_finite() {
        return Err("mouse_drag 缺少合法的起点/终点坐标（支持 x1_x/x1_y/x2_x/x2_y 或 x1/y1/x2/y2）".to_string());
    }
    Ok((
        cw_core::geometry::Point::new(cw_core::geometry::round_even(x1), cw_core::geometry::round_even(y1)),
        cw_core::geometry::Point::new(cw_core::geometry::round_even(x2), cw_core::geometry::round_even(y2)),
    ))
}
impl DataPlaneOps for NativeOps {
    fn window_info(&self) -> Result<Value, String> {
        serde_json::to_value(&probe_window()).map_err(|e| e.to_string())
    }
    fn capture_frame(&self) -> Result<Value, String> {
        platform!({
            let hwnd = probe_window().hwnd.ok_or_else(|| "未找到游戏窗口".to_string())?;
            let mut guard = self.capture_cache.lock().map_err(|_| "采集缓存锁中毒".to_string())?;
            let need_new = guard.as_ref().map(|(cached_hwnd, _, _)| *cached_hwnd != hwnd).unwrap_or(true);
            if need_new {
                let source = cw_core::capture::Win32Capture::with_defaults(hwnd).map_err(|e| e.to_string())?;
                *guard = Some((hwnd, source, cw_core::capture::FrameBuffer::new(0, 0)));
            }
            let (_, source, frame) = guard.as_mut().expect("capture cache populated");
            if let Err(e) = cw_core::capture::FrameSource::capture_into(source, frame) {
                *guard = None;
                return Err(e.to_string());
            }
            Ok(json!({ "width": frame.width, "height": frame.height, "stride": frame.stride, "frame_id": frame.frame_id, "timestamp_ms": frame.timestamp_ms, "encoding": "bgra8_base64", "bgra_b64": base64_encode(&frame.bgra) }))
        })
    }
    fn mouse_click(&self, params: &Value, dry_run: bool) -> Result<Value, String> {
        let (x, y) = (params.get("x").and_then(Value::as_f64).unwrap_or(f64::NAN), params.get("y").and_then(Value::as_f64).unwrap_or(f64::NAN));
        if !x.is_finite() || !y.is_finite() { return Err("mouse_click 缺少合法的 x/y".to_string()); }
        let normalized = params.get("normalized").map(cw_core::pipe_service::py_truthy).unwrap_or(false);
        let _ = (dry_run, normalized);
        platform!({
            let probe = probe_window();
            if normalized && (probe.hwnd.is_none() || probe.w <= 0 || probe.h <= 0) {
                return Err("未找到游戏窗口，无法解析归一化点击坐标".to_string());
            }
            let point = resolve_click_point(x, y, normalized, &probe);
            if dry_run { return Ok(json!({ "clicked": false, "dry_run": true, "point": [point.x, point.y] })); }
            self.actor()?.click(point, cw_core::action::ClickButton::Left).map_err(|e| e.to_string())?;
            Ok(json!({ "clicked": true, "point": [point.x, point.y] }))
        })
    }
    fn mouse_drag(&self, params: &Value, dry_run: bool) -> Result<Value, String> {
        let (from, to) = parse_drag_points(params)?;
        if dry_run { return Ok(json!({ "dragged": false, "dry_run": true, "from": [from.x, from.y], "to": [to.x, to.y] })); }
        platform!({
            self.actor()?.drag(from, to).map_err(|e| e.to_string())?;
            Ok(json!({ "dragged": true, "from": [from.x, from.y], "to": [to.x, to.y] }))
        })
    }
    fn vision_infer(&self, params: &Value) -> Result<Value, String> {
        let model_path = params.get("model_path").and_then(Value::as_str).filter(|v| !v.is_empty())
            .ok_or_else(|| "vision_infer 缺少 model_path".to_string())?;
        let pipeline = self.get_or_load_pipeline(model_path)?;
        let (classes, net) = (pipeline.detector().class_names().len(), pipeline.detector().net_size());
        let Some(image_path) = params.get("image_path").and_then(Value::as_str) else {
            return Ok(json!({ "loaded": true, "classes": classes, "net_size": [net.0, net.1] }));
        };
        let frame = cw_core::vision::load_frame_file(image_path).map_err(|e| e.to_string())?;
        let request = cw_core::protocol::InferRequest { conf_threshold: params.get("conf_threshold").and_then(Value::as_f64).map(|v| v as f32), ..Default::default() };
        let worker = cw_core::vision::ObserveWorker::from_shared(pipeline);
        let out = worker.infer_blocking(&frame, &request).map_err(|e| e.to_string())?;
        Ok(json!({ "loaded": true, "classes": classes, "net_size": [net.0, net.1], "detections": out.len(),
            "embeddings": out.embeddings.len(), "gallery_hits": out.gallery_hits.len(),
            "latency_ms": out.latency_ms.iter().map(|(stage, ms)| json!([stage, ms])).collect::<Vec<_>>() }))
    }
}
fn parse_args() -> Result<(PipeServiceConfig, bool), String> {
    let (mut config, mut dry_run) = (PipeServiceConfig::default(), false);
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--pipe" | "--pipe-name" => config.pipe_name = args.next().ok_or("--pipe 需要参数")?,
            "--user-sid" => config.user_sid = Some(args.next().ok_or("--user-sid 需要参数")?),
            "--max-connections" => config.max_connections = Some(args.next().ok_or("--max-connections 需要参数")?.parse().map_err(|e| format!("{e}"))?),
            "--dry-run" => dry_run = true,
            "--allow-remote-clients" => config.reject_remote_clients = false,
            "--help" | "-h" => {
                println!("cw_native_svc [--pipe NAME] [--user-sid SID] [--dry-run] [--max-connections N]");
                std::process::exit(0);
            }
            other => return Err(format!("未知参数: {other}")),
        }
    }
    Ok((config, dry_run))
}
fn main() -> std::process::ExitCode {
    let dpi = cw_core::ensure_process_initialized();
    let (config, dry_run) = parse_args().unwrap_or_else(|message| {
        eprintln!("参数错误: {message}");
        std::process::exit(2);
    });
    println!("cw_native_svc {} 启动: pipe={} dry_run={} protocol={} dpi={}", cw_core::VERSION, config.pipe_name, dry_run, cw_core::pipe_service::PROTOCOL_VERSION, dpi.as_str());
    println!("支持操作: {:?}", NativeOp::all());
    let state = Arc::new(DataPlaneState::new(dry_run));
    let ops = Arc::new(NativeOps::new(dry_run, state.fused_flag()));
    match serve(config, state, ops) {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(err) => { eprintln!("数据面服务异常: {err}"); std::process::ExitCode::FAILURE }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn base64_matches_rfc4648() {
        assert_eq!(base64_encode(b""), "");
        assert_eq!(base64_encode(b"f"), "Zg==");
        assert_eq!(base64_encode(b"fo"), "Zm8=");
        assert_eq!(base64_encode(b"foo"), "Zm9v");
        assert_eq!(base64_encode(b"foobar"), "Zm9vYmFy");
    }
    #[test]
    fn click_point_uses_16_9_viewport_without_inverted_dpi_scaling() {
        let probe = cw_core::game_window::WindowProbe { client_x: 100, client_y: 50, w: 2560, h: 1080, dpi: 144, ..Default::default() };
        // 2560x1080 has 320px pillarbox on each side; (0.5, 0.5) must land at client_x + 1280, client_y + 540 regardless of 150% DPI.
        let center = resolve_click_point(0.5, 0.5, true, &probe);
        assert_eq!((center.x, center.y), (1380, 590));
        let abs = resolve_click_point(500.5, 300.5, false, &probe);
        assert_eq!((abs.x, abs.y), (500, 300));
    }
    #[test]
    fn drag_points_support_legacy_and_standard_keys() {
        let (f1, t1) = parse_drag_points(&json!({"x1_x": 10, "x1_y": 20, "x2_x": 30, "x2_y": 40})).unwrap();
        assert_eq!(((f1.x, f1.y), (t1.x, t1.y)), ((10, 20), (30, 40)));
        let (f2, t2) = parse_drag_points(&json!({"x1": 10, "y1": 20, "x2": 30, "y2": 40})).unwrap();
        assert_eq!(((f2.x, f2.y), (t2.x, t2.y)), ((10, 20), (30, 40)));
        let (f3, t3) = parse_drag_points(&json!({"from_x": 1, "from_y": 2, "to_x": 3, "to_y": 4})).unwrap();
        assert_eq!(((f3.x, f3.y), (t3.x, t3.y)), ((1, 2), (3, 4)));
        assert!(parse_drag_points(&json!({"x1": 10})).is_err());
    }
}
