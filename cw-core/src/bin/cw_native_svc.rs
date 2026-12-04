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
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let n = chunk.iter().enumerate().fold(0u32, |n, (i, b)| n | (u32::from(*b) << (16 - 8 * i)));
        for i in 0..4usize {
            let idx = ((n >> (18 - 6 * i)) & 0x3f) as usize;
            out.push(if i > chunk.len() { '=' } else { T[idx] as char });
        }
    }
    out
}
struct NativeOps { actor: std::sync::Mutex<ActionActor> }
impl NativeOps {
    fn new(dry_run: bool) -> Self {
        let mut cfg = cw_core::action::ActionConfig::default();
        cfg.dry_run = dry_run;
        Self { actor: std::sync::Mutex::new(ActionActor::spawn(cfg)) }
    }
    fn actor(&self) -> Result<std::sync::MutexGuard<'_, ActionActor>, String> {
        self.actor.lock().map_err(|_| "动作执行器锁中毒".to_string())
    }
}
fn probe_window() -> cw_core::game_window::WindowProbe {
    cw_core::game_window::probe_game_window(&cw_core::game_window::MatchConfig::default())
}
impl DataPlaneOps for NativeOps {
    fn window_info(&self) -> Result<Value, String> {
        serde_json::to_value(&probe_window()).map_err(|e| e.to_string())
    }
    fn capture_frame(&self) -> Result<Value, String> {
        platform!({
            let hwnd = probe_window().hwnd.ok_or_else(|| "未找到游戏窗口".to_string())?;
            let mut source = cw_core::capture::Win32Capture::with_defaults(hwnd).map_err(|e| e.to_string())?;
            let frame = cw_core::capture::FrameSource::capture(&mut source).map_err(|e| e.to_string())?;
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
            let scale = if probe.dpi == 0 { 1.0 } else { 96.0 / f64::from(probe.dpi) };
            let at = |v: f64, origin: i32, span: f64| if normalized { (origin as f64 + v * span * scale).round() as i32 } else { v.round() as i32 };
            let point = cw_core::geometry::Point::new(at(x, probe.client_x, f64::from(probe.w)), at(y, probe.client_y, f64::from(probe.h)));
            if dry_run { return Ok(json!({ "clicked": false, "dry_run": true, "point": [point.x, point.y] })); }
            self.actor()?.click(point, cw_core::action::ClickButton::Left).map_err(|e| e.to_string())?;
            Ok(json!({ "clicked": true, "point": [point.x, point.y] }))
        })
    }
    fn mouse_drag(&self, params: &Value, dry_run: bool) -> Result<Value, String> {
        let read_point = |prefix: &str| -> Result<cw_core::geometry::Point, String> {
            let at = |k: String| params.get(k.as_str()).and_then(Value::as_f64).unwrap_or(f64::NAN);
            let (x, y) = (at(format!("{prefix}x")), at(format!("{prefix}y")));
            if !x.is_finite() || !y.is_finite() { return Err(format!("mouse_drag 缺少合法的 {prefix}x/{prefix}y")); }
            Ok(cw_core::geometry::Point::new(x.round() as i32, y.round() as i32))
        };
        let (from, to) = (read_point("x1_")?, read_point("x2_")?);
        if dry_run { return Ok(json!({ "dragged": false, "dry_run": true, "from": [from.x, from.y], "to": [to.x, to.y] })); }
        platform!({
            self.actor()?.drag(from, to).map_err(|e| e.to_string())?;
            Ok(json!({ "dragged": true, "from": [from.x, from.y], "to": [to.x, to.y] }))
        })
    }
    fn vision_infer(&self, params: &Value) -> Result<Value, String> {
        let model_path = params.get("model_path").and_then(Value::as_str).filter(|v| !v.is_empty())
            .ok_or_else(|| "vision_infer 缺少 model_path".to_string())?;
        let detector = cw_core::vision::YoloOnnxDetector::load(model_path, cw_core::vision::YoloOptions::default()).map_err(|e| e.to_string())?;
        let (classes, net) = (detector.class_names().len(), detector.net_size());
        let Some(image_path) = params.get("image_path").and_then(Value::as_str) else {
            return Ok(json!({ "loaded": true, "classes": classes, "net_size": [net.0, net.1] }));
        };
        let frame = cw_core::vision::load_frame_file(image_path).map_err(|e| e.to_string())?;
        let request = cw_core::protocol::InferRequest { conf_threshold: params.get("conf_threshold").and_then(Value::as_f64).map(|v| v as f32), ..Default::default() };
        let worker = cw_core::vision::ObserveWorker::new(cw_core::vision::VisionPipeline::new(detector));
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
    let (config, dry_run) = parse_args().unwrap_or_else(|message| {
        eprintln!("参数错误: {message}");
        std::process::exit(2);
    });
    println!("cw_native_svc {} 启动: pipe={} dry_run={} protocol={}", cw_core::VERSION, config.pipe_name, dry_run, cw_core::pipe_service::PROTOCOL_VERSION);
    println!("支持操作: {:?}", NativeOp::all());
    match serve(config, Arc::new(DataPlaneState::new(dry_run)), Arc::new(NativeOps::new(dry_run))) {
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
}
