//! Native data plane: newline-delimited JSON frames over a SYSTEM + current-user named pipe.
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
pub const DEFAULT_PIPE_NAME: &str = r"\\.\pipe\StarRailAutoChessNativeDataPlane";
pub const PROTOCOL_VERSION: u64 = 1;
/// Max bytes of one framed line.
pub const MAX_LINE_BYTES: usize = 32 * 1024 * 1024;
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NativeOp { Ping, Health, WindowInfo, CaptureFrame, MouseClick, MouseDrag, VisionInfer, EmergencyStop, ResetAbort }
impl NativeOp {
    const NAMES: [&str; 9] = ["ping", "health", "window_info", "capture_frame", "mouse_click", "mouse_drag", "vision_infer", "emergency_stop", "reset_abort"];
    pub fn as_str(self) -> &'static str { Self::NAMES[self as usize] }
    pub fn parse(raw: &str) -> Option<Self> {
        Some(match raw.trim().to_ascii_lowercase().as_str() {
            "ping" | "alive" => NativeOp::Ping,
            "health" | "status" | "healthz" => NativeOp::Health,
            "window_info" | "window" | "geometry" => NativeOp::WindowInfo,
            "capture_frame" | "capture" | "frame" => NativeOp::CaptureFrame,
            "mouse_click" | "click" => NativeOp::MouseClick,
            "mouse_drag" | "drag" => NativeOp::MouseDrag,
            "vision_infer" | "infer" | "vision" => NativeOp::VisionInfer,
            "emergency_stop" | "estop" | "fuse" => NativeOp::EmergencyStop,
            "reset_abort" | "reset" | "rearm" => NativeOp::ResetAbort,
            _ => return None,
        })
    }
    pub fn all() -> [NativeOp; 9] { use NativeOp::*; [Ping, Health, WindowInfo, CaptureFrame, MouseClick, MouseDrag, VisionInfer, EmergencyStop, ResetAbort] }
    pub fn is_mutating(self) -> bool { matches!(self, Self::MouseClick | Self::MouseDrag | Self::VisionInfer) }
}
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum ProtocolError {
    #[error("空协议帧")] Empty,
    #[error("协议帧不是合法 JSON: {0}")] Json(String),
    #[error("协议帧缺少字段: {0}")] MissingField(&'static str),
    #[error("协议版本不匹配: got {got}, want {want}")] VersionMismatch { got: u64, want: u64 },
    #[error("协议帧超长: {0} 字节")] TooLarge(usize),
    #[error("急停已锁存（FUSED），拒绝操作")] Fused,
    #[error("dry_run 只能单调收紧，放宽需先 reset_abort")] DryRunRelaxDenied,
    #[error("放宽 dry_run 需要 confirm=true 显式确认")] DryRunRelaxConfirmRequired,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct NativeRequest { pub id: u64, pub op: String, pub v: u64, pub params: Value }
impl Default for NativeRequest {
    fn default() -> Self { Self { id: 0, op: String::new(), v: PROTOCOL_VERSION, params: Value::Object(Map::new()) } }
}
impl NativeRequest {
    pub fn new(op: NativeOp) -> Self { Self { op: op.as_str().to_string(), ..Self::default() } }
    pub fn with_id(mut self, id: u64) -> Self { self.id = id; self }
    pub fn with_param(mut self, key: &str, value: impl Into<Value>) -> Self {
        if !self.params.is_object() { self.params = Value::Object(Map::new()); }
        if let Some(map) = self.params.as_object_mut() { map.insert(key.to_string(), value.into()); }
        self
    }
    pub fn parsed_op(&self) -> Option<NativeOp> { NativeOp::parse(&self.op) }
    pub fn param(&self, key: &str) -> Option<&Value> { self.params.get(key) }
    pub fn param_bool(&self, key: &str) -> Option<bool> { self.param(key).map(py_truthy) }
    pub fn param_f64(&self, key: &str) -> Option<f64> { let v = self.param(key)?; v.as_f64().or_else(|| v.as_i64().map(|i| i as f64)) }
    pub fn to_value(&self) -> Value { serde_json::to_value(self).unwrap_or(Value::Null) }
    pub fn encode_line(&self) -> Vec<u8> { line_bytes(&self.to_value()) }
    pub fn parse_line(line: &str) -> Result<Self, ProtocolError> { Self::from_value(&parse_obj(line)?) }
    pub fn from_value(value: &Value) -> Result<Self, ProtocolError> {
        let obj = value.as_object().ok_or_else(|| ProtocolError::Json("帧根节点不是对象".into()))?;
        let op = obj.get("op").and_then(Value::as_str).ok_or(ProtocolError::MissingField("op"))?.trim();
        let v = match obj.get("v") {
            None => PROTOCOL_VERSION,
            Some(raw_v) => raw_v.as_u64().ok_or_else(|| ProtocolError::Json("字段 v 必须是非负整数".into()))?,
        };
        if op.is_empty() { return Err(ProtocolError::MissingField("op")); }
        if v != PROTOCOL_VERSION { return Err(ProtocolError::VersionMismatch { got: v, want: PROTOCOL_VERSION }); }
        let params = obj.get("params").cloned().unwrap_or_else(|| Value::Object(Map::new()));
        Ok(Self { id: obj_u64(obj, "id", 0), op: op.to_string(), v, params })
    }
}
/// Empty optional fields are omitted on the wire.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct NativeResponse {
    pub id: u64, pub op: String, pub ok: bool,
    #[serde(skip_serializing_if = "Value::is_null")] pub result: Value,
    #[serde(skip_serializing_if = "String::is_empty")] pub reason: String,
    #[serde(skip_serializing_if = "String::is_empty")] pub message: String,
    /// The op was accepted but deliberately not executed (e.g. `dry_run`).
    #[serde(skip_serializing_if = "is_false")] pub skipped: bool,
    pub dry_run: bool, pub fused: bool,
}
/// `skip_serializing_if` helper: `false` is the default and stays off the wire.
fn is_false(value: &bool) -> bool { !*value }
impl NativeResponse {
    pub fn success(request: &NativeRequest, state: &DataPlaneState, result: Value) -> Self {
        Self { id: request.id, op: request.op.clone(), ok: true, result, message: "ok".into(), dry_run: state.dry_run(), fused: state.is_fused(), ..Default::default() }
    }
    pub fn failure(request: &NativeRequest, state: &DataPlaneState, reason: impl Into<String>, message: impl Into<String>) -> Self {
        Self { id: request.id, op: request.op.clone(), reason: reason.into(), message: message.into(), dry_run: state.dry_run(), fused: state.is_fused(), ..Default::default() }
    }
    /// Accepted-but-not-executed receipt (`skipped: true` + machine-readable `reason`).
    pub fn skipped(request: &NativeRequest, state: &DataPlaneState, reason: impl Into<String>, result: Value) -> Self {
        Self { id: request.id, op: request.op.clone(), ok: true, result, message: "skipped".into(),
               reason: reason.into(), skipped: true, dry_run: state.dry_run(), fused: state.is_fused() }
    }
    pub fn to_value(&self) -> Value { serde_json::to_value(self).unwrap_or(Value::Null) }
    pub fn encode_line(&self) -> Vec<u8> { line_bytes(&self.to_value()) }
    pub fn parse_line(line: &str) -> Result<Self, ProtocolError> {
        let value = parse_obj(line)?;
        let obj = value.as_object().ok_or_else(|| ProtocolError::Json("帧根节点不是对象".into()))?;
        let text = |k: &str| obj.get(k).and_then(Value::as_str).unwrap_or_default().to_string();
        let flag = |k: &str| obj.get(k).map(py_truthy).unwrap_or(false);
        let result = obj.get("result").cloned().unwrap_or(Value::Null);
        Ok(Self { id: obj_u64(obj, "id", 0), op: text("op"), ok: flag("ok"), result, reason: text("reason"), message: text("message"),
                  skipped: flag("skipped"), dry_run: flag("dry_run"), fused: flag("fused") })
    }
}
pub fn py_truthy(value: &Value) -> bool {
    match value {
        Value::Null => false, Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().map(|v| v != 0.0).unwrap_or(true),
        Value::String(s) => !s.is_empty(), Value::Array(a) => !a.is_empty(), Value::Object(o) => !o.is_empty(),
    }
}
fn obj_u64(obj: &Map<String, Value>, key: &str, fallback: u64) -> u64 { obj.get(key).and_then(Value::as_i64).unwrap_or(fallback as i64).max(0) as u64 }
fn parse_obj(line: &str) -> Result<Value, ProtocolError> {
    let trimmed = line.trim();
    if trimmed.is_empty() { return Err(ProtocolError::Empty); }
    if trimmed.len() > MAX_LINE_BYTES { return Err(ProtocolError::TooLarge(trimmed.len())); }
    serde_json::from_str(trimmed).map_err(|e| ProtocolError::Json(e.to_string()))
}
fn line_bytes(value: &Value) -> Vec<u8> { let mut bytes = serde_json::to_vec(value).unwrap_or_default(); bytes.push(b'\n'); bytes }
/// Safety state: one-way `dry_run` tightening plus a FUSED latch.
///
/// `dry_run` lives behind an [`Arc<AtomicBool>`] so the input actor
/// ([`crate::action::ActionActor`]) reads the very same latch before every action instead of
/// keeping a start-up copy.
#[derive(Debug)]
pub struct DataPlaneState { dry_run: Arc<AtomicBool>, fused: Arc<AtomicBool>, abort_epoch: AtomicU64, relax_count: AtomicU64, frame_seq: AtomicU64, started_ms: f64, max_instances: u32 }
impl Default for DataPlaneState { fn default() -> Self { Self::new(false) } }
impl DataPlaneState {
    pub fn new(dry_run: bool) -> Self {
        Self { dry_run: Arc::new(AtomicBool::new(dry_run)), fused: Arc::new(AtomicBool::new(false)), abort_epoch: AtomicU64::new(0),
               relax_count: AtomicU64::new(0), frame_seq: AtomicU64::new(0), started_ms: crate::capture::now_ms(), max_instances: 8 }
    }
    pub fn dry_run(&self) -> bool { self.dry_run.load(Ordering::Acquire) }
    /// The single `dry_run` authority handed to the input actor.
    pub fn dry_run_flag(&self) -> Arc<AtomicBool> { Arc::clone(&self.dry_run) }
    pub fn is_fused(&self) -> bool { self.fused.load(Ordering::Acquire) }
    pub fn fused_flag(&self) -> Arc<AtomicBool> { Arc::clone(&self.fused) }
    pub fn abort_epoch(&self) -> u64 { self.abort_epoch.load(Ordering::Acquire) }
    /// How many `reset_abort` calls have relaxed `dry_run` to live input (audit counter).
    pub fn relax_count(&self) -> u64 { self.relax_count.load(Ordering::Acquire) }
    pub fn frame_seq(&self) -> u64 { self.frame_seq.load(Ordering::Acquire) }
    pub fn max_instances(&self) -> u32 { self.max_instances }
    pub fn bump_frame(&self) -> u64 { self.frame_seq.fetch_add(1, Ordering::AcqRel) + 1 }
    pub fn uptime_ms(&self) -> f64 { (crate::capture::now_ms() - self.started_ms).max(0.0) }
    pub fn with_max_instances(mut self, value: u32) -> Self { self.max_instances = value.max(1); self }
    /// One-way: relaxing needs `reset_abort`.
    pub fn request_dry_run(&self, desired: bool) -> Result<bool, ProtocolError> {
        if desired { self.dry_run.store(true, Ordering::Release); return Ok(true); }
        if self.dry_run() { return Err(ProtocolError::DryRunRelaxDenied); }
        Ok(false)
    }
    pub fn fuse(&self) -> bool { self.fused.swap(true, Ordering::AcqRel) }
    /// Clear only the FUSED latch: `dry_run` is left exactly as it was.
    pub fn clear_fused(&self) -> bool {
        let was_fused = self.fused.swap(false, Ordering::AcqRel);
        if was_fused { self.abort_epoch.fetch_add(1, Ordering::AcqRel); }
        was_fused
    }
    /// Clear the latch and optionally relax `dry_run`; `(was_fused, was_dry_run, dry_run)`.
    ///
    /// Clearing FUSED and widening `dry_run` are two different safety decisions: when
    /// `relax_dry_run == false`, `dry_run` keeps its current value; only when
    /// `relax_dry_run == true` (gated by `confirm == true` in [`Self::reset_abort_confirmed`])
    /// is `dry_run` cleared to `false`.
    pub fn reset_abort(&self, relax_dry_run: bool) -> (bool, bool, bool) {
        let (was_fused, was_dry) = (self.fused.swap(false, Ordering::AcqRel), self.dry_run());
        if relax_dry_run {
            self.dry_run.store(false, Ordering::Release);
            self.relax_count.fetch_add(1, Ordering::AcqRel);
        }
        self.abort_epoch.fetch_add(1, Ordering::AcqRel);
        (was_fused, was_dry, self.dry_run())
    }
    /// [`Self::reset_abort`] with the relaxation gate: widening `dry_run` requires
    /// `confirm == true` and emits an audit record. Clearing FUSED alone never needs confirmation.
    pub fn reset_abort_confirmed(&self, relax_dry_run: bool, confirm: bool) -> Result<(bool, bool, bool), ProtocolError> {
        if relax_dry_run && !confirm { return Err(ProtocolError::DryRunRelaxConfirmRequired); }
        let outcome = self.reset_abort(relax_dry_run);
        if relax_dry_run {
            tracing::warn!(
                target: "cw_core::audit", op = "reset_abort", relax_dry_run = true, confirm = true,
                was_fused = outcome.0, was_dry_run = outcome.1, dry_run = outcome.2,
                abort_epoch = self.abort_epoch(), relax_count = self.relax_count(),
                "审计: 已显式确认放宽 dry_run（演练态 -> 实时输入）"
            );
        } else if outcome.0 {
            tracing::info!(target: "cw_core::audit", op = "reset_abort", was_fused = true, dry_run = outcome.2,
                abort_epoch = self.abort_epoch(), "审计: 清除 FUSED 锁存，dry_run 保持单调收紧");
        }
        Ok(outcome)
    }
    pub fn allows(&self, op: NativeOp) -> bool {
        !self.is_fused() || matches!(op, NativeOp::Ping | NativeOp::Health | NativeOp::EmergencyStop | NativeOp::ResetAbort)
    }
    pub fn health_value(&self, pipe_name: &str) -> Value {
        json!({
            "service": "cw_native_svc", "version": crate::VERSION, "protocol": PROTOCOL_VERSION,
            "pipe": pipe_name, "dry_run": self.dry_run(), "fused": self.is_fused(),
            "abort_epoch": self.abort_epoch(), "relax_count": self.relax_count(),
            "frame_seq": self.frame_seq(), "uptime_ms": self.uptime_ms(),
            "ops": NativeOp::all().iter().map(|op| op.as_str()).collect::<Vec<_>>() })
    }
}
pub trait DataPlaneOps: Send + Sync {
    fn window_info(&self) -> Result<Value, String> { Err("window_info 未实现".into()) }
    fn capture_frame(&self) -> Result<Value, String> { Err("capture_frame 未实现".into()) }
    fn capture_frame_with_params(&self, _params: &Value) -> Result<Value, String> { self.capture_frame() }
    fn mouse_click(&self, _params: &Value, _dry_run: bool) -> Result<Value, String> { Err("mouse_click 未实现".into()) }
    fn mouse_drag(&self, _params: &Value, _dry_run: bool) -> Result<Value, String> { Err("mouse_drag 未实现".into()) }
    fn vision_infer(&self, _params: &Value) -> Result<Value, String> { Err("vision_infer 未实现".into()) }
}
#[derive(Debug, Default)]
pub struct NullDataPlaneOps;
impl DataPlaneOps for NullDataPlaneOps {}
/// Turn one request into one response (pure, testable).
pub fn dispatch(request: &NativeRequest, state: &DataPlaneState, ops: &dyn DataPlaneOps, pipe_name: &str) -> NativeResponse {
    let Some(op) = request.parsed_op() else {
        return NativeResponse::failure(request, state, "unknown_op", format!("未知操作: {}", request.op));
    };
    if !state.allows(op) { return NativeResponse::failure(request, state, "fused", "急停已锁存（FUSED），拒绝操作"); }
    let result = match op {
        NativeOp::Ping => json!({ "pong": true, "ts": crate::capture::now_ms() }),
        NativeOp::Health => state.health_value(pipe_name),
        NativeOp::EmergencyStop => json!({ "fused": true, "already_fused": state.fuse() }),
        NativeOp::ResetAbort => {
            // Clearing FUSED is safe and unconditional; relaxing `dry_run` is a separate,
            // explicitly confirmed and audited operation.
            let relax = request.param_bool("relax_dry_run").unwrap_or(false);
            let confirm = request.param_bool("confirm").unwrap_or(false);
            match state.reset_abort_confirmed(relax, confirm) {
                Ok((was_fused, was_dry, now_dry)) => json!({
                    "fused": false, "was_fused": was_fused, "was_dry_run": was_dry, "dry_run": now_dry,
                    "relax_dry_run": relax, "confirmed": relax && confirm, "audited": relax,
                    "relax_count": state.relax_count() }),
                Err(err) => return NativeResponse::failure(request, state, "reset_abort_confirm_required", err.to_string()),
            }
        }
        _ => {
            // Optional one-way tightening; relaxing is refused.
            if let Some(desired) = request.param_bool("dry_run") {
                if let Err(err) = state.request_dry_run(desired) {
                    return NativeResponse::failure(request, state, "dry_run_relax_denied", err.to_string());
                }
            }
            let outcome = match op {
                NativeOp::WindowInfo => ops.window_info(),
                NativeOp::CaptureFrame => ops.capture_frame_with_params(&request.params),
                NativeOp::MouseClick => ops.mouse_click(&request.params, state.dry_run()),
                NativeOp::MouseDrag => ops.mouse_drag(&request.params, state.dry_run()),
                _ => ops.vision_infer(&request.params),
            };
            let mut value = match outcome {
                Ok(v) => v,
                Err(m) => {
                    let reason = if state.is_fused() { "fused" } else { "op_failed" };
                    return NativeResponse::failure(request, state, reason, m);
                }
            };
            if state.dry_run() { if let Some(map) = value.as_object_mut() { map.insert("dry_run".into(), Value::Bool(true)); } }
            value
        }
    };
    let mut response = NativeResponse::success(request, state, result);
    // An op may report "accepted but not executed" (e.g. `mouse_click` under dry_run); lift that
    // marker to the envelope so clients never have to dig into `result` for `skipped`/`reason`.
    let skip_reason = response.result.as_object()
        .filter(|object| object.get("skipped").map(py_truthy).unwrap_or(false))
        .map(|object| object.get("reason").and_then(Value::as_str).unwrap_or("skipped").to_string());
    if let Some(reason) = skip_reason { response = NativeResponse::skipped(request, state, reason, response.result); }
    response
}
/// Encode one outbound frame, downgrading an over-long payload to a `frame_too_large` error.
///
/// The wire protocol is line-framed: a truncated/oversized frame would desynchronize the client
/// parser, so an over-limit response is always replaced by a small, parseable error frame.
pub fn encode_response_bounded(response: &NativeResponse, state: &DataPlaneState) -> Vec<u8> {
    let bytes = response.encode_line();
    if bytes.len() <= MAX_LINE_BYTES {
        return bytes;
    }
    let mut req_ctx = NativeRequest::default();
    req_ctx.id = response.id;
    req_ctx.op = response.op.clone();
    let too_large = NativeResponse::failure(
        &req_ctx,
        state,
        "frame_too_large",
        format!("响应帧 {} 字节超过上限 {} 字节", bytes.len(), MAX_LINE_BYTES),
    );
    too_large.encode_line()
}
/// Best-effort request context for a frame that failed to parse.
///
/// A malformed frame still usually carries `id`/`op`; echoing them back lets the client correlate
/// the error response instead of guessing which request failed.
pub fn recover_request_context(line: &str) -> NativeRequest {
    let trimmed = line.trim();
    let mut request = NativeRequest::default();
    // Oversized frames are rejected before parsing; do not parse them twice.
    if trimmed.is_empty() || trimmed.len() > 64 * 1024 { return request; }
    let Ok(value) = serde_json::from_str::<Value>(trimmed) else { return request };
    if let Some(id) = value.get("id").and_then(Value::as_i64) { request.id = id.max(0) as u64; }
    if let Some(op) = value.get("op").and_then(Value::as_str) { request.op = op.trim().to_string(); }
    request
}
/// Handle one line of text, returning one response line (with `\n`).
pub fn handle_line(line: &str, state: &DataPlaneState, ops: &dyn DataPlaneOps, pipe_name: &str) -> String {
    let response = match NativeRequest::parse_line(line) {
        Ok(request) => dispatch(&request, state, ops, pipe_name),
        Err(e) => NativeResponse::failure(&recover_request_context(line), state, "protocol_error", e.to_string()),
    };
    String::from_utf8_lossy(&encode_response_bounded(&response, state)).to_string()
}
/// SDDL granting SYSTEM and one user full access (no inheritance).
pub fn user_scoped_sddl(user_sid: &str) -> String { format!("D:P(A;;GA;;;SY)(A;;GA;;;{})", user_sid.trim()) }
/// Validate `S-1-...` SID text so it cannot inject SDDL.
pub fn is_valid_sid(sid: &str) -> bool {
    let Some(rest) = sid.trim().strip_prefix("S-1-") else { return false };
    let parts: Vec<&str> = rest.split('-').collect();
    rest.len() <= 96 && parts.len() >= 2 && parts.iter().all(|p| !p.is_empty() && p.len() <= 10 && p.bytes().all(|c| c.is_ascii_digit()))
}
/// Resolved pipe ACL (SDDL + user SID).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PipeAcl { pub sddl: String, pub user_sid: String }
impl PipeAcl {
    pub fn for_user(user_sid: &str) -> Result<Self, ProtocolError> {
        if !is_valid_sid(user_sid) { return Err(ProtocolError::MissingField("user_sid")); }
        Ok(Self { sddl: user_scoped_sddl(user_sid), user_sid: user_sid.trim().to_string() })
    }
    /// Whether Everyone / Authenticated Users / Builtin Users are excluded.
    pub fn is_user_scoped(&self) -> bool {
        let sddl = self.sddl.to_ascii_uppercase();
        sddl.starts_with("D:P") && sddl.contains("(A;;GA;;;SY)") && !sddl.contains(";;;WD)") && !sddl.contains(";;;AU)") && !sddl.contains(";;;BU)")
    }
}
#[derive(Debug, thiserror::Error)]
pub enum PipeError {
    #[error("当前平台不支持 Windows 命名管道: {0}")] Unsupported(&'static str),
    #[error("Win32 {api} 失败: {code}")] Win32 { api: &'static str, code: i32 },
    #[error("安全描述符构造失败: {0}")] Security(String),
}
#[derive(Clone, Debug)]
pub struct PipeServiceConfig { pub pipe_name: String, pub user_sid: Option<String>, pub max_connections: Option<u64>, pub reject_remote_clients: bool }
impl Default for PipeServiceConfig {
    fn default() -> Self {
        Self { pipe_name: DEFAULT_PIPE_NAME.to_string(), user_sid: None, max_connections: None, reject_remote_clients: true }
    }
}
impl PipeServiceConfig {
    pub fn with_pipe_name(mut self, name: impl Into<String>) -> Self { self.pipe_name = name.into(); self }
    pub fn with_user_sid(mut self, sid: impl Into<String>) -> Self { self.user_sid = Some(sid.into()); self }
    pub fn with_max_connections(mut self, value: u64) -> Self { self.max_connections = Some(value); self }
}
pub mod util {
    /// Split complete `\n` frames, keeping a partial tail buffered.
    ///
    /// One linear scan over the buffer and exactly one `drain` at the end: the previous
    /// `position`+`drain` loop was O(n²) because every frame shifted the remaining bytes.
    pub fn drain_lines(buffer: &mut Vec<u8>) -> Vec<String> {
        let mut lines = Vec::new();
        let mut consumed = 0usize;
        for (idx, byte) in buffer.iter().enumerate() {
            if *byte != b'\n' {
                continue;
            }
            let text = String::from_utf8_lossy(&buffer[consumed..idx]).trim().to_string();
            if !text.is_empty() {
                lines.push(text);
            }
            consumed = idx + 1;
        }
        if consumed > 0 {
            buffer.drain(..consumed);
        }
        lines
    }
}
/// Zeroed operation histogram (health observability).
pub fn op_histogram() -> BTreeMap<&'static str, u32> { NativeOp::all().iter().map(|op| (op.as_str(), 0u32)).collect() }
/// Resolve the current process user SID (Windows only).
pub fn current_user_sid() -> Option<String> {
    #[cfg(windows)]
    { winp::current_user_sid() }
    #[cfg(not(windows))]
    { None }
}
/// Run the named-pipe server (blocks until `max_connections` is reached).
pub fn serve(config: PipeServiceConfig, state: Arc<DataPlaneState>, ops: Arc<dyn DataPlaneOps>) -> Result<(), PipeError> {
    #[cfg(windows)]
    { winp::serve(config, state, ops) }
    #[cfg(not(windows))]
    { let _ = (config, state, ops); Err(PipeError::Unsupported("named_pipe")) }
}
#[cfg(windows)]
pub use winp::PipeSecurity as UserScopedSecurity;
#[cfg(windows)]
mod winp {
    use super::*;
    use std::ffi::c_void;
    use windows::core::{PCWSTR, PWSTR};
    use windows::Win32::Foundation::{CloseHandle, LocalFree, ERROR_NO_DATA, ERROR_OPERATION_ABORTED, ERROR_PIPE_BUSY, ERROR_PIPE_CONNECTED, ERROR_PIPE_NOT_CONNECTED, HANDLE, HLOCAL};
    use windows::Win32::Security::Authorization::{ConvertSidToStringSidW, ConvertStringSecurityDescriptorToSecurityDescriptorW};
    use windows::Win32::Security::{GetTokenInformation, PSECURITY_DESCRIPTOR, PSID, SECURITY_ATTRIBUTES, TOKEN_QUERY, TOKEN_USER, TokenUser};
    use windows::Win32::Storage::FileSystem::{FlushFileBuffers, ReadFile, WriteFile, FILE_FLAGS_AND_ATTRIBUTES, FILE_FLAG_FIRST_PIPE_INSTANCE};
    use windows::Win32::System::Pipes::{ConnectNamedPipe, CreateNamedPipeW, DisconnectNamedPipe, PIPE_READMODE_BYTE, PIPE_REJECT_REMOTE_CLIENTS, PIPE_TYPE_BYTE, PIPE_WAIT};
    use windows::Win32::System::Threading::{GetCurrentProcess, OpenProcessToken};
    fn to_wide(value: &str) -> Vec<u16> { value.encode_utf16().chain(std::iter::once(0)).collect() }
    fn last_error_code() -> i32 { unsafe { windows::Win32::Foundation::GetLastError().0 as i32 } }
    /// Owns the SD memory handed to Win32 kernel objects (named pipe / SHM file mapping).
    pub struct PipeSecurity { descriptor: PSECURITY_DESCRIPTOR, pub(crate) attributes: SECURITY_ATTRIBUTES }
    impl Drop for PipeSecurity {
        fn drop(&mut self) { if !self.descriptor.0.is_null() { unsafe { let _ = LocalFree(Some(HLOCAL(self.descriptor.0 as *mut c_void))); } } }
    }
    impl PipeSecurity {
        pub fn current_user() -> Result<Self, PipeError> {
            let sid = match current_user_sid() {
                Some(sid) if is_valid_sid(&sid) => sid,
                Some(sid) => return Err(PipeError::Security(format!("非法用户 SID: {sid}"))),
                None => return Err(PipeError::Security("无法解析当前用户 SID".to_string())),
            };
            Self::from_sddl(&user_scoped_sddl(&sid))
        }
        pub fn attributes(&self) -> &SECURITY_ATTRIBUTES { &self.attributes }
        pub(crate) fn from_sddl(sddl: &str) -> Result<Self, PipeError> {
            let wide = to_wide(sddl);
            let mut descriptor = PSECURITY_DESCRIPTOR::default();
            unsafe { ConvertStringSecurityDescriptorToSecurityDescriptorW(PCWSTR(wide.as_ptr()), 1, &mut descriptor, None) }
                .map_err(|e| PipeError::Security(format!("ConvertStringSecurityDescriptor: {e}")))?;
            let attributes = SECURITY_ATTRIBUTES { nLength: std::mem::size_of::<SECURITY_ATTRIBUTES>() as u32, lpSecurityDescriptor: descriptor.0, bInheritHandle: windows::core::BOOL(0) };
            Ok(Self { descriptor, attributes })
        }
    }
    pub(crate) fn current_user_sid() -> Option<String> {
        unsafe {
            let mut token = HANDLE::default();
            if OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut token).is_err() { return None; }
            let mut size: u32 = 0;
            let _ = GetTokenInformation(token, TokenUser, None, 0, &mut size);
            if size == 0 { let _ = CloseHandle(token); return None; }
            let mut buffer = vec![0u8; size as usize];
            let ok = GetTokenInformation(token, TokenUser, Some(buffer.as_mut_ptr() as *mut c_void), size, &mut size);
            let _ = CloseHandle(token);
            if ok.is_err() { return None; }
            sid_to_string((*(buffer.as_ptr() as *const TOKEN_USER)).User.Sid)
        }
    }
    fn sid_to_string(sid: PSID) -> Option<String> {
        let mut raw = PWSTR::null();
        unsafe {
            ConvertSidToStringSidW(sid, &mut raw).ok()?;
            let text = raw.to_string().ok();
            let _ = LocalFree(Some(HLOCAL(raw.0 as *mut c_void)));
            text
        }
    }
    pub(crate) fn serve(config: PipeServiceConfig, state: Arc<DataPlaneState>, ops: Arc<dyn DataPlaneOps>) -> Result<(), PipeError> {
        let sid = match config.user_sid.clone().or_else(current_user_sid) {
            Some(sid) if is_valid_sid(&sid) => sid,
            Some(sid) => return Err(PipeError::Security(format!("非法用户 SID: {sid}"))),
            None => return Err(PipeError::Security("无法解析当前用户 SID".to_string())),
        };
        let security = PipeSecurity::from_sddl(&user_scoped_sddl(&sid))?;
        let (wide_name, mut handled, mut first_instance) = (to_wide(&config.pipe_name), 0u64, true);
        let mut workers: Vec<std::thread::JoinHandle<()>> = Vec::new();
        loop {
            let mut mode = PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT;
            if config.reject_remote_clients { mode |= PIPE_REJECT_REMOTE_CLIENTS; }
            // 3 = PIPE_ACCESS_DUPLEX; enforce FILE_FLAG_FIRST_PIPE_INSTANCE on first create to block pipe squatting.
            let open_mode = if first_instance {
                FILE_FLAGS_AND_ATTRIBUTES(3 | FILE_FLAG_FIRST_PIPE_INSTANCE.0)
            } else {
                FILE_FLAGS_AND_ATTRIBUTES(3)
            };
            let handle = unsafe {
                CreateNamedPipeW(PCWSTR(wide_name.as_ptr()), open_mode, mode, state.max_instances(), 64 * 1024, 64 * 1024, 0, Some(&security.attributes))
            };
            if handle.is_invalid() {
                let code = last_error_code();
                if !first_instance && code == ERROR_PIPE_BUSY.0 as i32 {
                    workers.retain(|w| !w.is_finished());
                    std::thread::sleep(std::time::Duration::from_millis(10));
                    continue;
                }
                return Err(PipeError::Win32 { api: "CreateNamedPipeW", code });
            }
            first_instance = false;
            // Connection races are routine: a client may connect during the blocking call
            // (ERROR_PIPE_CONNECTED) or disappear just before it (ERROR_NO_DATA /
            // ERROR_PIPE_NOT_CONNECTED / ERROR_OPERATION_ABORTED). Only a genuinely unexpected
            // error may take the whole service down.
            if unsafe { ConnectNamedPipe(handle, None) }.is_err() {
                let code = last_error_code();
                if (code as u32) != ERROR_PIPE_CONNECTED.0 {
                    unsafe { let _ = DisconnectNamedPipe(handle); let _ = CloseHandle(handle); }
                    let benign = [ERROR_NO_DATA.0, ERROR_PIPE_NOT_CONNECTED.0, ERROR_OPERATION_ABORTED.0].contains(&(code as u32));
                    if benign {
                        // Drop this instance, keep serving: never exit on a client teardown.
                        tracing::debug!(target: "cw_core::pipe_service", code, "客户端在连接建立前关闭，回收管道实例后继续服务");
                        workers.retain(|w| !w.is_finished());
                        continue;
                    }
                    return Err(PipeError::Win32 { api: "ConnectNamedPipe", code });
                }
            }
            // Spawn a dedicated worker per connected client so emergency_stop is never blocked by long ops.
            let raw_handle = handle.0 as usize;
            let (st, op_ref, pname) = (Arc::clone(&state), Arc::clone(&ops), config.pipe_name.clone());
            workers.retain(|w| !w.is_finished());
            if let Ok(worker) = std::thread::Builder::new().name("cw-pipe-client".into()).spawn(move || {
                let h = HANDLE(raw_handle as *mut c_void);
                serve_client(h, &st, op_ref.as_ref(), &pname);
                unsafe { let _ = DisconnectNamedPipe(h); let _ = CloseHandle(h); }
            }) {
                workers.push(worker);
            } else {
                serve_client(handle, &state, ops.as_ref(), &config.pipe_name);
                unsafe { let _ = DisconnectNamedPipe(handle); let _ = CloseHandle(handle); }
            }
            handled += 1;
            if config.max_connections.is_some_and(|limit| handled >= limit) {
                for worker in workers { let _ = worker.join(); }
                return Ok(());
            }
        }
    }
    fn serve_client(handle: HANDLE, state: &DataPlaneState, ops: &dyn DataPlaneOps, pipe_name: &str) {
        let (mut pending, mut chunk) = (Vec::new(), vec![0u8; 8192]);
        loop {
            let mut read: u32 = 0;
            if unsafe { ReadFile(handle, Some(&mut chunk), Some(&mut read), None) }.is_err() || read == 0 { break; }
            pending.extend_from_slice(&chunk[..read as usize]);
            if pending.len() > MAX_LINE_BYTES {
                let response = NativeResponse::failure(&NativeRequest::default(), state, "frame_too_large", "帧超长");
                let _ = write_all(handle, &response.encode_line());
                let _ = unsafe { FlushFileBuffers(handle) };
                break;
            }
            for line in util::drain_lines(&mut pending) {
                let mut bytes = handle_line(&line, state, ops, pipe_name).into_bytes();
                // Defence in depth: `handle_line` is already bounded, but a frame must never
                // exceed the protocol limit on the wire.
                if bytes.len() > MAX_LINE_BYTES {
                    bytes = encode_response_bounded(
                        &NativeResponse::failure(&NativeRequest::default(), state, "frame_too_large", "响应帧超长"),
                        state,
                    );
                }
                if !write_all(handle, &bytes) { return; }
            }
        }
        let _ = unsafe { FlushFileBuffers(handle) };
    }
    fn write_all(handle: HANDLE, mut data: &[u8]) -> bool {
        while !data.is_empty() {
            let mut written: u32 = 0;
            if unsafe { WriteFile(handle, Some(data), Some(&mut written), None) }.is_err() || written == 0 {
                return false;
            }
            data = &data[written as usize..];
        }
        true
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drain_lines_keeps_partial_tail_and_consumes_complete_frames() {
        let mut buffer: Vec<u8> = b"{\"op\":\"pi".to_vec();
        assert!(util::drain_lines(&mut buffer).is_empty(), "半包不得被交付");
        buffer.extend_from_slice(b"ng\"}\n  \n{\"op\":\"health\"}\n{\"op\":".as_slice());
        let lines = util::drain_lines(&mut buffer);
        assert_eq!(lines, vec!["{\"op\":\"ping\"}".to_string(), "{\"op\":\"health\"}".to_string()]);
        assert_eq!(buffer, b"{\"op\":".to_vec(), "只保留未完成的尾帧");
        // Empty buffer stays empty and is never drained spuriously.
        assert!(util::drain_lines(&mut buffer).is_empty());
        assert_eq!(buffer, b"{\"op\":".to_vec());
    }

    #[test]
    fn drain_lines_is_linear_for_many_frames() {
        let mut buffer: Vec<u8> = Vec::new();
        for i in 0..20_000u32 {
            buffer.extend_from_slice(format!("{{\"id\":{i}}}\n").as_bytes());
        }
        let start = std::time::Instant::now();
        let lines = util::drain_lines(&mut buffer);
        let elapsed = start.elapsed();
        assert_eq!(lines.len(), 20_000);
        assert!(buffer.is_empty());
        // O(n²) byte shifting on 20k frames took seconds; linear scan stays well under that.
        assert!(elapsed < std::time::Duration::from_secs(2), "drain_lines 退化为 O(n²): {elapsed:?}");
    }

    #[test]
    fn dry_run_op_is_marked_skipped_with_reason() {
        struct SkipOps;
        impl DataPlaneOps for SkipOps {
            fn mouse_click(&self, _params: &Value, dry_run: bool) -> Result<Value, String> {
                Ok(if dry_run { json!({ "clicked": false, "skipped": true, "reason": "dry_run" }) } else { json!({ "clicked": true }) })
            }
            fn mouse_drag(&self, _params: &Value, dry_run: bool) -> Result<Value, String> {
                Ok(if dry_run { json!({ "dragged": false, "skipped": true, "reason": "dry_run" }) } else { json!({ "dragged": true }) })
            }
        }
        let state = DataPlaneState::new(true);
        for op in [NativeOp::MouseClick, NativeOp::MouseDrag] {
            let request = NativeRequest::new(op).with_id(5);
            let response = NativeResponse::parse_line(&handle_line(&request.to_value().to_string(), &state, &SkipOps, "p")).expect("响应可解析");
            assert!(response.ok, "{op:?} 在 dry_run 下不是错误");
            assert!(response.skipped, "{op:?} 必须标注 skipped:true");
            assert_eq!((response.id, response.reason.as_str()), (5, "dry_run"), "{op:?}");
            assert_eq!(response.result["skipped"], json!(true));
            // `skipped` 必须能在线路上往返，客户端才能区分“没执行”和“执行了”。
            let reparsed = NativeResponse::parse_line(std::str::from_utf8(&response.encode_line()).unwrap()).unwrap();
            assert_eq!(reparsed, response);
        }
        let live = DataPlaneState::new(false);
        let executed = NativeResponse::parse_line(&handle_line(&NativeRequest::new(NativeOp::MouseClick).to_value().to_string(), &live, &SkipOps, "p")).unwrap();
        assert!(!executed.skipped && executed.reason.is_empty(), "实时模式不得误标 skipped");
    }

    #[test]
    fn reset_abort_separates_fused_clear_from_dry_run_relaxation() {
        let state = DataPlaneState::new(true);
        state.fuse();
        let frame = |params: Value| json!({ "id": 3, "op": "reset_abort", "v": PROTOCOL_VERSION, "params": params }).to_string();
        // 放宽 dry_run 未显式确认：整体拒绝，不得顺手清掉 FUSED。
        let denied = NativeResponse::parse_line(&handle_line(&frame(json!({ "relax_dry_run": true })), &state, &NullDataPlaneOps, "p")).unwrap();
        assert!(!denied.ok);
        assert_eq!(denied.reason, "reset_abort_confirm_required");
        assert!(state.is_fused() && state.dry_run(), "未确认的放宽既不清锁存也不放宽演练态");
        assert_eq!(state.relax_count(), 0);
        // 默认（不带 relax）：只清 FUSED，dry_run 保持单调收紧。
        let cleared = NativeResponse::parse_line(&handle_line(&frame(json!({})), &state, &NullDataPlaneOps, "p")).unwrap();
        assert!(cleared.ok && !state.is_fused() && state.dry_run());
        assert_eq!((cleared.result["was_fused"].clone(), cleared.result["dry_run"].clone()), (json!(true), json!(true)));
        // 带 confirm 的显式放宽：允许，并记录审计计数。
        let relaxed = NativeResponse::parse_line(&handle_line(&frame(json!({ "relax_dry_run": true, "confirm": true })), &state, &NullDataPlaneOps, "p")).unwrap();
        assert!(relaxed.ok && !state.dry_run(), "显式确认后允许放宽 dry_run");
        assert_eq!((relaxed.result["audited"].clone(), relaxed.result["confirmed"].clone()), (json!(true), json!(true)));
        assert_eq!(state.relax_count(), 1);
        assert_eq!(relaxed.result["relax_count"], json!(1));
        // 放宽之后仍然只能单调收紧。
        assert!(state.request_dry_run(true).is_ok() && state.dry_run());
    }

    #[test]
    fn unparsable_frames_echo_back_the_request_context() {
        let state = DataPlaneState::new(true);
        let response = NativeResponse::parse_line(&handle_line(
            r#"{"id": 42, "op": "mouse_click", "v": "nan"}"#, &state, &NullDataPlaneOps, "p")).unwrap();
        assert!(!response.ok);
        assert_eq!(response.reason, "protocol_error");
        assert_eq!((response.id, response.op.as_str()), (42, "mouse_click"), "解析失败也要回填 id/op");
        let garbage = NativeResponse::parse_line(&handle_line("{not json", &state, &NullDataPlaneOps, "p")).unwrap();
        assert!(!garbage.ok && garbage.id == 0 && garbage.reason == "protocol_error");
        let recovered = recover_request_context(r#"{"id": 9, "op": " ping "}"#);
        assert_eq!((recovered.id, recovered.op.as_str()), (9, "ping"));
        assert_eq!(recover_request_context("[]").op, "");
        assert_eq!(recover_request_context("").id, 0);
        // 超长垃圾帧不做二次解析（避免为了报错再解析一次 32MB）。
        let huge = format!("{{\"id\":1,\"pad\":\"{}\"", "x".repeat(65 * 1024));
        assert_eq!(recover_request_context(&huge).id, 0);
    }

    #[test]
    fn oversized_responses_downgrade_to_frame_too_large_instead_of_truncating() {
        let state = DataPlaneState::new(true);
        let small = NativeResponse::failure(&NativeRequest::default(), &state, "boom", "small");
        let bounded = encode_response_bounded(&small, &state);
        assert!(bounded.len() <= MAX_LINE_BYTES);
        assert_eq!(bounded.last(), Some(&b'\n'));
        assert!(!NativeResponse::parse_line(std::str::from_utf8(&bounded).unwrap()).unwrap().ok);

        let req = NativeRequest::new(NativeOp::CaptureFrame).with_id(99);
        let huge = NativeResponse::success(
            &req,
            &state,
            json!({ "pad": "x".repeat(MAX_LINE_BYTES + 64) }),
        );
        assert!(huge.encode_line().len() > MAX_LINE_BYTES);
        let bounded = encode_response_bounded(&huge, &state);
        assert!(bounded.len() <= MAX_LINE_BYTES, "超限响应必须被替换，而不是发出破帧");
        let parsed = NativeResponse::parse_line(std::str::from_utf8(&bounded).unwrap()).expect("替换帧必须可解析");
        assert!(!parsed.ok);
        assert_eq!(parsed.reason, "frame_too_large");
        assert_eq!(parsed.id, 99);
        assert_eq!(parsed.op, "capture_frame");
    }
}

