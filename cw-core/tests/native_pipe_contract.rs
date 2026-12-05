//! Wave 3 · D1 + D3: native data-plane wire-protocol contract tests (no Win32 needed).
use cw_core::pipe_service::{
    handle_line, is_valid_sid, op_histogram, user_scoped_sddl, util::drain_lines, DataPlaneOps,
    DataPlaneState, NativeOp, NativeRequest, NativeResponse, PipeAcl, PipeServiceConfig,
    DEFAULT_PIPE_NAME, MAX_LINE_BYTES, PROTOCOL_VERSION,
};
use serde_json::{json, Value};
use std::sync::atomic::{AtomicU32, Ordering};
/// Records every native call; ping/health/estop must leave it untouched.
#[derive(Default)]
struct CountingOps { calls: AtomicU32 }
impl DataPlaneOps for CountingOps {
    fn window_info(&self) -> Result<Value, String> { self.count(); Ok(json!({ "hwnd": 42 })) }
    fn capture_frame(&self) -> Result<Value, String> { self.count(); Ok(json!({ "width": 4, "height": 2 })) }
    fn mouse_click(&self, _p: &Value, dry_run: bool) -> Result<Value, String> { self.count(); Ok(json!({ "clicked": !dry_run })) }
    fn mouse_drag(&self, _p: &Value, dry_run: bool) -> Result<Value, String> { self.count(); Ok(json!({ "dragged": !dry_run })) }
    fn vision_infer(&self, _p: &Value) -> Result<Value, String> { self.count(); Ok(json!({ "detections": 0 })) }
}
impl CountingOps {
    fn count(&self) { self.calls.fetch_add(1, Ordering::SeqCst); }
    fn total(&self) -> u32 { self.calls.load(Ordering::SeqCst) }
}
fn roundtrip(request: &NativeRequest, state: &DataPlaneState, ops: &dyn DataPlaneOps) -> NativeResponse {
    NativeResponse::parse_line(&handle_line(&request.to_value().to_string(), state, ops, "test-pipe")).expect("响应帧必须可解析")
}
#[test]
fn frames_roundtrip_within_the_named_pipe_namespace() {
    assert_eq!(DEFAULT_PIPE_NAME, r"\\.\pipe\StarRailAutoChessNativeDataPlane");
    assert_eq!(PipeServiceConfig::default().pipe_name, DEFAULT_PIPE_NAME);
    let cfg = PipeServiceConfig::default().with_pipe_name(r"\\.\pipe\TestCw").with_max_connections(1).with_user_sid("S-1-5-18");
    assert_eq!((cfg.pipe_name.as_str(), cfg.max_connections, cfg.user_sid.as_deref()), (r"\\.\pipe\TestCw", Some(1), Some("S-1-5-18")));
    let request = NativeRequest::new(NativeOp::MouseClick).with_id(7).with_param("x", 960).with_param("normalized", true);
    let bytes = request.encode_line();
    assert_eq!(bytes.last(), Some(&b'\n'));
    let parsed = NativeRequest::parse_line(std::str::from_utf8(&bytes).unwrap()).expect("解析请求");
    assert_eq!((parsed.id, parsed.v, parsed.parsed_op()), (7, PROTOCOL_VERSION, Some(NativeOp::MouseClick)));
    assert_eq!(parsed.param_f64("x"), Some(960.0));
    assert!(parsed.param_bool("normalized").unwrap());
    let (state, ops) = (DataPlaneState::new(true), CountingOps::default());
    let response = roundtrip(&parsed, &state, &ops);
    assert!(response.ok && response.dry_run);
    assert_eq!((response.id, response.op.as_str()), (7, "mouse_click"));
    assert_eq!(NativeResponse::parse_line(std::str::from_utf8(&response.encode_line()).unwrap()).unwrap(), response);
    let mut buffer: Vec<u8> = b"{\"id\":1,\"op\":\"pi".to_vec();
    assert!(drain_lines(&mut buffer).is_empty(), "半包不得被当作完整帧交付");
    buffer.extend_from_slice(b"ng\",\"v\":1}\n{\"id\":2,\"op\":\"health\",\"v\":1}\n");
    let lines = drain_lines(&mut buffer);
    assert_eq!(lines.len(), 2);
    assert!(lines[0].contains("\"ping\"") && lines[1].contains("\"health\""));
    assert!(buffer.is_empty(), "完整帧消费后不得残留字节");
    let huge = format!("{{\"id\":1,\"op\":\"ping\",\"v\":1,\"params\":{{\"pad\":\"{}\"}}}}", "x".repeat(MAX_LINE_BYTES + 16));
    let big = NativeResponse::parse_line(&handle_line(&huge, &state, &ops, "p")).expect("超长帧也要给出可解析的错误响应");
    assert!(!big.ok && big.reason == "protocol_error");
    for (frame, reason) in [
        ("{not json", "protocol_error"),
        (r#"{"id":1,"op":"buy","v":1,"params":{}}"#, "unknown_op"),
        (r#"{"id":2,"op":"ping","v":999,"params":{}}"#, "protocol_error"),
        (r#"{"id":3,"op":"ping","v":"999","params":{}}"#, "protocol_error"),
        (r#"{"id":4,"op":"ping","v":null,"params":{}}"#, "protocol_error"),
    ] {
        let parsed = NativeResponse::parse_line(&handle_line(frame, &state, &ops, "p")).expect("错误帧也必须可解析");
        assert!(!parsed.ok, "{frame}");
        assert_eq!(parsed.reason, reason, "{frame}");
    }
    assert_eq!(ops.total(), 1, "只有前面那一次合法点击执行过，其余帧都被拒绝");
}
#[test]
fn safety_state_is_one_way_and_health_is_readonly() {
    let (state, ops) = (DataPlaneState::new(false), CountingOps::default());
    state.bump_frame();
    assert!(roundtrip(&NativeRequest::new(NativeOp::Ping), &state, &ops).ok);
    let health = roundtrip(&NativeRequest::new(NativeOp::Health), &state, &ops);
    assert!(health.ok);
    assert_eq!(ops.total(), 0, "存活探针/健康快照不得触碰任何原生资源");
    assert_eq!(health.result["pipe"], json!("test-pipe"));
    assert_eq!(health.result["frame_seq"], json!(1));
    assert_eq!(health.result["protocol"], json!(PROTOCOL_VERSION));
    assert_eq!(health.result["ops"].as_array().unwrap().len(), NativeOp::all().len());
    assert!(roundtrip(&NativeRequest::new(NativeOp::MouseClick).with_param("dry_run", true), &state, &ops).ok);
    assert!(state.dry_run());
    let relaxed = roundtrip(&NativeRequest::new(NativeOp::MouseClick).with_param("dry_run", false), &state, &ops);
    assert!(!relaxed.ok);
    assert_eq!(relaxed.reason, "dry_run_relax_denied");
    assert!(state.dry_run(), "dry_run 只能收紧，绝不能被普通请求放宽");
    assert!(roundtrip(&NativeRequest::new(NativeOp::EmergencyStop), &state, &ops).ok);
    assert!(state.is_fused());
    for op in [NativeOp::MouseClick, NativeOp::MouseDrag, NativeOp::VisionInfer, NativeOp::CaptureFrame] {
        let blocked = roundtrip(&NativeRequest::new(op).with_param("x", 1), &state, &ops);
        assert!(!blocked.ok && blocked.fused, "{op:?} 在 FUSED 下必须被拒绝");
        assert_eq!(blocked.reason, "fused");
    }
    assert_eq!(ops.total(), 1, "FUSED 下不得触达任何原生执行体");
    assert_eq!(roundtrip(&NativeRequest::new(NativeOp::Health), &state, &ops).result["fused"], json!(true));
    let reset = roundtrip(&NativeRequest::new(NativeOp::ResetAbort), &state, &ops);
    assert!(reset.ok && !state.is_fused());
    assert!(state.dry_run(), "reset_abort 不带 relax_dry_run 时必须保守地保持/收紧到演练态");
    assert_eq!(reset.result["was_fused"], json!(true));
    assert!(roundtrip(&NativeRequest::new(NativeOp::MouseClick), &state, &ops).ok);
    assert_eq!(ops.total(), 2, "复位后变更类操作恢复可用");
}
#[test]
fn reset_abort_separates_latch_clear_from_dry_run_relaxation() {
    let (state, ops) = (DataPlaneState::new(true), CountingOps::default());
    assert!(roundtrip(&NativeRequest::new(NativeOp::EmergencyStop), &state, &ops).ok);
    // 放宽 dry_run 需要显式 confirm：拒绝时既不清 FUSED，也不放宽演练态。
    let denied = roundtrip(&NativeRequest::new(NativeOp::ResetAbort).with_param("relax_dry_run", true), &state, &ops);
    assert!(!denied.ok);
    assert_eq!(denied.reason, "reset_abort_confirm_required");
    assert!(state.is_fused() && state.dry_run(), "未确认的放宽必须整体拒绝");
    assert_eq!(state.relax_count(), 0);
    // 默认语义不变：只清锁存，dry_run 保持单调收紧。
    let cleared = roundtrip(&NativeRequest::new(NativeOp::ResetAbort), &state, &ops);
    assert!(cleared.ok && !state.is_fused() && state.dry_run());
    assert_eq!(cleared.result["was_fused"], json!(true));
    // 显式确认后才允许放宽，并留下审计痕迹。
    let relaxed = roundtrip(&NativeRequest::new(NativeOp::ResetAbort).with_param("relax_dry_run", true).with_param("confirm", true), &state, &ops);
    assert!(relaxed.ok && !state.is_fused());
    assert!(!state.dry_run(), "明确确认后才允许回到实时输入");
    assert_eq!((relaxed.result["audited"].clone(), relaxed.result["confirmed"].clone()), (json!(true), json!(true)));
    assert_eq!(state.relax_count(), 1);
    // 实时态下再次触发急停，仅清 FUSED（不传 relax_dry_run）应保持 dry_run 原值（false），不再强置 true。
    assert!(roundtrip(&NativeRequest::new(NativeOp::EmergencyStop), &state, &ops).ok);
    assert!(state.is_fused() && !state.dry_run());
    let keep_live = roundtrip(&NativeRequest::new(NativeOp::ResetAbort), &state, &ops);
    assert!(keep_live.ok && !state.is_fused() && !state.dry_run());
    assert_eq!(keep_live.result["was_dry_run"], json!(false));
    assert_eq!(keep_live.result["dry_run"], json!(false));
    assert_eq!(state.relax_count(), 1, "未放宽 dry_run 时不得增加 relax_count");
    assert_eq!(ops.total(), 0, "安全操作不得触达任何原生执行体");
}
#[test]
fn malformed_frames_echo_the_request_context() {
    let (state, ops) = (DataPlaneState::new(true), CountingOps::default());
    let parsed = NativeResponse::parse_line(&handle_line(r#"{"id": 77, "op": "mouse_click", "v": "x"}"#, &state, &ops, "p")).expect("错误帧可解析");
    assert!(!parsed.ok && parsed.reason == "protocol_error");
    assert_eq!((parsed.id, parsed.op.as_str()), (77, "mouse_click"), "错误帧必须回填 id/op 便于客户端关联");
    let garbage = NativeResponse::parse_line(&handle_line("{oops", &state, &ops, "p")).expect("垃圾帧也要有可解析的响应");
    assert!(!garbage.ok && garbage.id == 0 && garbage.reason == "protocol_error");
    assert_eq!(ops.total(), 0);
}
#[test]
fn operation_surface_and_acl_stay_native_and_user_scoped() {
    let mutating: Vec<&str> = NativeOp::all().into_iter().filter(|op| op.is_mutating()).map(NativeOp::as_str).collect();
    assert_eq!(mutating, vec!["mouse_click", "mouse_drag", "vision_infer"]);
    assert_eq!(NativeOp::all().len(), 9, "数据面只承载高频原生能力");
    for business in ["buy", "deploy", "battle", "pick_card", "sell", "observe", "act"] {
        assert!(NativeOp::parse(business).is_none(), "{business} 属于 Python 编排层语义");
    }
    assert_eq!(op_histogram().len(), 9);
    let sid = "S-1-5-21-111111111-222222222-333333333-1001";
    assert!(is_valid_sid(sid));
    assert_eq!(user_scoped_sddl(sid), format!("D:P(A;;GA;;;SY)(A;;GA;;;{sid})"));
    let acl = PipeAcl::for_user(sid).expect("合法 SID");
    assert!(acl.is_user_scoped());
    assert!(!acl.sddl.contains(";;;WD)") && !acl.sddl.contains(";;;AU)") && !acl.sddl.contains(";;;BU)"));
    for bad in ["", "S-1-5-21-1);(A;;GA;;;WD", "S-1-5-21-1)(A;;GA;;;WD", "WD", "S-1-"] {
        assert!(PipeAcl::for_user(bad).is_err(), "{bad:?} 必须被拒绝");
    }
}
