//! Phase 2 HTTP 集成测试：6 条冻结 v1 路由 + 字段投影 + 动作执行 + `unchanged` 快路径。
//!
//! 覆盖两种真实验证方式：
//! 1. `tower::ServiceExt::oneshot`：进程内直接驱动 `axum` Router，验证状态码/JSON 结构；
//! 2. 真实 `TcpListener`（`127.0.0.1:0` 临时端口）+ 手写 HTTP/1.1 客户端：验证监听/序列化/关闭语义。

use std::path::PathBuf;
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::http::{header, Method, Request, StatusCode};
use axum::Router;
use cw_core::capture::MockFrameSource;
use cw_core::daemon::{DaemonConfig, DaemonState, ObserveRequest, QueryRequest};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

fn mock_state(width: u32, height: u32, step: u8) -> DaemonState {
    let mut config = DaemonConfig::dry_run();
    config.capture_interval = Duration::from_millis(4);
    let state = DaemonState::builder(config).without_autostart().build();
    state.start_capture(Box::new(
        MockFrameSource::new(width, height).with_step(step),
    ));
    state
}

/// 严格静止的帧源：像素与 `frame_id` 无关，用于验证 `unchanged` / `stable` 快路径。
struct StaticFrameSource {
    width: u32,
    height: u32,
    frame_id: u64,
}

impl StaticFrameSource {
    fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            frame_id: 0,
        }
    }
}

impl cw_core::capture::FrameSource for StaticFrameSource {
    fn capture_into(
        &mut self,
        out: &mut cw_core::capture::FrameBuffer,
    ) -> Result<cw_core::capture::FrameInfo, cw_core::capture::CaptureError> {
        out.resize(self.width, self.height);
        for (index, pixel) in out.bgra.chunks_exact_mut(4).enumerate() {
            let x = (index % self.width as usize) as u8;
            let y = (index / self.width as usize) as u8;
            pixel[0] = x.wrapping_mul(3);
            pixel[1] = y.wrapping_mul(5);
            pixel[2] = x.wrapping_add(y);
            pixel[3] = 255;
        }
        self.frame_id += 1;
        out.frame_id = self.frame_id;
        out.timestamp_ms = 1_700_000_000_000.0 + self.frame_id as f64;
        Ok(cw_core::capture::FrameInfo {
            width: self.width,
            height: self.height,
            frame_id: out.frame_id,
            timestamp_ms: out.timestamp_ms,
            backend: cw_core::capture::CaptureBackend::Mock,
        })
    }

    fn backend(&self) -> cw_core::capture::CaptureBackend {
        cw_core::capture::CaptureBackend::Mock
    }
}

fn static_state(width: u32, height: u32) -> DaemonState {
    let mut config = DaemonConfig::dry_run();
    config.capture_interval = Duration::from_millis(4);
    let state = DaemonState::builder(config).without_autostart().build();
    state.start_capture(Box::new(StaticFrameSource::new(width, height)));
    state
}

async fn wait_for_frame(state: &DaemonState) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        if state.store().published() > 0 {
            return;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    panic!("超时：mock 帧源未产出任何帧");
}

async fn request(
    app: Router,
    method: Method,
    uri: &str,
    body: Option<Value>,
) -> (StatusCode, Value) {
    let mut builder = Request::builder().method(method).uri(uri);
    let request = match body {
        Some(value) => {
            builder = builder.header(header::CONTENT_TYPE, "application/json");
            builder
                .body(Body::from(serde_json::to_vec(&value).unwrap()))
                .unwrap()
        }
        None => builder.body(Body::empty()).unwrap(),
    };
    let response = app.oneshot(request).await.expect("router 不应 panic");
    let status = response.status();
    let bytes = response
        .into_body()
        .collect()
        .await
        .expect("读取响应体")
        .to_bytes();
    let value: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    (status, value)
}

async fn get(app: Router, uri: &str) -> (StatusCode, Value) {
    request(app, Method::GET, uri, None).await
}

async fn post(app: Router, uri: &str, body: Value) -> (StatusCode, Value) {
    request(app, Method::POST, uri, Some(body)).await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn health_and_status_routes_are_alive() {
    let state = mock_state(64, 36, 5);
    wait_for_frame(&state).await;

    let app = cw_core::daemon::router(state.clone());
    let (status, body) = get(app.clone(), "/health").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["ok"], json!(true));
    assert_eq!(body["status"], json!("ok"));
    assert_eq!(body["schema_version"], json!("1.0.0"));
    assert!(body["version"].as_str().unwrap().split('.').count() == 3);
    assert!(body["pid"].as_u64().unwrap() > 0);
    assert_eq!(body["daemon"]["running"], json!(true));

    let (status, body) = get(app.clone(), "/status").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["ok"], json!(true));
    assert_eq!(body["dry_run"], json!(true));
    // 无游戏窗口时应安全返回 found=false，而不是报错
    assert_eq!(body["window"]["found"], json!(false));
    assert_eq!(body["capture"]["running"], json!(true));
    assert_eq!(body["capture"]["backend"], json!("mock"));
    assert!(body["capture"]["frames"].as_u64().unwrap() >= 1);
    assert!(body["engine"]["actions"].as_u64().is_some());

    // ?lite=1 只返回窗口/采集摘要
    let (status, lite) = get(app, "/status?lite=1").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(lite["ok"], json!(true));
    assert!(lite.get("engine").is_none());
    assert!(lite["window"].get("found").is_some());
    state.stop_capture();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn observe_supports_projection_and_unchanged() {
    let state = static_state(80, 45); // 严格静止帧源：验证 unchanged 快路径
    wait_for_frame(&state).await;
    let app = cw_core::daemon::router(state.clone());

    let (status, full) = post(app.clone(), "/observe", json!({})).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(full["ok"], json!(true));
    assert_eq!(full["resolution"], json!([80, 45]));
    assert!(full["frame_id"].as_u64().unwrap() >= 1);
    assert_eq!(full["unchanged"], json!(false));
    assert_eq!(full["hud"]["ocr"], json!(false));
    assert!(full.get("annotated_image").is_none());

    // lite 投影：字段白名单（state.id / hud.*）+ 元控制键
    let (_, lite) = post(app.clone(), "/observe", json!({"lite": true})).await;
    assert_eq!(lite["ok"], json!(true));
    let keys: Vec<&String> = lite.as_object().unwrap().keys().collect();
    assert!(keys.iter().all(|key| matches!(
        key.as_str(),
        "ok" | "frame_id" | "unchanged" | "diagnostics" | "state" | "hud"
    )), "lite 投影出现额外键: {keys:?}");
    assert_eq!(lite["hud"]["ocr"], json!(false));
    assert!(lite.get("resolution").is_none());

    // fields 点路径投影：命中才写入，未命中静默跳过
    let (_, projected) = post(
        app.clone(),
        "/observe",
        json!({"fields": ["state.id", "hud.vision", "hud.not_exists", "board.front"]}),
    )
    .await;
    assert_eq!(projected["state"]["id"], json!("unknown"));
    assert_eq!(projected["hud"]["vision"], json!(false));
    assert!(projected["hud"].get("not_exists").is_none());
    assert_eq!(projected["board"]["front"], json!([]));
    assert!(projected.get("resolution").is_none());

    // 画面恒定时第二次观测走 unchanged 快路径
    let (_, second) = post(app.clone(), "/observe", json!({})).await;
    assert_eq!(second["unchanged"], json!(true));
    assert!(state.store().published() >= 2);

    // 客户端回传相同 frame_id 时同样标记 unchanged
    let frame_id = second["frame_id"].as_u64().unwrap();
    let (_, third) = post(app.clone(), "/observe", json!({"frame_id": frame_id})).await;
    assert_eq!(third["unchanged"], json!(true));
    state.stop_capture();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn observe_reads_offline_image_path() {
    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("cw-core 上级目录")
        .to_path_buf();
    let image = repo_root.join("autochess/captures/bad_cases/special_unknown_20261203_161557.png");
    if !image.is_file() {
        eprintln!("跳过：缺少离线截图 {}", image.display());
        return;
    }
    let mut config = DaemonConfig::dry_run();
    config.capture_interval = Duration::from_millis(5);
    let state = DaemonState::builder(config).without_autostart().build();
    let app = cw_core::daemon::router(state.clone());

    let (status, body) = post(
        app,
        "/observe",
        json!({"image_path": image.to_string_lossy(), "diagnostics": true}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["ok"], json!(true), "离线观测失败: {body}");
    let resolution = body["resolution"].as_array().unwrap();
    assert!(resolution[0].as_i64().unwrap() > 640);
    assert!(resolution[1].as_i64().unwrap() > 360);
    assert!(body["diagnostics"]["brightness"].as_f64().unwrap() >= 0.0);
    // 直接调用引擎 API 的等价路径（ObserveRequest::from_value 解析契约）
    let parsed = ObserveRequest::from_value(&json!({"image_path": image.to_string_lossy()}));
    assert_eq!(parsed.image_path.as_deref(), Some(image.to_string_lossy().as_ref()));
    let direct = state.observe(parsed).await;
    assert_eq!(direct["ok"], json!(true));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn act_dispatches_dry_run_actions_and_records_them() {
    let state = mock_state(64, 36, 9);
    wait_for_frame(&state).await;
    let app = cw_core::daemon::router(state.clone());

    for (action, params, expect) in [
        ("focus", json!({}), "focus"),
        ("move_to", json!({"x": 10, "y": 20}), "move_to"),
        ("click", json!({"x": 100, "y": 200}), "click"),
        ("click_rect", json!({"rect": [10, 10, 40, 30]}), "click_rect"),
        ("drag", json!({"x1": 1, "y1": 2, "x2": 30, "y2": 40}), "drag"),
        ("press_key", json!({"key": "v"}), "press_key"),
        ("scroll", json!({"delta": -3}), "scroll"),
    ] {
        let (status, body) = post(app.clone(), "/act", json!({"action": action, "params": params})).await;
        assert_eq!(status, StatusCode::OK, "{action} 返回非 200");
        assert_eq!(body["ok"], json!(true), "{action} 失败: {body}");
        assert_eq!(body["action"], json!(expect));
        assert_eq!(body["dry_run"], json!(true));
        assert!(body["message"].as_str().unwrap().len() > 2);
        assert!(body["detail"]["records"].as_u64().is_some(), "{action} 回执缺少 records");
    }

    // 未知动作 -> 结构化失败，而不是 500
    let (status, body) = post(app.clone(), "/act", json!({"action": "teleport"})).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["ok"], json!(false));
    assert_eq!(body["reason"], json!("unknown_action"));

    // 缺参数 -> invalid_params
    let (_, body) = post(app.clone(), "/act", json!({"action": "click"})).await;
    assert_eq!(body["ok"], json!(false));
    assert_eq!(body["reason"], json!("invalid_params"));

    // 扁平参数回退（无 params 对象时把顶层键当参数）
    let (_, body) = post(app.clone(), "/act", json!({"action": "click", "x": 5, "y": 6})).await;
    assert_eq!(body["ok"], json!(true));

    // observe_after 回执附带观测
    let (_, body) = post(
        app.clone(),
        "/act",
        json!({"action": "click", "params": {"x": 1, "y": 1}, "observe_after": true, "observe_delay_s": 0.0}),
    )
    .await;
    assert_eq!(body["observation"]["ok"], json!(true));

    // 非法 JSON / 非对象体 -> 400
    let response = cw_core::daemon::router(state.clone())
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri("/act")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from("{not json}"))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    state.stop_capture();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn wait_until_polls_frame_delta_locally() {
    let moving = mock_state(48, 27, 7);
    wait_for_frame(&moving).await;
    let app = cw_core::daemon::router(moving.clone());
    let (status, body) = post(
        app.clone(),
        "/act",
        json!({"action": "wait_until", "params": {"until": "frame_change", "timeout_s": 3.0, "poll_interval_s": 0.02}}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["ok"], json!(true), "wait_until frame_change 失败: {body}");
    assert_eq!(body["detail"]["until"], json!("frame_change"));
    assert!(body["detail"]["polls"].as_u64().unwrap() >= 1);

    // 恒定画面 -> unchanged/stable 条件可满足
    let stable = static_state(48, 27);
    wait_for_frame(&stable).await;
    tokio::time::sleep(Duration::from_millis(60)).await;
    let app = cw_core::daemon::router(stable.clone());
    let (_, body) = post(
        app,
        "/act",
        json!({"action": "wait_until", "params": {"until": "stable", "timeout_s": 3.0, "poll_interval_s": 0.02, "stable_frames": 2}}),
    )
    .await;
    assert_eq!(body["ok"], json!(true), "wait_until stable 失败: {body}");

    // 未知条件 -> unknown_until
    let (_, body) = post(
        cw_core::daemon::router(moving.clone()),
        "/act",
        json!({"action": "wait_until", "params": {"until": "teleport_done"}}),
    )
    .await;
    assert_eq!(body["ok"], json!(false));
    assert_eq!(body["reason"], json!("unknown_until"));
    moving.stop_capture();
    stable.stop_capture();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn query_reads_ssot_and_reset_clears_counters() {
    let mut config = DaemonConfig::dry_run();
    config.capture_interval = Duration::from_millis(5);
    let state = DaemonState::builder(config).without_autostart().build();
    let app = cw_core::daemon::router(state.clone());

    // 未挂载数据目录 -> ok=false 且给出可读原因
    let (status, body) = post(app.clone(), "/query", json!({"kind": "summary"})).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["ok"], json!(false));
    assert!(body["error"].as_str().unwrap().contains("SSOT"));

    // 挂载真实 autochess/data 后 summary/role/bond 均应命中
    let data_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).parent().unwrap().join("autochess/data");
    if data_dir.is_dir() {
        let provider = std::sync::Arc::new(cw_core::daemon::SsotQueryProvider::load(&data_dir));
        assert!(provider.character_count() > 20, "角色表数量异常: {}", provider.character_count());
        let summary = cw_core::daemon::QueryProvider::query(
            provider.as_ref(),
            &QueryRequest::from_value(&json!({"kind": "summary"})),
        );
        assert_eq!(summary["ok"], json!(true));
        assert!(summary["characters_count"].as_u64().unwrap() > 20);
        let bond = cw_core::daemon::QueryProvider::query(
            provider.as_ref(),
            &QueryRequest::from_value(&json!({"kind": "bond", "name": "巡海游侠"})),
        );
        assert_eq!(bond["ok"], json!(true), "bond 查询失败: {bond}");
        assert!(bond["bond"]["breakpoints"].is_array());
        let roles = cw_core::daemon::QueryProvider::query(
            provider.as_ref(),
            &QueryRequest::from_value(&json!({"kind": "role", "limit": 5})),
        );
        assert_eq!(roles["ok"], json!(true));
        assert_eq!(roles["roles"].as_array().unwrap().len(), 5);
        let state2 = DaemonState::builder(cw_core::daemon::DaemonConfig {
            data_dir: Some(data_dir.clone()),
            ..DaemonConfig::dry_run()
        })
        .without_autostart()
        .build();
        let (_status, body) = post(
            cw_core::daemon::router(state2),
            "/query",
            json!({"kind": "summary"}),
        )
        .await;
        assert_eq!(body["ok"], json!(true));
    }

    // /reset 清空计数与角色缓存
    state.reset(false).await;
    let (status, body) = post(app, "/reset", json!({})).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["ok"], json!(true));
    state.stop_capture();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn real_tcp_listener_serves_health() {
    let mut config = DaemonConfig::dry_run();
    config.capture_interval = Duration::from_millis(5);
    let state = DaemonState::builder(config).without_autostart().build();
    state.start_capture(Box::new(MockFrameSource::new(32, 18)));
    wait_for_frame(&state).await;

    let (listener, port) = state.bind_ephemeral().await.expect("绑定临时端口");
    let server = tokio::spawn(state.clone().serve_listener(listener));

    let mut stream = None;
    for _ in 0..50 {
        match tokio::net::TcpStream::connect(("127.0.0.1", port)).await {
            Ok(value) => {
                stream = Some(value);
                break;
            }
            Err(_) => tokio::time::sleep(Duration::from_millis(20)).await,
        }
    }
    let mut stream = stream.expect("连接守护进程失败");
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let request = format!(
        "GET /health HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n"
    );
    stream.write_all(request.as_bytes()).await.unwrap();
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).await.unwrap();
    let text = String::from_utf8_lossy(&raw);
    assert!(text.starts_with("HTTP/1.1 200"), "响应行异常: {text}");
    let body_start = text.find("\r\n\r\n").expect("缺少响应头分隔");
    let body: Value = serde_json::from_str(&text[body_start + 4..]).expect("响应体不是 JSON");
    assert_eq!(body["ok"], json!(true));
    assert_eq!(body["daemon"]["running"], json!(true));

    state.request_shutdown();
    let _ = tokio::time::timeout(Duration::from_secs(3), server).await;
    state.stop_capture();
}
