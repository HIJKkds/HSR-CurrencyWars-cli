//! backend.rs - 本地后端进程托管、健康检查、看门狗自愈与原生 HTTP 客户端
use serde::{Deserialize, Serialize};
use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};
/// 后端生命周期事件名
pub const BACKEND_STATE_TOPIC: &str = "backend://state";
/// 看门狗连续自愈失败上限
pub const SELF_HEAL_MAX_CONSECUTIVE_FAILURES: u32 = 5;
const BACKOFF_BASE_MS: u64 = 1000;
const BACKOFF_CAP_MS: u64 = 30_000;
const WATCHDOG_TICK_SECS: u64 = 2;
const INITIAL_READY_TIMEOUT_MS: u64 = 6000;
const CREATE_NO_WINDOW: u32 = 0x0800_0000;
#[derive(Debug, Serialize, Deserialize)]
pub struct RawHttpResponse { pub status: u16, pub body: String }
/// backend://state 事件负载（前端按 state 路由）
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BackendStatePayload {
    pub state: String,
    #[serde(skip_serializing_if = "Option::is_none")] pub reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")] pub log_path: Option<String>,
}
impl BackendStatePayload {
    fn new(state: &str, reason: Option<String>, log_path: Option<String>) -> Self { Self { state: state.to_string(), reason, log_path } }
    pub fn starting() -> Self { Self::new("starting", None, None) }
    pub fn ready() -> Self { Self::new("ready", None, None) }
    pub fn failed(reason: impl Into<String>, log_path: Option<String>) -> Self { Self::new("failed", Some(reason.into()), log_path) }
}
/// 状态回调：由 lib.rs 注入 Tauri emit
pub type BackendStateSink = Arc<dyn Fn(BackendStatePayload) + Send + Sync>;
#[cfg(windows)]
#[link(name = "bcrypt")]
extern "system" {
    fn BCryptGenRandom(h_algorithm: *mut std::ffi::c_void, pb_buffer: *mut u8, cb_buffer: u32, dw_flags: u32) -> i32;
}
#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn OpenProcess(dw_desired_access: u32, b_inherit_handle: i32, dw_process_id: u32) -> *mut std::ffi::c_void;
    fn GetExitCodeProcess(h_process: *mut std::ffi::c_void, lp_exit_code: *mut u32) -> i32;
    fn CloseHandle(h_object: *mut std::ffi::c_void) -> i32;
}
/// 生成 32 字节（256-bit）密码学随机会话令牌（64 位小写十六进制）
pub fn generate_session_token() -> String {
    let mut bytes = [0u8; 32];
    #[cfg(windows)]
    let ok = unsafe { BCryptGenRandom(std::ptr::null_mut(), bytes.as_mut_ptr(), bytes.len() as u32, 0x0000_0002) } == 0;
    #[cfg(not(windows))]
    let ok = false;
    if !ok {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};
        for (i, chunk) in bytes.chunks_mut(8).enumerate() {
            let mut h = DefaultHasher::new();
            std::time::SystemTime::now().hash(&mut h);
            std::process::id().hash(&mut h);
            i.hash(&mut h);
            chunk.copy_from_slice(&h.finish().to_le_bytes());
        }
    }
    let mut out = String::with_capacity(64);
    for b in bytes { out.push_str(&format!("{b:02x}")); }
    out
}
/// 校验状态文件记录的 pid 是否仍存活。
/// 目的：后端崩溃/被杀后残留的 logs/cw_api_server.json 仍带旧端口与旧令牌，
/// 若直接采信会让桌面端拿陈旧令牌去连新实例，导致 401 且误判为「已就绪」。
#[cfg(windows)]
fn is_process_alive(pid: u32) -> bool {
    const PROCESS_QUERY_LIMITED_INFORMATION: u32 = 0x1000;
    const STILL_ACTIVE: u32 = 259;
    const ERROR_INVALID_PARAMETER: i32 = 87;
    if pid == 0 { return false; }
    let handle = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid) };
    if handle.is_null() {
        // 87 = 进程不存在（陈旧文件，必须拒绝）；其余（如 5 = 无权限查询）保守视为存活，
        // 避免把同机其他账户正在运行的后端判死而误触发重启。
        return std::io::Error::last_os_error().raw_os_error() != Some(ERROR_INVALID_PARAMETER);
    }
    let mut code: u32 = 0;
    let ok = unsafe { GetExitCodeProcess(handle, &mut code) } != 0;
    unsafe { CloseHandle(handle) };
    ok && code == STILL_ACTIVE
}

#[cfg(not(windows))]
fn is_process_alive(pid: u32) -> bool { pid > 0 && Path::new(&format!("/proc/{pid}")).exists() }

/// 读取统一后端会话令牌（与 Python daemon.py / Node index.js 对齐：优先按端口匹配 logs/cw_api_server.json，再回退 CW_API_TOKEN）
pub fn read_unified_api_token_for_port(port: u16) -> Option<String> {
    if let Some(root) = resolve_working_root() {
        if let Ok(content) = fs::read_to_string(root.join("logs").join("cw_api_server.json")) {
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(&content) {
                let port_matches = val.get("port").and_then(|v| v.as_u64()).map(|p| p == u64::from(port)).unwrap_or(false);
                // 端口与 pid 必须同时匹配、且该进程仍存活，状态文件才可信（陈旧文件一律忽略）
                let recorded_pid = val.get("pid").and_then(|v| v.as_u64()).and_then(|p| u32::try_from(p).ok()).unwrap_or(0);
                if port_matches && is_process_alive(recorded_pid) {
                    if let Some(tok) = val.get("token").and_then(|v| v.as_str()).map(str::trim).filter(|s| !s.is_empty()) {
                        return Some(tok.to_string());
                    }
                }
            }
        }
    }
    std::env::var("CW_API_TOKEN").ok().map(|t| t.trim().to_string()).filter(|t| !t.is_empty())
}
struct SupervisorInner {
    port: u16, child: Mutex<Option<Child>>, shutting_down: AtomicBool,
    watchdog_generation: AtomicU64, healing_paused: AtomicBool,
    log_path: Mutex<Option<String>>, api_token: Mutex<String>,
    last_state: Mutex<BackendStatePayload>, sink: Option<BackendStateSink>,
}
impl SupervisorInner {
    fn emit(&self, payload: BackendStatePayload) {
        if let Ok(mut guard) = self.last_state.lock() { *guard = payload.clone(); }
        if let Some(sink) = &self.sink { (**sink)(payload); }
    }
    fn online(&self) -> bool { !self.shutting_down.load(Ordering::SeqCst) }
    fn set_log_path(&self, path: Option<String>) { if let Ok(mut guard) = self.log_path.lock() { *guard = path; } }
    fn log_path(&self) -> Option<String> { self.log_path.lock().ok().and_then(|g| g.clone()) }
    fn api_token(&self) -> String { self.api_token.lock().ok().map(|g| g.clone()).unwrap_or_default() }
    fn set_api_token(&self, tok: String) { if let Ok(mut guard) = self.api_token.lock() { *guard = tok; } }
}
/// 本地 Python 后端监督器；构造不阻塞，spawn_bootstrap 在后台线程拉起
#[derive(Clone)]
pub struct BackendSupervisor { inner: Arc<SupervisorInner> }
impl BackendSupervisor {
    pub fn new(port: u16, sink: Option<BackendStateSink>) -> Self {
        Self { inner: Arc::new(SupervisorInner {
            port, child: Mutex::new(None), shutting_down: AtomicBool::new(false), watchdog_generation: AtomicU64::new(0),
            healing_paused: AtomicBool::new(false), log_path: Mutex::new(None),
            api_token: Mutex::new(generate_session_token()),
            last_state: Mutex::new(BackendStatePayload::starting()), sink,
        }) }
    }
    pub fn port(&self) -> u16 { self.inner.port }
    pub fn api_token(&self) -> String { self.inner.api_token() }
    pub fn current_state(&self) -> BackendStatePayload {
        self.inner.last_state.lock().map(|g| g.clone()).unwrap_or_else(|_| BackendStatePayload::starting())
    }
    /// 立即返回，把拉起/健康等待丢到后台线程，绝不阻塞首帧
    pub fn spawn_bootstrap(&self) { let inner = self.inner.clone(); thread::spawn(move || bootstrap_sequence(inner)); }
    /// 通知后端停止并清理托管子进程树
    pub fn shutdown(&self, abort_engine: bool) {
        let inner = self.inner.as_ref();
        inner.shutting_down.store(true, Ordering::SeqCst);
        inner.watchdog_generation.fetch_add(1, Ordering::SeqCst);
        let tok = inner.api_token();
        post_local_api_with_token(inner.port, if abort_engine { "/api/v1/engine/abort" } else { "/api/v1/engine/stop" }, Some(&tok));
        post_local_api_with_token(inner.port, "/api/v1/system/shutdown", Some(&tok));
        let Some(mut child) = take_child(inner) else {
            wait_until_down(inner.port, Duration::from_millis(1200));
            return;
        };
        let (pid, deadline) = (child.id(), Instant::now() + Duration::from_millis(700));
        let mut exited = false;
        while Instant::now() < deadline {
            if let Ok(Some(_)) = child.try_wait() { exited = true; break; }
            thread::sleep(Duration::from_millis(40));
        }
        if !exited { kill_process_tree(pid); let _ = child.kill(); let _ = child.wait(); }
        wait_until_down(inner.port, Duration::from_millis(1000));
    }
    /// 取消提权重启后恢复看门狗运行标志
    pub fn resume_after_cancelled_relaunch(&self) {
        self.inner.shutting_down.store(false, Ordering::SeqCst);
        self.inner.healing_paused.store(false, Ordering::SeqCst);
        if !is_api_healthy(self.inner.port) { self.spawn_bootstrap(); }
    }
}
fn take_child(inner: &SupervisorInner) -> Option<Child> { inner.child.lock().ok().and_then(|mut g| g.take()) }
fn store_child(inner: &SupervisorInner, child: Child) { if let Ok(mut guard) = inner.child.lock() { *guard = Some(child); } }
/// 回收已退出子进程句柄；返回 true 表示子进程已提前退出
fn reap_child(inner: &SupervisorInner) -> bool {
    let mut exited = false;
    if let Ok(mut guard) = inner.child.lock() {
        if let Some(child) = guard.as_mut() { if let Ok(Some(_)) = child.try_wait() { *guard = None; exited = true; } }
    }
    exited
}
fn is_stale(inner: &SupervisorInner, generation: u64) -> bool { !inner.online() || inner.watchdog_generation.load(Ordering::SeqCst) != generation }
/// 指数退避：1s / 2s / 4s / 8s / 16s，封顶 30s
pub(crate) fn self_heal_backoff(failures: u32) -> Duration {
    Duration::from_millis(BACKOFF_BASE_MS.saturating_mul(1u64 << failures.saturating_sub(1).min(5)).min(BACKOFF_CAP_MS))
}
/// 连续失败达到上限后暂停自愈
pub(crate) fn should_pause_self_heal(failures: u32) -> bool { failures > SELF_HEAL_MAX_CONSECUTIVE_FAILURES }
/// 带令牌的鉴权自检结果：必须把「未就绪」与「令牌失配」分开，
/// 令牌失配时绝不能当成 ready（否则前端会带着错误令牌一路 401，却显示服务正常）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AuthProbe { Authorized, Unauthorized, NotReady }

/// 用 X-CW-Token 请求受保护端点（/api/v1/engine/status）做真实鉴权自检。
fn probe_api_auth(port: u16, token: &str) -> AuthProbe {
    let tok = token.trim();
    // 本地开发可能以 --no-auth 启动（后端忽略令牌头），此时仍必须带令牌自检，返回 200 即通过。
    let auth = (!tok.is_empty()).then_some(tok);
    match raw_http_request_with_token(port, "GET", "/api/v1/engine/status", None, 1200, auth) {
        Ok(resp) if matches!(resp.status, 401 | 403) => AuthProbe::Unauthorized,
        Ok(resp) if (200..300).contains(&resp.status) => AuthProbe::Authorized,
        // 4xx/5xx（引擎尚未初始化）或连接失败：属于「还没就绪」，继续等待
        Ok(_) | Err(_) => AuthProbe::NotReady,
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Readiness { Ready, TokenRejected, NotReady }
/// 等待后端就绪：TCP 健康 + 受保护端点鉴权双通过才算 ready；令牌失配立刻返回 TokenRejected。
fn wait_until_ready(inner: &SupervisorInner, timeout: Duration) -> Readiness {
    let deadline = Instant::now() + timeout;
    let mut token_rejected = false;
    while Instant::now() < deadline {
        if is_api_healthy(inner.port) {
            match probe_api_auth(inner.port, &inner.api_token()) {
                AuthProbe::Authorized => return Readiness::Ready,
                AuthProbe::Unauthorized => { token_rejected = true; break; }
                AuthProbe::NotReady => {}
            }
        }
        if !inner.online() || reap_child(inner) { return Readiness::NotReady; }
        thread::sleep(Duration::from_millis(120));
    }
    if token_rejected { return Readiness::TokenRejected; }
    if is_api_healthy(inner.port) {
        return match probe_api_auth(inner.port, &inner.api_token()) {
            AuthProbe::Authorized => Readiness::Ready,
            AuthProbe::Unauthorized => Readiness::TokenRejected,
            AuthProbe::NotReady => Readiness::NotReady,
        };
    }
    Readiness::NotReady
}
enum LaunchOutcome { Ready, NotReady, Failed }
/// 拉起后端并等待就绪；失败时已上报 failed
fn launch_and_wait(inner: &SupervisorInner, timeout: Duration) -> LaunchOutcome {
    let token = inner.api_token();
    match spawn_python_backend(inner.port, &token) {
        Ok(spawned) => {
            inner.set_log_path(Some(spawned.log_path.clone()));
            store_child(inner, spawned.child);
            match wait_until_ready(inner, timeout) {
                Readiness::Ready => LaunchOutcome::Ready,
                Readiness::TokenRejected => {
                    // 令牌失配：本机已有后端在跑但用的是另一枚令牌（或状态文件陈旧），必须显式 failed
                    inner.emit(BackendStatePayload::failed(
                        "本地后端已响应但鉴权自检失败：X-CW-Token 被拒绝（会话令牌失配）。请彻底退出桌面端与旧后端进程，或删除 logs/cw_api_server.json 后重启。",
                        inner.log_path()));
                    LaunchOutcome::Failed
                }
                Readiness::NotReady => LaunchOutcome::NotReady,
            }
        }
        Err(err) => {
            inner.set_log_path(err.log_path.clone());
            inner.emit(BackendStatePayload::failed(err.reason, err.log_path));
            LaunchOutcome::Failed
        }
    }
}
fn wait_until_down(port: u16, timeout: Duration) {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if !is_api_healthy(port) { return; }
        thread::sleep(Duration::from_millis(50));
    }
}
fn is_running_backend_admin(port: u16) -> Option<bool> {
    let resp = raw_http_request(port, "GET", "/api/v1/system/game-status", None, 800).ok()?;
    if resp.status != 200 { return None; }
    let val: serde_json::Value = serde_json::from_str(&resp.body).ok()?;
    val.get("is_admin").and_then(|v| v.as_bool())
}
/// 首次拉起：starting → 拉起/复用（若当前桌面端已提权而旧后端未提权则先替换）→ ready 或 failed，随后启动看门狗
fn bootstrap_sequence(inner: Arc<SupervisorInner>) {
    if !inner.online() { return; }
    inner.emit(BackendStatePayload::starting());
    if is_api_healthy(inner.port) {
        if crate::elevation::is_process_elevated() && is_running_backend_admin(inner.port) == Some(false) {
            post_local_api(inner.port, "/api/v1/engine/stop");
            post_local_api(inner.port, "/api/v1/system/shutdown");
            wait_until_down(inner.port, Duration::from_millis(1800));
        }
        if is_api_healthy(inner.port) {
            if let Some(existing_tok) = read_unified_api_token_for_port(inner.port) { inner.set_api_token(existing_tok); }
            // 复用已有实例前同样做鉴权自检：端口活着 ≠ 我们拿得到它的数据，仅 Authorized 放行
            match probe_api_auth(inner.port, &inner.api_token()) {
                AuthProbe::Authorized => {
                    inner.emit(BackendStatePayload::ready());
                    spawn_watchdog(inner);
                    return;
                }
                AuthProbe::Unauthorized => {
                    inner.emit(BackendStatePayload::failed(
                        "检测到已在运行的本机后端，但会话令牌失配（X-CW-Token 被拒绝）：请彻底退出旧后端进程，或删除 logs/cw_api_server.json 后重启桌面端。",
                        inner.log_path()));
                    spawn_watchdog(inner);
                    return;
                }
                AuthProbe::NotReady => {
                    inner.emit(BackendStatePayload::failed(
                        "检测到已在运行的本机后端，但服务尚未就绪（/api/v1/engine/status 未响应 200），看门狗将继续自愈",
                        inner.log_path()));
                    spawn_watchdog(inner);
                    return;
                }
            }
        }
    }
    match launch_and_wait(&inner, Duration::from_millis(INITIAL_READY_TIMEOUT_MS)) {
        LaunchOutcome::Ready => inner.emit(BackendStatePayload::ready()),
        LaunchOutcome::NotReady => inner.emit(BackendStatePayload::failed(
            "后端进程已拉起但健康检查超时（6s 内 /api/v1/system/health 未就绪），看门狗将继续自愈", inner.log_path())),
        LaunchOutcome::Failed => {}
    }
    spawn_watchdog(inner);
}
/// 后台看门狗：指数退避自愈，连续失败达到上限后暂停并上报 failed
fn spawn_watchdog(inner: Arc<SupervisorInner>) {
    let generation = inner.watchdog_generation.fetch_add(1, Ordering::SeqCst) + 1;
    thread::spawn(move || {
        let mut consecutive_failures: u32 = 0;
        loop {
            thread::sleep(Duration::from_secs(WATCHDOG_TICK_SECS));
            if is_stale(&inner, generation) || inner.healing_paused.load(Ordering::SeqCst) { return; }
            let _ = reap_child(&inner);
            if is_api_healthy(inner.port) && probe_api_auth(inner.port, &inner.api_token()) == AuthProbe::Authorized {
                consecutive_failures = 0;
                continue;
            }
            consecutive_failures += 1;
            if should_pause_self_heal(consecutive_failures) {
                inner.healing_paused.store(true, Ordering::SeqCst);
                inner.emit(BackendStatePayload::failed(
                    format!("连续 {} 次自愈失败，已暂停自动重启；请手动重启应用或查看后端日志", SELF_HEAL_MAX_CONSECUTIVE_FAILURES),
                    inner.log_path()));
                return;
            }
            // 指数退避等待（可被 shutdown/新代际随时打断）
            let deadline = Instant::now() + self_heal_backoff(consecutive_failures);
            while Instant::now() < deadline {
                if is_stale(&inner, generation) { return; }
                thread::sleep(Duration::from_millis(100));
            }
            if is_stale(&inner, generation) { return; }
            // 清理仍存活但不健康的旧 child 以释放端口
            if let Some(mut old) = take_child(&inner) { kill_process_tree(old.id()); let _ = old.kill(); let _ = old.wait(); }
            inner.emit(BackendStatePayload::starting());
            match launch_and_wait(&inner, Duration::from_secs(5)) {
                LaunchOutcome::Ready => inner.emit(BackendStatePayload::ready()),
                LaunchOutcome::NotReady => inner.emit(BackendStatePayload::failed(
                    "后端自愈拉起但健康检查超时（5s 内未就绪），看门狗将继续重试",
                    inner.log_path(),
                )),
                LaunchOutcome::Failed => {}
            }
        }
    });
}
fn kill_process_tree(pid: u32) {
    use std::os::windows::process::CommandExt;
    let _ = Command::new("taskkill").args(["/PID", &pid.to_string(), "/T", "/F"])
        .creation_flags(CREATE_NO_WINDOW).stdout(Stdio::null()).stderr(Stdio::null()).status();
}
pub fn is_api_healthy(port: u16) -> bool {
    let Ok(addr) = format!("127.0.0.1:{port}").parse::<SocketAddr>() else { return false; };
    let Ok(mut stream) = TcpStream::connect_timeout(&addr, Duration::from_millis(250)) else { return false; };
    let _ = stream.set_read_timeout(Some(Duration::from_millis(350)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(250)));
    let req = format!("GET /api/v1/system/health HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n");
    if stream.write_all(req.as_bytes()).is_err() { return false; }
    let mut buf = [0u8; 256];
    match stream.read(&mut buf) {
        Ok(n) if n > 0 => { let text = String::from_utf8_lossy(&buf[..n]); text.contains("200 OK") || text.contains("\"ok\":true") }
        _ => false,
    }
}
pub fn post_local_api(port: u16, path: &str) { let _ = raw_http_request(port, "POST", path, None, 400); }
pub fn post_local_api_with_token(port: u16, path: &str, token: Option<&str>) { let _ = raw_http_request_with_token(port, "POST", path, None, 400, token); }
/// 原生 TcpStream 直接请求 127.0.0.1 后端（自动附带会话令牌，绕过系统代理、CORS 与 WebView2 PNA）
pub fn raw_http_request(port: u16, method: &str, path: &str, body: Option<&str>, timeout_ms: u64) -> Result<RawHttpResponse, String> {
    let tok = read_unified_api_token_for_port(port);
    raw_http_request_with_token(port, method, path, body, timeout_ms, tok.as_deref())
}
pub fn raw_http_request_with_token(port: u16, method: &str, path: &str, body: Option<&str>, timeout_ms: u64, token: Option<&str>) -> Result<RawHttpResponse, String> {
    let addr: SocketAddr = format!("127.0.0.1:{port}").parse().map_err(|e: std::net::AddrParseError| e.to_string())?;
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_millis(timeout_ms.min(1500))).map_err(|e| format!("连接本地后端失败: {e}"))?;
    let rw_timeout = Some(Duration::from_millis(timeout_ms.max(500)));
    let _ = stream.set_write_timeout(rw_timeout);
    let _ = stream.set_read_timeout(rw_timeout);
    let bytes = body.unwrap_or("").as_bytes();
    let content_headers = if !bytes.is_empty() || matches!(method, "POST" | "PUT" | "PATCH") {
        format!("Content-Type: application/json\r\nContent-Length: {}\r\n", bytes.len())
    } else { String::new() };
    let auth_header = token.map(str::trim).filter(|t| !t.is_empty())
        .map(|t| format!("X-CW-Token: {t}\r\n")).unwrap_or_default();
    let req_head = format!("{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAccept: application/json\r\n{auth_header}{content_headers}Connection: close\r\n\r\n");
    stream.write_all(req_head.as_bytes()).map_err(|e| e.to_string())?;
    if !bytes.is_empty() { stream.write_all(bytes).map_err(|e| e.to_string())?; }
    let _ = stream.flush();
    let mut resp_bytes = Vec::with_capacity(4096);
    stream.read_to_end(&mut resp_bytes).map_err(|e| e.to_string())?;
    let raw = String::from_utf8_lossy(&resp_bytes);
    let Some((head, raw_body)) = raw.split_once("\r\n\r\n") else { return Err("本地服务返回格式异常".to_string()); };
    let status = head.lines().next().and_then(|line| line.split_whitespace().nth(1)).and_then(|code| code.parse::<u16>().ok()).unwrap_or(500);
    let is_chunked = head.lines().any(|l| l.to_ascii_lowercase().contains("transfer-encoding: chunked"));
    Ok(RawHttpResponse { status, body: if is_chunked { decode_chunked_body(raw_body) } else { raw_body.to_string() } })
}
fn decode_chunked_body(input: &str) -> String {
    let mut out = String::new();
    let mut rest = input.as_bytes();
    while let Some(pos) = rest.windows(2).position(|w| w == b"\r\n") {
        let len_str = String::from_utf8_lossy(&rest[..pos]);
        let size = match usize::from_str_radix(len_str.trim(), 16) { Ok(0) => break, Ok(n) => n, Err(_) => return input.to_string() };
        let chunk_start = pos + 2;
        if rest.len() < chunk_start + size { out.push_str(&String::from_utf8_lossy(&rest[chunk_start..])); break; }
        out.push_str(&String::from_utf8_lossy(&rest[chunk_start..chunk_start + size]));
        let next = chunk_start + size + 2;
        if rest.len() <= next { break; }
        rest = &rest[next..];
    }
    out
}
fn is_app_root(dir: &Path) -> bool { dir.join("api_server.py").is_file() }
/// 剥离 Windows canonicalize() 产生的 \\?\ 前缀
fn strip_verbatim_prefix(path: PathBuf) -> PathBuf {
    let s = path.to_string_lossy();
    if let Some(rest) = s.strip_prefix(r"\\?\UNC\") { return PathBuf::from(format!(r"\\{rest}")); }
    match s.strip_prefix(r"\\?\") { Some(rest) => PathBuf::from(rest), None => path }
}
fn canonical_or(path: PathBuf) -> PathBuf { path.canonicalize().map(strip_verbatim_prefix).unwrap_or(path) }
fn scan_dir_for_app_root(base: &Path) -> Option<PathBuf> {
    if is_app_root(base) { return Some(canonical_or(base.to_path_buf())); }
    for name in ["autochess", "working"] {
        let sub = base.join(name);
        if is_app_root(&sub) { return Some(canonical_or(sub)); }
    }
    let mut subdirs: Vec<PathBuf> = fs::read_dir(base).ok()?.filter_map(|e| e.ok()).map(|e| e.path())
        .filter(|p| p.is_dir() && !matches!(p.file_name().and_then(|n| n.to_str()).unwrap_or(""), ".git" | "node_modules" | "target" | "YOLO" | ".venv"))
        .collect();
    subdirs.sort();
    subdirs.into_iter().find(|sub| is_app_root(sub)).map(canonical_or)
}
/// 兜底日志文件候选路径（按优先级）
fn fallback_log_candidates() -> Vec<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(local_app_data) = std::env::var("LOCALAPPDATA") {
        let trimmed = local_app_data.trim();
        if !trimmed.is_empty() { candidates.push(PathBuf::from(trimmed).join("CurrencyWarDesktop").join("logs").join("desktop_backend_error.log")); }
    }
    if let Some(exe_dir) = std::env::current_exe().ok().and_then(|p| p.parent().map(Path::to_path_buf)) { candidates.push(exe_dir.join("currency-war-desktop-backend.log")); }
    candidates.push(std::env::temp_dir().join("currency-war-desktop-backend.log"));
    candidates
}
fn fallback_log_path() -> Option<String> { fallback_log_candidates().first().map(|p| p.display().to_string()) }
fn write_fallback_error_log(message: &str) {
    eprintln!("[CurrencyWarDesktop] {message}");
    for path in fallback_log_candidates() {
        if let Some(parent) = path.parent() { let _ = fs::create_dir_all(parent); }
        if let Ok(mut file) = OpenOptions::new().create(true).append(true).open(&path) { let _ = writeln!(file, "[CurrencyWarDesktop] {message}"); break; }
    }
}
pub fn resolve_working_root() -> Option<PathBuf> {
    for key in ["CW_APP_DIR", "CW_WORKING_DIR"] {
        if let Ok(env_dir) = std::env::var(key) {
            let trimmed = env_dir.trim().trim_end_matches(['\\', '/']);
            if !trimmed.is_empty() && is_app_root(&PathBuf::from(trimmed)) { return Some(canonical_or(PathBuf::from(trimmed))); }
        }
    }
    if let Ok(exe_path) = std::env::current_exe() {
        for anc in exe_path.ancestors().take(7) { if let Some(found) = scan_dir_for_app_root(anc) { return Some(found); } }
    }
    if let Ok(cwd) = std::env::current_dir() {
        for cand in [cwd.clone(), cwd.join(".."), cwd.join("../..")] { if let Some(found) = scan_dir_for_app_root(&cand) { return Some(found); } }
    }
    None
}
/// Windows 应用商店 python.exe 别名（0 字节占位）必须拒绝
fn is_windows_store_alias(path: &Path) -> bool {
    let s = path.to_string_lossy().replace('/', "\\").to_ascii_lowercase();
    s.contains("\\windowsapps\\") || s.ends_with("\\windowsapps")
}
/// 捆绑解释器候选（绝对路径，永不回退裸名 "python"）
fn venv_python_candidates(root: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Some(parent) = root.parent() { out.push(parent.join("YOLO").join(".venv").join("Scripts").join("python.exe")); }
    out.push(root.join("YOLO").join(".venv").join("Scripts").join("python.exe"));
    out.push(root.join(".venv").join("Scripts").join("python.exe"));
    out
}
/// 只允许 CW_PYTHON 指定的绝对路径或仓库内捆绑 venv
fn resolve_python_interpreter(root: &Path, explicit: Option<&Path>, exists: &dyn Fn(&Path) -> bool) -> Result<PathBuf, String> {
    if let Some(p) = explicit {
        if is_windows_store_alias(p) {
            return Err(format!("拒绝使用 Windows 应用商店的 python.exe 别名: {}（请改用捆绑 venv 或通过 CW_PYTHON 指定真实解释器）", p.display()));
        }
        if !exists(p) { return Err(format!("CW_PYTHON 指定的 Python 解释器不存在: {}", p.display())); }
        return Ok(p.to_path_buf());
    }
    for cand in venv_python_candidates(root) { if !is_windows_store_alias(&cand) && exists(&cand) { return Ok(cand); } }
    Err("未找到可用的 Python 解释器：请创建捆绑 venv（YOLO/.venv/Scripts/python.exe）或通过 CW_PYTHON 指定绝对路径；已彻底移除裸名 python 与 Windows 商店别名回退".to_string())
}
fn env_explicit_python() -> Option<PathBuf> {
    for key in ["CW_PYTHON", "CW_PYTHON_EXE"] {
        if let Ok(raw) = std::env::var(key) {
            let trimmed = raw.trim().trim_matches('"').trim();
            if !trimmed.is_empty() { return Some(PathBuf::from(trimmed)); }
        }
    }
    None
}
struct SpawnedBackend { child: Child, log_path: String }
struct BackendStartError { reason: String, log_path: Option<String> }
fn append_stdio(path: &Path) -> Stdio { OpenOptions::new().create(true).append(true).open(path).map(Stdio::from).unwrap_or_else(|_| Stdio::null()) }
fn spawn_python_backend(port: u16, api_token: &str) -> Result<SpawnedBackend, BackendStartError> {
    let root = resolve_working_root().ok_or_else(|| {
        let exe_desc = std::env::current_exe().map(|p| p.display().to_string()).unwrap_or_else(|_| "<unknown>".to_string());
        let cwd_desc = std::env::current_dir().map(|p| p.display().to_string()).unwrap_or_else(|_| "<unknown>".to_string());
        let reason = format!("无法定位后端入口 api_server.py（已检查环境变量 CW_APP_DIR / CW_WORKING_DIR、候选目录 [autochess, working] 及一级子目录；exe={exe_desc}, cwd={cwd_desc}）");
        write_fallback_error_log(&reason);
        BackendStartError { reason, log_path: fallback_log_path() }
    })?;
    let explicit = env_explicit_python();
    let interpreter = resolve_python_interpreter(&root, explicit.as_deref(), &|p| p.is_file()).map_err(|reason| {
        write_fallback_error_log(&reason);
        BackendStartError { reason, log_path: fallback_log_path() }
    })?;
    let logs_dir = root.join("logs");
    let _ = fs::create_dir_all(&logs_dir);
    let log_path = logs_dir.join("api_server.log");
    let mut cmd = Command::new(&interpreter);
    cmd.current_dir(&root)
        .env("PYTHONIOENCODING", "utf-8").env("PYTHONUNBUFFERED", "1")
        .env("NO_PROXY", "127.0.0.1,localhost").env("no_proxy", "127.0.0.1,localhost")
        .env("CW_API_TOKEN", api_token)
        .arg(root.join("api_server.py"))
        .args(["--host", "127.0.0.1", "--port", &port.to_string()])
        .stdout(append_stdio(&log_path)).stderr(append_stdio(&log_path));
    use std::os::windows::process::CommandExt;
    cmd.creation_flags(CREATE_NO_WINDOW);
    let log_path_str = log_path.display().to_string();
    match cmd.spawn() {
        Ok(child) => Ok(SpawnedBackend { child, log_path: log_path_str }),
        Err(err) => {
            let reason = format!("启动后端进程失败（interpreter={}, root={}, error={}）", interpreter.display(), root.display(), err);
            write_fallback_error_log(&reason);
            Err(BackendStartError { reason, log_path: Some(log_path_str) })
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn self_heal_backoff_is_exponential_and_capped() {
        let ms = |n: u32| self_heal_backoff(n).as_millis();
        assert_eq!((ms(1), ms(5), ms(20)), (1000, 16000, 30000));
        assert!(should_pause_self_heal(SELF_HEAL_MAX_CONSECUTIVE_FAILURES + 1));
    }
    #[test]
    fn process_liveness_gate_rejects_stale_pid() {
        // 当前进程必须判活；0 / 不存在的 pid 必须判死，否则陈旧 logs/cw_api_server.json 会被采信
        assert!(is_process_alive(std::process::id()));
        assert!(!is_process_alive(0));
        assert!(!is_process_alive(u32::MAX - 1));
    }
    #[test]
    fn auth_probe_never_reports_ready_on_unreachable_backend() {
        // 未监听的端口绝不能返回 Authorized（必须 NotReady，等待或失败）
        assert_eq!(probe_api_auth(1, "deadbeef"), AuthProbe::NotReady);
    }
}
