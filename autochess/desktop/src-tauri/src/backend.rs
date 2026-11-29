//! backend.rs - 本地 Python FastAPI 后端进程托管、健康就绪等待、日志落盘与看门狗守护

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

#[derive(Debug, Serialize, Deserialize)]
pub struct RawHttpResponse {
    pub status: u16,
    pub body: String,
}

pub struct BackendSupervisor {
    port: u16,
    child: Arc<Mutex<Option<Child>>>,
    shutting_down: Arc<AtomicBool>,
    watchdog_generation: Arc<AtomicU64>,
}

impl BackendSupervisor {
    pub fn start(port: u16) -> Self {
        let child = Arc::new(Mutex::new(None));
        let shutting_down = Arc::new(AtomicBool::new(false));

        let sup = Self {
            port,
            child,
            shutting_down,
            watchdog_generation: Arc::new(AtomicU64::new(0)),
        };

        // 启动时若健康接口未就绪则拉起 Python 后端，并同步等待其就绪（最多 5.5s）
        if !is_api_healthy(port) {
            if let Some(proc_child) = spawn_python_backend(port) {
                if let Ok(mut guard) = sup.child.lock() {
                    *guard = Some(proc_child);
                }
                sup.wait_until_ready(Duration::from_millis(5500));
            }
        }

        sup.spawn_watchdog();
        sup
    }

    pub fn port(&self) -> u16 {
        self.port
    }

    fn wait_until_ready(&self, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        while Instant::now() < deadline {
            if is_api_healthy(self.port) {
                return true;
            }
            // 若子进程已异常提前退出，立即结束等待避免无谓阻塞
            if let Ok(mut guard) = self.child.lock() {
                if let Some(c) = guard.as_mut() {
                    if let Ok(Some(_status)) = c.try_wait() {
                        *guard = None;
                        return false;
                    }
                }
            }
            thread::sleep(Duration::from_millis(100));
        }
        is_api_healthy(self.port)
    }

    /// 后台轻量看门狗：若托管的 Python 后端意外崩溃且程序未在退出，自动拉起恢复连接
    fn spawn_watchdog(&self) {
        let port = self.port;
        let child_arc = self.child.clone();
        let stopping = self.shutting_down.clone();
        let gen_arc = self.watchdog_generation.clone();
        let my_gen = gen_arc.fetch_add(1, Ordering::SeqCst) + 1;

        thread::spawn(move || {
            let mut unhealthy_streak: u32 = 0;
            let stale = || stopping.load(Ordering::SeqCst) || gen_arc.load(Ordering::SeqCst) != my_gen;
            loop {
                thread::sleep(Duration::from_secs(2));
                if stale() {
                    break;
                }

                // 清理已退出子进程句柄
                let mut child_exited = false;
                if let Ok(mut guard) = child_arc.lock() {
                    if let Some(c) = guard.as_mut() {
                        if let Ok(Some(_)) = c.try_wait() {
                            *guard = None;
                            child_exited = true;
                        }
                    }
                }

                if is_api_healthy(port) {
                    unhealthy_streak = 0;
                    continue;
                }

                unhealthy_streak += 1;
                if child_exited || unhealthy_streak >= 2 {
                    unhealthy_streak = 0;
                    if stale() {
                        break;
                    }
                    // 若仍有存活但不健康的旧 child，先彻底清理以释放端口
                    if let Ok(mut guard) = child_arc.lock() {
                        if let Some(mut old) = guard.take() {
                            kill_process_tree(old.id());
                            let _ = old.kill();
                            let _ = old.wait();
                        }
                    }
                    if let Some(new_child) = spawn_python_backend(port) {
                        if let Ok(mut guard) = child_arc.lock() {
                            *guard = Some(new_child);
                        }
                        // 给新进程最多 5s 启动时间，防止重复拉起
                        let deadline = Instant::now() + Duration::from_secs(5);
                        while Instant::now() < deadline && !stale() {
                            if is_api_healthy(port) {
                                break;
                            }
                            thread::sleep(Duration::from_millis(150));
                        }
                    }
                }
            }
        });
    }

    /// 优雅通知本地 API 停止引擎与服务，并彻底清理托管子进程树（防止 .venv shim 残留子 python.exe）
    pub fn shutdown(&self, abort_engine: bool) {
        self.shutting_down.store(true, Ordering::SeqCst);
        self.watchdog_generation.fetch_add(1, Ordering::SeqCst);
        if abort_engine {
            post_local_api(self.port, "/api/v1/engine/abort");
        } else {
            post_local_api(self.port, "/api/v1/engine/stop");
        }
        post_local_api(self.port, "/api/v1/system/shutdown");

        if let Ok(mut guard) = self.child.lock() {
            if let Some(mut c) = guard.take() {
                let pid = c.id();
                let deadline = Instant::now() + Duration::from_millis(700);
                let mut exited = false;
                while Instant::now() < deadline {
                    if let Ok(Some(_)) = c.try_wait() {
                        exited = true;
                        break;
                    }
                    thread::sleep(Duration::from_millis(40));
                }
                if !exited {
                    kill_process_tree(pid);
                    let _ = c.kill();
                    let _ = c.wait();
                }
            }
        }
    }

    /// 取消提权重启时恢复看门狗运行标志
    pub fn resume_after_cancelled_relaunch(&self) {
        self.shutting_down.store(false, Ordering::SeqCst);
        if !is_api_healthy(self.port) {
            if let Some(proc_child) = spawn_python_backend(self.port) {
                if let Ok(mut guard) = self.child.lock() {
                    *guard = Some(proc_child);
                }
                self.wait_until_ready(Duration::from_millis(5500));
            }
        }
        self.spawn_watchdog();
    }
}

fn kill_process_tree(pid: u32) {
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        let _ = Command::new("taskkill")
            .args(["/PID", &pid.to_string(), "/T", "/F"])
            .creation_flags(CREATE_NO_WINDOW)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = pid;
    }
}

pub fn is_api_healthy(port: u16) -> bool {
    let addr: SocketAddr = match format!("127.0.0.1:{}", port).parse() {
        Ok(a) => a,
        Err(_) => return false,
    };
    let mut stream = match TcpStream::connect_timeout(&addr, Duration::from_millis(250)) {
        Ok(s) => s,
        Err(_) => return false,
    };
    let _ = stream.set_read_timeout(Some(Duration::from_millis(350)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(250)));
    let req = format!(
        "GET /api/v1/system/health HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nConnection: close\r\n\r\n",
        port
    );
    if stream.write_all(req.as_bytes()).is_err() {
        return false;
    }
    let mut buf = [0u8; 256];
    match stream.read(&mut buf) {
        Ok(n) if n > 0 => {
            let text = String::from_utf8_lossy(&buf[..n]);
            text.contains("200 OK") || text.contains("\"ok\":true")
        }
        _ => false,
    }
}

pub fn post_local_api(port: u16, path: &str) {
    let _ = raw_http_request(port, "POST", path, None, 400);
}

/// 通过原生本地 TcpStream 直接请求 127.0.0.1 后端（100% 绕过系统代理、CORS 与 WebView2 PNA 限制）
pub fn raw_http_request(
    port: u16,
    method: &str,
    path: &str,
    body: Option<&str>,
    timeout_ms: u64,
) -> Result<RawHttpResponse, String> {
    let addr: SocketAddr = format!("127.0.0.1:{}", port)
        .parse()
        .map_err(|e: std::net::AddrParseError| e.to_string())?;
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_millis(timeout_ms.min(1500)))
        .map_err(|e| format!("连接本地后端失败: {}", e))?;
    let rw_timeout = Some(Duration::from_millis(timeout_ms.max(500)));
    let _ = stream.set_write_timeout(rw_timeout);
    let _ = stream.set_read_timeout(rw_timeout);

    let payload = body.unwrap_or("");
    let bytes = payload.as_bytes();
    let content_headers = if !bytes.is_empty() || matches!(method, "POST" | "PUT" | "PATCH") {
        format!(
            "Content-Type: application/json\r\nContent-Length: {}\r\n",
            bytes.len()
        )
    } else {
        String::new()
    };

    let req_head = format!(
        "{} {} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAccept: application/json\r\n{}Connection: close\r\n\r\n",
        method, path, port, content_headers
    );
    stream
        .write_all(req_head.as_bytes())
        .map_err(|e| e.to_string())?;
    if !bytes.is_empty() {
        stream.write_all(bytes).map_err(|e| e.to_string())?;
    }
    let _ = stream.flush();

    let mut resp_bytes = Vec::with_capacity(4096);
    stream
        .read_to_end(&mut resp_bytes)
        .map_err(|e| e.to_string())?;
    let raw = String::from_utf8_lossy(&resp_bytes);
    let (head, raw_body) = match raw.split_once("\r\n\r\n") {
        Some((h, b)) => (h, b),
        None => return Err("本地服务返回格式异常".to_string()),
    };

    let status = head
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .and_then(|code| code.parse::<u16>().ok())
        .unwrap_or(500);

    let is_chunked = head
        .lines()
        .any(|l| l.to_ascii_lowercase().contains("transfer-encoding: chunked"));
    let decoded_body = if is_chunked {
        decode_chunked_body(raw_body)
    } else {
        raw_body.to_string()
    };

    Ok(RawHttpResponse {
        status,
        body: decoded_body,
    })
}

fn decode_chunked_body(input: &str) -> String {
    let mut out = String::new();
    let mut rest = input.as_bytes();
    while let Some(pos) = rest.windows(2).position(|w| w == b"\r\n") {
        let len_str = String::from_utf8_lossy(&rest[..pos]);
        let size = match usize::from_str_radix(len_str.trim(), 16) {
            Ok(0) => break,
            Ok(n) => n,
            Err(_) => return input.to_string(),
        };
        let chunk_start = pos + 2;
        if rest.len() < chunk_start + size {
            out.push_str(&String::from_utf8_lossy(&rest[chunk_start..]));
            break;
        }
        out.push_str(&String::from_utf8_lossy(&rest[chunk_start..chunk_start + size]));
        let next = chunk_start + size + 2;
        if rest.len() <= next {
            break;
        }
        rest = &rest[next..];
    }
    out
}

fn is_app_root(dir: &Path) -> bool {
    dir.join("api_server.py").is_file()
}

/// 剥离 Windows canonicalize() 产生的 `\\?\` / `\\?\UNC\` 前缀
fn strip_verbatim_prefix(path: PathBuf) -> PathBuf {
    let s = path.to_string_lossy();
    if let Some(rest) = s.strip_prefix(r"\\?\UNC\") {
        return PathBuf::from(format!(r"\\{}", rest));
    }
    if let Some(rest) = s.strip_prefix(r"\\?\") {
        return PathBuf::from(rest);
    }
    path
}

fn canonical_or(path: PathBuf) -> PathBuf {
    match path.canonicalize() {
        Ok(p) => strip_verbatim_prefix(p),
        Err(_) => path,
    }
}

fn scan_dir_for_app_root(base: &Path) -> Option<PathBuf> {
    if is_app_root(base) {
        return Some(canonical_or(base.to_path_buf()));
    }
    for cand_name in ["autochess", "working"] {
        let sub = base.join(cand_name);
        if is_app_root(&sub) {
            return Some(canonical_or(sub));
        }
    }
    let entries = fs::read_dir(base).ok()?;
    let mut subdirs: Vec<PathBuf> = entries
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| {
            if !p.is_dir() {
                return false;
            }
            let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
            !matches!(name, ".git" | "node_modules" | "target" | "YOLO" | ".venv")
        })
        .collect();
    subdirs.sort();
    for sub in subdirs {
        if is_app_root(&sub) {
            return Some(canonical_or(sub));
        }
    }
    None
}

fn write_fallback_error_log(message: &str) {
    eprintln!("[CurrencyWarDesktop] {}", message);
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(local_app_data) = std::env::var("LOCALAPPDATA") {
        let trimmed = local_app_data.trim();
        if !trimmed.is_empty() {
            candidates.push(
                PathBuf::from(trimmed)
                    .join("CurrencyWarDesktop")
                    .join("logs")
                    .join("desktop_backend_error.log"),
            );
        }
    }
    if let Ok(exe_path) = std::env::current_exe() {
        if let Some(exe_dir) = exe_path.parent() {
            candidates.push(exe_dir.join("currency-war-desktop-backend.log"));
        }
    }
    candidates.push(std::env::temp_dir().join("currency-war-desktop-backend.log"));

    for path in candidates {
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        if let Ok(mut file) = OpenOptions::new().create(true).append(true).open(&path) {
            let _ = writeln!(file, "[CurrencyWarDesktop] {}", message);
            break;
        }
    }
}

pub fn resolve_working_root() -> Option<PathBuf> {
    for env_key in ["CW_APP_DIR", "CW_WORKING_DIR"] {
        if let Ok(env_dir) = std::env::var(env_key) {
            let trimmed = env_dir.trim().trim_end_matches(['\\', '/']);
            if !trimmed.is_empty() {
                let p = PathBuf::from(trimmed);
                if is_app_root(&p) {
                    return Some(canonical_or(p));
                }
            }
        }
    }
    if let Ok(exe_path) = std::env::current_exe() {
        for anc in exe_path.ancestors().take(7) {
            if let Some(found) = scan_dir_for_app_root(anc) {
                return Some(found);
            }
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        for cand in [cwd.clone(), cwd.join(".."), cwd.join("../..")] {
            if let Some(found) = scan_dir_for_app_root(&cand) {
                return Some(found);
            }
        }
    }
    None
}

fn spawn_python_backend(port: u16) -> Option<Child> {
    let root = match resolve_working_root() {
        Some(r) => r,
        None => {
            let exe_desc = std::env::current_exe()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|_| "<unknown>".to_string());
            let cwd_desc = std::env::current_dir()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|_| "<unknown>".to_string());
            write_fallback_error_log(&format!(
                "无法定位后端入口 api_server.py（已检查环境变量 CW_APP_DIR / CW_WORKING_DIR、候选目录 [autochess, working] 及一级子目录；exe={}, cwd={}）",
                exe_desc, cwd_desc
            ));
            return None;
        }
    };
    let venv_python = root
        .parent()
        .map(|p| p.join("YOLO").join(".venv").join("Scripts").join("python.exe"))
        .filter(|p| p.exists());

    let mut cmd = match venv_python {
        Some(py) => Command::new(py),
        None => Command::new("python"),
    };

    // 将后端输出写入 <app_root>/logs/api_server.log，便于维护排障（绝不静默丢弃错误）
    let logs_dir = root.join("logs");
    let _ = fs::create_dir_all(&logs_dir);
    let log_path = logs_dir.join("api_server.log");
    let stdout_cfg = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&log_path)
        .map(Stdio::from)
        .unwrap_or_else(|_| Stdio::null());
    let stderr_cfg = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&log_path)
        .map(Stdio::from)
        .unwrap_or_else(|_| Stdio::null());

    cmd.current_dir(&root)
        .env("PYTHONIOENCODING", "utf-8")
        .env("PYTHONUNBUFFERED", "1")
        .env("NO_PROXY", "127.0.0.1,localhost")
        .env("no_proxy", "127.0.0.1,localhost")
        .arg(root.join("api_server.py"))
        .arg("--host")
        .arg("127.0.0.1")
        .arg("--port")
        .arg(port.to_string())
        .stdout(stdout_cfg)
        .stderr(stderr_cfg);

    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    match cmd.spawn() {
        Ok(child) => Some(child),
        Err(err) => {
            write_fallback_error_log(&format!(
                "启动后端进程失败（root={}, error={}）",
                root.display(),
                err
            ));
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scan_dir_prefers_autochess_and_discovers_arbitrary_subdir_with_anchor() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let base = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join(format!("cw_backend_test_{}_{}", std::process::id(), nanos));
        let _ = fs::remove_dir_all(&base);
        let custom = base.join("custom_app");
        fs::create_dir_all(&custom).unwrap_or_else(|e| panic!("create_dir_all({:?}) failed: {}", custom, e));
        fs::write(custom.join("api_server.py"), "# anchor\n").unwrap();

        let found_custom = scan_dir_for_app_root(&base).expect("should find custom_app via anchor");
        assert_eq!(found_custom, canonical_or(custom));

        let autochess = base.join("autochess");
        fs::create_dir_all(&autochess).unwrap();
        fs::write(autochess.join("api_server.py"), "# anchor\n").unwrap();

        let found_autochess = scan_dir_for_app_root(&base).expect("should prefer autochess");
        assert_eq!(found_autochess, canonical_or(autochess));

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn strip_verbatim_prefix_handles_disk_and_unc() {
        assert_eq!(strip_verbatim_prefix(PathBuf::from(r"\\?\A:\x\y")), PathBuf::from(r"A:\x\y"));
        assert_eq!(strip_verbatim_prefix(PathBuf::from(r"\\?\UNC\srv\share\a")), PathBuf::from(r"\\srv\share\a"));
        assert_eq!(strip_verbatim_prefix(PathBuf::from(r"C:\plain")), PathBuf::from(r"C:\plain"));
    }
}
