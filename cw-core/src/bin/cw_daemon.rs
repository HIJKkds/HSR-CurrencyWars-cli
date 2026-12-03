//! `cw_daemon` — 常驻守护进程可执行入口（默认 `127.0.0.1:18766`）
//!
//! 用法：
//!
//! ```text
//! cw_daemon [--host 127.0.0.1] [--port 18766] [--dry-run] [--mock]
//!           [--data-dir ../autochess/data]
//!           [--yolo-model ../YOLO/runs/my_model/weights/best_cpu.onnx]
//!           [--ort-dylib <onnxruntime.dll>]
//!           [--capture-interval-ms 35]
//! ```
//!
//! * `--dry-run`：所有鼠标/键盘动作只记录不注入（无窗口也能启动）；
//! * `--mock`：使用确定性合成帧源（无头演示 / CI / 压测 HTTP 契约）；
//! * `--yolo-model`：挂接 Phase 3 的 `ort` ONNX 检测器，`/observe` 直接返回语义句柄；
//! * `--data-dir`：挂接 Season 2 SSOT，`/query` 可用 `summary`/`role`/`bond`/`item`；
//! * Ctrl+C 触发 axum 优雅退出并 join 采集线程。

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use cw_core::capture::{CaptureBackend, FrameBuffer, FrameSource};
use cw_core::daemon::{DaemonConfig, DaemonState, VisionSnapshotBuilder};
use cw_core::protocol::{DaemonEndpoint, VisionBackend};

fn usage() -> String {
    [
        "cw_daemon — 货币战争 Rust 常驻守护进程",
        "",
        "选项：",
        "  --host <addr>                 监听地址（默认 127.0.0.1）",
        "  --port <port>                 监听端口（默认 18766）",
        "  --dry-run                     只记录不注入输入",
        "  --mock                        使用合成帧源（无头演示）",
        "  --data-dir <dir>              Season 2 SSOT 数据目录（autochess/data）",
        "  --yolo-model <onnx>           Phase 3 ONNX YOLO 模型路径",
        "  --ort-dylib <dll>             onnxruntime 动态库路径",
        "  --capture-interval-ms <ms>    采集轮询间隔（默认 35）",
        "  --capture-backend <name>      auto | wgc | print_window | bitblt",
        "  -h, --help                    显示帮助",
    ]
    .join("\n")
}

struct Args {
    host: String,
    port: u16,
    dry_run: bool,
    mock: bool,
    data_dir: Option<PathBuf>,
    yolo_model: Option<PathBuf>,
    ort_dylib: Option<PathBuf>,
    capture_interval_ms: u64,
    capture_backend: CaptureBackend,
}

impl Default for Args {
    fn default() -> Self {
        let endpoint = DaemonEndpoint::default();
        Self {
            host: endpoint.host,
            port: endpoint.port,
            dry_run: false,
            mock: false,
            data_dir: None,
            yolo_model: None,
            ort_dylib: None,
            capture_interval_ms: cw_core::daemon::DEFAULT_CAPTURE_INTERVAL_MS,
            capture_backend: CaptureBackend::Auto,
        }
    }
}

fn parse_args() -> Result<Option<Args>, String> {
    let mut args = Args::default();
    let mut iter = std::env::args().skip(1);
    while let Some(flag) = iter.next() {
        let mut value = || -> Result<String, String> {
            iter.next()
                .ok_or_else(|| format!("选项 {flag} 缺少参数值"))
        };
        match flag.as_str() {
            "-h" | "--help" => return Ok(None),
            "--host" => args.host = value()?,
            "--port" => {
                args.port = value()?
                    .parse::<u16>()
                    .map_err(|err| format!("--port 非法: {err}"))?
            }
            "--dry-run" => args.dry_run = true,
            "--mock" => args.mock = true,
            "--data-dir" => args.data_dir = Some(PathBuf::from(value()?)),
            "--yolo-model" => args.yolo_model = Some(PathBuf::from(value()?)),
            "--ort-dylib" => args.ort_dylib = Some(PathBuf::from(value()?)),
            "--capture-interval-ms" => {
                args.capture_interval_ms = value()?
                    .parse::<u64>()
                    .map_err(|err| format!("--capture-interval-ms 非法: {err}"))?
                    .clamp(1, 5000)
            }
            "--capture-backend" => args.capture_backend = CaptureBackend::parse(&value()?),
            other => return Err(format!("未知选项: {other}\n\n{}", usage())),
        }
    }
    Ok(Some(args))
}

fn main() {
    let args = match parse_args() {
        Ok(Some(args)) => args,
        Ok(None) => {
            println!("{}", usage());
            return;
        }
        Err(err) => {
            eprintln!("{err}");
            std::process::exit(2);
        }
    };

    let runtime = match tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .worker_threads(2)
        .build()
    {
        Ok(runtime) => runtime,
        Err(err) => {
            eprintln!("创建 tokio 运行时失败: {err}");
            std::process::exit(1);
        }
    };
    if let Err(err) = runtime.block_on(run(args)) {
        eprintln!("cw_daemon 退出: {err}");
        std::process::exit(1);
    }
}

async fn run(args: Args) -> Result<(), Box<dyn std::error::Error>> {
    let mut config = DaemonConfig {
        endpoint: DaemonEndpoint::new(args.host.clone(), args.port),
        dry_run: args.dry_run,
        require_foreground: !args.dry_run,
        capture_backend: args.capture_backend,
        capture_interval: Duration::from_millis(args.capture_interval_ms),
        data_dir: args.data_dir.clone(),
        yolo_model: args.yolo_model.clone(),
        ort_dylib: args.ort_dylib.clone(),
        ..DaemonConfig::default()
    };
    if args.mock {
        config.dry_run = true;
        config.require_foreground = false;
    }

    // Phase 3：按需初始化 ONNX Runtime 并挂接 YOLO 检测器
    let mut builder = DaemonState::builder(config.clone());
    if let Some(model) = config.yolo_model.clone() {
        if let Some(dylib) = config.ort_dylib.clone() {
            std::env::set_var(cw_core::vision::ENV_ORT_DYLIB, &dylib);
        }
        match cw_core::vision::OrtVisionBackend::with_defaults(&model) {
            Ok(backend) => {
                let detector = backend.detector();
                println!(
                    "ONNX YOLO 已就绪: {} | 静态输入={} | 网络={:?} | 类别={}",
                    model.display(),
                    detector.is_static(),
                    detector.net_size(),
                    backend.class_names().len()
                );
                builder = builder
                    .with_snapshot_builder(Arc::new(VisionSnapshotBuilder::new(Arc::new(backend))));
            }
            Err(err) => {
                eprintln!("ONNX YOLO 加载失败（回退像素级 HUD 快照）: {err}");
            }
        }
    }
    if let Some(dir) = config.data_dir.clone() {
        if dir.is_dir() {
            println!("SSOT 数据目录: {}", dir.display());
        } else {
            eprintln!("SSOT 数据目录不存在: {}（/query 将返回空结果）", dir.display());
        }
    }

    let state = builder.build();
    if args.mock {
        state.start_capture(Box::new(MockFrameSource::new(1920, 1080)));
    }
    let addr = config.listen_addr();
    let listener = tokio::net::TcpListener::bind(addr.as_str()).await?;
    let local = listener.local_addr()?;
    println!("cw_daemon 监听 http://{local}  (dry_run={})", config.dry_run);
    println!("  GET  /health   GET /status   POST /observe  /act  /query  /reset");
    println!("  Ctrl+C 停止");

    let serve_state = state.clone();
    let result = axum::serve(listener, cw_core::daemon::router(state))
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
            println!("\n收到 Ctrl+C，正在优雅退出…");
        })
        .await;
    serve_state.stop_capture();
    result?;
    Ok(())
}

/// 与 `cw_core::capture::MockFrameSource` 同构的最小包装（仅用于 `--mock`）。
struct MockFrameSource {
    inner: cw_core::capture::MockFrameSource,
}

impl MockFrameSource {
    fn new(width: u32, height: u32) -> Self {
        Self {
            inner: cw_core::capture::MockFrameSource::new(width, height).with_step(3),
        }
    }
}

impl FrameSource for MockFrameSource {
    fn capture_into(
        &mut self,
        out: &mut FrameBuffer,
    ) -> Result<cw_core::capture::FrameInfo, cw_core::capture::CaptureError> {
        self.inner.capture_into(out)
    }

    fn backend(&self) -> CaptureBackend {
        CaptureBackend::Mock
    }
}
