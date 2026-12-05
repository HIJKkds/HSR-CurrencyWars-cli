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

/// 32-byte little-endian header for `bgra8_shm` zero-copy frame transport:
/// [0..8] magic ("CWSHMFRM"), [8..16] seqlock (even=stable, odd=writing),
/// [16..20] width, [20..24] height, [24..28] stride, [28..32] byte_len.
const SHM_MAGIC: u64 = 0x4357_5348_4D46_524D;
const SHM_HEADER_BYTES: usize = 32;

fn encode_shm_header(seq: u64, width: u32, height: u32, stride: u32, byte_len: u32) -> [u8; SHM_HEADER_BYTES] {
    let mut hdr = [0u8; SHM_HEADER_BYTES];
    hdr[0..8].copy_from_slice(&SHM_MAGIC.to_le_bytes());
    hdr[8..16].copy_from_slice(&seq.to_le_bytes());
    hdr[16..20].copy_from_slice(&width.to_le_bytes());
    hdr[20..24].copy_from_slice(&height.to_le_bytes());
    hdr[24..28].copy_from_slice(&stride.to_le_bytes());
    hdr[28..32].copy_from_slice(&byte_len.to_le_bytes());
    hdr
}

/// Shared-memory name of ring slot `slot` at `generation` (a new generation = a fresh mapping).
fn shm_slot_name(pid: u32, slot: usize, generation: u32) -> String {
    format!("Local\\cw_native_shm_{pid}_s{slot}_g{generation}")
}

#[cfg(windows)]
mod shm_win32 {
    use super::{encode_shm_header, shm_slot_name, SHM_HEADER_BYTES};
    use std::sync::atomic::{fence, Ordering};
    use windows::core::PCWSTR;
    use windows::Win32::Foundation::{CloseHandle, GetLastError, ERROR_ALREADY_EXISTS, HANDLE, INVALID_HANDLE_VALUE};
    use windows::Win32::System::Memory::{
        CreateFileMappingW, MapViewOfFile, UnmapViewOfFile, FILE_MAP_WRITE, MEMORY_MAPPED_VIEW_ADDRESS,
        PAGE_READWRITE,
    };

    const MIN_SHM_BYTES: usize = 16 * 1024 * 1024; // 16 MiB (fits up to 1440p+ without realloc)
    /// Rotating slots: back-to-back frames never reuse the mapping a reader just picked up.
    const SHM_RING_SLOTS: usize = 4;

    /// One mapped frame slot (`handle` + view + capacity), reclaimed on drop/rotation.
    struct ShmSlot {
        handle: HANDLE,
        view: MEMORY_MAPPED_VIEW_ADDRESS,
        capacity: usize,
        name: String,
        generation: u32,
    }
    impl ShmSlot {
        const fn empty() -> Self {
            Self {
                handle: HANDLE(std::ptr::null_mut()),
                view: MEMORY_MAPPED_VIEW_ADDRESS { Value: std::ptr::null_mut() },
                capacity: 0,
                name: String::new(),
                generation: 0,
            }
        }
        fn release(&mut self) {
            unsafe {
                if !self.view.Value.is_null() {
                    let _ = UnmapViewOfFile(self.view);
                    self.view = MEMORY_MAPPED_VIEW_ADDRESS { Value: std::ptr::null_mut() };
                }
                if !self.handle.is_invalid() && !self.handle.0.is_null() {
                    let _ = CloseHandle(self.handle);
                    self.handle = HANDLE(std::ptr::null_mut());
                }
            }
            self.capacity = 0;
        }
    }
    impl Drop for ShmSlot {
        fn drop(&mut self) {
            self.release();
        }
    }

    /// Small ring of frame mappings so two clients reading consecutive frames cannot tear each other.
    pub struct ShmFrameWriter {
        slots: [ShmSlot; SHM_RING_SLOTS],
        cursor: usize,
        seq: u64,
    }
    // SAFETY: Exclusively owned behind NativeOps::capture_cache Mutex.
    unsafe impl Send for ShmFrameWriter {}

    impl ShmFrameWriter {
        pub fn new() -> Self {
            Self { slots: std::array::from_fn(|_| ShmSlot::empty()), cursor: 0, seq: 0 }
        }

        /// (Re)map one ring slot at its next generation when the requested size no longer fits.
        fn ensure_capacity(&mut self, slot: usize, needed: usize) -> Result<(), String> {
            if !self.slots[slot].view.Value.is_null() && self.slots[slot].capacity >= needed {
                return Ok(());
            }
            let capacity = needed.max(MIN_SHM_BYTES);
            let security = cw_core::pipe_service::UserScopedSecurity::current_user()
                .map_err(|e| format!("构造 SHM 安全描述符失败: {e}"))?;
            let target = &mut self.slots[slot];
            target.release();
            let hi = ((capacity as u64) >> 32) as u32;
            let lo = (capacity as u64 & 0xFFFF_FFFF) as u32;
            for _attempt in 0..8 {
                target.generation = target.generation.wrapping_add(1);
                let name = shm_slot_name(std::process::id(), slot, target.generation);
                let wide: Vec<u16> = name.encode_utf16().chain(std::iter::once(0)).collect();
                unsafe {
                    let handle = CreateFileMappingW(
                        INVALID_HANDLE_VALUE,
                        Some(security.attributes()),
                        PAGE_READWRITE,
                        hi,
                        lo,
                        PCWSTR(wide.as_ptr()),
                    )
                    .map_err(|e| format!("CreateFileMappingW 失败: {e}"))?;
                    // Reject pre-existing mappings to prevent object squatting across processes.
                    if GetLastError() == ERROR_ALREADY_EXISTS {
                        let _ = CloseHandle(handle);
                        continue;
                    }
                    let view = MapViewOfFile(handle, FILE_MAP_WRITE, 0, 0, capacity);
                    if view.Value.is_null() {
                        let _ = CloseHandle(handle);
                        return Err("MapViewOfFile 返回空指针".to_string());
                    }
                    target.name = name;
                    target.handle = handle;
                    target.view = view;
                    target.capacity = capacity;
                }
                return Ok(());
            }
            Err("CreateFileMappingW 连续检测到同名对象预占，已拒绝复用".to_string())
        }

        pub fn write_frame(&mut self, frame: &cw_core::capture::FrameBuffer) -> Result<(String, u64, usize, usize), String> {
            let byte_len = frame.bgra.len();
            let total = SHM_HEADER_BYTES.checked_add(byte_len).ok_or_else(|| "帧长度溢出".to_string())?;
            // Rotate first: consecutive frames always land in different slots.
            let slot = self.cursor % SHM_RING_SLOTS;
            self.cursor = (slot + 1) % SHM_RING_SLOTS;
            self.ensure_capacity(slot, total)?;
            // Seqlock: odd seq while writing, even seq once pixels are completely written.
            let odd_seq = self.seq.wrapping_add(1);
            let even_seq = odd_seq.wrapping_add(1);
            self.seq = even_seq;
            let target = &self.slots[slot];
            let ptr = target.view.Value as *mut u8;
            unsafe {
                let hdr_odd = encode_shm_header(odd_seq, frame.width, frame.height, frame.stride as u32, byte_len as u32);
                std::ptr::copy_nonoverlapping(hdr_odd.as_ptr(), ptr, SHM_HEADER_BYTES);
                fence(Ordering::Release);
                std::ptr::copy_nonoverlapping(frame.bgra.as_ptr(), ptr.add(SHM_HEADER_BYTES), byte_len);
                fence(Ordering::Release);
                std::ptr::copy_nonoverlapping(even_seq.to_le_bytes().as_ptr(), ptr.add(8), 8);
            }
            Ok((target.name.clone(), even_seq, target.capacity, byte_len))
        }
    }
}

struct NativeOps {
    actor: std::sync::Mutex<ActionActor>,
    /// Shared `dry_run` authority (same `Arc` as [`DataPlaneState`]): read before every input op.
    dry_run: Arc<std::sync::atomic::AtomicBool>,
    /// Launch-time floor: once started in rehearsal the process can never become live.
    launch_dry_run: bool,
    #[cfg(windows)]
    capture_cache: std::sync::Mutex<Option<(isize, u32, cw_core::capture::Win32Capture, cw_core::capture::FrameBuffer)>>,
    #[cfg(windows)]
    shm_writer: std::sync::Mutex<shm_win32::ShmFrameWriter>,
    vision_cache: std::sync::Mutex<Option<(String, Arc<cw_core::vision::VisionPipeline>)>>,
}
impl NativeOps {
    fn new(dry_run: bool, abort_flag: Arc<std::sync::atomic::AtomicBool>, dry_run_flag: Arc<std::sync::atomic::AtomicBool>) -> Self {
        let mut cfg = cw_core::action::ActionConfig::default();
        cfg.dry_run = dry_run;
        Self {
            // The actor keeps the shared latch, so a later tightening takes effect immediately.
            actor: std::sync::Mutex::new(ActionActor::spawn_with_state(cfg, Some(abort_flag), Arc::clone(&dry_run_flag))),
            dry_run: dry_run_flag,
            launch_dry_run: dry_run,
            #[cfg(windows)]
            capture_cache: std::sync::Mutex::new(None),
            #[cfg(windows)]
            shm_writer: std::sync::Mutex::new(shm_win32::ShmFrameWriter::new()),
            vision_cache: std::sync::Mutex::new(None),
        }
    }
    /// Live dry-run state shared with the data plane and the input actor (tightening only).
    fn effective_dry_run(&self, op_dry_run: bool) -> bool {
        op_dry_run || self.launch_dry_run || self.dry_run.load(std::sync::atomic::Ordering::Acquire)
    }
    /// A panicked action thread must not take the whole data plane down: recover the guard.
    fn actor(&self) -> std::sync::MutexGuard<'_, ActionActor> {
        self.actor.lock().unwrap_or_else(|poisoned| {
            tracing::error!(target: "cw_core::native_svc", "动作执行器锁中毒，回收内部状态后继续");
            poisoned.into_inner()
        })
    }
    fn get_or_load_pipeline(&self, model_path: &str) -> Result<Arc<cw_core::vision::VisionPipeline>, String> {
        let mut guard = self.vision_cache.lock().unwrap_or_else(|poisoned| {
            tracing::error!(target: "cw_core::native_svc", "视觉缓存锁中毒，回收内部状态后继续");
            poisoned.into_inner()
        });
        if let Some((cached_path, pipeline)) = guard.as_ref() {
            if cached_path == model_path { return Ok(Arc::clone(pipeline)); }
        }
        let detector = cw_core::vision::YoloOnnxDetector::load(model_path, cw_core::vision::YoloOptions::default()).map_err(|e| e.to_string())?;
        let _ = detector.warmup();
        let pipeline = Arc::new(cw_core::vision::VisionPipeline::new(detector));
        *guard = Some((model_path.to_string(), Arc::clone(&pipeline)));
        Ok(pipeline)
    }
}
fn probe_window() -> cw_core::game_window::WindowProbe {
    cw_core::game_window::probe_game_window(&cw_core::game_window::MatchConfig::default())
}
/// Absolute desktop coordinates stay inside a sane pixel range (int16 desktop bounds).
const MAX_ABS_COORD: i32 = 32_767;

/// Clamp one absolute coordinate: NaN/inf must never reach `SendInput`.
fn clamp_abs_coord(value: f64) -> i32 {
    if !value.is_finite() {
        return 0;
    }
    cw_core::geometry::round_even(value).clamp(-MAX_ABS_COORD, MAX_ABS_COORD)
}

/// Clamp one normalized (0..=1) anchor so an out-of-range request cannot point outside the viewport.
fn clamp_normalized(value: f64) -> f64 {
    if value.is_finite() {
        value.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// Resolve click point: normalized coordinates use 16:9 content viewport + client origin (no inverted DPI scaling).
fn resolve_click_point(x: f64, y: f64, normalized: bool, probe: &cw_core::game_window::WindowProbe) -> cw_core::geometry::Point {
    if normalized {
        let anchor = cw_core::geometry::get_anchor_pos((
            clamp_normalized(x),
            clamp_normalized(y),
        ), probe.w, probe.h);
        cw_core::geometry::Point::new(probe.client_x + anchor.x, probe.client_y + anchor.y)
    } else {
        cw_core::geometry::Point::new(clamp_abs_coord(x), clamp_abs_coord(y))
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
        cw_core::geometry::Point::new(clamp_abs_coord(x1), clamp_abs_coord(y1)),
        cw_core::geometry::Point::new(clamp_abs_coord(x2), clamp_abs_coord(y2)),
    ))
}
impl DataPlaneOps for NativeOps {
    fn window_info(&self) -> Result<Value, String> {
        serde_json::to_value(&probe_window()).map_err(|e| e.to_string())
    }
    fn capture_frame(&self) -> Result<Value, String> {
        self.capture_frame_with_params(&Value::Null)
    }
    fn capture_frame_with_params(&self, params: &Value) -> Result<Value, String> {
        let prefer_shm = params.get("prefer_shm").map(cw_core::pipe_service::py_truthy).unwrap_or(false);
        let _ = prefer_shm;
        platform!({
            let probe = probe_window();
            let hwnd = probe.hwnd.ok_or_else(|| "未找到游戏窗口".to_string())?;
            let mut guard = self.capture_cache.lock().unwrap_or_else(|poisoned| {
                tracing::error!(target: "cw_core::native_svc", "采集缓存锁中毒，回收内部状态后继续");
                poisoned.into_inner()
            });
            // A cached HWND is only reused while its owning process is still alive: Windows recycles
            // handle values, so a restarted game could otherwise be captured through a dead handle.
            let need_new = match guard.as_ref() {
                Some((cached_hwnd, cached_pid, _, _)) => *cached_hwnd != hwnd || *cached_pid == 0
                    || !cw_core::game_window::is_pid_alive(*cached_pid),
                None => true,
            };
            if need_new {
                let source = cw_core::capture::Win32Capture::with_defaults(hwnd).map_err(|e| e.to_string())?;
                *guard = Some((hwnd, probe.pid.unwrap_or(0), source, cw_core::capture::FrameBuffer::new(0, 0)));
            }
            let (_, _, source, frame) = guard.as_mut().expect("capture cache populated");
            if let Err(e) = cw_core::capture::FrameSource::capture_into(source, frame) {
                *guard = None;
                // The handle is suspect: force the next probe to re-enumerate instead of trusting it.
                cw_core::game_window::invalidate_game_window_cache();
                return Err(e.to_string());
            }
            if prefer_shm {
                if let Ok(mut shm) = self.shm_writer.lock() {
                    if let Ok((shm_name, shm_seq, shm_size, byte_len)) = shm.write_frame(frame) {
                        return Ok(json!({
                            "width": frame.width, "height": frame.height, "stride": frame.stride,
                            "frame_id": frame.frame_id, "timestamp_ms": frame.timestamp_ms,
                            "encoding": "bgra8_shm", "shm_name": shm_name, "shm_seq": shm_seq,
                            "shm_size": shm_size, "byte_len": byte_len
                        }));
                    }
                }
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
            // `dry_run` is decided from the live shared latch, never from a start-up copy.
            if self.effective_dry_run(dry_run) {
                return Ok(json!({ "clicked": false, "skipped": true, "reason": "dry_run", "dry_run": true, "point": [point.x, point.y] }));
            }
            self.actor().click(point, cw_core::action::ClickButton::Left).map_err(|e| e.to_string())?;
            Ok(json!({ "clicked": true, "point": [point.x, point.y] }))
        })
    }
    fn mouse_drag(&self, params: &Value, dry_run: bool) -> Result<Value, String> {
        let (from, to) = parse_drag_points(params)?;
        if self.effective_dry_run(dry_run) {
            return Ok(json!({ "dragged": false, "skipped": true, "reason": "dry_run", "dry_run": true, "from": [from.x, from.y], "to": [to.x, to.y] }));
        }
        platform!({
            self.actor().drag(from, to).map_err(|e| e.to_string())?;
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
    // One shared `dry_run` latch is handed to both the state and the input actor.
    let ops = Arc::new(NativeOps::new(dry_run, state.fused_flag(), state.dry_run_flag()));
    match serve(config, state, ops) {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(err) => { eprintln!("数据面服务异常: {err}"); std::process::ExitCode::FAILURE }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn shm_slot_names_are_per_slot_and_generation() {
        assert_eq!(shm_slot_name(4242, 0, 1), "Local\\cw_native_shm_4242_s0_g1");
        assert_ne!(shm_slot_name(4242, 0, 1), shm_slot_name(4242, 1, 1));
        assert_ne!(shm_slot_name(4242, 0, 1), shm_slot_name(4242, 0, 2));
        assert!(shm_slot_name(7, 3, 9).ends_with("_s3_g9"));
    }
    #[test]
    fn click_coordinates_are_finite_and_clamped() {
        let probe = cw_core::game_window::WindowProbe { client_x: 0, client_y: 0, w: 1920, h: 1080, ..Default::default() };
        let far = resolve_click_point(1e12, -1e12, false, &probe);
        assert_eq!((far.x, far.y), (MAX_ABS_COORD, -MAX_ABS_COORD));
        let broken = resolve_click_point(f64::NAN, f64::INFINITY, false, &probe);
        assert_eq!((broken.x, broken.y), (0, 0), "非有限坐标必须夹紧为 0，绝不能下发");
        let normalized = resolve_click_point(9.0, -3.0, true, &probe);
        assert_eq!((normalized.x, normalized.y), (1920, 0));
        let exact = resolve_click_point(500.5, 300.5, false, &probe);
        assert_eq!((exact.x, exact.y), (500, 300));
    }
    #[test]
    fn shm_header_encoding_is_little_endian_32_bytes() {
        let hdr = encode_shm_header(42, 1920, 1080, 7680, 8294400);
        assert_eq!(hdr.len(), SHM_HEADER_BYTES);
        assert_eq!(u64::from_le_bytes(hdr[0..8].try_into().unwrap()), SHM_MAGIC);
        assert_eq!(u64::from_le_bytes(hdr[8..16].try_into().unwrap()), 42);
        assert_eq!(u32::from_le_bytes(hdr[16..20].try_into().unwrap()), 1920);
        assert_eq!(u32::from_le_bytes(hdr[20..24].try_into().unwrap()), 1080);
        assert_eq!(u32::from_le_bytes(hdr[24..28].try_into().unwrap()), 7680);
        assert_eq!(u32::from_le_bytes(hdr[28..32].try_into().unwrap()), 8294400);
    }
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
    fn ops_with_shared_dry_run(dry_run: bool, flag: Arc<std::sync::atomic::AtomicBool>) -> NativeOps {
        NativeOps::new(dry_run, Arc::new(std::sync::atomic::AtomicBool::new(false)), flag)
    }
    #[test]
    fn input_ops_follow_the_shared_dry_run_latch() {
        let flag = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let ops = ops_with_shared_dry_run(true, Arc::clone(&flag));
        assert!(ops.effective_dry_run(true));
        assert!(ops.effective_dry_run(false), "启动即演练：任何 op 都不得注入");
        let live_flag = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let live = ops_with_shared_dry_run(false, Arc::clone(&live_flag));
        assert!(!live.effective_dry_run(false), "未收紧时为实时模式");
        live_flag.store(true, std::sync::atomic::Ordering::Release);
        assert!(live.effective_dry_run(false), "数据面收紧后必须立即变为演练态（无需重启）");
    }
    #[cfg(windows)]
    #[test]
    fn dry_run_click_and_drag_are_marked_skipped() {
        let ops = ops_with_shared_dry_run(true, Arc::new(std::sync::atomic::AtomicBool::new(true)));
        let click = ops.mouse_click(&json!({ "x": 100, "y": 200 }), true).expect("dry-run click");
        assert_eq!((click["skipped"].clone(), click["reason"].clone()), (json!(true), json!("dry_run")));
        assert_eq!(click["clicked"], json!(false));
        let drag = ops.mouse_drag(&json!({ "x1": 10, "y1": 20, "x2": 30, "y2": 40 }), true).expect("dry-run drag");
        assert_eq!((drag["skipped"].clone(), drag["reason"].clone()), (json!(true), json!("dry_run")));
        assert_eq!(drag["dragged"], json!(false));
    }
}
