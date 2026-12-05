//! win_tracker.rs - 游戏窗口追踪、HUD 跟随与截屏排除（Win32 探测复用 cw_core::game_window）
use cw_core::game_window::{is_pid_alive, probe_game_window, MatchConfig};
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;
use tauri::{AppHandle, Emitter, Manager, PhysicalPosition, PhysicalSize};
/// 游戏活跃时的轮询间隔（ms）
pub const POLL_ACTIVE_MS: u64 = 200;
/// 无游戏时的轮询间隔（ms）
pub const POLL_IDLE_MS: u64 = 1000;
/// WDA_EXCLUDEFROMCAPTURE (0x11)：BitBlt 类截屏看不到该窗口
pub const WDA_EXCLUDEFROMCAPTURE: u32 = 0x0000_0011;
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GamePresence { Absent = 0, Running = 1, Minimized = 2 }
/// 追踪线程写、命令线程读的共享状态
#[derive(Clone)]
pub struct GamePresenceState { flag: Arc<AtomicU8> }
impl GamePresenceState {
    pub fn new() -> Self { Self { flag: Arc::new(AtomicU8::new(GamePresence::Absent as u8)) } }
    pub fn get(&self) -> GamePresence {
        match self.flag.load(Ordering::Relaxed) { 1 => GamePresence::Running, 2 => GamePresence::Minimized, _ => GamePresence::Absent }
    }
    pub fn set(&self, presence: GamePresence) { self.flag.store(presence as u8, Ordering::Relaxed); }
}
impl Default for GamePresenceState { fn default() -> Self { Self::new() } }
/// 自适应轮询间隔：游戏活跃 200ms，无游戏 1000ms
pub fn poll_interval(game_found: bool) -> Duration { Duration::from_millis(if game_found { POLL_ACTIVE_MS } else { POLL_IDLE_MS }) }
#[link(name = "user32")]
extern "system" { fn SetWindowDisplayAffinity(hwnd: *mut std::ffi::c_void, affinity: u32) -> i32; }
/// 尽力让 HUD 对截屏不可见；失败只记日志，绝不移动窗口
pub fn apply_exclude_from_capture<R: tauri::Runtime>(hud_window: &tauri::WebviewWindow<R>) -> bool {
    let raw = match hud_window.hwnd() {
        Ok(hwnd) => hwnd.0 as *mut std::ffi::c_void,
        Err(err) => {
            eprintln!("[CurrencyWarDesktop] 读取 HUD 窗口句柄失败，跳过 WDA_EXCLUDEFROMCAPTURE: {err}");
            return false;
        }
    };
    if raw.is_null() {
        eprintln!("[CurrencyWarDesktop] HUD 窗口句柄为空，跳过 WDA_EXCLUDEFROMCAPTURE");
        return false;
    }
    if unsafe { SetWindowDisplayAffinity(raw, WDA_EXCLUDEFROMCAPTURE) } == 0 {
        eprintln!("[CurrencyWarDesktop] WDA_EXCLUDEFROMCAPTURE 失败（HUD 保持原位）: {}", std::io::Error::last_os_error());
        return false;
    }
    true
}
/// 窗口消失后连续命中多少次才确认游戏已关闭（约 2s）
const GAME_CLOSED_TICKS: u32 = 2;
#[derive(Clone, Copy)]
struct GameWindowInfo { pid: u32, minimized: bool, client_x: i32, client_y: i32, client_w: u32, client_h: u32 }
/// 复用 cw_core 的原生客户端窗口匹配（与原实现一致，不回退云客户端）
fn probe() -> Option<GameWindowInfo> {
    let cfg = MatchConfig { allow_cloud: false, ..MatchConfig::default() };
    let probe = probe_game_window(&cfg);
    probe.hwnd?;
    Some(GameWindowInfo {
        pid: probe.pid.unwrap_or(0), minimized: probe.minimized, client_x: probe.client_x, client_y: probe.client_y,
        client_w: probe.w.max(0) as u32, client_h: probe.h.max(0) as u32,
    })
}
/// 客户区右上角固定大悬浮窗的物理屏幕位置与尺寸
fn hud_rect(info: &GameWindowInfo) -> (i32, i32, u32, u32) {
    let cw = info.client_w.max(640) as f32;
    let ch = info.client_h.max(360) as f32;
    let margin_x = (cw * 0.012).round().clamp(12.0, 26.0) as i32;
    let margin_y = (ch * 0.016).round().clamp(12.0, 28.0) as i32;
    let max_w = info.client_w.saturating_sub((margin_x * 2).max(0) as u32).max(280);
    let max_h = info.client_h.saturating_sub((margin_y * 2).max(0) as u32).max(180);
    let w = ((cw * 0.27).round().clamp(400.0, 520.0) as u32).min(max_w);
    let h = ((ch * 0.44).round().clamp(340.0, 500.0) as u32).min(max_h);
    (info.client_x + info.client_w as i32 - w as i32 - margin_x, info.client_y + margin_y, w, h)
}
pub fn spawn_game_window_tracker(app_handle: AppHandle, hud_enabled: Arc<AtomicBool>, presence: GamePresenceState) {
    thread::spawn(move || {
        let (mut seen_game, mut tracked_pid, mut closed_ticks, mut closed_notified) = (false, 0u32, 0u32, false);
        let (mut last_rect, mut last_visible, mut exclusion_applied): (Option<(i32, i32, u32, u32)>, bool, bool) = (None, false, false);
        loop {
            match probe() {
                Some(info) => {
                    seen_game = true;
                    if info.pid != 0 { tracked_pid = info.pid; }
                    closed_ticks = 0;
                    presence.set(if info.minimized { GamePresence::Minimized } else { GamePresence::Running });
                    // 仅在最小化/尺寸不可用时隐藏；仅失去焦点绝不隐藏
                    let should_show = hud_enabled.load(Ordering::Relaxed) && !info.minimized && info.client_w >= 320 && info.client_h >= 240;
                    if let Some(hud) = app_handle.get_webview_window("hud") {
                        if should_show {
                            let rect = hud_rect(&info);
                            if last_rect != Some(rect) {
                                let _ = hud.set_size(PhysicalSize::new(rect.2, rect.3));
                                let _ = hud.set_position(PhysicalPosition::new(rect.0, rect.1));
                                let _ = hud.set_ignore_cursor_events(true);
                                last_rect = Some(rect);
                            }
                            if !last_visible {
                                let _ = hud.set_ignore_cursor_events(true);
                                let _ = hud.show();
                                last_visible = true;
                                if !exclusion_applied { exclusion_applied = apply_exclude_from_capture(&hud); }
                                let _ = app_handle.emit("hud://visibility", true);
                            }
                        } else if last_visible {
                            let _ = hud.hide();
                            last_visible = false;
                            let _ = app_handle.emit("hud://visibility", false);
                        }
                    }
                    thread::sleep(poll_interval(true));
                }
                None => {
                    presence.set(GamePresence::Absent);
                    if last_visible {
                        if let Some(hud) = app_handle.get_webview_window("hud") { let _ = hud.hide(); }
                        last_visible = false;
                        let _ = app_handle.emit("hud://visibility", false);
                    }
                    // 游戏进程退出：仅隐藏 HUD 并通知前端，绝不强杀应用
                    if seen_game {
                        if is_pid_alive(tracked_pid) { closed_ticks = 0; closed_notified = false; }
                        else {
                            closed_ticks += 1;
                            if closed_ticks >= GAME_CLOSED_TICKS && !closed_notified {
                                closed_notified = true;
                                if let Some(hud) = app_handle.get_webview_window("hud") { let _ = hud.hide(); }
                                let _ = app_handle.emit("hud://visibility", false);
                                let _ = app_handle.emit("game://closed", ());
                            }
                        }
                    }
                    thread::sleep(poll_interval(false));
                }
            }
        }
    });
}
