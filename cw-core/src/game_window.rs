//! Win32 game-window probing: enumeration, native/cloud matching, client geometry, DPI, focus.
use serde::{Deserialize, Serialize};
use crate::geometry::{Point, Rect, WindowGeometry};
pub const TARGET_PROCESS: &str = "StarRail.exe";
pub const TARGET_CLASS: &str = "UnityWndClass";
pub const TARGET_TITLES: [&str; 3] = ["崩坏：星穹铁道", "崩坏: 星穹铁道", "Honkai: Star Rail"];
pub const CLOUD_TARGET_TITLES: [&str; 8] = ["云·星穹铁道", "云·崩坏：星穹铁道", "云·崩坏: 星穹铁道",
    "云崩坏：星穹铁道", "云星穹铁道", "Cloud Honkai: Star Rail", "Honkai: Star Rail Cloud",
    "Honkai Star Rail Cloud"];
pub const CLOUD_TARGET_PROCESSES: [&str; 4] = ["CloudStarRail.exe", "miHoYoCloudGame.exe",
    "StarRailCloud.exe", "云·星穹铁道.exe"];
pub const CLOUD_ALLOWED_CLASS_PREFIXES: [&str; 9] = ["Chrome_WidgetWin_", "CefBrowserWindow", "Qt5",
    "Qt6", "ApplicationFrameWindow", "UnityWndClass", "SDL_app", "Electron_WidgetWin_", "HwndWrapper"];
pub const EXCLUDED_WINDOW_CLASSES: [&str; 11] = ["ConsoleWindowClass", "CASCADIA_HOSTING_WINDOW_CLASS",
    "Notepad", "CabinetWClass", "ExploreWClass", "Shell_TrayWnd", "WorkerW", "Progman",
    "TaskManagerWindow", "TkTopLevel", "Windows.UI.Core.CoreWindow"];
/// Window matching policy (Python `find_game_window` kwargs).
#[derive(Clone, Debug)]
pub struct MatchConfig {
    pub target_title: Option<String>,
    pub target_titles: Vec<String>,
    pub target_class: Option<String>,
    pub require_visible: bool,
    pub require_non_minimized: bool,
    pub min_width: i32,
    pub min_height: i32,
    pub allow_cloud: bool,
}
impl Default for MatchConfig {
    fn default() -> Self {
        Self {
            target_title: None,
            target_titles: TARGET_TITLES.iter().map(|s| (*s).to_string()).collect(),
            target_class: Some(TARGET_CLASS.to_string()),
            require_visible: true,
            require_non_minimized: false,
            min_width: 0,
            min_height: 0,
            allow_cloud: true,
        }
    }
}
impl MatchConfig {
    pub fn native_only() -> Self { Self::default() }
    pub fn lenient() -> Self { Self { target_class: None, ..Self::default() } }
    pub fn with_min_size(mut self, width: i32, height: i32) -> Self { self.min_width = width; self.min_height = height; self }
    pub fn with_require_non_minimized(mut self, required: bool) -> Self { self.require_non_minimized = required; self }
}
/// Located game window.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GameWindow {
    pub hwnd: isize,
    pub title: String,
}
impl GameWindow {
    pub fn new(hwnd: isize, title: impl Into<String>) -> Self { Self { hwnd, title: title.into() } }
}
/// Selection priority: env override > native match > largest cloud candidate.
pub(crate) fn select_game_window(env_match: Option<(isize, String, i64)>,
                                 native_match: Option<(isize, String)>,
                                 cloud_candidates: Vec<(i64, isize, String)>) -> Option<GameWindow> {
    if let Some((hwnd, title, _)) = env_match { return Some(GameWindow::new(hwnd, title)); }
    if let Some((hwnd, title)) = native_match { return Some(GameWindow::new(hwnd, title)); }
    cloud_candidates.into_iter().max_by_key(|c| c.0).map(|(_, hwnd, title)| GameWindow::new(hwnd, title))
}
/// Full window probe snapshot (Python `probe_game_window`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WindowProbe {
    pub hwnd: Option<isize>,
    pub title: Option<String>,
    pub pid: Option<u32>,
    pub minimized: bool,
    pub is_foreground: bool,
    pub w: i32,
    pub h: i32,
    pub client_x: i32,
    pub client_y: i32,
    pub win_x: i32,
    pub win_y: i32,
    pub win_w: i32,
    pub win_h: i32,
    pub dpi: u32,
}
impl WindowProbe {
    pub fn found(&self) -> bool { self.hwnd.is_some() }
    pub fn client_rect_on_screen(&self) -> Rect { Rect::from_xywh(self.client_x, self.client_y, self.w, self.h) }
    pub fn dpi_scale(&self) -> f64 { if self.dpi == 0 { 1.0 } else { f64::from(self.dpi) / 96.0 } }
}
pub fn is_cloud_game_title(title: &str) -> bool {
    let s = title.trim();
    !s.is_empty() && CLOUD_TARGET_TITLES.iter().any(|t| s.contains(t))
}
/// Cloud class acceptance rule (Python `_is_cloud_class_acceptable`).
pub fn is_cloud_class_acceptable(class_name: &str, w: i32, h: i32) -> bool {
    if EXCLUDED_WINDOW_CLASSES.contains(&class_name) { return false; }
    CLOUD_ALLOWED_CLASS_PREFIXES.iter().any(|p| class_name.starts_with(p)) || (w >= 640 && h >= 360)
}
/// Title match (Python `_title_matches`).
pub fn title_matches(title: &str, cfg: &MatchConfig) -> bool {
    match cfg.target_title.as_deref() {
        Some(explicit) => title.contains(explicit),
        None => cfg.target_titles.iter().any(|t| title.contains(t.as_str())),
    }
}
/// Effective `SR_GAME_WINDOW_TITLE` override.
///
/// Python parity: the environment variable is a *fallback*. When a caller passes an explicit
/// `target_title`, the env var is ignored entirely (previously both were consulted at once, so an
/// env var + `target_title` combination matched nothing at all).
pub fn effective_env_title<'a>(target_title: Option<&str>, env_title: Option<&'a str>) -> Option<&'a str> {
    if target_title.is_some() { return None; }
    env_title.map(str::trim).filter(|value| !value.is_empty())
}
/// One cached window handle together with the process that owned it when it was resolved.
#[derive(Clone, Debug, PartialEq)]
pub struct CachedHwnd { pub hwnd: isize, pub pid: u32, pub title: String, pub resolved_ms: f64 }
/// Single-slot HWND cache keyed by the match configuration.
///
/// A cached handle is only reused while its owning process is still alive *and* the window still
/// exists: Windows recycles HWND values, so a stale handle from a restarted game would silently
/// send input to an unrelated window.
#[derive(Clone, Debug)]
pub struct HwndCache { slot: Option<(String, CachedHwnd)>, ttl_ms: f64 }
impl Default for HwndCache {
    fn default() -> Self { Self { slot: None, ttl_ms: 750.0 } }
}
impl HwndCache {
    pub fn new(ttl_ms: f64) -> Self { Self { slot: None, ttl_ms: if ttl_ms.is_finite() { ttl_ms.clamp(0.0, 60_000.0) } else { 750.0 } } }
    pub fn ttl_ms(&self) -> f64 { self.ttl_ms }
    pub fn clear(&mut self) { self.slot = None; }
    pub fn cached(&self) -> Option<&CachedHwnd> { self.slot.as_ref().map(|(_, entry)| entry) }
    /// Cache hit with injected validators (pure: unit-testable without any Win32 call).
    pub fn lookup_with(&mut self, key: &str, now_ms: f64, pid_alive: impl Fn(u32) -> bool, window_exists: impl Fn(isize) -> bool) -> Option<GameWindow> {
        let Some((cached_key, entry)) = self.slot.as_ref() else { return None };
        let fresh = now_ms.is_finite() && entry.resolved_ms.is_finite() && (now_ms - entry.resolved_ms).abs() <= self.ttl_ms;
        let valid = cached_key == key && fresh && entry.pid != 0 && pid_alive(entry.pid) && window_exists(entry.hwnd);
        if !valid { self.slot = None; return None; }
        let entry = self.cached()?.clone();
        Some(GameWindow::new(entry.hwnd, entry.title))
    }
    /// Cache hit validated against the live process table and window list.
    pub fn lookup(&mut self, key: &str, now_ms: f64) -> Option<GameWindow> {
        self.lookup_with(key, now_ms, is_pid_alive, is_window)
    }
    /// Store a resolved window (PID must be known, otherwise the entry is never reused).
    pub fn store(&mut self, key: &str, hwnd: isize, pid: u32, title: &str, now_ms: f64) {
        let resolved_ms = if now_ms.is_finite() { now_ms } else { 0.0 };
        self.slot = Some((key.to_string(), CachedHwnd { hwnd, pid, title: title.to_string(), resolved_ms }));
    }
}
/// Cache key covering every `MatchConfig` field that changes which window is matched.
pub fn match_config_key(cfg: &MatchConfig) -> String {
    format!("{:?}|{}|{:?}|{}|{}|{}|{}|{}", cfg.target_title, cfg.target_titles.join("\u{1f}"), cfg.target_class,
            cfg.require_visible, cfg.require_non_minimized, cfg.min_width, cfg.min_height, cfg.allow_cloud)
}
#[cfg(windows)]
mod win_impl {
    use super::*;
    use windows::core::BOOL;
    use windows::Win32::Foundation::{CloseHandle, HWND, LPARAM, POINT, RECT};
    use windows::Win32::Graphics::Gdi::ClientToScreen;
    use windows::Win32::System::Threading::{GetExitCodeProcess, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION};
    use windows::Win32::UI::HiDpi::{AreDpiAwarenessContextsEqual, GetDpiForWindow,
        GetThreadDpiAwarenessContext, SetProcessDpiAwarenessContext, DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE,
        DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, DPI_AWARENESS_CONTEXT_SYSTEM_AWARE, DPI_AWARENESS_CONTEXT_UNAWARE};
    use windows::Win32::UI::WindowsAndMessaging::{BringWindowToTop, EnumWindows, GetClassNameW,
        GetClientRect, GetForegroundWindow, GetSystemMetrics, GetWindowRect, GetWindowTextW,
        GetWindowThreadProcessId, IsIconic, IsWindow, IsWindowVisible, SetForegroundWindow, ShowWindow,
        SM_CXVIRTUALSCREEN, SM_CYVIRTUALSCREEN, SM_CXSCREEN, SM_CYSCREEN, SM_XVIRTUALSCREEN,
        SM_YVIRTUALSCREEN, SW_RESTORE};
    pub(crate) fn to_hwnd(hwnd: isize) -> HWND { HWND(hwnd as *mut core::ffi::c_void) }
    pub(crate) fn hwnd_isize(hwnd: HWND) -> isize { hwnd.0 as isize }
    pub(crate) fn window_title(hwnd: HWND) -> String {
        let mut buf = [0u16; 512];
        let n = unsafe { GetWindowTextW(hwnd, &mut buf) };
        if n <= 0 { String::new() } else { String::from_utf16_lossy(&buf[..n as usize]) }
    }
    pub(crate) fn window_class(hwnd: HWND) -> String {
        let mut buf = [0u16; 256];
        let n = unsafe { GetClassNameW(hwnd, &mut buf) };
        if n <= 0 { String::new() } else { String::from_utf16_lossy(&buf[..n as usize]) }
    }
    pub(crate) fn client_size(hwnd: HWND) -> (i32, i32) {
        let mut rc = RECT::default();
        if unsafe { GetClientRect(hwnd, &mut rc) }.is_err() { return (0, 0); }
        ((rc.right - rc.left).max(0), (rc.bottom - rc.top).max(0))
    }
    pub(crate) fn window_rect(hwnd: HWND) -> Option<Rect> {
        let mut rc = RECT::default();
        unsafe { GetWindowRect(hwnd, &mut rc) }.ok()?;
        Some(Rect::new(rc.left, rc.top, rc.right, rc.bottom))
    }
    pub(crate) fn client_origin(hwnd: HWND) -> Option<Point> {
        let mut pt = POINT { x: 0, y: 0 };
        if unsafe { ClientToScreen(hwnd, &mut pt) }.0 == 0 { return None; }
        Some(Point::new(pt.x, pt.y))
    }
    pub(crate) fn dpi_for_hwnd(hwnd: HWND) -> u32 {
        let dpi = unsafe { GetDpiForWindow(hwnd) };
        if dpi == 0 { 96 } else { dpi }
    }
    struct EnumCtx<'a> {
        cfg: &'a MatchConfig,
        env_title: Option<String>,
        env_class: Option<String>,
        cloud_fallback: bool,
        native_match: Option<(isize, String)>,
        env_match: Option<(isize, String, i64)>,
        cloud_candidates: Vec<(i64, isize, String)>,
    }
    impl EnumCtx<'_> {
        fn too_small(&self, w: i32, h: i32) -> bool {
            (self.cfg.min_width > 0 && w < self.cfg.min_width) || (self.cfg.min_height > 0 && h < self.cfg.min_height)
        }
    }
    unsafe extern "system" fn enum_cb(hwnd: HWND, lparam: LPARAM) -> BOOL {
        let ctx = unsafe { &mut *(lparam.0 as *mut EnumCtx<'_>) };
        let cfg = ctx.cfg;
        if (cfg.require_visible && unsafe { IsWindowVisible(hwnd) }.0 == 0)
            || (cfg.require_non_minimized && unsafe { IsIconic(hwnd) }.0 != 0) { return BOOL(1); }
        let title = window_title(hwnd);
        if title.is_empty() { return BOOL(1); }
        // 0. Explicit SR_GAME_WINDOW_TITLE / SR_GAME_WINDOW_CLASS override. `env_title` is already
        //    filtered down to `None` when the caller passed an explicit `target_title`.
        if let Some(env_title) = ctx.env_title.as_deref() {
            if !title.contains(env_title) { return BOOL(1); }
            let cls = window_class(hwnd);
            if let Some(env_class) = ctx.env_class.as_deref() {
                if cls != env_class { return BOOL(1); }
            } else if EXCLUDED_WINDOW_CLASSES.contains(&cls.as_str()) { return BOOL(1); }
            let (w, h) = client_size(hwnd);
            if ctx.too_small(w, h) { return BOOL(1); }
            let area = i64::from(w) * i64::from(h);
            if ctx.env_match.as_ref().map(|m| area > m.2).unwrap_or(true) {
                ctx.env_match = Some((hwnd_isize(hwnd), title, area));
            }
            return BOOL(1);
        }
        // 1. Native client (strict class match); BOOL(0) stops enumeration.
        if title_matches(&title, cfg) {
            let class_ok = cfg.target_class.as_deref().map(|c| window_class(hwnd) == c).unwrap_or(true);
            if class_ok {
                let (w, h) = client_size(hwnd);
                if !ctx.too_small(w, h) {
                    ctx.native_match = Some((hwnd_isize(hwnd), title));
                    return BOOL(0);
                }
                return BOOL(1);
            }
        }
        // 2. Cloud client / standalone window.
        if ctx.cloud_fallback && is_cloud_game_title(&title) {
            let cls = window_class(hwnd);
            let (w, h) = client_size(hwnd);
            if !is_cloud_class_acceptable(&cls, w, h) || ctx.too_small(w, h) { return BOOL(1); }
            if unsafe { IsIconic(hwnd) }.0 == 0 && (w < 300 || h < 200) { return BOOL(1); }
            ctx.cloud_candidates.push((i64::from(w) * i64::from(h), hwnd_isize(hwnd), title));
        }
        BOOL(1)
    }
    pub(crate) fn find_game_window(cfg: &MatchConfig) -> Option<GameWindow> {
        let env_var = |name: &str| std::env::var(name).ok().map(|v| v.trim().to_string()).filter(|v| !v.is_empty());
        let raw_env_title = env_var("SR_GAME_WINDOW_TITLE");
        // Python parity: an explicit `target_title` always wins over SR_GAME_WINDOW_TITLE.
        let env_title = effective_env_title(cfg.target_title.as_deref(), raw_env_title.as_deref()).map(str::to_string);
        let env_class = if env_title.is_some() { env_var("SR_GAME_WINDOW_CLASS") } else { None };
        let cloud_fallback = cfg.allow_cloud && cfg.target_title.is_none() && env_title.is_none()
            && cfg.target_class.as_deref() == Some(TARGET_CLASS);
        let mut ctx = EnumCtx { cfg, env_title, env_class, cloud_fallback, native_match: None,
                                env_match: None, cloud_candidates: Vec::new() };
        let ctx_ptr: *mut EnumCtx<'_> = &mut ctx;
        if let Err(err) = unsafe { EnumWindows(Some(enum_cb), LPARAM(ctx_ptr as isize)) } {
            // A BOOL(0) early exit also surfaces as Err; only drop the result when nothing matched.
            if ctx.native_match.is_none() && ctx.env_match.is_none() && ctx.cloud_candidates.is_empty() {
                tracing::debug!(target: "cw_core::game_window", error = %err, "EnumWindows failed");
                return None;
            }
        }
        select_game_window(ctx.env_match, ctx.native_match, ctx.cloud_candidates)
    }
    pub(crate) fn probe(cfg: &MatchConfig) -> WindowProbe {
        // Identity comes from the PID-validated cache; geometry is always re-read live.
        let Some(game) = find_game_window_cached(cfg) else { return WindowProbe::default() };
        let hwnd = to_hwnd(game.hwnd);
        let mut out = WindowProbe { hwnd: Some(game.hwnd), title: Some(game.title), ..WindowProbe::default() };
        unsafe {
            let mut pid: u32 = 0;
            GetWindowThreadProcessId(hwnd, Some(&mut pid));
            let minimized = IsIconic(hwnd).0 != 0;
            let (w, h) = client_size(hwnd);
            let origin = client_origin(hwnd).unwrap_or_default();
            let win = window_rect(hwnd).unwrap_or_default();
            let fg = GetForegroundWindow();
            out.pid = (pid != 0).then_some(pid);
            out.minimized = minimized;
            out.is_foreground = !minimized && !fg.is_invalid() && fg == hwnd;
            out.w = w; out.h = h;
            out.client_x = origin.x; out.client_y = origin.y;
            out.win_x = win.left; out.win_y = win.top;
            out.win_w = win.width().max(0); out.win_h = win.height().max(0);
            out.dpi = dpi_for_hwnd(hwnd);
        }
        out
    }
    pub(crate) fn is_window(hwnd: isize) -> bool { hwnd != 0 && unsafe { IsWindow(Some(to_hwnd(hwnd))) }.0 != 0 }
    pub(crate) fn is_minimized(hwnd: isize) -> bool { hwnd != 0 && unsafe { IsIconic(to_hwnd(hwnd)) }.0 != 0 }
    pub(crate) fn is_foreground(hwnd: isize) -> bool {
        if hwnd == 0 || is_minimized(hwnd) { return false; }
        let fg = unsafe { GetForegroundWindow() };
        !fg.is_invalid() && fg == to_hwnd(hwnd)
    }
    pub(crate) fn client_rect(hwnd: isize) -> Option<Rect> {
        if !is_window(hwnd) { return None; }
        let h = to_hwnd(hwnd);
        let (w, hh) = client_size(h);
        let origin = client_origin(h)?;
        Some(Rect::from_xywh(origin.x, origin.y, w, hh))
    }
    pub(crate) fn geometry(hwnd: isize) -> Option<WindowGeometry> {
        if !is_window(hwnd) { return None; }
        let h = to_hwnd(hwnd);
        let win = window_rect(h)?;
        let (w, hh) = client_size(h);
        let origin = client_origin(h)?;
        Some(WindowGeometry::new(hwnd, win, Rect::from_xywh(0, 0, w, hh), origin, desktop_size()).with_dpi(dpi_for_hwnd(h)))
    }
    pub(crate) fn desktop_size() -> (i32, i32) {
        let (mut vw, mut vh) = unsafe { (GetSystemMetrics(SM_CXVIRTUALSCREEN), GetSystemMetrics(SM_CYVIRTUALSCREEN)) };
        if vw <= 0 || vh <= 0 {
            vw = unsafe { GetSystemMetrics(SM_CXSCREEN) }.max(1);
            vh = unsafe { GetSystemMetrics(SM_CYSCREEN) }.max(1);
        }
        (vw, vh)
    }
    pub(crate) fn virtual_desktop_rect() -> Rect {
        let (vx, vy) = unsafe { (GetSystemMetrics(SM_XVIRTUALSCREEN), GetSystemMetrics(SM_YVIRTUALSCREEN)) };
        let (vw, vh) = desktop_size();
        Rect::from_xywh(vx, vy, vw.max(1), vh.max(1))
    }
    pub(crate) fn dpi(hwnd: isize) -> u32 { if is_window(hwnd) { dpi_for_hwnd(to_hwnd(hwnd)) } else { 96 } }
    /// Restores (optionally) and activates the window; never forces focus on a dead handle.
    pub(crate) fn focus(hwnd: isize, restore_if_minimized: bool) -> bool {
        if !is_window(hwnd) { return false; }
        let h = to_hwnd(hwnd);
        unsafe {
            if restore_if_minimized && IsIconic(h).0 != 0 {
                let _ = ShowWindow(h, SW_RESTORE);
                std::thread::sleep(std::time::Duration::from_millis(40));
            }
            if GetForegroundWindow() == h { return true; }
            let _ = BringWindowToTop(h);
            let _ = SetForegroundWindow(h);
            std::thread::sleep(std::time::Duration::from_millis(40));
            GetForegroundWindow() == h
        }
    }
    pub(crate) fn process_dpi_awareness() -> DpiAwareness {
        let current = unsafe { GetThreadDpiAwarenessContext() };
        if current.is_invalid() { return DpiAwareness::Unknown; }
        for (context, level) in [
            (DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, DpiAwareness::PerMonitorV2),
            (DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE, DpiAwareness::PerMonitor),
            (DPI_AWARENESS_CONTEXT_SYSTEM_AWARE, DpiAwareness::System),
            (DPI_AWARENESS_CONTEXT_UNAWARE, DpiAwareness::Unaware),
        ] {
            if unsafe { AreDpiAwarenessContextsEqual(current, context) }.0 != 0 { return level; }
        }
        DpiAwareness::Unknown
    }
    pub(crate) fn init_process_dpi_awareness() -> DpiAwareness {
        let observed = process_dpi_awareness();
        if observed == DpiAwareness::PerMonitorV2 { return observed; }
        let applied = unsafe { SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2) };
        // Trust the read-back, never the return code alone.
        let readback = process_dpi_awareness();
        if applied.is_err() && readback == DpiAwareness::Unknown {
            tracing::debug!(target: "cw_core::game_window", ?observed, "DPI awareness could not be set or read back");
        }
        readback
    }
    pub(crate) fn is_pid_alive(pid: u32) -> bool {
        if pid == 0 { return false; }
        unsafe {
            let Ok(handle) = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid) else { return false };
            if handle.is_invalid() { return false; }
            let mut code: u32 = 0;
            let ok = GetExitCodeProcess(handle, &mut code).is_ok();
            let _ = CloseHandle(handle);
            ok && code == 259 // STILL_ACTIVE
        }
    }
    /// Owning process of `hwnd` (`None` when the handle is already gone).
    pub(crate) fn window_pid(hwnd: isize) -> Option<u32> {
        if hwnd == 0 { return None; }
        let mut pid: u32 = 0;
        unsafe { GetWindowThreadProcessId(to_hwnd(hwnd), Some(&mut pid)); }
        (pid != 0).then_some(pid)
    }
}
#[cfg(not(windows))]
mod win_impl {
    use super::*;
    pub(crate) fn find_game_window(_cfg: &MatchConfig) -> Option<GameWindow> { None }
    pub(crate) fn probe(_cfg: &MatchConfig) -> WindowProbe { WindowProbe::default() }
    pub(crate) fn is_window(_hwnd: isize) -> bool { false }
    pub(crate) fn is_minimized(_hwnd: isize) -> bool { false }
    pub(crate) fn is_foreground(_hwnd: isize) -> bool { false }
    pub(crate) fn client_rect(_hwnd: isize) -> Option<Rect> { None }
    pub(crate) fn geometry(_hwnd: isize) -> Option<WindowGeometry> { None }
    pub(crate) fn desktop_size() -> (i32, i32) { (0, 0) }
    pub(crate) fn virtual_desktop_rect() -> Rect { Rect::default() }
    pub(crate) fn dpi(_hwnd: isize) -> u32 { 96 }
    pub(crate) fn focus(_hwnd: isize, _restore: bool) -> bool { false }
    pub(crate) fn is_pid_alive(_pid: u32) -> bool { false }
    pub(crate) fn window_pid(_hwnd: isize) -> Option<u32> { None }
    pub(crate) fn process_dpi_awareness() -> DpiAwareness { DpiAwareness::Unknown }
    pub(crate) fn init_process_dpi_awareness() -> DpiAwareness { DpiAwareness::Unknown }
}
/// Effective process DPI awareness (read back, never assumed).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DpiAwareness { PerMonitorV2, PerMonitor, System, Unaware, #[default] Unknown }
impl DpiAwareness {
    pub fn is_per_monitor_v2(self) -> bool { matches!(self, Self::PerMonitorV2) }
    pub fn as_str(self) -> &'static str {
        match self {
            Self::PerMonitorV2 => "per_monitor_v2",
            Self::PerMonitor => "per_monitor",
            Self::System => "system",
            Self::Unaware => "unaware",
            Self::Unknown => "unknown",
        }
    }
}
pub fn init_process_dpi_awareness() -> DpiAwareness { win_impl::init_process_dpi_awareness() }
pub fn process_dpi_awareness() -> DpiAwareness { win_impl::process_dpi_awareness() }
pub fn find_game_window(cfg: &MatchConfig) -> Option<GameWindow> { win_impl::find_game_window(cfg) }
fn window_cache() -> &'static std::sync::Mutex<HwndCache> {
    static CACHE: std::sync::OnceLock<std::sync::Mutex<HwndCache>> = std::sync::OnceLock::new();
    CACHE.get_or_init(|| std::sync::Mutex::new(HwndCache::default()))
}
/// Locate the game window through the PID-validated HWND cache.
///
/// Only the window *identity* is cached; every hit re-checks that the owning process is alive and
/// that the handle still exists, so a recycled HWND is never reused for a different process.
pub fn find_game_window_cached(cfg: &MatchConfig) -> Option<GameWindow> {
    let key = match_config_key(cfg);
    let now_ms = crate::capture::now_ms();
    let mut cache = window_cache().lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(window) = cache.lookup(&key, now_ms) { return Some(window); }
    let window = win_impl::find_game_window(cfg)?;
    let pid = win_impl::window_pid(window.hwnd).unwrap_or(0);
    cache.store(&key, window.hwnd, pid, &window.title, now_ms);
    Some(window)
}
/// Drop the cached handle (the next probe re-enumerates the window list).
pub fn invalidate_game_window_cache() {
    let mut cache = window_cache().lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    cache.clear();
}
pub fn probe_game_window(cfg: &MatchConfig) -> WindowProbe { win_impl::probe(cfg) }
pub fn is_window(hwnd: isize) -> bool { win_impl::is_window(hwnd) }
pub fn is_minimized(hwnd: isize) -> bool { win_impl::is_minimized(hwnd) }
pub fn is_game_foreground(hwnd: isize) -> bool { win_impl::is_foreground(hwnd) }
pub fn client_rect(hwnd: isize) -> Option<Rect> { win_impl::client_rect(hwnd) }
pub fn window_geometry(hwnd: isize) -> Option<WindowGeometry> { win_impl::geometry(hwnd) }
pub fn desktop_size() -> (i32, i32) { win_impl::desktop_size() }
pub fn virtual_desktop_rect() -> Rect { win_impl::virtual_desktop_rect() }
pub fn dpi_for_window(hwnd: isize) -> u32 { win_impl::dpi(hwnd) }
pub fn focus_game_window(hwnd: isize) -> bool { focus_game_window_with(hwnd, true) }
pub fn focus_game_window_with(hwnd: isize, restore_if_minimized: bool) -> bool { win_impl::focus(hwnd, restore_if_minimized) }
pub fn is_pid_alive(pid: u32) -> bool { win_impl::is_pid_alive(pid) }
/// Locates a visible, non-minimized game window and returns its client rect.
pub fn find_game_client_rect(cfg: &MatchConfig) -> Option<Rect> {
    let mut cfg = cfg.clone();
    cfg.require_visible = true;
    cfg.require_non_minimized = true;
    if cfg.min_width <= 0 { cfg.min_width = 300; }
    if cfg.min_height <= 0 { cfg.min_height = 200; }
    let rect = client_rect(find_game_window(&cfg)?.hwnd)?;
    (rect.width() >= cfg.min_width && rect.height() >= cfg.min_height).then_some(rect)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn dpi_levels_are_classified_and_idempotent() {
        assert!(DpiAwareness::PerMonitorV2.is_per_monitor_v2());
        assert!(!DpiAwareness::System.is_per_monitor_v2());
        assert_eq!(DpiAwareness::PerMonitorV2.as_str(), "per_monitor_v2");
        assert_eq!(DpiAwareness::default(), DpiAwareness::Unknown);
        let first = init_process_dpi_awareness();
        assert_eq!(first, init_process_dpi_awareness());
        assert_eq!(process_dpi_awareness(), first);
    }
    #[test]
    fn title_and_cloud_rules() {
        let cfg = MatchConfig::default();
        for title in ["崩坏：星穹铁道", "崩坏: 星穹铁道", "Honkai: Star Rail"] { assert!(title_matches(title, &cfg)); }
        assert!(!title_matches("原神", &cfg));
        let explicit = MatchConfig { target_title: Some("StarRail".into()), ..MatchConfig::default() };
        assert!(title_matches("Honkai: StarRail Beta", &explicit));
        assert!(!title_matches("崩坏：星穹铁道", &explicit));
        assert!(is_cloud_game_title("云·星穹铁道") && is_cloud_game_title("Cloud Honkai: Star Rail"));
        assert!(!is_cloud_game_title("崩坏：星穹铁道") && !is_cloud_game_title("   "));
        assert!(is_cloud_class_acceptable("Chrome_WidgetWin_1", 10, 10));
        assert!(is_cloud_class_acceptable("SomeUnknownFrame", 1280, 720));
        assert!(!is_cloud_class_acceptable("SomeUnknownFrame", 200, 100));
        assert!(!is_cloud_class_acceptable("ConsoleWindowClass", 1920, 1080));
    }
    #[test]
    fn env_title_never_overrides_an_explicit_target_title() {
        assert_eq!(effective_env_title(None, Some(" SR-Enved ")), Some("SR-Enved"));
        assert_eq!(effective_env_title(Some("Honkai: StarRail"), Some("SR-Enved")), None,
                   "显式 target_title 存在时必须忽略 SR_GAME_WINDOW_TITLE（与 Python 一致）");
        assert_eq!(effective_env_title(None, Some("   ")), None);
        assert_eq!(effective_env_title(None, None), None);
        let base = MatchConfig::default();
        let explicit = MatchConfig { target_title: Some("Honkai: StarRail".into()), ..MatchConfig::default() };
        assert_ne!(match_config_key(&base), match_config_key(&explicit), "缓存键必须区分不同匹配配置");
        assert_eq!(match_config_key(&base), match_config_key(&MatchConfig::default()));
    }
    #[test]
    fn hwnd_cache_requires_a_live_pid_and_an_existing_window() {
        let (alive, exists) = (|pid: u32| pid == 7, |hwnd: isize| hwnd == 42);
        let mut cache = HwndCache::new(500.0);
        assert!(cache.lookup_with("k", 1_000.0, alive, exists).is_none(), "空缓存不得命中");
        cache.store("k", 42, 7, "崩坏：星穹铁道", 1_000.0);
        let hit = cache.lookup_with("k", 1_100.0, alive, exists).expect("进程存活且窗口存在时应命中");
        assert_eq!((hit.hwnd, hit.title.as_str()), (42, "崩坏：星穹铁道"));
        assert!(cache.lookup_with("k", 1_100.0, |_| false, exists).is_none(), "进程已退出必须失效");
        cache.store("k", 42, 7, "t", 1_000.0);
        assert!(cache.lookup_with("k", 1_100.0, alive, |_| false).is_none(), "窗口已销毁必须失效");
        cache.store("k", 42, 7, "t", 1_000.0);
        assert!(cache.lookup_with("k", 1_600.0, alive, exists).is_none(), "超过 TTL 必须失效");
        cache.store("k", 42, 7, "t", 1_000.0);
        assert!(cache.lookup_with("other", 1_100.0, alive, exists).is_none(), "配置变更后不得复用");
        cache.store("k", 42, 0, "t", 1_000.0);
        assert!(cache.lookup_with("k", 1_100.0, alive, exists).is_none(), "PID 未知时不能复用句柄");
        cache.store("k", 42, 7, "t", 1_000.0);
        assert!(cache.lookup_with("k", f64::NAN, alive, exists).is_none(), "非法时间戳必须失效");
        cache.store("k", 42, 7, "t", 1_000.0);
        cache.clear();
        assert!(cache.lookup_with("k", 1_100.0, alive, exists).is_none());
        assert_eq!(HwndCache::new(f64::NAN).ttl_ms(), 750.0);
    }
    #[test]
    fn config_builders_probe_defaults_and_selection() {
        let cfg = MatchConfig::native_only().with_min_size(1280, 720).with_require_non_minimized(true);
        assert_eq!(cfg.target_class.as_deref(), Some(TARGET_CLASS));
        assert_eq!((cfg.min_width, cfg.min_height), (1280, 720));
        assert!(cfg.require_non_minimized && MatchConfig::lenient().target_class.is_none());
        let probe = WindowProbe::default();
        assert!(!probe.found() && probe.dpi_scale() == 1.0 && probe.client_rect_on_screen() == Rect::default());
        let native = Some((22isize, "native".to_string()));
        let clouds = vec![(100i64, 33isize, "small".to_string()), (900i64, 44isize, "big".to_string())];
        let picked = select_game_window(Some((11, "env".into(), 1_920_000)), native.clone(), clouds.clone()).unwrap();
        assert_eq!((picked.hwnd, picked.title.as_str()), (11, "env"));
        assert_eq!(select_game_window(None, native, clouds.clone()).unwrap().hwnd, 22);
        assert_eq!(select_game_window(None, None, clouds).unwrap().hwnd, 44);
        assert!(select_game_window(None, None, Vec::new()).is_none());
    }
}
