//! `game_window` - 《崩坏：星穹铁道》Win32 窗口探测与客户区几何查询
//!
//! 与 Python `autochess/core/infra/game_window.py` + `geometry.py::CoordinateTransformer` 对齐：
//! 顶层窗口枚举、标题/类名/进程多级匹配（原生客户端 + 云·星穹铁道客户端）、
//! 客户区屏幕坐标（`GetClientRect` + `ClientToScreen`）、DPI 感知、前台判定、
//! 最小化检测以及受控的 `focus_game_window`。
//!
//! 依赖与 `autochess/desktop/src-tauri` 完全一致的 `windows` 0.62 crate，
//! 避免同一进程内链接两份 windows 绑定。

use serde::{Deserialize, Serialize};

use crate::geometry::{Point, Rect, WindowGeometry};

/// 原生客户端进程名
pub const TARGET_PROCESS: &str = "StarRail.exe";
/// 原生客户端窗口类名（Unity 独立播放器）
pub const TARGET_CLASS: &str = "UnityWndClass";
/// 原生客户端标题关键字（缺省匹配集）
pub const TARGET_TITLES: [&str; 3] = ["崩坏：星穹铁道", "崩坏: 星穹铁道", "Honkai: Star Rail"];

/// 《云·星穹铁道》PC 桌面客户端 / PWA / 浏览器独立窗口标题
pub const CLOUD_TARGET_TITLES: [&str; 8] = [
    "云·星穹铁道",
    "云·崩坏：星穹铁道",
    "云·崩坏: 星穹铁道",
    "云崩坏：星穹铁道",
    "云星穹铁道",
    "Cloud Honkai: Star Rail",
    "Honkai: Star Rail Cloud",
    "Honkai Star Rail Cloud",
];

/// 《云·星穹铁道》客户端进程名
pub const CLOUD_TARGET_PROCESSES: [&str; 4] = [
    "CloudStarRail.exe",
    "miHoYoCloudGame.exe",
    "StarRailCloud.exe",
    "云·星穹铁道.exe",
];

/// 云客户端允许的窗口类名前缀
pub const CLOUD_ALLOWED_CLASS_PREFIXES: [&str; 9] = [
    "Chrome_WidgetWin_",
    "CefBrowserWindow",
    "Qt5",
    "Qt6",
    "ApplicationFrameWindow",
    "UnityWndClass",
    "SDL_app",
    "Electron_WidgetWin_",
    "HwndWrapper",
];

/// 排除窗口类（终端、资源管理器、任务管理器等）
pub const EXCLUDED_WINDOW_CLASSES: [&str; 11] = [
    "ConsoleWindowClass",
    "CASCADIA_HOSTING_WINDOW_CLASS",
    "Notepad",
    "CabinetWClass",
    "ExploreWClass",
    "Shell_TrayWnd",
    "WorkerW",
    "Progman",
    "TaskManagerWindow",
    "TkTopLevel",
    "Windows.UI.Core.CoreWindow",
];

/// 窗口匹配策略（与 Python `find_game_window` 的关键字参数一一对应）。
#[derive(Clone, Debug)]
pub struct MatchConfig {
    /// 显式标题关键字（覆盖 `target_titles`）
    pub target_title: Option<String>,
    /// 标题关键字集合
    pub target_titles: Vec<String>,
    /// 窗口类名精确匹配（`Some` 时强制校验）
    pub target_class: Option<String>,
    /// 要求窗口可见
    pub require_visible: bool,
    /// 要求窗口未最小化
    pub require_non_minimized: bool,
    /// 客户区最小宽度
    pub min_width: i32,
    /// 客户区最小高度
    pub min_height: i32,
    /// 是否允许回退匹配《云·星穹铁道》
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
    /// 仅匹配原生客户端（Unity 窗口，最严格）。
    pub fn native_only() -> Self {
        Self::default()
    }

    /// 宽松匹配：不校验类名，允许云客户端与网页壳窗口。
    pub fn lenient() -> Self {
        Self {
            target_class: None,
            allow_cloud: true,
            ..Self::default()
        }
    }

    /// 设定客户区最小尺寸。
    pub fn with_min_size(mut self, width: i32, height: i32) -> Self {
        self.min_width = width;
        self.min_height = height;
        self
    }

    /// 设定是否要求窗口非最小化。
    pub fn with_require_non_minimized(mut self, required: bool) -> Self {
        self.require_non_minimized = required;
        self
    }
}

/// 已定位的游戏窗口。
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GameWindow {
    /// 原生窗口句柄（以 `isize` 表达，跨 FFI 安全）
    pub hwnd: isize,
    /// 窗口标题
    pub title: String,
}

impl GameWindow {
    /// new
    #[inline]
    pub fn new(hwnd: isize, title: impl Into<String>) -> Self {
        Self {
            hwnd,
            title: title.into(),
        }
    }
}

/// 游戏窗口完整探测快照，字段与 Python `probe_game_window` 返回值逐项对应。
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WindowProbe {
    /// hwnd
    pub hwnd: Option<isize>,
    /// 窗口标题
    pub title: Option<String>,
    /// 进程 PID
    pub pid: Option<u32>,
    /// 是否最小化
    pub minimized: bool,
    /// 是否处于前台激活状态
    pub is_foreground: bool,
    /// 客户区宽
    pub w: i32,
    /// 客户区高
    pub h: i32,
    /// 客户区左上角物理屏幕 X
    pub client_x: i32,
    /// 客户区左上角物理屏幕 Y
    pub client_y: i32,
    /// win_x
    pub win_x: i32,
    /// win_y
    pub win_y: i32,
    /// win_w
    pub win_w: i32,
    /// win_h
    pub win_h: i32,
    /// 窗口 DPI（96 = 100%）
    pub dpi: u32,
}

impl WindowProbe {
    /// 是否找到了游戏窗口。
    #[inline]
    pub fn found(&self) -> bool {
        self.hwnd.is_some()
    }

    /// 客户区在屏幕上的矩形。
    #[inline]
    pub fn client_rect_on_screen(&self) -> Rect {
        Rect::from_xywh(self.client_x, self.client_y, self.w, self.h)
    }

    /// DPI 缩放比率。
    #[inline]
    pub fn dpi_scale(&self) -> f64 {
        if self.dpi == 0 {
            1.0
        } else {
            f64::from(self.dpi) / 96.0
        }
    }
}

/// 标题是否属于《云·星穹铁道》。
pub fn is_cloud_game_title(title: &str) -> bool {
    let s = title.trim();
    if s.is_empty() {
        return false;
    }
    CLOUD_TARGET_TITLES.iter().any(|t| s.contains(t))
}

/// 云客户端窗口类名是否可接受（对应 Python `_is_cloud_class_acceptable`）。
pub fn is_cloud_class_acceptable(class_name: &str, w: i32, h: i32) -> bool {
    if EXCLUDED_WINDOW_CLASSES.contains(&class_name) {
        return false;
    }
    if CLOUD_ALLOWED_CLASS_PREFIXES
        .iter()
        .any(|prefix| class_name.starts_with(prefix))
    {
        return true;
    }
    w >= 640 && h >= 360
}

/// 标题匹配（对应 Python `_title_matches`）。
pub fn title_matches(title: &str, cfg: &MatchConfig) -> bool {
    if let Some(explicit) = cfg.target_title.as_deref() {
        return title.contains(explicit);
    }
    cfg.target_titles.iter().any(|t| title.contains(t.as_str()))
}

// ---------------------------------------------------------------------------
// Windows 本地实现
// ---------------------------------------------------------------------------

#[cfg(windows)]
mod win_impl {
    use super::*;
    use windows::core::BOOL;
    use windows::Win32::Foundation::{HWND, LPARAM, POINT, RECT};
    use windows::Win32::Graphics::Gdi::ClientToScreen;
    use windows::Win32::System::Threading::{
        GetExitCodeProcess, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION,
    };
    use windows::Win32::UI::HiDpi::GetDpiForWindow;
    use windows::Win32::UI::WindowsAndMessaging::{
        BringWindowToTop, EnumWindows, GetClassNameW, GetClientRect, GetForegroundWindow,
        GetSystemMetrics, GetWindowRect, GetWindowThreadProcessId, GetWindowTextW, IsIconic,
        IsWindow, IsWindowVisible, SetForegroundWindow, ShowWindow, SM_CXVIRTUALSCREEN,
        SM_CYVIRTUALSCREEN, SM_CXSCREEN, SM_CYSCREEN, SM_XVIRTUALSCREEN, SM_YVIRTUALSCREEN,
        SW_RESTORE,
    };

    /// `isize` -> HWND。
    #[inline]
    pub(crate) fn to_hwnd(hwnd: isize) -> HWND {
        HWND(hwnd as *mut core::ffi::c_void)
    }

    /// HWND -> `isize`。
    #[inline]
    pub(crate) fn hwnd_isize(hwnd: HWND) -> isize {
        hwnd.0 as isize
    }

    /// 读取窗口标题（UTF-16 -> String）。
    pub(crate) fn window_title(hwnd: HWND) -> String {
        let mut buf = [0u16; 512];
        let copied = unsafe { GetWindowTextW(hwnd, &mut buf) };
        if copied <= 0 {
            return String::new();
        }
        String::from_utf16_lossy(&buf[..copied as usize])
    }

    /// 读取窗口类名。
    pub(crate) fn window_class(hwnd: HWND) -> String {
        let mut buf = [0u16; 256];
        let copied = unsafe { GetClassNameW(hwnd, &mut buf) };
        if copied <= 0 {
            return String::new();
        }
        String::from_utf16_lossy(&buf[..copied as usize])
    }

    /// 客户区尺寸 `(w, h)`。
    pub(crate) fn client_size(hwnd: HWND) -> (i32, i32) {
        let mut rc = RECT::default();
        if unsafe { GetClientRect(hwnd, &mut rc) }.is_err() {
            return (0, 0);
        }
        ((rc.right - rc.left).max(0), (rc.bottom - rc.top).max(0))
    }

    /// 窗口矩形。
    pub(crate) fn window_rect(hwnd: HWND) -> Option<Rect> {
        let mut rc = RECT::default();
        unsafe { GetWindowRect(hwnd, &mut rc) }.ok()?;
        Some(Rect::new(rc.left, rc.top, rc.right, rc.bottom))
    }

    /// 客户区左上角的物理屏幕坐标。
    pub(crate) fn client_origin(hwnd: HWND) -> Option<Point> {
        let mut pt = POINT { x: 0, y: 0 };
        let ok = unsafe { ClientToScreen(hwnd, &mut pt) };
        if ok.0 == 0 {
            return None;
        }
        Some(Point::new(pt.x, pt.y))
    }

    /// 窗口 DPI（失败回退 96）。
    pub(crate) fn dpi_for_hwnd(hwnd: HWND) -> u32 {
        let dpi = unsafe { GetDpiForWindow(hwnd) };
        if dpi == 0 {
            96
        } else {
            dpi
        }
    }

    /// 枚举上下文
    struct EnumCtx<'a> {
        cfg: &'a MatchConfig,
        env_title: Option<String>,
        env_class: Option<String>,
        use_default_cloud_fallback: bool,
        native_match: Option<(isize, String)>,
        env_match: Option<(isize, String, i64)>,
        cloud_candidates: Vec<(i64, isize, String)>,
    }

    unsafe extern "system" fn enum_cb(hwnd: HWND, lparam: LPARAM) -> BOOL {
        let ctx = unsafe { &mut *(lparam.0 as *mut EnumCtx<'_>) };
        let cfg = ctx.cfg;

        if cfg.require_visible && unsafe { IsWindowVisible(hwnd) }.0 == 0 {
            return BOOL(1);
        }
        if cfg.require_non_minimized && unsafe { IsIconic(hwnd) }.0 != 0 {
            return BOOL(1);
        }
        let title = window_title(hwnd);
        if title.is_empty() {
            return BOOL(1);
        }

        // 0. 环境变量显式覆盖（SR_GAME_WINDOW_TITLE / SR_GAME_WINDOW_CLASS）
        if let Some(env_title) = ctx.env_title.as_deref() {
            if cfg.target_title.is_none() && title.contains(env_title) {
                let cls = window_class(hwnd);
                if let Some(env_class) = ctx.env_class.as_deref() {
                    if cls != env_class {
                        return BOOL(1);
                    }
                } else if EXCLUDED_WINDOW_CLASSES.contains(&cls.as_str()) {
                    return BOOL(1);
                }
                let (w, h) = client_size(hwnd);
                if (cfg.min_width > 0 && w < cfg.min_width) || (cfg.min_height > 0 && h < cfg.min_height)
                {
                    return BOOL(1);
                }
                let area = i64::from(w) * i64::from(h);
                if ctx.env_match.as_ref().map(|m| area > m.2).unwrap_or(true) {
                    ctx.env_match = Some((hwnd_isize(hwnd), title, area));
                }
                return BOOL(1);
            }
            return BOOL(1);
        }

        // 1. 原生客户端精确匹配
        if title_matches(&title, cfg) {
            let mut class_ok = true;
            if let Some(target_class) = cfg.target_class.as_deref() {
                class_ok = window_class(hwnd) == target_class;
            }
            if class_ok {
                if cfg.min_width > 0 || cfg.min_height > 0 {
                    let (w, h) = client_size(hwnd);
                    if w < cfg.min_width || h < cfg.min_height {
                        return BOOL(1);
                    }
                }
                ctx.native_match = Some((hwnd_isize(hwnd), title));
                return BOOL(0);
            }
        }

        // 2. 《云·星穹铁道》PC 客户端 / 独立窗口
        if ctx.use_default_cloud_fallback && is_cloud_game_title(&title) {
            let cls = window_class(hwnd);
            let (w, h) = client_size(hwnd);
            if !is_cloud_class_acceptable(&cls, w, h) {
                return BOOL(1);
            }
            if (cfg.min_width > 0 && w < cfg.min_width) || (cfg.min_height > 0 && h < cfg.min_height) {
                return BOOL(1);
            }
            let minimized = unsafe { IsIconic(hwnd) }.0 != 0;
            if !minimized && (w < 300 || h < 200) {
                return BOOL(1);
            }
            ctx.cloud_candidates
                .push((i64::from(w) * i64::from(h), hwnd_isize(hwnd), title));
        }
        BOOL(1)
    }

    pub(crate) fn find_game_window(cfg: &MatchConfig) -> Option<GameWindow> {
        let env_title = std::env::var("SR_GAME_WINDOW_TITLE")
            .ok()
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty());
        let env_class = std::env::var("SR_GAME_WINDOW_CLASS")
            .ok()
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty());
        let use_default_cloud_fallback = cfg.allow_cloud
            && cfg.target_title.is_none()
            && env_title.is_none()
            && cfg.target_class.as_deref() == Some(TARGET_CLASS);

        let mut ctx = EnumCtx {
            cfg,
            env_title,
            env_class,
            use_default_cloud_fallback,
            native_match: None,
            env_match: None,
            cloud_candidates: Vec::new(),
        };
        let ctx_ptr: *mut EnumCtx<'_> = &mut ctx;
        let ok = unsafe { EnumWindows(Some(enum_cb), LPARAM(ctx_ptr as isize)) };
        if let Err(err) = ok {
            tracing::debug!(target: "cw_core::game_window", error = %err, "EnumWindows 失败");
            return None;
        }

        if let Some((hwnd, title, _)) = ctx.env_match {
            return Some(GameWindow::new(hwnd, title));
        }
        if let Some((hwnd, title)) = ctx.native_match {
            return Some(GameWindow::new(hwnd, title));
        }
        ctx.cloud_candidates.sort_by_key(|c| std::cmp::Reverse(c.0));
        ctx.cloud_candidates
            .into_iter()
            .next()
            .map(|(_, hwnd, title)| GameWindow::new(hwnd, title))
    }

    pub(crate) fn probe(cfg: &MatchConfig) -> WindowProbe {
        let mut out = WindowProbe::default();
        let Some(game) = find_game_window(cfg) else {
            return out;
        };
        let hwnd = to_hwnd(game.hwnd);
        unsafe {
            let mut pid: u32 = 0;
            GetWindowThreadProcessId(hwnd, Some(&mut pid));
            let minimized = IsIconic(hwnd).0 != 0;
            let (w, h) = client_size(hwnd);
            let origin = client_origin(hwnd).unwrap_or_default();
            let win = window_rect(hwnd).unwrap_or_default();
            let fg = GetForegroundWindow();
            let is_foreground = !minimized && !fg.is_invalid() && fg == hwnd;

            out.hwnd = Some(game.hwnd);
            out.title = Some(game.title);
            out.pid = if pid != 0 { Some(pid) } else { None };
            out.minimized = minimized;
            out.is_foreground = is_foreground;
            out.w = w;
            out.h = h;
            out.client_x = origin.x;
            out.client_y = origin.y;
            out.win_x = win.left;
            out.win_y = win.top;
            out.win_w = win.width().max(0);
            out.win_h = win.height().max(0);
            out.dpi = dpi_for_hwnd(hwnd);
        }
        out
    }

    pub(crate) fn is_window(hwnd: isize) -> bool {
        if hwnd == 0 {
            return false;
        }
        unsafe { IsWindow(Some(to_hwnd(hwnd))).0 != 0 }
    }

    pub(crate) fn is_minimized(hwnd: isize) -> bool {
        if hwnd == 0 {
            return false;
        }
        unsafe { IsIconic(to_hwnd(hwnd)).0 != 0 }
    }

    pub(crate) fn is_foreground(hwnd: isize) -> bool {
        if hwnd == 0 || is_minimized(hwnd) {
            return false;
        }
        let target = to_hwnd(hwnd);
        let fg = unsafe { GetForegroundWindow() };
        !fg.is_invalid() && fg == target
    }

    pub(crate) fn client_rect(hwnd: isize) -> Option<Rect> {
        if !is_window(hwnd) {
            return None;
        }
        let h = to_hwnd(hwnd);
        let (w, hh) = client_size(h);
        let origin = client_origin(h)?;
        Some(Rect::from_xywh(origin.x, origin.y, w, hh))
    }

    pub(crate) fn geometry(hwnd: isize) -> Option<WindowGeometry> {
        if !is_window(hwnd) {
            return None;
        }
        let h = to_hwnd(hwnd);
        let win = window_rect(h)?;
        let (w, hh) = client_size(h);
        let cli = Rect::from_xywh(0, 0, w, hh);
        let origin = client_origin(h)?;
        let desktop = desktop_size();
        Some(WindowGeometry::new(hwnd, win, cli, origin, desktop).with_dpi(dpi_for_hwnd(h)))
    }

    pub(crate) fn desktop_size() -> (i32, i32) {
        let mut vw = unsafe { GetSystemMetrics(SM_CXVIRTUALSCREEN) };
        let mut vh = unsafe { GetSystemMetrics(SM_CYVIRTUALSCREEN) };
        if vw <= 0 || vh <= 0 {
            vw = unsafe { GetSystemMetrics(SM_CXSCREEN) }.max(1);
            vh = unsafe { GetSystemMetrics(SM_CYSCREEN) }.max(1);
        }
        (vw, vh)
    }

    pub(crate) fn virtual_desktop_rect() -> Rect {
        let vx = unsafe { GetSystemMetrics(SM_XVIRTUALSCREEN) };
        let vy = unsafe { GetSystemMetrics(SM_YVIRTUALSCREEN) };
        let (vw, vh) = desktop_size();
        Rect::from_xywh(vx, vy, vw.max(1), vh.max(1))
    }

    pub(crate) fn dpi(hwnd: isize) -> u32 {
        if !is_window(hwnd) {
            return 96;
        }
        dpi_for_hwnd(to_hwnd(hwnd))
    }

    /// 安全置前：仅在窗口存在时恢复最小化并尝试激活，绝不强抢不存在窗口的焦点。
    pub(crate) fn focus(hwnd: isize, restore_if_minimized: bool) -> bool {
        if !is_window(hwnd) {
            return false;
        }
        let h = to_hwnd(hwnd);
        unsafe {
            if restore_if_minimized && IsIconic(h).0 != 0 {
                let _ = ShowWindow(h, SW_RESTORE);
                std::thread::sleep(std::time::Duration::from_millis(40));
            }
            if GetForegroundWindow() == h {
                return true;
            }
            let _ = BringWindowToTop(h);
            let _ = SetForegroundWindow(h);
            std::thread::sleep(std::time::Duration::from_millis(40));
            GetForegroundWindow() == h
        }
    }

    /// 进程是否仍存活（用于游戏退出自动停机）。
    pub(crate) fn is_pid_alive(pid: u32) -> bool {
        if pid == 0 {
            return false;
        }
        unsafe {
            let Ok(handle) = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid) else {
                return false;
            };
            if handle.is_invalid() {
                return false;
            }
            let mut code: u32 = 0;
            let ok = GetExitCodeProcess(handle, &mut code).is_ok();
            let _ = windows::Win32::Foundation::CloseHandle(handle);
            ok && code == 259 // STILL_ACTIVE
        }
    }
}

// ---------------------------------------------------------------------------
// 非 Windows 桩实现（保证 crate 可跨平台编译，便于 CI 与单测）
// ---------------------------------------------------------------------------

#[cfg(not(windows))]
mod win_impl {
    use super::*;

    pub(crate) fn find_game_window(_cfg: &MatchConfig) -> Option<GameWindow> {
        None
    }
    pub(crate) fn probe(_cfg: &MatchConfig) -> WindowProbe {
        WindowProbe::default()
    }
    pub(crate) fn is_window(_hwnd: isize) -> bool {
        false
    }
    pub(crate) fn is_minimized(_hwnd: isize) -> bool {
        false
    }
    pub(crate) fn is_foreground(_hwnd: isize) -> bool {
        false
    }
    pub(crate) fn client_rect(_hwnd: isize) -> Option<Rect> {
        None
    }
    pub(crate) fn geometry(_hwnd: isize) -> Option<WindowGeometry> {
        None
    }
    pub(crate) fn desktop_size() -> (i32, i32) {
        (0, 0)
    }
    pub(crate) fn virtual_desktop_rect() -> Rect {
        Rect::default()
    }
    pub(crate) fn dpi(_hwnd: isize) -> u32 {
        96
    }
    pub(crate) fn focus(_hwnd: isize, _restore_if_minimized: bool) -> bool {
        false
    }
    pub(crate) fn is_pid_alive(_pid: u32) -> bool {
        false
    }
}

/// 枚举顶层窗口，定位《崩坏：星穹铁道》原生客户端或《云·星穹铁道》客户端。
pub fn find_game_window(cfg: &MatchConfig) -> Option<GameWindow> {
    win_impl::find_game_window(cfg)
}

/// 探测游戏窗口完整状态（等价 Python `probe_game_window`）。
pub fn probe_game_window(cfg: &MatchConfig) -> WindowProbe {
    win_impl::probe(cfg)
}

/// 窗口句柄是否有效。
pub fn is_window(hwnd: isize) -> bool {
    win_impl::is_window(hwnd)
}

/// 窗口是否最小化。
pub fn is_minimized(hwnd: isize) -> bool {
    win_impl::is_minimized(hwnd)
}

/// 游戏窗口是否处于最上方前台激活状态（纯被动检测，绝不抢焦点）。
pub fn is_game_foreground(hwnd: isize) -> bool {
    win_impl::is_foreground(hwnd)
}

/// 客户区屏幕矩形 `(x, y, w, h)`，等价 Python `client_rect`。
pub fn client_rect(hwnd: isize) -> Option<Rect> {
    win_impl::client_rect(hwnd)
}

/// 窗口几何结构（含边框/标题栏推导与 DPI），等价 Python `CoordinateTransformer.get_geometry`。
pub fn window_geometry(hwnd: isize) -> Option<WindowGeometry> {
    win_impl::geometry(hwnd)
}

/// 定位非最小化游戏窗口并返回其客户区屏幕矩形（等价 `find_game_client_rect`）。
pub fn find_game_client_rect(cfg: &MatchConfig) -> Option<Rect> {
    let mut cfg = cfg.clone();
    cfg.require_visible = true;
    cfg.require_non_minimized = true;
    if cfg.min_width <= 0 {
        cfg.min_width = 300;
    }
    if cfg.min_height <= 0 {
        cfg.min_height = 200;
    }
    let game = find_game_window(&cfg)?;
    let rect = client_rect(game.hwnd)?;
    if rect.width() < cfg.min_width || rect.height() < cfg.min_height {
        return None;
    }
    Some(rect)
}

/// 虚拟桌面尺寸 `(width, height)`。
pub fn desktop_size() -> (i32, i32) {
    win_impl::desktop_size()
}

/// 虚拟桌面矩形（支持多显示器负坐标）。
pub fn virtual_desktop_rect() -> Rect {
    win_impl::virtual_desktop_rect()
}

/// 窗口 DPI（96 = 100%）。
pub fn dpi_for_window(hwnd: isize) -> u32 {
    win_impl::dpi(hwnd)
}

/// 显式置前游戏窗口（仅在调用方明确请求时使用；默认被动守护绝不抢焦点）。
pub fn focus_game_window(hwnd: isize) -> bool {
    focus_game_window_with(hwnd, true)
}

/// 带选项的置前操作。
pub fn focus_game_window_with(hwnd: isize, restore_if_minimized: bool) -> bool {
    win_impl::focus(hwnd, restore_if_minimized)
}

/// 进程是否仍存活。
pub fn is_pid_alive(pid: u32) -> bool {
    win_impl::is_pid_alive(pid)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn title_matching_covers_native_variants() {
        let cfg = MatchConfig::default();
        assert!(title_matches("崩坏：星穹铁道", &cfg));
        assert!(title_matches("崩坏: 星穹铁道", &cfg));
        assert!(title_matches("Honkai: Star Rail", &cfg));
        assert!(!title_matches("原神", &cfg));
    }

    #[test]
    fn explicit_title_overrides_default_set() {
        let cfg = MatchConfig {
            target_title: Some("StarRail".to_string()),
            ..MatchConfig::default()
        };
        assert!(title_matches("Honkai: StarRail Beta", &cfg));
        assert!(!title_matches("崩坏：星穹铁道", &cfg));
    }

    #[test]
    fn cloud_title_detection() {
        assert!(is_cloud_game_title("云·星穹铁道"));
        assert!(is_cloud_game_title("Cloud Honkai: Star Rail"));
        assert!(!is_cloud_game_title("崩坏：星穹铁道"));
        assert!(!is_cloud_game_title("   "));
    }

    #[test]
    fn cloud_class_acceptance_rules() {
        assert!(is_cloud_class_acceptable("Chrome_WidgetWin_1", 10, 10));
        assert!(is_cloud_class_acceptable("SomeUnknownFrame", 1280, 720));
        assert!(!is_cloud_class_acceptable("SomeUnknownFrame", 200, 100));
        assert!(!is_cloud_class_acceptable("ConsoleWindowClass", 1920, 1080));
    }

    #[test]
    fn match_config_builders() {
        let cfg = MatchConfig::native_only().with_min_size(1280, 720);
        assert_eq!(cfg.target_class.as_deref(), Some(TARGET_CLASS));
        assert_eq!((cfg.min_width, cfg.min_height), (1280, 720));
        let cfg = MatchConfig::lenient();
        assert!(cfg.target_class.is_none());
    }

    #[test]
    fn probe_defaults_are_safe() {
        let probe = WindowProbe::default();
        assert!(!probe.found());
        assert_eq!(probe.dpi_scale(), 1.0);
        assert_eq!(probe.client_rect_on_screen(), Rect::default());
    }
}
