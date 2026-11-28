//! win_tracker.rs - Windows 原生游戏窗口实时追踪（80ms 紧贴右上角悬浮窗 + 游戏关闭自动退出）

#[cfg(target_os = "windows")]
mod imp {
    use crate::backend::BackendSupervisor;
    use std::ffi::c_void;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use std::thread;
    use std::time::Duration;
    use tauri::{AppHandle, Emitter, Manager, PhysicalPosition, PhysicalSize};

    type Hwnd = *mut c_void;
    type Handle = *mut c_void;
    type Bool = i32;
    type Lparam = isize;
    type Dword = u32;

    #[repr(C)]
    #[derive(Default, Clone, Copy)]
    struct Rect {
        left: i32,
        top: i32,
        right: i32,
        bottom: i32,
    }

    #[repr(C)]
    #[derive(Default, Clone, Copy)]
    struct Point {
        x: i32,
        y: i32,
    }

    #[link(name = "user32")]
    extern "system" {
        fn EnumWindows(lp_enum_func: unsafe extern "system" fn(Hwnd, Lparam) -> Bool, lparam: Lparam) -> Bool;
        fn IsWindowVisible(hwnd: Hwnd) -> Bool;
        fn IsIconic(hwnd: Hwnd) -> Bool;
        fn GetWindowTextLengthW(hwnd: Hwnd) -> i32;
        fn GetWindowTextW(hwnd: Hwnd, lp_string: *mut u16, n_max_count: i32) -> i32;
        fn GetClassNameW(hwnd: Hwnd, lp_class_name: *mut u16, n_max_count: i32) -> i32;
        fn GetClientRect(hwnd: Hwnd, lp_rect: *mut Rect) -> Bool;
        fn ClientToScreen(hwnd: Hwnd, lp_point: *mut Point) -> Bool;
        fn GetForegroundWindow() -> Hwnd;
        fn GetWindowThreadProcessId(hwnd: Hwnd, lpdw_process_id: *mut Dword) -> Dword;
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn OpenProcess(dw_desired_access: Dword, b_inherit_handle: Bool, dw_process_id: Dword) -> Handle;
        fn GetExitCodeProcess(h_process: Handle, lp_exit_code: *mut Dword) -> Bool;
        fn CloseHandle(h_object: Handle) -> Bool;
    }

    #[derive(Clone, Copy, Debug)]
    struct GameWindowInfo {
        pid: u32,
        minimized: bool,
        is_foreground: bool,
        client_x: i32,
        client_y: i32,
        client_w: u32,
        client_h: u32,
    }

    struct EnumSearch {
        found: Option<GameWindowInfo>,
    }

    unsafe extern "system" fn enum_cb(hwnd: Hwnd, lparam: Lparam) -> Bool {
        if IsWindowVisible(hwnd) == 0 {
            return 1;
        }
        let len = GetWindowTextLengthW(hwnd);
        if len <= 0 {
            return 1;
        }
        let mut title_buf = vec![0u16; (len as usize) + 1];
        let copied = GetWindowTextW(hwnd, title_buf.as_mut_ptr(), title_buf.len() as i32);
        if copied <= 0 {
            return 1;
        }
        let title = String::from_utf16_lossy(&title_buf[..copied as usize]);
        let title_match = title.contains("崩坏：星穹铁道")
            || title.contains("崩坏: 星穹铁道")
            || title.contains("Honkai: Star Rail");
        if !title_match {
            return 1;
        }

        let mut cls_buf = [0u16; 128];
        let cls_len = GetClassNameW(hwnd, cls_buf.as_mut_ptr(), cls_buf.len() as i32);
        if cls_len <= 0 {
            return 1;
        }
        let cls = String::from_utf16_lossy(&cls_buf[..cls_len as usize]);
        if cls != "UnityWndClass" {
            return 1;
        }

        let mut pid: Dword = 0;
        GetWindowThreadProcessId(hwnd, &mut pid);
        let minimized = IsIconic(hwnd) != 0;
        let mut rc = Rect::default();
        GetClientRect(hwnd, &mut rc);
        let cw = (rc.right - rc.left).max(0) as u32;
        let ch = (rc.bottom - rc.top).max(0) as u32;
        let mut pt = Point::default();
        ClientToScreen(hwnd, &mut pt);
        let fg = GetForegroundWindow();
        let is_foreground = !minimized && !fg.is_null() && fg == hwnd;

        let ctx = &mut *(lparam as *mut EnumSearch);
        ctx.found = Some(GameWindowInfo {
            pid,
            minimized,
            is_foreground,
            client_x: pt.x,
            client_y: pt.y,
            client_w: cw,
            client_h: ch,
        });
        0
    }

    fn probe_game_window() -> Option<GameWindowInfo> {
        let mut state = EnumSearch { found: None };
        unsafe {
            EnumWindows(enum_cb, (&mut state as *mut EnumSearch) as Lparam);
        }
        state.found
    }

    fn is_pid_alive(pid: u32) -> bool {
        if pid == 0 {
            return false;
        }
        const PROCESS_QUERY_LIMITED_INFORMATION: Dword = 0x1000;
        const STILL_ACTIVE: Dword = 259;
        unsafe {
            let h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
            if h.is_null() {
                return false;
            }
            let mut code: Dword = 0;
            let ok = GetExitCodeProcess(h, &mut code);
            CloseHandle(h);
            ok != 0 && code == STILL_ACTIVE
        }
    }

    /// 计算游戏窗口右上角固定大悬浮窗的物理屏幕位置与尺寸
    fn compute_top_right_hud_rect(info: &GameWindowInfo) -> (i32, i32, u32, u32) {
        let cw = info.client_w.max(640) as f32;
        let ch = info.client_h.max(360) as f32;
        let hud_w = (cw * 0.25).round().clamp(380.0, 500.0) as u32;
        let hud_h = (ch * 0.36).round().clamp(300.0, 410.0) as u32;
        let margin_x = (cw * 0.012).round().clamp(12.0, 26.0) as i32;
        let margin_y = (ch * 0.016).round().clamp(12.0, 28.0) as i32;

        let max_w = info.client_w.saturating_sub((margin_x * 2).max(0) as u32).max(280);
        let max_h = info.client_h.saturating_sub((margin_y * 2).max(0) as u32).max(180);
        let final_w = hud_w.min(max_w);
        let final_h = hud_h.min(max_h);

        let hud_x = info.client_x + (info.client_w as i32) - (final_w as i32) - margin_x;
        let hud_y = info.client_y + margin_y;
        (hud_x, hud_y, final_w, final_h)
    }

    pub fn spawn_game_window_tracker(app_handle: AppHandle, hud_enabled: Arc<AtomicBool>) {
        thread::spawn(move || {
            let mut seen_game = false;
            let mut tracked_pid: u32 = 0;
            let mut closed_ticks: u32 = 0;
            let mut last_rect: Option<(i32, i32, u32, u32)> = None;
            let mut last_visible: bool = false;

            loop {
                thread::sleep(Duration::from_millis(80));

                match probe_game_window() {
                    Some(info) => {
                        seen_game = true;
                        if info.pid != 0 {
                            tracked_pid = info.pid;
                        }
                        closed_ticks = 0;

                        let enabled = hud_enabled.load(Ordering::Relaxed);
                        let should_show = enabled
                            && !info.minimized
                            && info.is_foreground
                            && info.client_w >= 320
                            && info.client_h >= 240;

                        if let Some(hud) = app_handle.get_webview_window("hud") {
                            if should_show {
                                let rect = compute_top_right_hud_rect(&info);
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
                                    let _ = app_handle.emit("hud://visibility", true);
                                }
                            } else if last_visible {
                                let _ = hud.hide();
                                last_visible = false;
                                let _ = app_handle.emit("hud://visibility", false);
                            }
                        }
                    }
                    None => {
                        if last_visible {
                            if let Some(hud) = app_handle.get_webview_window("hud") {
                                let _ = hud.hide();
                            }
                            last_visible = false;
                            let _ = app_handle.emit("hud://visibility", false);
                        }

                        // 若此前已检测到《崩坏：星穹铁道》，且窗口与游戏进程均已退出，自动停止程序
                        if seen_game {
                            if is_pid_alive(tracked_pid) {
                                closed_ticks = 0;
                            } else {
                                closed_ticks += 1;
                                if closed_ticks >= 12 {
                                    let _ = app_handle.emit("game://closed-auto-exit", ());
                                    if let Some(hud) = app_handle.get_webview_window("hud") {
                                        let _ = hud.hide();
                                        let _ = hud.destroy();
                                    }
                                    if let Some(sup) = app_handle.try_state::<BackendSupervisor>() {
                                        sup.shutdown(true);
                                    }
                                    app_handle.exit(0);
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        });
    }
}

#[cfg(not(target_os = "windows"))]
mod imp {
    use std::sync::atomic::AtomicBool;
    use std::sync::Arc;
    use tauri::AppHandle;

    pub fn spawn_game_window_tracker(_app_handle: AppHandle, _hud_enabled: Arc<AtomicBool>) {}
}

pub use imp::spawn_game_window_tracker;
