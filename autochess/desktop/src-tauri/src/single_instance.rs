//! single_instance.rs - Windows 命名互斥量单实例锁、已有窗口唤起与官方 ShellExecuteW 管理员重启

#[cfg(target_os = "windows")]
mod imp {
    use std::ffi::c_void;
    use std::ptr;
    use std::sync::Mutex;

    type Handle = *mut c_void;
    type Hwnd = *mut c_void;
    type Hinstance = isize;
    type Bool = i32;
    type Dword = u32;

    const ERROR_ALREADY_EXISTS: Dword = 183;
    const SW_SHOW: i32 = 5;
    const SW_RESTORE: i32 = 9;
    const SW_SHOWNORMAL: i32 = 1;

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateMutexW(
            lp_mutex_attributes: *mut c_void,
            b_initial_owner: Bool,
            lp_name: *const u16,
        ) -> Handle;
        fn GetLastError() -> Dword;
        fn CloseHandle(h_object: Handle) -> Bool;
    }

    #[link(name = "user32")]
    extern "system" {
        fn FindWindowW(lp_class_name: *const u16, lp_window_name: *const u16) -> Hwnd;
        fn ShowWindow(hwnd: Hwnd, n_cmd_show: i32) -> Bool;
        fn IsIconic(hwnd: Hwnd) -> Bool;
        fn SetForegroundWindow(hwnd: Hwnd) -> Bool;
        fn BringWindowToTop(hwnd: Hwnd) -> Bool;
    }

    #[link(name = "shell32")]
    extern "system" {
        fn ShellExecuteW(
            hwnd: Hwnd,
            lp_operation: *const u16,
            lp_file: *const u16,
            lp_parameters: *const u16,
            lp_directory: *const u16,
            n_show_cmd: i32,
        ) -> Hinstance;
    }

    fn to_wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    pub struct SingleInstanceGuard {
        handle: Mutex<usize>,
    }

    impl SingleInstanceGuard {
        /// 显式提前释放单实例互斥量（用于原生管理员提权重启前交棒给新进程）
        pub fn release(&self) {
            if let Ok(mut guard) = self.handle.lock() {
                let raw = *guard;
                if raw != 0 {
                    unsafe {
                        CloseHandle(raw as Handle);
                    }
                    *guard = 0;
                }
            }
        }

        /// UAC 取消/提权失败时重新获取单实例互斥量，恢复单实例保护
        pub fn reacquire(&self) -> bool {
            if let Ok(mut guard) = self.handle.lock() {
                if *guard != 0 {
                    return true;
                }
                let mutex_name = to_wide("Local\\CurrencyWarDesktop_SingleInstance_v1");
                unsafe {
                    let handle = CreateMutexW(ptr::null_mut(), 0, mutex_name.as_ptr());
                    if handle.is_null() {
                        return false;
                    }
                    if GetLastError() == ERROR_ALREADY_EXISTS {
                        CloseHandle(handle);
                        return false;
                    }
                    *guard = handle as usize;
                    return true;
                }
            }
            false
        }
    }

    impl Drop for SingleInstanceGuard {
        fn drop(&mut self) {
            self.release();
        }
    }

    /// 尝试获取单实例锁；若已有实例运行，则唤起旧窗口并返回 None
    pub fn acquire_or_focus_existing(api_port: u16) -> Option<SingleInstanceGuard> {
        let mutex_name = to_wide("Local\\CurrencyWarDesktop_SingleInstance_v1");
        unsafe {
            let handle = CreateMutexW(ptr::null_mut(), 0, mutex_name.as_ptr());
            if handle.is_null() {
                return Some(SingleInstanceGuard {
                    handle: Mutex::new(0),
                });
            }
            if GetLastError() == ERROR_ALREADY_EXISTS {
                CloseHandle(handle);
                focus_existing_main_window();
                crate::backend::post_local_api(api_port, "/api/v1/system/focus-main");
                return None;
            }
            Some(SingleInstanceGuard {
                handle: Mutex::new(handle as usize),
            })
        }
    }

    /// 通过 Windows 官方 ShellExecuteW("runas") 以管理员身份直接拉起当前 exe（不依赖任何 .bat）
    pub fn relaunch_current_exe_as_admin() -> Result<(), String> {
        let exe_path = std::env::current_exe().map_err(|e| format!("无法获取当前程序路径: {}", e))?;
        let exe_str = exe_path.to_string_lossy().to_string();
        let dir_str = exe_path
            .parent()
            .map(|p| p.to_string_lossy().to_string())
            .unwrap_or_default();

        let verb = to_wide("runas");
        let file = to_wide(&exe_str);
        let dir = to_wide(&dir_str);

        let ret = unsafe {
            ShellExecuteW(
                ptr::null_mut(),
                verb.as_ptr(),
                file.as_ptr(),
                ptr::null(),
                if dir_str.is_empty() { ptr::null() } else { dir.as_ptr() },
                SW_SHOWNORMAL,
            )
        };
        if ret > 32 {
            Ok(())
        } else {
            Err("已取消管理员权限授权（你也可以右键主目录下的 currency-war-desktop.exe 选择「以管理员身份运行」）".to_string())
        }
    }

    fn focus_existing_main_window() {
        let title = to_wide("货币战争");
        unsafe {
            let hwnd = FindWindowW(ptr::null(), title.as_ptr());
            if !hwnd.is_null() {
                ShowWindow(hwnd, SW_SHOW);
                if IsIconic(hwnd) != 0 {
                    ShowWindow(hwnd, SW_RESTORE);
                }
                BringWindowToTop(hwnd);
                SetForegroundWindow(hwnd);
            }
        }
    }
}

#[cfg(not(target_os = "windows"))]
mod imp {
    pub struct SingleInstanceGuard;

    impl SingleInstanceGuard {
        pub fn release(&self) {}
        pub fn reacquire(&self) -> bool {
            true
        }
    }

    pub fn acquire_or_focus_existing(_api_port: u16) -> Option<SingleInstanceGuard> {
        Some(SingleInstanceGuard)
    }

    pub fn relaunch_current_exe_as_admin() -> Result<(), String> {
        Err("当前非 Windows 环境，无需 UAC 提权".to_string())
    }
}

pub use imp::{acquire_or_focus_existing, relaunch_current_exe_as_admin, SingleInstanceGuard};
