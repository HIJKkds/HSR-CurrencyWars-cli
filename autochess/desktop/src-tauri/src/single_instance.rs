//! single_instance.rs - 命名互斥量单实例锁、唤起旧窗口、管理员重启与外部链接打开
use std::ffi::c_void;
use std::ptr;
use std::sync::Mutex;
type Handle = *mut c_void;
type Hwnd = *mut c_void;
const ERROR_ACCESS_DENIED: u32 = 5;
const ERROR_ALREADY_EXISTS: u32 = 183;
const MUTEX_NAME: &str = "Local\\CurrencyWarDesktop_SingleInstance_v1";
#[link(name = "kernel32")]
extern "system" {
    fn CreateMutexW(attrs: *mut c_void, owner: i32, name: *const u16) -> Handle;
    fn OpenMutexW(access: u32, inherit: i32, name: *const u16) -> Handle;
    fn GetLastError() -> u32;
    fn CloseHandle(handle: Handle) -> i32;
}
#[link(name = "user32")]
extern "system" {
    fn FindWindowW(class: *const u16, title: *const u16) -> Hwnd;
    fn ShowWindow(hwnd: Hwnd, cmd: i32) -> i32;
    fn IsIconic(hwnd: Hwnd) -> i32;
    fn SetForegroundWindow(hwnd: Hwnd) -> i32;
    fn BringWindowToTop(hwnd: Hwnd) -> i32;
    fn GetForegroundWindow() -> Hwnd;
}
#[link(name = "shell32")]
extern "system" {
    fn ShellExecuteW(hwnd: Hwnd, operation: *const u16, file: *const u16, params: *const u16, directory: *const u16, show: i32) -> isize;
}
fn wide(s: &str) -> Vec<u16> { s.encode_utf16().chain(std::iter::once(0)).collect() }
/// 独占的命名互斥量；release 后 handle 归零，可被 reacquire 重新获取
pub struct SingleInstanceGuard { handle: Mutex<usize> }
impl SingleInstanceGuard {
    /// 提前释放互斥量（提权重启前交棒给新进程）
    pub fn release(&self) {
        if let Ok(mut guard) = self.handle.lock() {
            let raw = std::mem::replace(&mut *guard, 0);
            if raw != 0 { unsafe { CloseHandle(raw as Handle) }; }
        }
    }
    /// UAC 取消/提权失败后重新获取互斥量
    pub fn reacquire(&self) -> bool {
        let Ok(mut guard) = self.handle.lock() else { return false; };
        if *guard != 0 { return true; }
        match acquire_mutex() { Ok(handle) => { *guard = handle as usize; true } Err(_) => false }
    }
}
impl Drop for SingleInstanceGuard { fn drop(&mut self) { self.release(); } }
/// Ok(handle)=独占成功；Err(true)=已有实例；Err(false)=其它创建失败
fn acquire_mutex() -> Result<Handle, bool> {
    let name = wide(MUTEX_NAME);
    unsafe {
        let handle = CreateMutexW(ptr::null_mut(), 0, name.as_ptr());
        if !handle.is_null() {
            if GetLastError() == ERROR_ALREADY_EXISTS { CloseHandle(handle); return Err(true); }
            return Ok(handle);
        }
        Err(GetLastError() == ERROR_ACCESS_DENIED)
    }
}
/// 轻量检测是否已有实例（高权限实例持有时普通权限得到 ERROR_ACCESS_DENIED）
pub fn is_existing_instance_running() -> bool {
    let name = wide(MUTEX_NAME);
    unsafe {
        let handle = OpenMutexW(0x0010_0000, 0, name.as_ptr());
        if !handle.is_null() { CloseHandle(handle); return true; }
        GetLastError() == ERROR_ACCESS_DENIED
    }
}
/// 已有实例时唤起旧窗口并返回 true，不创建/占用互斥量
pub fn focus_if_already_running(api_port: u16) -> bool {
    if !is_existing_instance_running() { return false; }
    focus_existing_main_window();
    crate::backend::post_local_api(api_port, "/api/v1/system/focus-main");
    true
}
/// 尝试获取单实例锁；已有实例时唤起旧窗口并返回 None
pub fn acquire_or_focus_existing(api_port: u16) -> Option<SingleInstanceGuard> {
    match acquire_mutex() {
        Ok(handle) => Some(SingleInstanceGuard { handle: Mutex::new(handle as usize) }),
        Err(false) => Some(SingleInstanceGuard { handle: Mutex::new(0) }),
        Err(true) => { focus_existing_main_window(); crate::backend::post_local_api(api_port, "/api/v1/system/focus-main"); None }
    }
}
/// ShellExecuteW("runas") 以管理员身份拉起当前 exe（剥离 \\?\ 前缀并绑定当前前台窗口，确保 UAC 置前弹出）
pub fn relaunch_current_exe_as_admin_with_args(args: Option<&str>) -> Result<(), String> {
    let exe = crate::elevation::canonical_current_exe()
        .or_else(|| std::env::current_exe().ok())
        .ok_or_else(|| "无法获取当前程序路径".to_string())?;
    let exe_str = exe.to_string_lossy().to_string();
    let dir_str = exe.parent().map(|p| p.to_string_lossy().to_string()).unwrap_or_default();
    let (verb, file, dir) = (wide("runas"), wide(&exe_str), wide(&dir_str));
    let params = args.map(wide);
    let ret = unsafe {
        let parent_hwnd = GetForegroundWindow();
        ShellExecuteW(parent_hwnd, verb.as_ptr(), file.as_ptr(),
            params.as_ref().map_or(ptr::null(), |v| v.as_ptr()),
            if dir_str.is_empty() { ptr::null() } else { dir.as_ptr() }, 1)
    };
    if ret > 32 { Ok(()) } else { Err(format!("已取消管理员权限授权（ShellExecuteW={ret}；也可右键 exe 选择「以管理员身份运行」）")) }
}
pub fn relaunch_current_exe_as_admin() -> Result<(), String> { relaunch_current_exe_as_admin_with_args(Some(crate::elevation::ARG_FROM_UAC)) }
/// 用系统默认浏览器打开链接
pub fn open_url(url: &str) -> Result<(), String> {
    let (verb, file) = (wide("open"), wide(url));
    let ret = unsafe { ShellExecuteW(ptr::null_mut(), verb.as_ptr(), file.as_ptr(), ptr::null(), ptr::null(), 1) };
    if ret > 32 { Ok(()) } else { Err(format!("系统拒绝打开链接（ShellExecuteW 返回 {ret}）")) }
}
fn focus_existing_main_window() {
    let title = wide("货币战争");
    unsafe {
        let hwnd = FindWindowW(ptr::null(), title.as_ptr());
        if !hwnd.is_null() {
            ShowWindow(hwnd, 5); // SW_SHOW
            if IsIconic(hwnd) != 0 { ShowWindow(hwnd, 9); } // SW_RESTORE
            BringWindowToTop(hwnd);
            SetForegroundWindow(hwnd);
        }
    }
}
