//! elevation.rs - Windows 提权边界：仅受保护系统安装目录允许免 UAC 计划任务，便携目录统一走标准 UAC
use serde::Serialize;
use std::ffi::c_void;
use std::fs;
use std::os::windows::ffi::OsStrExt;
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::ptr;
use std::thread;
use std::time::{Duration, Instant};
#[derive(Debug, Clone, Serialize)]
pub struct AutoElevateStatus {
    pub is_admin: bool, pub task_registered: bool, pub auto_elevate_enabled: bool,
    /// scheduled_task / explicit_uac / already_elevated / unsupported
    pub elevation_mode: String,
    pub elevation_reason: String,
}
impl AutoElevateStatus {
    /// 读取失败时的兜底状态（绝不谎报已注册计划任务）
    pub fn fallback(is_admin: bool) -> Self {
        let (mode, reason) = elevation_mode_for(is_admin, ElevationLocation::Unknown);
        Self { is_admin, task_registered: false, auto_elevate_enabled: false, elevation_mode: mode.to_string(), elevation_reason: reason }
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StartupElevationOutcome { Continue, ExitParent }
/// 当前 exe 所在目录的可信度分类
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ElevationLocation { ProtectedInstall, UserWritable, Unknown }
fn env_dir(key: &str) -> Option<PathBuf> {
    let raw = std::env::var(key).ok()?;
    let trimmed = raw.trim().trim_matches('"').trim();
    (!trimmed.is_empty()).then(|| PathBuf::from(trimmed))
}
/// 受保护的系统安装根目录
pub fn protected_install_roots() -> Vec<PathBuf> {
    ["ProgramFiles", "ProgramFiles(x86)", "ProgramW6432", "SystemRoot"].iter().filter_map(|key| env_dir(key)).collect()
}
/// 统一比较用路径文本：去 \\?\ 前缀、反斜杠、小写、去结尾分隔符
fn normalize_path_str(raw: &str) -> String {
    let trimmed = raw.trim().trim_matches('"').trim();
    let stripped = trimmed.strip_prefix(r"\\?\UNC\").map(|rest| format!(r"\\{rest}"))
        .or_else(|| trimmed.strip_prefix(r"\\?\").map(str::to_string)).unwrap_or_else(|| trimmed.to_string());
    stripped.replace('/', "\\").to_ascii_lowercase().trim_end_matches('\\').to_string()
}
fn normalize_for_compare(path: &Path) -> String { normalize_path_str(&path.to_string_lossy()) }
/// 目录边界匹配，杜绝 C:\Program FilesEvil 之类前缀误判
pub fn match_protected_root(exe: &Path, roots: &[PathBuf]) -> Option<String> {
    let exe_norm = normalize_for_compare(exe);
    if exe_norm.is_empty() { return None; }
    roots.iter().find_map(|root| {
        let root_norm = normalize_for_compare(root);
        if root_norm.is_empty() { return None; }
        (exe_norm == root_norm || exe_norm.starts_with(&format!("{root_norm}\\"))).then(|| format!("可执行文件位于受保护的系统安装目录 {}", root.display()))
    })
}
/// 注入式分类（便于单元测试，不依赖真实环境变量）
pub fn classify_exe_location_with(exe: &Path, roots: &[PathBuf]) -> (ElevationLocation, String) {
    if let Some(reason) = match_protected_root(exe, roots) { return (ElevationLocation::ProtectedInstall, reason); }
    if roots.is_empty() {
        return (ElevationLocation::Unknown, "无法读取系统受保护安装目录环境变量（ProgramFiles / SystemRoot），已保守拒绝注册免 UAC 计划任务".to_string());
    }
    let dir = exe.parent().map(|p| p.display().to_string()).unwrap_or_else(|| exe.display().to_string());
    (ElevationLocation::UserWritable, format!("可执行文件位于用户可写目录 {dir}（绿色/便携发行），禁止注册免 UAC 常驻提权任务（统一走标准 UAC）"))
}
pub fn classify_exe_location(exe: &Path) -> (ElevationLocation, String) { classify_exe_location_with(exe, &protected_install_roots()) }
/// 提权模式决策（纯函数）：返回 (elevation_mode, reason)
pub fn elevation_mode_for(is_admin: bool, location: ElevationLocation) -> (&'static str, String) {
    let (mode, reason) = match (is_admin, location) {
        (true, ElevationLocation::ProtectedInstall) => ("already_elevated", "当前进程已拥有管理员权限；位于受保护系统目录，支持通过计划任务实现后续启动免 UAC 自动提权"),
        (true, _) => ("already_elevated", "当前进程已拥有管理员权限；位于用户可写目录，不注册免 UAC 计划任务，后续启动将走标准 UAC"),
        (false, ElevationLocation::ProtectedInstall) => ("scheduled_task", "首次 UAC 授权后将绑定受保护安装目录注册高权限计划任务，后续启动自动免弹窗提权"),
        (false, _) => ("explicit_uac", "当前为普通权限（用户可写/未知目录）；点击提权将通过标准 Windows UAC 获取管理员权限，不注册免 UAC 计划任务"),
    };
    (mode, reason.to_string())
}
/// 仅受保护系统安装目录允许注册免 UAC 计划任务；用户可写便携目录统一走显式 UAC 以杜绝本地提权链
pub fn can_register_scheduled_task(location: ElevationLocation) -> bool { matches!(location, ElevationLocation::ProtectedInstall) }
pub const TASK_NAME: &str = "CurrencyWarDesktop_AutoElevate";
pub const TASK_FULL_NAME: &str = r"\CurrencyWarDesktop_AutoElevate";
pub const ARG_FROM_TASK: &str = "--from-task";
pub const ARG_FROM_UAC: &str = "--elevated-from-uac";
pub const ARG_NO_AUTO_ELEVATE: &str = "--no-auto-elevate";
pub const ARG_UNINSTALL_AUTO_ELEVATE: &str = "--uninstall-auto-elevate";
const CREATE_NO_WINDOW: u32 = 0x0800_0000;
const SEE_MASK_NOCLOSEPROCESS: u32 = 0x0000_0040;
const SEE_MASK_FLAG_NO_UI: u32 = 0x0000_1000;
const TOKEN_QUERY: u32 = 0x0008;
const TOKEN_ELEVATION_CLASS: u32 = 20;
const STAMP_VERSION: &str = "v2";
type Handle = *mut c_void;
type Dword = u32;
#[link(name = "kernel32")]
extern "system" {
    fn GetCurrentProcess() -> Handle;
    fn CloseHandle(handle: Handle) -> i32;
    fn WaitForSingleObject(handle: Handle, milliseconds: Dword) -> Dword;
    fn GetExitCodeProcess(process: Handle, exit_code: *mut Dword) -> i32;
}
#[link(name = "advapi32")]
extern "system" {
    fn OpenProcessToken(process: Handle, access: Dword, token: *mut Handle) -> i32;
    fn GetTokenInformation(token: Handle, class: Dword, info: *mut c_void, len: Dword, returned: *mut Dword) -> i32;
}
#[repr(C)]
struct ShellExecuteInfoW {
    cb_size: Dword, f_mask: Dword, hwnd: Handle, lp_verb: *const u16, lp_file: *const u16,
    lp_parameters: *const u16, lp_directory: *const u16, n_show: i32, h_inst_app: Handle,
    lp_id_list: *mut c_void, lp_class: *const u16, h_key_class: Handle, dw_hot_key: Dword,
    h_icon_or_monitor: Handle, h_process: Handle,
}
#[link(name = "shell32")]
extern "system" { fn ShellExecuteExW(info: *mut ShellExecuteInfoW) -> i32; }
fn system_root() -> PathBuf {
    std::env::var("SystemRoot").ok().map(|v| v.trim().to_string()).filter(|v| !v.is_empty())
        .map(PathBuf::from).unwrap_or_else(|| PathBuf::from(r"C:\Windows"))
}
fn system32_exe(name: &str) -> PathBuf { system_root().join("System32").join(name) }
fn schtasks_exe() -> PathBuf { system32_exe("schtasks.exe") }
fn powershell_exe() -> PathBuf { system32_exe("WindowsPowerShell").join("v1.0").join("powershell.exe") }
/// 检查当前进程令牌是否已拥有管理员高完整性权限
pub fn is_process_elevated() -> bool {
    unsafe {
        let mut token: Handle = ptr::null_mut();
        if OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut token) == 0 || token.is_null() { return false; }
        let (mut elevation, mut returned): (u32, Dword) = (0, 0);
        let ok = GetTokenInformation(token, TOKEN_ELEVATION_CLASS, (&mut elevation as *mut u32).cast(), std::mem::size_of::<u32>() as Dword, &mut returned);
        CloseHandle(token);
        ok != 0 && elevation != 0
    }
}
pub fn canonical_current_exe() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    let canon = exe.canonicalize().unwrap_or(exe);
    let text = canon.to_string_lossy().to_string();
    let stripped = text.strip_prefix(r"\\?\UNC\").map(|rest| format!(r"\\{rest}"))
        .or_else(|| text.strip_prefix(r"\\?\").map(str::to_string)).unwrap_or(text);
    Some(PathBuf::from(stripped))
}
pub fn current_exe_location() -> (ElevationLocation, String) {
    match canonical_current_exe() {
        Some(exe) => classify_exe_location(&exe),
        None => (ElevationLocation::Unknown, "无法获取当前可执行文件路径，已保守拒绝注册免 UAC 计划任务".to_string()),
    }
}
fn app_state_dir() -> Option<PathBuf> {
    let base = std::env::var("LOCALAPPDATA").ok()?;
    let trimmed = base.trim();
    (!trimmed.is_empty()).then(|| PathBuf::from(trimmed).join("CurrencyWarDesktop"))
}
fn disabled_marker_path() -> Option<PathBuf> { Some(app_state_dir()?.join("auto_elevate_disabled")) }
fn stamp_path() -> Option<PathBuf> { Some(app_state_dir()?.join("auto_elevate_stamp.txt")) }
pub fn is_auto_elevate_disabled() -> bool { disabled_marker_path().map(|p| p.is_file()).unwrap_or(false) }
pub fn set_auto_elevate_disabled(disabled: bool) -> Result<(), String> {
    let path = disabled_marker_path().ok_or_else(|| "无法定位 LOCALAPPDATA 目录".to_string())?;
    if disabled {
        if let Some(parent) = path.parent() { fs::create_dir_all(parent).map_err(|e| format!("创建配置目录失败: {e}"))?; }
        fs::write(&path, "disabled\n").map_err(|e| format!("写入禁用标记失败: {e}"))?;
    } else if path.exists() {
        let _ = fs::remove_file(&path);
    }
    Ok(())
}
/// 拒绝 UNC 网络共享路径、系统临时目录及非 .exe 路径注册免 UAC 计划任务
pub(crate) fn is_safe_task_exe_path(exe: &Path) -> bool {
    let norm = normalize_for_compare(exe);
    if norm.is_empty() || norm.starts_with(r"\\") || !norm.ends_with(".exe") {
        return false;
    }
    for key in ["TEMP", "TMP"] {
        if let Some(dir) = env_dir(key) {
            let dir_norm = normalize_for_compare(&dir);
            if !dir_norm.is_empty() && (norm == dir_norm || norm.starts_with(&format!("{dir_norm}\\"))) {
                return false;
            }
        }
    }
    true
}
fn exe_fingerprint(exe: &Path) -> (u64, u64) {
    match fs::metadata(exe) {
        Ok(meta) => {
            let len = meta.len();
            let mtime = meta.modified().ok()
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map(|d| d.as_secs()).unwrap_or(0);
            (len, mtime)
        }
        Err(_) => (0, 0),
    }
}
fn expected_stamp(exe: &Path) -> String {
    let (len, mtime) = exe_fingerprint(exe);
    format!("{STAMP_VERSION}|{}|{len}|{mtime}", normalize_path_str(&exe.to_string_lossy()))
}
fn has_matching_stamp(exe: &Path) -> bool {
    stamp_path().and_then(|p| fs::read_to_string(p).ok()).map(|content| content.trim() == expected_stamp(exe)).unwrap_or(false)
}
fn write_stamp(exe: &Path) {
    if let Some(path) = stamp_path() {
        if let Some(parent) = path.parent() { let _ = fs::create_dir_all(parent); }
        let _ = fs::write(path, expected_stamp(exe));
    }
}
fn clear_stamp() { if let Some(path) = stamp_path() { let _ = fs::remove_file(path); } }
fn utf16_lossy(bytes: &[u8], little_endian: bool) -> String {
    let units: Vec<u16> = bytes.chunks_exact(2)
        .map(|c| if little_endian { u16::from_le_bytes([c[0], c[1]]) } else { u16::from_be_bytes([c[0], c[1]]) }).collect();
    String::from_utf16_lossy(&units)
}
fn decode_xml_bytes(bytes: &[u8]) -> Option<String> {
    match bytes {
        [] => None,
        [0xFF, 0xFE, rest @ ..] => Some(utf16_lossy(rest, true)),
        [0xFE, 0xFF, rest @ ..] => Some(utf16_lossy(rest, false)),
        [_, 0, _, 0, ..] => Some(utf16_lossy(bytes, true)),
        _ => Some(String::from_utf8_lossy(bytes).into_owned()),
    }
}
fn read_task_xml() -> Option<String> {
    let direct = system_root().join("System32").join("Tasks").join(TASK_NAME);
    if let Ok(bytes) = fs::read(&direct) {
        if let Some(xml) = decode_xml_bytes(&bytes) { if xml.contains("<Task") { return Some(xml); } }
    }
    let output = Command::new(schtasks_exe()).args(["/Query", "/TN", TASK_FULL_NAME, "/XML"])
        .creation_flags(CREATE_NO_WINDOW).stdin(Stdio::null()).output().ok()?;
    if !output.status.success() { return None; }
    decode_xml_bytes(&output.stdout)
}
fn unescape_xml(text: &str) -> String {
    text.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", "\"").replace("&apos;", "'")
}
pub(crate) fn extract_xml_tag(xml: &str, tag: &str) -> Option<String> {
    let (open, close) = (format!("<{tag}>"), format!("</{tag}>"));
    let start = xml.find(&open)? + open.len();
    let rest = &xml[start..];
    Some(unescape_xml(rest[..rest.find(&close)?].trim()))
}
pub(crate) fn task_xml_matches_exe(xml: &str, exe_path: &Path) -> bool {
    let Some(run_level) = extract_xml_tag(xml, "RunLevel") else { return false; };
    if !run_level.eq_ignore_ascii_case("HighestAvailable") { return false; }
    if extract_xml_tag(xml, "Enabled").map(|e| e.eq_ignore_ascii_case("false")).unwrap_or(false) { return false; }
    match extract_xml_tag(xml, "Command") { Some(cmd) => normalize_path_str(&cmd) == normalize_path_str(&exe_path.to_string_lossy()), None => false }
}
pub fn is_task_configured_for_current_exe() -> bool {
    canonical_current_exe().and_then(|exe| read_task_xml().map(|xml| task_xml_matches_exe(&xml, &exe))).unwrap_or(false)
}
pub(crate) fn is_registered_task_trusted_at(location: ElevationLocation) -> bool {
    let exe_verified = canonical_current_exe()
        .map(|exe| is_safe_task_exe_path(&exe) && has_matching_stamp(&exe))
        .unwrap_or(false);
    can_register_scheduled_task(location) && exe_verified && is_task_configured_for_current_exe()
}
pub fn is_registered_task_trusted() -> bool {
    let (location, _) = current_exe_location();
    is_registered_task_trusted_at(location)
}
fn is_auto_elevate_active_in_this_build() -> bool {
    if cfg!(debug_assertions) { std::env::var("CW_ENABLE_AUTO_ELEVATE_DEV").as_deref() == Ok("1") } else { true }
}
fn log_elevation_note(msg: &str) {
    if let Some(dir) = app_state_dir() {
        let log_dir = dir.join("logs");
        let _ = fs::create_dir_all(&log_dir);
        if let Ok(mut file) = fs::OpenOptions::new().create(true).append(true).open(log_dir.join("elevation.log")) {
            use std::io::Write;
            let _ = writeln!(file, "[CurrencyWarDesktop] {msg}");
        }
    }
}
/// 注册免 UAC 计划任务：绑定当前用户 SID + 交互登录 + 最高权限，并仅授予当前用户 SID FRFX（只读+可执行，禁止普通权限修改任务）
pub(crate) const REGISTER_TASK_PS: &str = r#"
$ErrorActionPreference = 'Stop'
$taskName = $env:CW_TASK_NAME; $exePath = $env:CW_TASK_EXE; $workDir = $env:CW_TASK_DIR
$sid = ([Security.Principal.WindowsIdentity]::GetCurrent()).User.Value
$svc = New-Object -ComObject Schedule.Service; $svc.Connect(); $root = $svc.GetFolder('\')
$def = $svc.NewTask(0)
$def.RegistrationInfo.Author = 'CurrencyWarDesktop'
$def.RegistrationInfo.Description = 'Allow authorized user to launch CurrencyWarDesktop elevated without repeated UAC prompts'
$def.Principal.UserId = $sid; $def.Principal.LogonType = 3; $def.Principal.RunLevel = 1
$def.Settings.Enabled = $true; $def.Settings.AllowDemandStart = $true
$def.Settings.DisallowStartIfOnBatteries = $false; $def.Settings.StopIfGoingOnBatteries = $false
$def.Settings.ExecutionTimeLimit = 'PT0S'; $def.Settings.MultipleInstances = 0; $def.Settings.Priority = 4; $def.Settings.Hidden = $false
$action = $def.Actions.Create(0); $action.Path = $exePath; $action.Arguments = '--from-task'
if ($workDir) { $action.WorkingDirectory = $workDir }
$registered = $root.RegisterTaskDefinition($taskName, $def, 6, $sid, $null, 3, $null)
$dacl = $registered.GetSecurityDescriptor(4)
$ace = "(A;;FRFX;;;$sid)"
if ($dacl -notlike "*$ace*" -and $dacl -notlike "*(A;;GRGX;;;$sid)*") { $registered.SetSecurityDescriptor($dacl + $ace, 0) }
"#;
/// 必须在管理员权限下调用：绑定当前 exe 路径注册免 UAC 计划任务
pub fn register_auto_elevate_task_sync() -> Result<(), String> {
    if !is_process_elevated() { return Err("需要管理员权限才能注册自动授权计划任务".to_string()); }
    let exe = canonical_current_exe().ok_or_else(|| "无法获取当前可执行文件路径".to_string())?;
    let (location, _) = classify_exe_location(&exe);
    if !can_register_scheduled_task(location) || !is_safe_task_exe_path(&exe) {
        return Err(format!("拒绝为不安全路径注册免 UAC 计划任务（禁止 UNC/临时目录/非 exe）: {}", exe.display()));
    }
    let exe_str = exe.to_string_lossy().to_string();
    let work_dir = exe.parent().map(|p| p.to_string_lossy().to_string()).unwrap_or_default();
    let _ = set_auto_elevate_disabled(false);
    let output = Command::new(powershell_exe())
        .args(["-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", REGISTER_TASK_PS])
        .env("CW_TASK_NAME", TASK_NAME).env("CW_TASK_EXE", &exe_str).env("CW_TASK_DIR", &work_dir)
        .creation_flags(CREATE_NO_WINDOW).stdin(Stdio::null()).output()
        .map_err(|e| format!("调用 PowerShell 注册计划任务失败: {e}"))?;
    if output.status.success() {
        write_stamp(&exe);
        log_elevation_note(&format!("register_auto_elevate_task_sync ok: exe={exe_str}, mode=scheduled_task"));
        return Ok(());
    }
    let (stderr, stdout) = (String::from_utf8_lossy(&output.stderr).trim().to_string(), String::from_utf8_lossy(&output.stdout).trim().to_string());
    let detail = if stderr.is_empty() { stdout } else { stderr };
    log_elevation_note(&format!("register_auto_elevate_task_sync failed: {detail}"));
    Err(format!("注册自动管理员授权任务失败: {detail}"))
}
/// 必须在管理员权限下调用：删除计划任务并写入禁用标记
pub fn unregister_auto_elevate_task_sync() -> Result<(), String> {
    let _ = set_auto_elevate_disabled(true);
    clear_stamp();
    if !is_process_elevated() { return Err("需要管理员权限才能删除高权限计划任务".to_string()); }
    let output = Command::new(schtasks_exe()).args(["/Delete", "/TN", TASK_FULL_NAME, "/F"])
        .creation_flags(CREATE_NO_WINDOW).stdin(Stdio::null()).output()
        .map_err(|e| format!("调用 schtasks 删除任务失败: {e}"))?;
    // 任务本来就不存在时同样视为清理成功
    if output.status.success() || (!is_task_configured_for_current_exe() && read_task_xml().is_none()) { return Ok(()); }
    let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
    log_elevation_note(&format!("unregister_auto_elevate_task_sync failed: {stderr}"));
    Err(format!("删除自动管理员授权任务失败: {stderr}"))
}
/// 撤销自动管理员授权（任意权限入口，一次性静默子进程，绝不重启父应用）
pub fn uninstall_auto_elevate_task_once(wait_timeout_ms: u32) -> Result<bool, String> {
    let _ = set_auto_elevate_disabled(true);
    clear_stamp();
    if is_process_elevated() {
        unregister_auto_elevate_task_sync()?;
        return Ok(!is_task_configured_for_current_exe() && read_task_xml().is_none());
    }
    let schtasks = schtasks_exe();
    if !schtasks.is_file() { return Err(format!("未找到系统 schtasks.exe: {}（拒绝回退裸名以杜绝 PATH 劫持）", schtasks.display())); }
    let verb: Vec<u16> = "runas\0".encode_utf16().collect();
    let file: Vec<u16> = schtasks.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
    let params: Vec<u16> = format!("/Delete /TN {TASK_FULL_NAME} /F\0").encode_utf16().collect();
    // SAFETY: 结构体按 Win32 SHELLEXECUTEINFOW 布局定义，UTF-16 缓冲区在调用期间存活
    let mut info: ShellExecuteInfoW = unsafe { std::mem::zeroed() };
    info.cb_size = std::mem::size_of::<ShellExecuteInfoW>() as Dword;
    info.f_mask = SEE_MASK_NOCLOSEPROCESS | SEE_MASK_FLAG_NO_UI;
    info.lp_verb = verb.as_ptr();
    info.lp_file = file.as_ptr();
    info.lp_parameters = params.as_ptr();
    let started = unsafe { ShellExecuteExW(&mut info) };
    if started == 0 || info.h_process.is_null() {
        log_elevation_note("uninstall_auto_elevate_task_once: ShellExecuteExW runas 未启动（可能用户取消 UAC）");
        return Err("UAC 提权卸载子进程未启动（用户取消或系统拒绝）".to_string());
    }
    let wait = unsafe { WaitForSingleObject(info.h_process, wait_timeout_ms.max(1000)) };
    let mut exit_code: Dword = 1;
    let got_code = unsafe { GetExitCodeProcess(info.h_process, &mut exit_code) };
    let _ = unsafe { CloseHandle(info.h_process) };
    if is_task_configured_for_current_exe() || read_task_xml().is_some() {
        log_elevation_note(&format!("uninstall_auto_elevate_task_once: task still present (wait={wait}, got_code={got_code}, exit={exit_code})"));
        return Err(format!("卸载自动管理员授权任务未生效（exit={exit_code}）；已回读确认任务仍存在"));
    }
    Ok(true)
}
/// 非管理员入口：触发已注册的高权限计划任务并确认管理员实例拉起
pub fn run_registered_elevated_task() -> bool {
    let output = match Command::new(schtasks_exe()).args(["/Run", "/TN", TASK_FULL_NAME])
        .creation_flags(CREATE_NO_WINDOW).stdin(Stdio::null()).output()
    {
        Ok(out) => out,
        Err(e) => { log_elevation_note(&format!("schtasks /Run spawn error: {e}")); return false; }
    };
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        log_elevation_note(&format!("schtasks /Run failed: {stderr}"));
        return false;
    }
    // 等待管理员实例获取单实例互斥量（通常 <200ms，最多 4s）
    let deadline = Instant::now() + Duration::from_millis(4000);
    while Instant::now() < deadline {
        if crate::single_instance::is_existing_instance_running() { return true; }
        thread::sleep(Duration::from_millis(50));
    }
    log_elevation_note("schtasks /Run returned 0 but elevated instance did not acquire mutex within 4s");
    false
}
/// 启动最早期调用：卸载参数、已有实例聚焦、首次 UAC 提权与后续免弹窗自动提权
pub fn handle_startup_elevation(api_port: u16) -> StartupElevationOutcome {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let has_arg = |flag: &str| args.iter().any(|a| a.eq_ignore_ascii_case(flag));
    let (location, location_reason) = current_exe_location();
    let (mode, mode_reason) = elevation_mode_for(is_process_elevated(), location);
    log_elevation_note(&format!("elevation decision: mode={mode} reason={mode_reason} | location: {location_reason}"));
    // 1. 命令行静默卸载自动授权任务
    if has_arg(ARG_UNINSTALL_AUTO_ELEVATE) {
        if is_process_elevated() { let _ = unregister_auto_elevate_task_sync(); }
        else { let _ = crate::single_instance::relaunch_current_exe_as_admin_with_args(Some(ARG_UNINSTALL_AUTO_ELEVATE)); }
        return StartupElevationOutcome::ExitParent;
    }
    // 2. 已有实例：直接聚焦并退出，避免多余提权
    if crate::single_instance::focus_if_already_running(api_port) { return StartupElevationOutcome::ExitParent; }
    // 3. 当前已是管理员：未禁用且任务未同步到当前 exe 路径时自动后台注册/更新
    if is_process_elevated() {
        if can_register_scheduled_task(location) && is_auto_elevate_active_in_this_build() && !is_auto_elevate_disabled() {
            let force_sync = has_arg(ARG_FROM_UAC);
            let already_synced = canonical_current_exe().map(|exe| has_matching_stamp(&exe) && is_task_configured_for_current_exe()).unwrap_or(false);
            if force_sync || !already_synced { thread::spawn(|| { let _ = register_auto_elevate_task_sync(); }); }
        }
        return StartupElevationOutcome::Continue;
    }
    // 4. 普通权限：防循环 / 开发模式 / 手动禁用保护
    if !is_auto_elevate_active_in_this_build() || std::env::var("CW_NO_AUTO_ELEVATE").as_deref() == Ok("1")
        || has_arg(ARG_FROM_TASK) || has_arg(ARG_FROM_UAC) || has_arg(ARG_NO_AUTO_ELEVATE) || is_auto_elevate_disabled()
    {
        return StartupElevationOutcome::Continue;
    }
    // 5. 免 UAC 快路径：仅在路径安全、任务指向当前 exe 且二进制指纹未变化时静默触发计划任务（若 exe 被替换则回落至显式 UAC）
    if is_registered_task_trusted_at(location) && run_registered_elevated_task() {
        return StartupElevationOutcome::ExitParent;
    }
    // 6. 首次授权或任务失效：标准 UAC 授权并携带 --elevated-from-uac（管理员实例启动后自动注册计划任务）
    if crate::single_instance::relaunch_current_exe_as_admin_with_args(Some(ARG_FROM_UAC)).is_ok() {
        return StartupElevationOutcome::ExitParent;
    }
    StartupElevationOutcome::Continue
}
pub fn get_status() -> AutoElevateStatus {
    let is_admin = is_process_elevated();
    let task_registered = is_task_configured_for_current_exe();
    let (location, _) = current_exe_location();
    let auto_elevate_enabled = can_register_scheduled_task(location) && !is_auto_elevate_disabled() && task_registered;
    let (mode, reason) = elevation_mode_for(is_admin, location);
    AutoElevateStatus { is_admin, task_registered, auto_elevate_enabled, elevation_mode: mode.to_string(), elevation_reason: reason }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn location_classification_is_strict() {
        let roots = vec![PathBuf::from(r"C:\Program Files"), PathBuf::from(r"C:\Windows")];
        assert_eq!(classify_exe_location_with(Path::new(r"C:\Program Files\a.exe"), &roots).0, ElevationLocation::ProtectedInstall);
        assert_eq!(classify_exe_location_with(Path::new(r"C:\Program FilesEvil\a.exe"), &roots).0, ElevationLocation::UserWritable);
        assert!(can_register_scheduled_task(ElevationLocation::ProtectedInstall));
        assert!(!can_register_scheduled_task(ElevationLocation::UserWritable));
        assert!(!can_register_scheduled_task(ElevationLocation::Unknown));
        assert_eq!(elevation_mode_for(false, ElevationLocation::ProtectedInstall).0, "scheduled_task");
        assert_eq!(elevation_mode_for(false, ElevationLocation::UserWritable).0, "explicit_uac");
    }
    #[test]
    fn task_xml_and_registration_script_are_strict() {
        let xml = r#"<Task><RunLevel>HighestAvailable</RunLevel><Enabled>true</Enabled><Command>"A:\StarRailAutoChess\app.exe"</Command></Task>"#;
        assert!(task_xml_matches_exe(xml, Path::new(r"a:\starrailautochess\app.exe")));
        assert!(!task_xml_matches_exe(xml, Path::new(r"D:\Other\app.exe")));
        assert!(!task_xml_matches_exe(&xml.replace("<Enabled>true</Enabled>", "<Enabled>false</Enabled>"), Path::new(r"A:\StarRailAutoChess\app.exe")));
        assert!(REGISTER_TASK_PS.contains("SetSecurityDescriptor($dacl + $ace, 0)"));
        assert!(REGISTER_TASK_PS.contains("(A;;FRFX;;;$sid)"));
        assert!(!is_safe_task_exe_path(Path::new(r"\\fileserver\share\app.exe")));
        assert!(!is_safe_task_exe_path(Path::new(r"C:\Tools\app.bat")));
        assert!(is_safe_task_exe_path(Path::new(r"D:\Games\CurrencyWar\currency-war-desktop.exe")));
    }
}
