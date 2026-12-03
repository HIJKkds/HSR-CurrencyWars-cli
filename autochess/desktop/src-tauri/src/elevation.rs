//! elevation.rs - Windows 首次 UAC 授权 + 后续免弹窗自动管理员启动（基于官方任务计划程序）
//!
//! 工作流：
//! 1. 首次以普通权限启动时，不存在匹配当前 exe 的高权限计划任务，自动通过 Windows 原生
//!    `ShellExecuteW("runas")` 弹出标准 UAC 管理员授权确认框。
//! 2. 用户批准后，管理员实例在后台注册只针对当前用户 SID、绑定当前 exe 精确路径的
//!    Task Scheduler 任务（`RunLevel = HighestAvailable`, `LogonType = InteractiveToken`,
//!    `Priority = 4 (Normal)`, `ExecutionTimeLimit = PT0S`），并仅授予当前用户 SID
//!    `FRFX`（只读+可执行，不可篡改任务内容）权限。
//! 3. 后续双击启动时，普通权限入口在 <1ms 内校验计划任务指向当前 exe 且为最高权限，
//!    直接调用 `schtasks /Run` 静默拉起管理员实例并退出自身，全程无需重复确认 UAC。
//! 4. 内置防递归标志（`--from-task` / `--elevated-from-uac` / `--no-auto-elevate`），
//!    杜绝任何异常场景下的重启死循环；用户也可在设置页随时撤销自动授权。

use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct AutoElevateStatus {
    pub is_admin: bool,
    pub task_registered: bool,
    pub auto_elevate_enabled: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StartupElevationOutcome {
    Continue,
    ExitParent,
}

#[cfg(target_os = "windows")]
mod imp {
    use super::{AutoElevateStatus, StartupElevationOutcome};
    use std::ffi::c_void;
    use std::fs;
    use std::os::windows::process::CommandExt;
    use std::path::{Path, PathBuf};
    use std::process::{Command, Stdio};
    use std::ptr;
    use std::thread;
    use std::time::{Duration, Instant};

    pub const TASK_NAME: &str = "CurrencyWarDesktop_AutoElevate";
    pub const TASK_FULL_NAME: &str = r"\CurrencyWarDesktop_AutoElevate";
    pub const ARG_FROM_TASK: &str = "--from-task";
    pub const ARG_FROM_UAC: &str = "--elevated-from-uac";
    pub const ARG_NO_AUTO_ELEVATE: &str = "--no-auto-elevate";
    pub const ARG_UNINSTALL_AUTO_ELEVATE: &str = "--uninstall-auto-elevate";

    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    const TOKEN_QUERY: u32 = 0x0008;
    const TOKEN_ELEVATION_CLASS: u32 = 20;
    const STAMP_VERSION: &str = "v1";

    type Handle = *mut c_void;
    type Bool = i32;
    type Dword = u32;

    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> Handle;
        fn CloseHandle(h_object: Handle) -> Bool;
    }

    #[link(name = "advapi32")]
    extern "system" {
        fn OpenProcessToken(
            process_handle: Handle,
            desired_access: Dword,
            token_handle: *mut Handle,
        ) -> Bool;
        fn GetTokenInformation(
            token_handle: Handle,
            token_information_class: Dword,
            token_information: *mut c_void,
            token_information_length: Dword,
            return_length: *mut Dword,
        ) -> Bool;
    }

    /// 检查当前进程令牌是否已拥有管理员高完整性权限（TokenElevation）
    pub fn is_process_elevated() -> bool {
        unsafe {
            let mut token: Handle = ptr::null_mut();
            if OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut token) == 0 || token.is_null() {
                return false;
            }
            let mut elevation: u32 = 0;
            let mut ret_len: Dword = 0;
            let ok = GetTokenInformation(
                token,
                TOKEN_ELEVATION_CLASS,
                (&mut elevation as *mut u32) as *mut c_void,
                std::mem::size_of::<u32>() as Dword,
                &mut ret_len,
            );
            CloseHandle(token);
            ok != 0 && elevation != 0
        }
    }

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

    pub fn canonical_current_exe() -> Option<PathBuf> {
        let exe = std::env::current_exe().ok()?;
        match exe.canonicalize() {
            Ok(p) => Some(strip_verbatim_prefix(p)),
            Err(_) => Some(strip_verbatim_prefix(exe)),
        }
    }

    fn normalize_windows_path(raw: &str) -> String {
        let trimmed = raw.trim().trim_matches('"').trim();
        let stripped = if let Some(rest) = trimmed.strip_prefix(r"\\?\UNC\") {
            format!(r"\\{}", rest)
        } else if let Some(rest) = trimmed.strip_prefix(r"\\?\") {
            rest.to_string()
        } else {
            trimmed.to_string()
        };
        stripped.replace('/', "\\").to_ascii_lowercase()
    }

    fn app_state_dir() -> Option<PathBuf> {
        let base = std::env::var("LOCALAPPDATA").ok()?;
        let trimmed = base.trim();
        if trimmed.is_empty() {
            return None;
        }
        Some(PathBuf::from(trimmed).join("CurrencyWarDesktop"))
    }

    fn disabled_marker_path() -> Option<PathBuf> {
        Some(app_state_dir()?.join("auto_elevate_disabled"))
    }

    fn stamp_file_path() -> Option<PathBuf> {
        Some(app_state_dir()?.join("auto_elevate_stamp.txt"))
    }

    pub fn is_auto_elevate_disabled() -> bool {
        disabled_marker_path().map(|p| p.is_file()).unwrap_or(false)
    }

    pub fn set_auto_elevate_disabled(disabled: bool) -> Result<(), String> {
        let path = disabled_marker_path().ok_or_else(|| "无法定位 LOCALAPPDATA 目录".to_string())?;
        if disabled {
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent).map_err(|e| format!("创建配置目录失败: {}", e))?;
            }
            fs::write(&path, "disabled\n").map_err(|e| format!("写入禁用标记失败: {}", e))?;
        } else if path.exists() {
            let _ = fs::remove_file(&path);
        }
        Ok(())
    }

    fn expected_stamp_content(exe: &Path) -> String {
        format!("{}|{}", STAMP_VERSION, normalize_windows_path(&exe.to_string_lossy()))
    }

    fn has_matching_stamp(exe: &Path) -> bool {
        let Some(path) = stamp_file_path() else {
            return false;
        };
        match fs::read_to_string(path) {
            Ok(content) => content.trim() == expected_stamp_content(exe),
            Err(_) => false,
        }
    }

    fn write_stamp(exe: &Path) {
        if let Some(path) = stamp_file_path() {
            if let Some(parent) = path.parent() {
                let _ = fs::create_dir_all(parent);
            }
            let _ = fs::write(path, expected_stamp_content(exe));
        }
    }

    fn clear_stamp() {
        if let Some(path) = stamp_file_path() {
            let _ = fs::remove_file(path);
        }
    }

    fn decode_xml_bytes(bytes: &[u8]) -> Option<String> {
        if bytes.is_empty() {
            return None;
        }
        if bytes.len() >= 2 && bytes[0] == 0xFF && bytes[1] == 0xFE {
            let units: Vec<u16> = bytes[2..]
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect();
            return Some(String::from_utf16_lossy(&units));
        }
        if bytes.len() >= 2 && bytes[0] == 0xFE && bytes[1] == 0xFF {
            let units: Vec<u16> = bytes[2..]
                .chunks_exact(2)
                .map(|c| u16::from_be_bytes([c[0], c[1]]))
                .collect();
            return Some(String::from_utf16_lossy(&units));
        }
        if bytes.len() >= 4 && bytes[1] == 0 && bytes[3] == 0 {
            let units: Vec<u16> = bytes
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect();
            return Some(String::from_utf16_lossy(&units));
        }
        Some(String::from_utf8_lossy(bytes).into_owned())
    }

    fn read_task_xml() -> Option<String> {
        let sys_root = std::env::var("SystemRoot").unwrap_or_else(|_| r"C:\Windows".to_string());
        let direct_path = PathBuf::from(sys_root)
            .join("System32")
            .join("Tasks")
            .join(TASK_NAME);
        if let Ok(bytes) = fs::read(&direct_path) {
            if let Some(xml) = decode_xml_bytes(&bytes) {
                if xml.contains("<Task") {
                    return Some(xml);
                }
            }
        }

        let output = Command::new("schtasks")
            .args(["/Query", "/TN", TASK_FULL_NAME, "/XML"])
            .creation_flags(CREATE_NO_WINDOW)
            .stdin(Stdio::null())
            .output()
            .ok()?;
        if !output.status.success() {
            return None;
        }
        decode_xml_bytes(&output.stdout)
    }

    fn unescape_xml(text: &str) -> String {
        text.replace("&amp;", "&")
            .replace("&lt;", "<")
            .replace("&gt;", ">")
            .replace("&quot;", "\"")
            .replace("&apos;", "'")
    }

    pub(crate) fn extract_xml_tag(xml: &str, tag: &str) -> Option<String> {
        let open = format!("<{}>", tag);
        let close = format!("</{}>", tag);
        let start = xml.find(&open)? + open.len();
        let rest = &xml[start..];
        let end = rest.find(&close)?;
        Some(unescape_xml(rest[..end].trim()))
    }

    pub(crate) fn task_xml_matches_exe(xml: &str, exe_path: &Path) -> bool {
        let Some(run_level) = extract_xml_tag(xml, "RunLevel") else {
            return false;
        };
        if !run_level.eq_ignore_ascii_case("HighestAvailable") {
            return false;
        }
        if let Some(enabled) = extract_xml_tag(xml, "Enabled") {
            if enabled.eq_ignore_ascii_case("false") {
                return false;
            }
        }
        let Some(cmd) = extract_xml_tag(xml, "Command") else {
            return false;
        };
        normalize_windows_path(&cmd) == normalize_windows_path(&exe_path.to_string_lossy())
    }

    pub fn is_task_configured_for_current_exe() -> bool {
        let Some(exe) = canonical_current_exe() else {
            return false;
        };
        let Some(xml) = read_task_xml() else {
            return false;
        };
        task_xml_matches_exe(&xml, &exe)
    }

    fn is_auto_elevate_active_in_this_build() -> bool {
        if cfg!(debug_assertions) {
            std::env::var("CW_ENABLE_AUTO_ELEVATE_DEV").as_deref() == Ok("1")
        } else {
            true
        }
    }

    fn log_elevation_note(msg: &str) {
        if let Some(dir) = app_state_dir() {
            let log_dir = dir.join("logs");
            let _ = fs::create_dir_all(&log_dir);
            let log_path = log_dir.join("elevation.log");
            if let Ok(mut f) = fs::OpenOptions::new().create(true).append(true).open(log_path) {
                use std::io::Write;
                let _ = writeln!(f, "[CurrencyWarDesktop] {}", msg);
            }
        }
    }

    /// 必须在管理员权限下调用：通过 Task Scheduler 2.0 COM 注册高权限交互任务，
    /// 并仅授予当前用户 SID `FRFX`（只读+可执行）ACL，确保后续双击免 UAC 自动提权。
    pub fn register_auto_elevate_task_sync() -> Result<(), String> {
        if !is_process_elevated() {
            return Err("需要管理员权限才能注册自动授权计划任务".to_string());
        }
        let exe = canonical_current_exe().ok_or_else(|| "无法获取当前可执行文件路径".to_string())?;
        let exe_str = exe.to_string_lossy().to_string();
        let work_dir = exe
            .parent()
            .map(|p| p.to_string_lossy().to_string())
            .unwrap_or_default();

        let _ = set_auto_elevate_disabled(false);

        let ps_script = r#"
$ErrorActionPreference = 'Stop'
$taskName = $env:CW_TASK_NAME
$exePath  = $env:CW_TASK_EXE
$workDir  = $env:CW_TASK_DIR
$sid = ([Security.Principal.WindowsIdentity]::GetCurrent()).User.Value
$svc = New-Object -ComObject Schedule.Service
$svc.Connect()
$root = $svc.GetFolder('\')
$def = $svc.NewTask(0)
$def.RegistrationInfo.Author = 'CurrencyWarDesktop'
$def.RegistrationInfo.Description = 'Allow authorized user to launch CurrencyWarDesktop elevated without repeated UAC prompts'
$def.Principal.UserId = $sid
$def.Principal.LogonType = 3
$def.Principal.RunLevel = 1
$def.Settings.Enabled = $true
$def.Settings.AllowDemandStart = $true
$def.Settings.DisallowStartIfOnBatteries = $false
$def.Settings.StopIfGoingOnBatteries = $false
$def.Settings.ExecutionTimeLimit = 'PT0S'
$def.Settings.MultipleInstances = 0
$def.Settings.Priority = 4
$def.Settings.Hidden = $false
$action = $def.Actions.Create(0)
$action.Path = $exePath
$action.Arguments = '--from-task'
if ($workDir) { $action.WorkingDirectory = $workDir }
$registered = $root.RegisterTaskDefinition($taskName, $def, 6, $sid, $null, 3, $null)
$dacl = $registered.GetSecurityDescriptor(4)
$ace = "(A;;FRFX;;;$sid)"
if ($dacl -notlike "*$ace*" -and $dacl -notlike "*(A;;GRGX;;;$sid)*") {
    $registered.SetSecurityDescriptor($dacl + $ace, 0)
}
"#;

        let output = Command::new("powershell.exe")
            .args([
                "-NoProfile",
                "-NonInteractive",
                "-ExecutionPolicy",
                "Bypass",
                "-Command",
                ps_script,
            ])
            .env("CW_TASK_NAME", TASK_NAME)
            .env("CW_TASK_EXE", &exe_str)
            .env("CW_TASK_DIR", &work_dir)
            .creation_flags(CREATE_NO_WINDOW)
            .stdin(Stdio::null())
            .output()
            .map_err(|e| format!("调用 PowerShell 注册计划任务失败: {}", e))?;

        if output.status.success() {
            write_stamp(&exe);
            Ok(())
        } else {
            let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
            let stdout = String::from_utf8_lossy(&output.stdout).trim().to_string();
            let detail = if !stderr.is_empty() { stderr } else { stdout };
            log_elevation_note(&format!("register_auto_elevate_task_sync failed: {}", detail));
            Err(format!("注册自动管理员授权任务失败: {}", detail))
        }
    }

    /// 必须在管理员权限下调用：删除计划任务并写入禁用标记
    pub fn unregister_auto_elevate_task_sync() -> Result<(), String> {
        let _ = set_auto_elevate_disabled(true);
        clear_stamp();

        if !is_process_elevated() {
            return Err("需要管理员权限才能删除高权限计划任务".to_string());
        }

        let output = Command::new("schtasks")
            .args(["/Delete", "/TN", TASK_FULL_NAME, "/F"])
            .creation_flags(CREATE_NO_WINDOW)
            .stdin(Stdio::null())
            .output()
            .map_err(|e| format!("调用 schtasks 删除任务失败: {}", e))?;

        if output.status.success() {
            Ok(())
        } else {
            // 若任务本来就不存在，也视为成功清理
            if !is_task_configured_for_current_exe() && read_task_xml().is_none() {
                Ok(())
            } else {
                let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
                log_elevation_note(&format!("unregister_auto_elevate_task_sync failed: {}", stderr));
                Err(format!("删除自动管理员授权任务失败: {}", stderr))
            }
        }
    }

    /// 非管理员入口：触发已注册的高权限计划任务，并确认管理员实例成功拉起
    fn run_registered_elevated_task() -> bool {
        let output = match Command::new("schtasks")
            .args(["/Run", "/TN", TASK_FULL_NAME])
            .creation_flags(CREATE_NO_WINDOW)
            .stdin(Stdio::null())
            .output()
        {
            Ok(out) => out,
            Err(e) => {
                log_elevation_note(&format!("schtasks /Run spawn error: {}", e));
                return false;
            }
        };

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
            log_elevation_note(&format!("schtasks /Run failed: {}", stderr));
            return false;
        }

        // 等待管理员实例获取单实例互斥量（通常 < 200ms，最多等待 4s），确认启动确实成功
        let deadline = Instant::now() + Duration::from_millis(4000);
        while Instant::now() < deadline {
            if crate::single_instance::is_existing_instance_running() {
                return true;
            }
            thread::sleep(Duration::from_millis(50));
        }

        log_elevation_note("schtasks /Run returned 0 but elevated instance did not acquire mutex within 4s");
        false
    }

    /// 进程启动最早期调用：处理卸载参数、已有实例聚焦、首次 UAC 提权与后续免弹窗自动提权
    pub fn handle_startup_elevation(api_port: u16) -> StartupElevationOutcome {
        let args: Vec<String> = std::env::args().skip(1).collect();
        let has_arg = |flag: &str| args.iter().any(|a| a.eq_ignore_ascii_case(flag));

        // 1. 支持命令行静默卸载自动授权任务（如普通权限点击撤销时通过 UAC 触发）
        if has_arg(ARG_UNINSTALL_AUTO_ELEVATE) {
            if is_process_elevated() {
                let _ = unregister_auto_elevate_task_sync();
            } else {
                let _ = crate::single_instance::relaunch_current_exe_as_admin_with_args(Some(
                    ARG_UNINSTALL_AUTO_ELEVATE,
                ));
            }
            return StartupElevationOutcome::ExitParent;
        }

        // 2. 先检测是否已有实例运行：若已运行则直接置顶聚焦并退出，避免多余的 UAC 或计划任务触发
        if crate::single_instance::focus_if_already_running(api_port) {
            return StartupElevationOutcome::ExitParent;
        }

        // 3. 当前已是管理员：若未手动禁用且任务尚未同步到当前路径，则在后台自动注册/更新任务
        if is_process_elevated() {
            if is_auto_elevate_active_in_this_build() && !is_auto_elevate_disabled() {
                let force_sync = has_arg(ARG_FROM_UAC);
                let already_synced = canonical_current_exe()
                    .map(|exe| has_matching_stamp(&exe) && is_task_configured_for_current_exe())
                    .unwrap_or(false);
                if force_sync || !already_synced {
                    thread::spawn(|| {
                        let _ = register_auto_elevate_task_sync();
                    });
                }
            }
            return StartupElevationOutcome::Continue;
        }

        // 4. 当前为普通权限：防循环 / 开发模式 / 手动禁用保护
        if !is_auto_elevate_active_in_this_build()
            || std::env::var("CW_NO_AUTO_ELEVATE").as_deref() == Ok("1")
            || has_arg(ARG_FROM_TASK)
            || has_arg(ARG_FROM_UAC)
            || has_arg(ARG_NO_AUTO_ELEVATE)
            || is_auto_elevate_disabled()
        {
            return StartupElevationOutcome::Continue;
        }

        // 5. 后续启动快路径：若已存在匹配当前 exe 的最高权限计划任务，直接静默拉起管理员实例
        if is_task_configured_for_current_exe() && run_registered_elevated_task() {
            return StartupElevationOutcome::ExitParent;
        }

        // 6. 首次启动（或 exe 移动路径/任务被外部删除）：弹出标准 Windows UAC 请求一次授权
        if crate::single_instance::relaunch_current_exe_as_admin_with_args(Some(ARG_FROM_UAC))
            .is_ok()
        {
            return StartupElevationOutcome::ExitParent;
        }

        // 用户在 UAC 弹窗点击了“否”：优雅降级为普通权限打开界面（保留页面内“以管理员身份重启”入口）
        StartupElevationOutcome::Continue
    }

    pub fn get_status() -> AutoElevateStatus {
        let is_admin = is_process_elevated();
        let task_registered = is_task_configured_for_current_exe();
        let auto_elevate_enabled = !is_auto_elevate_disabled() && task_registered;
        AutoElevateStatus {
            is_admin,
            task_registered,
            auto_elevate_enabled,
        }
    }
}

#[cfg(not(target_os = "windows"))]
mod imp {
    use super::{AutoElevateStatus, StartupElevationOutcome};

    pub const ARG_FROM_UAC: &str = "--elevated-from-uac";
    pub const ARG_UNINSTALL_AUTO_ELEVATE: &str = "--uninstall-auto-elevate";

    pub fn is_process_elevated() -> bool {
        true
    }

    pub fn is_auto_elevate_disabled() -> bool {
        false
    }

    pub fn set_auto_elevate_disabled(_disabled: bool) -> Result<(), String> {
        Ok(())
    }

    pub fn register_auto_elevate_task_sync() -> Result<(), String> {
        Ok(())
    }

    pub fn unregister_auto_elevate_task_sync() -> Result<(), String> {
        Ok(())
    }

    pub fn handle_startup_elevation(_api_port: u16) -> StartupElevationOutcome {
        StartupElevationOutcome::Continue
    }

    pub fn get_status() -> AutoElevateStatus {
        AutoElevateStatus {
            is_admin: true,
            task_registered: false,
            auto_elevate_enabled: false,
        }
    }
}

pub use imp::{
    get_status, handle_startup_elevation, is_process_elevated, register_auto_elevate_task_sync,
    set_auto_elevate_disabled, unregister_auto_elevate_task_sync, ARG_FROM_UAC,
    ARG_UNINSTALL_AUTO_ELEVATE,
};

#[cfg(all(test, target_os = "windows"))]
mod tests {
    use super::imp::{extract_xml_tag, task_xml_matches_exe};
    use std::path::Path;

    #[test]
    fn xml_matching_validates_run_level_enabled_and_exe_path() {
        let sample = r#"<?xml version="1.0" encoding="UTF-16"?>
<Task version="1.2">
  <Principals>
    <Principal id="Author">
      <UserId>S-1-5-21-1-2-3-1001</UserId>
      <LogonType>InteractiveToken</LogonType>
      <RunLevel>HighestAvailable</RunLevel>
    </Principal>
  </Principals>
  <Settings>
    <Enabled>true</Enabled>
  </Settings>
  <Actions>
    <Exec>
      <Command>"A:\StarRailAutoChess\currency-war-desktop.exe"</Command>
      <Arguments>--from-task</Arguments>
    </Exec>
  </Actions>
</Task>"#;

        assert_eq!(
            extract_xml_tag(sample, "RunLevel").as_deref(),
            Some("HighestAvailable")
        );
        assert!(task_xml_matches_exe(
            sample,
            Path::new(r"a:\starrailautochess\currency-war-desktop.exe")
        ));
        assert!(!task_xml_matches_exe(
            sample,
            Path::new(r"D:\Other\currency-war-desktop.exe")
        ));

        let disabled = sample.replace("<Enabled>true</Enabled>", "<Enabled>false</Enabled>");
        assert!(!task_xml_matches_exe(
            &disabled,
            Path::new(r"A:\StarRailAutoChess\currency-war-desktop.exe")
        ));

        let least_priv = sample.replace("HighestAvailable", "LeastPrivilege");
        assert!(!task_xml_matches_exe(
            &least_priv,
            Path::new(r"A:\StarRailAutoChess\currency-war-desktop.exe")
        ));
    }
}
