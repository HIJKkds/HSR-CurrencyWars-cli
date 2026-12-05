//! lib.rs - Tauri 组装、命令入口、全局快捷键与单实例/提权启动流程
mod backend;
mod elevation;
mod single_instance;
mod win_tracker;
use std::collections::HashMap;
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use serde::{Deserialize, Serialize};
use tauri::{AppHandle, Emitter, Manager, RunEvent, WindowEvent};
use tauri_plugin_global_shortcut::{GlobalShortcutExt, Shortcut, ShortcutState};
use backend::{BackendStatePayload, BackendStateSink, BackendSupervisor};
use single_instance::SingleInstanceGuard;
use win_tracker::{GamePresence, GamePresenceState};
struct HudControlState { user_enabled: Arc<AtomicBool> }
struct ExitInProgress(AtomicBool);
/// set_hud_visible 返回体：真实可见状态 + 可读原因
#[derive(Debug, Clone, Serialize)]
pub struct HudVisibility { pub visible: bool, pub reason: String }
/// 单个全局快捷键的注册结果
#[derive(Debug, Clone, Serialize)]
pub struct HotkeyStatus {
    pub action: String, pub accelerator: String, pub registered: bool,
    #[serde(skip_serializing_if = "Option::is_none")] pub error: Option<String>,
}
#[derive(Debug, Clone, Deserialize)]
pub struct HotkeyInput { pub action: String, pub accelerator: String }
/// 兼容 Record<string,string> 与 [{action,accelerator}] 两种入参
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum HotkeyUpdate { Map(HashMap<String, String>), List(Vec<HotkeyInput>) }
impl HotkeyUpdate {
    fn into_inputs(self) -> Vec<HotkeyInput> {
        match self {
            HotkeyUpdate::List(list) => list,
            HotkeyUpdate::Map(map) => {
                let mut items: Vec<HotkeyInput> = map.into_iter().map(|(action, accelerator)| HotkeyInput { action, accelerator }).collect();
                items.sort_by(|a, b| a.action.cmp(&b.action));
                items
            }
        }
    }
}
#[derive(Debug, Clone)]
struct HotkeySpec { action: String, accelerator: String, event: String }
/// 全局快捷键当前注册状态
struct HotkeyRegistryState(Mutex<Vec<HotkeyStatus>>);
/// 默认快捷键（动作, 按键, 前端事件）
const DEFAULT_HOTKEYS: [(&str, &str, &str); 4] = [
    ("toggle_run", "F7", "hotkey://toggle-run"),
    ("capture", "F8", "hotkey://capture"),
    ("toggle_hud", "F9", "hotkey://toggle-hud"),
    ("emergency_abort", "Shift+Escape", "hotkey://emergency-abort"),
];
fn default_hotkey_specs() -> Vec<HotkeySpec> {
    DEFAULT_HOTKEYS.iter().map(|(a, k, e)| HotkeySpec { action: (*a).into(), accelerator: (*k).into(), event: (*e).into() }).collect()
}
/// 动作名 -> 前端事件名（下划线与连字符等价）
fn event_for_action(action: &str) -> Option<&'static str> {
    match action.replace('-', "_").as_str() {
        "toggle_run" => Some("hotkey://toggle-run"),
        "capture" => Some("hotkey://capture"),
        "toggle_hud" => Some("hotkey://toggle-hud"),
        "emergency_abort" => Some("hotkey://emergency-abort"),
        _ => None,
    }
}
/// 逐项注销旧快捷键 + 逐项注册新快捷键，返回真实结果
fn apply_hotkeys(app: &AppHandle, specs: Vec<HotkeySpec>) -> Vec<HotkeyStatus> {
    if let Some(state) = app.try_state::<HotkeyRegistryState>() {
        let previous: Vec<HotkeyStatus> = state.0.lock().map(|g| g.clone()).unwrap_or_default();
        for item in previous.iter().filter(|s| s.registered) {
            if let Ok(sc) = Shortcut::from_str(&item.accelerator) {
                if let Err(err) = app.global_shortcut().unregister(sc) { eprintln!("[CurrencyWarDesktop] 注销旧快捷键失败 {} ({}) : {}", item.action, item.accelerator, err); }
            }
        }
    }
    let statuses: Vec<HotkeyStatus> = specs.into_iter().map(|spec| {
        let mut status = HotkeyStatus { action: spec.action, accelerator: spec.accelerator, registered: false, error: None };
        match Shortcut::from_str(&status.accelerator) {
            Ok(sc) => {
                let event = spec.event;
                let result = app.global_shortcut().on_shortcut(sc, move |app_handle, _sc, ev| { if ev.state() == ShortcutState::Pressed { let _ = app_handle.emit(&event, ()); } });
                match result {
                    Ok(()) if app.global_shortcut().is_registered(sc) => status.registered = true,
                    Ok(()) => status.error = Some("注册调用成功但系统未回读为已注册".to_string()),
                    Err(err) => status.error = Some(format!("注册全局快捷键失败: {err}")),
                }
            }
            Err(err) => status.error = Some(format!("快捷键格式无效: {err}")),
        }
        if let Some(error) = &status.error { eprintln!("[CurrencyWarDesktop] 全局快捷键不可用 {} ({}): {}", status.action, status.accelerator, error); }
        status
    }).collect();
    if let Some(state) = app.try_state::<HotkeyRegistryState>() { if let Ok(mut guard) = state.0.lock() { *guard = statuses.clone(); } }
    statuses
}
fn register_global_hotkeys(app: &AppHandle) -> Vec<HotkeyStatus> { apply_hotkeys(app, default_hotkey_specs()) }
/// 关闭所有窗口、清理后端进程树并立即退出，不留托盘/最小化残留
fn perform_clean_exit(app: &AppHandle, abort_engine: bool) {
    if let Some(flag) = app.try_state::<ExitInProgress>() { if flag.0.swap(true, Ordering::SeqCst) { return; } }
    if let Some(hud) = app.get_webview_window("hud") { let _ = hud.hide(); let _ = hud.destroy(); }
    if let Some(sup) = app.try_state::<BackendSupervisor>() { sup.shutdown(abort_engine); }
    if let Some(guard) = app.try_state::<SingleInstanceGuard>() { guard.release(); }
    app.exit(0);
}
#[tauri::command]
fn exit_app(app: AppHandle) { perform_clean_exit(&app, false); }
fn relaunch_as_admin_sync(app: &AppHandle) -> Result<(), String> {
    let _ = elevation::set_auto_elevate_disabled(false);
    // 若当前进程已是管理员但后端权限异常，直接就地重启托管后端即可，无需重复弹 UAC
    if elevation::is_process_elevated() {
        if let Some(sup) = app.try_state::<BackendSupervisor>() {
            sup.shutdown(false);
            sup.resume_after_cancelled_relaunch();
        }
        return Ok(());
    }
    // 原子门闩：与 perform_clean_exit / RunEvent::Exit 共用，保证后端只被关闭一次
    let gate = app.try_state::<ExitInProgress>();
    if let Some(flag) = &gate { if flag.0.swap(true, Ordering::SeqCst) { return Ok(()); } }
    if let Some(sup) = app.try_state::<BackendSupervisor>() { sup.shutdown(false); }
    if let Some(guard) = app.try_state::<SingleInstanceGuard>() { guard.release(); }
    let launched = if elevation::is_registered_task_trusted() && elevation::run_registered_elevated_task() {
        Ok(())
    } else {
        single_instance::relaunch_current_exe_as_admin()
    };
    match launched {
        Ok(()) => {
            if let Some(hud) = app.get_webview_window("hud") { let _ = hud.destroy(); }
            app.exit(0);
            Ok(())
        }
        Err(msg) => {
            // 用户取消 UAC：撤销门闩，恢复单实例锁与后端
            if let Some(flag) = &gate { flag.0.store(false, Ordering::SeqCst); }
            if let Some(guard) = app.try_state::<SingleInstanceGuard>() { let _ = guard.reacquire(); }
            if let Some(sup) = app.try_state::<BackendSupervisor>() { sup.resume_after_cancelled_relaunch(); }
            Err(msg)
        }
    }
}
#[tauri::command]
async fn relaunch_as_admin(app: AppHandle) -> Result<(), String> {
    tauri::async_runtime::spawn_blocking(move || relaunch_as_admin_sync(&app))
        .await
        .map_err(|e| format!("提权重启调度异常: {e}"))?
}
async fn current_elevation_status() -> elevation::AutoElevateStatus {
    tauri::async_runtime::spawn_blocking(elevation::get_status).await.unwrap_or_else(|_| elevation::AutoElevateStatus::fallback(elevation::is_process_elevated()))
}
#[tauri::command]
async fn get_auto_elevate_status() -> elevation::AutoElevateStatus { current_elevation_status().await }
#[tauri::command]
async fn set_auto_elevate_enabled(app: AppHandle, enabled: bool) -> Result<elevation::AutoElevateStatus, String> {
    if enabled {
        tauri::async_runtime::spawn_blocking(|| elevation::set_auto_elevate_disabled(false))
            .await
            .map_err(|e| format!("写入提权标记异常: {e}"))??;
        if elevation::is_process_elevated() {
            tauri::async_runtime::spawn_blocking(elevation::register_auto_elevate_task_sync)
                .await
                .map_err(|e| format!("注册任务调度异常: {e}"))??;
        } else {
            tauri::async_runtime::spawn_blocking(move || relaunch_as_admin_sync(&app))
                .await
                .map_err(|e| format!("提权重启调度异常: {e}"))??;
        }
        return Ok(current_elevation_status().await);
    }
    if elevation::is_process_elevated() {
        tauri::async_runtime::spawn_blocking(elevation::unregister_auto_elevate_task_sync)
            .await
            .map_err(|e| format!("卸载任务调度异常: {e}"))??;
    } else {
        tauri::async_runtime::spawn_blocking(|| elevation::set_auto_elevate_disabled(true))
            .await
            .map_err(|e| format!("写入提权标记异常: {e}"))??;
        if current_elevation_status().await.task_registered {
            // 普通权限撤销：UAC 拉起一次性静默卸载子进程，父进程保持存活
            tauri::async_runtime::spawn_blocking(|| elevation::uninstall_auto_elevate_task_once(15_000))
                .await
                .map_err(|e| format!("卸载任务调度异常: {e}"))??;
        }
    }
    Ok(current_elevation_status().await)
}
/// 悬浮窗显示/隐藏：先校验前置条件再 show()，回传真实可见状态与原因
fn set_hud_visible_impl(app: &AppHandle, visible: bool) -> Result<HudVisibility, String> {
    if let Some(state) = app.try_state::<HudControlState>() { state.user_enabled.store(visible, Ordering::Relaxed); }
    let Some(win) = app.get_webview_window("hud") else {
        return Ok(HudVisibility { visible: false, reason: "未找到悬浮窗实例（HUD 窗口尚未创建）".to_string() });
    };
    if !visible {
        win.hide().map_err(|e| format!("隐藏悬浮窗失败: {e}"))?;
        let _ = app.emit("hud://visibility", false);
        return Ok(HudVisibility { visible: false, reason: "已按用户请求隐藏悬浮窗".to_string() });
    }
    // 前置条件：游戏必须真的在运行，否则 show() 后也会被追踪线程立刻隐藏
    let blocked = match app.try_state::<GamePresenceState>().map(|s| s.get()).unwrap_or(GamePresence::Absent) {
        GamePresence::Running => None,
        GamePresence::Absent => Some("未检测到《崩坏：星穹铁道》游戏窗口；已记录开启意图，游戏启动后悬浮窗会自动显示"),
        GamePresence::Minimized => Some("游戏窗口当前处于最小化状态；恢复窗口后悬浮窗会自动显示"),
    };
    if let Some(reason) = blocked { return Ok(HudVisibility { visible: false, reason: reason.to_string() }); }
    let _ = win.set_ignore_cursor_events(true);
    win.show().map_err(|e| format!("显示悬浮窗失败: {e}"))?;
    let actually_visible = win.is_visible().unwrap_or(false);
    let _ = app.emit("hud://visibility", actually_visible);
    Ok(HudVisibility {
        visible: actually_visible,
        reason: if actually_visible { "悬浮窗已显示".to_string() } else { "已调用 show() 但窗口仍不可见（可能被系统或窗口管理器隐藏）".to_string() },
    })
}
#[tauri::command]
fn set_hud_visible(app: AppHandle, visible: bool) -> Result<HudVisibility, String> { set_hud_visible_impl(&app, visible) }
#[tauri::command]
fn toggle_hud_window(app: AppHandle) -> Result<bool, String> {
    let next = if let Some(state) = app.try_state::<HudControlState>() {
        !state.user_enabled.load(Ordering::Relaxed)
    } else if let Some(win) = app.get_webview_window("hud") {
        !win.is_visible().unwrap_or(false)
    } else {
        false
    };
    Ok(set_hud_visible_impl(&app, next)?.visible)
}
#[tauri::command]
fn check_backend_health(app: AppHandle) -> bool { backend::is_api_healthy(app.try_state::<BackendSupervisor>().map(|s| s.port()).unwrap_or(18765)) }
#[tauri::command]
fn get_backend_state(app: AppHandle) -> BackendStatePayload {
    app.try_state::<BackendSupervisor>()
        .map(|s| s.current_state())
        .unwrap_or_else(BackendStatePayload::starting)
}
#[tauri::command]
fn get_api_token(app: AppHandle) -> Option<String> {
    let port = app.try_state::<BackendSupervisor>().map(|s| s.port()).unwrap_or(18765);
    backend::read_unified_api_token_for_port(port).or_else(|| {
        app.try_state::<BackendSupervisor>()
            .map(|s| s.api_token())
            .filter(|t| !t.is_empty())
    })
}
#[tauri::command]
async fn proxy_api_request(app: AppHandle, method: String, path: String, body: Option<String>, timeout_ms: Option<u64>) -> Result<backend::RawHttpResponse, String> {
    let port = app.try_state::<BackendSupervisor>().map(|s| s.port()).unwrap_or(18765);
    let token = get_api_token(app);
    let timeout = timeout_ms.unwrap_or(8000);
    tauri::async_runtime::spawn_blocking(move || backend::raw_http_request_with_token(port, &method, &path, body.as_deref(), timeout, token.as_deref())).await.map_err(|e| format!("本地请求调度失败: {e}"))?
}
/// 只允许 http(s) 链接，杜绝通过外部打开命令执行任意本地程序
pub(crate) fn ensure_safe_external_url(url: &str) -> Result<String, String> {
    let trimmed = url.trim();
    if trimmed.is_empty() { return Err("链接为空".to_string()); }
    let lowered = trimmed.to_ascii_lowercase();
    if lowered.starts_with("http://") || lowered.starts_with("https://") { Ok(trimmed.to_string()) } else { Err("仅允许以 http:// 或 https:// 开头的链接".to_string()) }
}
/// 用系统默认浏览器打开链接（WebView2 内 window.open 常被拦截）
#[tauri::command]
fn open_external_url(url: String) -> Result<(), String> { single_instance::open_url(&ensure_safe_external_url(&url)?) }
/// 返回当前全局快捷键的真实注册状态
#[tauri::command]
fn get_hotkey_statuses(app: AppHandle) -> Vec<HotkeyStatus> {
    app.try_state::<HotkeyRegistryState>().and_then(|state| state.0.lock().ok().map(|guard| guard.clone())).unwrap_or_default()
}
/// 更新全局快捷键（逐项返回成功/失败）
#[tauri::command]
fn update_hotkeys(app: AppHandle, hotkeys: HotkeyUpdate) -> Vec<HotkeyStatus> {
    let mut specs: Vec<HotkeySpec> = Vec::new();
    let mut invalid: Vec<HotkeyStatus> = Vec::new();
    for item in hotkeys.into_inputs() {
        match event_for_action(&item.action) {
            Some(event) => specs.push(HotkeySpec { action: item.action, accelerator: item.accelerator, event: event.to_string() }),
            None => invalid.push(HotkeyStatus { action: item.action, accelerator: item.accelerator, registered: false, error: Some("未知的快捷键动作".to_string()) }),
        }
    }
    let mut statuses = apply_hotkeys(&app, specs);
    statuses.extend(invalid);
    statuses
}
pub fn run() {
    // 强制 WebView2 绕过系统代理并放行本地私有网络请求
    std::env::set_var("WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS", "--no-proxy-server --disable-features=BlockInsecurePrivateNetworkRequests,PrivateNetworkAccessSendPreflights,PrivateNetworkAccessRespectPreflightResults");
    std::env::set_var("NO_PROXY", "127.0.0.1,localhost");
    std::env::set_var("no_proxy", "127.0.0.1,localhost");
    let port: u16 = std::env::var("CW_API_PORT").ok().and_then(|s| s.parse().ok()).unwrap_or(18765);
    // 0. 首次 UAC 授权 / 后续免弹窗自动管理员拉起（先检查已有实例，防止多余提权）
    if matches!(elevation::handle_startup_elevation(port), elevation::StartupElevationOutcome::ExitParent) { return; }
    // 1. 严格单实例：已有实例时唤起旧窗口并立即退出
    let Some(instance_guard) = single_instance::acquire_or_focus_existing(port) else { return; };
    let hud_enabled = Arc::new(AtomicBool::new(true));
    let hud_enabled_tracker = hud_enabled.clone();
    let presence = GamePresenceState::new();
    let presence_tracker = presence.clone();
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_global_shortcut::Builder::new().build())
        .manage(instance_guard)
        .manage(ExitInProgress(AtomicBool::new(false)))
        .manage(HudControlState { user_enabled: hud_enabled })
        .manage(presence)
        .manage(HotkeyRegistryState(Mutex::new(Vec::new())))
        .invoke_handler(tauri::generate_handler![
            exit_app, relaunch_as_admin, get_auto_elevate_status, set_auto_elevate_enabled, set_hud_visible,
            toggle_hud_window, check_backend_health, get_backend_state, get_api_token, proxy_api_request, get_hotkey_statuses, update_hotkeys, open_external_url
        ])
        .on_window_event(|window, event| {
            // 关闭主窗口时连同隐藏悬浮窗与后端进程树一并彻底退出
            if window.label() == "main" {
                if let WindowEvent::CloseRequested { api, .. } = event { api.prevent_close(); perform_clean_exit(window.app_handle(), false); }
            }
        })
        .setup(move |app| {
            // 窗口已由 tauri.conf.json 创建；后端异步拉起，绝不阻塞首帧
            let handle = app.handle().clone();
            let sink: BackendStateSink = Arc::new(move |payload: BackendStatePayload| { let _ = handle.emit(backend::BACKEND_STATE_TOPIC, payload); });
            let supervisor = BackendSupervisor::new(port, Some(sink));
            supervisor.spawn_bootstrap();
            app.manage(supervisor);
            if let Some(hud) = app.get_webview_window("hud") { let _ = hud.set_ignore_cursor_events(true); win_tracker::apply_exclude_from_capture(&hud); }
            for status in register_global_hotkeys(app.handle()).iter().filter(|s| !s.registered) {
                eprintln!("[CurrencyWarDesktop] 启动时全局快捷键注册失败 {} ({}) : {:?}", status.action, status.accelerator, status.error);
            }
            win_tracker::spawn_game_window_tracker(app.handle().clone(), hud_enabled_tracker, presence_tracker);
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("构建 Tauri 应用失败");
    app.run(move |app_handle, event| {
        if let RunEvent::Exit = event {
            // 已由 perform_clean_exit / relaunch_as_admin 清理时绝不再关闭后端
            let already_cleaned = app_handle.try_state::<ExitInProgress>().map(|flag| flag.0.swap(true, Ordering::SeqCst)).unwrap_or(false);
            if already_cleaned { return; }
            if let Some(sup) = app_handle.try_state::<BackendSupervisor>() { sup.shutdown(false); }
            if let Some(guard) = app_handle.try_state::<SingleInstanceGuard>() { guard.release(); }
        }
    });
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn hotkeys_and_urls_are_validated() {
        for spec in default_hotkey_specs() { assert!(Shortcut::from_str(&spec.accelerator).is_ok()); assert_eq!(event_for_action(&spec.action), Some(spec.event.as_str())); }
        assert_eq!(event_for_action("toggle-run"), Some("hotkey://toggle-run"));
        assert!(ensure_safe_external_url("file:///C:/Windows/System32/cmd.exe").is_err());
    }
}
