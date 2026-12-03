mod backend;
mod elevation;
mod single_instance;
mod win_tracker;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use tauri::{AppHandle, Emitter, Manager, PhysicalPosition, PhysicalSize, RunEvent, WindowEvent};
use tauri_plugin_global_shortcut::{Code, GlobalShortcutExt, Modifiers, Shortcut, ShortcutState};

use backend::BackendSupervisor;
use single_instance::SingleInstanceGuard;

struct HudControlState {
    user_enabled: Arc<AtomicBool>,
}

struct ExitInProgress(AtomicBool);

/// 彻底关闭所有窗口（含隐藏悬浮窗）、清理后台 Python 进程树并立即退出主进程，不留任何最小化/托盘残留
fn perform_clean_exit(app: &AppHandle, abort_engine: bool) {
    if let Some(flag) = app.try_state::<ExitInProgress>() {
        if flag.0.swap(true, Ordering::SeqCst) {
            return;
        }
    }
    if let Some(hud) = app.get_webview_window("hud") {
        let _ = hud.hide();
        let _ = hud.destroy();
    }
    if let Some(sup) = app.try_state::<BackendSupervisor>() {
        sup.shutdown(abort_engine);
    }
    if let Some(guard) = app.try_state::<SingleInstanceGuard>() {
        guard.release();
    }
    app.exit(0);
}

#[tauri::command]
fn exit_app(app: AppHandle) {
    perform_clean_exit(&app, false);
}

#[tauri::command]
fn relaunch_as_admin(app: AppHandle) -> Result<(), String> {
    let _ = elevation::set_auto_elevate_disabled(false);
    // 1. 先停掉当前普通权限后端并释放单实例锁，确保新拉起的管理员实例能独占端口并拉起管理员级后端
    if let Some(sup) = app.try_state::<BackendSupervisor>() {
        sup.shutdown(false);
    }
    if let Some(guard) = app.try_state::<SingleInstanceGuard>() {
        guard.release();
    }

    // 2. 通过 Windows 原生 ShellExecuteW("runas") 提权启动当前 exe（无需 .bat 脚本）
    match single_instance::relaunch_current_exe_as_admin() {
        Ok(()) => {
            if let Some(hud) = app.get_webview_window("hud") {
                let _ = hud.destroy();
            }
            app.exit(0);
            Ok(())
        }
        Err(msg) => {
            // 用户在 UAC 中点了取消：恢复单实例锁与当前后端以便继续正常查看界面
            if let Some(guard) = app.try_state::<SingleInstanceGuard>() {
                let _ = guard.reacquire();
            }
            if let Some(sup) = app.try_state::<BackendSupervisor>() {
                sup.resume_after_cancelled_relaunch();
            }
            Err(msg)
        }
    }
}

#[tauri::command]
async fn get_auto_elevate_status() -> elevation::AutoElevateStatus {
    tauri::async_runtime::spawn_blocking(elevation::get_status)
        .await
        .unwrap_or(elevation::AutoElevateStatus {
            is_admin: elevation::is_process_elevated(),
            task_registered: false,
            auto_elevate_enabled: false,
        })
}

#[tauri::command]
async fn set_auto_elevate_enabled(
    app: AppHandle,
    enabled: bool,
) -> Result<elevation::AutoElevateStatus, String> {
    if enabled {
        elevation::set_auto_elevate_disabled(false)?;
        if elevation::is_process_elevated() {
            tauri::async_runtime::spawn_blocking(elevation::register_auto_elevate_task_sync)
                .await
                .map_err(|e| format!("注册任务调度异常: {}", e))??;
            return Ok(
                tauri::async_runtime::spawn_blocking(elevation::get_status)
                    .await
                    .unwrap_or(elevation::AutoElevateStatus {
                        is_admin: true,
                        task_registered: true,
                        auto_elevate_enabled: true,
                    }),
            );
        }
        relaunch_as_admin(app)?;
        return Ok(elevation::get_status());
    }

    if elevation::is_process_elevated() {
        tauri::async_runtime::spawn_blocking(elevation::unregister_auto_elevate_task_sync)
            .await
            .map_err(|e| format!("卸载任务调度异常: {}", e))??;
    } else {
        elevation::set_auto_elevate_disabled(true)?;
        if elevation::get_status().task_registered {
            let _ = single_instance::relaunch_current_exe_as_admin_with_args(Some(
                elevation::ARG_UNINSTALL_AUTO_ELEVATE,
            ));
        }
    }

    Ok(
        tauri::async_runtime::spawn_blocking(elevation::get_status)
            .await
            .unwrap_or(elevation::AutoElevateStatus {
                is_admin: elevation::is_process_elevated(),
                task_registered: false,
                auto_elevate_enabled: false,
            }),
    )
}

#[tauri::command]
fn set_hud_visible(app: AppHandle, visible: bool) -> Result<bool, String> {
    if let Some(state) = app.try_state::<HudControlState>() {
        state.user_enabled.store(visible, Ordering::Relaxed);
    }
    let win = app
        .get_webview_window("hud")
        .ok_or_else(|| "未找到悬浮窗实例".to_string())?;
    let _ = win.set_ignore_cursor_events(true);
    if !visible {
        win.hide().map_err(|e| e.to_string())?;
    }
    Ok(visible)
}

#[tauri::command]
fn toggle_hud_window(app: AppHandle) -> Result<bool, String> {
    let next = if let Some(state) = app.try_state::<HudControlState>() {
        !state.user_enabled.load(Ordering::Relaxed)
    } else if let Some(win) = app.get_webview_window("hud") {
        !win.is_visible().unwrap_or(false)
    } else {
        false
    };
    set_hud_visible(app, next)
}

#[tauri::command]
fn sync_hud_geometry(
    app: AppHandle,
    x: i32,
    y: i32,
    width: u32,
    height: u32,
) -> Result<(), String> {
    let win = app
        .get_webview_window("hud")
        .ok_or_else(|| "未找到悬浮窗实例".to_string())?;
    win.set_size(PhysicalSize::new(width.max(300), height.max(200)))
        .map_err(|e| e.to_string())?;
    win.set_position(PhysicalPosition::new(x, y))
        .map_err(|e| e.to_string())?;
    let _ = win.set_ignore_cursor_events(true);
    Ok(())
}

#[tauri::command]
fn check_backend_health(app: AppHandle) -> bool {
    let port = app
        .try_state::<BackendSupervisor>()
        .map(|s| s.port())
        .unwrap_or(18765);
    backend::is_api_healthy(port)
}

#[tauri::command]
async fn proxy_api_request(
    app: AppHandle,
    method: String,
    path: String,
    body: Option<String>,
    timeout_ms: Option<u64>,
) -> Result<backend::RawHttpResponse, String> {
    let port = app
        .try_state::<BackendSupervisor>()
        .map(|s| s.port())
        .unwrap_or(18765);
    let timeout = timeout_ms.unwrap_or(8000);
    tauri::async_runtime::spawn_blocking(move || {
        backend::raw_http_request(port, &method, &path, body.as_deref(), timeout)
    })
    .await
    .map_err(|e| format!("本地请求调度失败: {}", e))?
}

fn register_global_hotkeys(app: &AppHandle) {
    let shortcuts = [
        (Shortcut::new(None, Code::F7), "hotkey://toggle-run"),
        (Shortcut::new(None, Code::F8), "hotkey://capture"),
        (Shortcut::new(None, Code::F9), "hotkey://toggle-hud"),
        (
            Shortcut::new(Some(Modifiers::SHIFT), Code::Escape),
            "hotkey://emergency-abort",
        ),
    ];

    for (shortcut, event_name) in shortcuts {
        let evt = event_name.to_string();
        let _ = app
            .global_shortcut()
            .on_shortcut(shortcut, move |app_handle, _sc, event| {
                if event.state() == ShortcutState::Pressed {
                    let _ = app_handle.emit(&evt, ());
                }
            });
    }
}

pub fn run() {
    // 强制 WebView2 绕过本机系统代理（如 Clash 127.0.0.1:7890 的 <local> 不排除 127.0.0.1 缺陷）并放行本地私有网络请求
    std::env::set_var(
        "WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS",
        "--no-proxy-server --disable-features=BlockInsecurePrivateNetworkRequests,PrivateNetworkAccessSendPreflights,PrivateNetworkAccessRespectPreflightResults",
    );
    std::env::set_var("NO_PROXY", "127.0.0.1,localhost");
    std::env::set_var("no_proxy", "127.0.0.1,localhost");

    let port: u16 = std::env::var("CW_API_PORT")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(18765);

    // 0. 首次启动 UAC 授权 + 后续免弹窗自动管理员拉起（先检查已有实例，防止多余提权）
    if matches!(
        elevation::handle_startup_elevation(port),
        elevation::StartupElevationOutcome::ExitParent
    ) {
        return;
    }

    // 1. 严格单实例保护：若已有实例运行，自动唤起旧窗口并立即退出，杜绝重复打开
    let instance_guard = match single_instance::acquire_or_focus_existing(port) {
        Some(g) => g,
        None => return,
    };

    // 2. 启动并同步等待 Python 后端健康就绪（自带崩溃看门狗、日志落盘与进程树清理）
    let backend_supervisor = BackendSupervisor::start(port);
    let hud_enabled = Arc::new(AtomicBool::new(true));
    let hud_enabled_tracker = hud_enabled.clone();

    let app = tauri::Builder::default()
        .plugin(tauri_plugin_global_shortcut::Builder::new().build())
        .manage(instance_guard)
        .manage(backend_supervisor)
        .manage(ExitInProgress(AtomicBool::new(false)))
        .manage(HudControlState {
            user_enabled: hud_enabled,
        })
        .invoke_handler(tauri::generate_handler![
            exit_app,
            relaunch_as_admin,
            get_auto_elevate_status,
            set_auto_elevate_enabled,
            set_hud_visible,
            toggle_hud_window,
            sync_hud_geometry,
            check_backend_health,
            proxy_api_request
        ])
        .on_window_event(|window, event| {
            // 关闭主窗口时（点 × / Alt+F4 / 任务栏关闭）立即连同隐藏悬浮窗和后端进程树一并彻底退出
            if window.label() == "main" {
                if let WindowEvent::CloseRequested { api, .. } = event {
                    api.prevent_close();
                    perform_clean_exit(window.app_handle(), false);
                }
            }
        })
        .setup(move |app| {
            if let Some(hud) = app.get_webview_window("hud") {
                let _ = hud.set_ignore_cursor_events(true);
            }
            register_global_hotkeys(app.handle());
            win_tracker::spawn_game_window_tracker(app.handle().clone(), hud_enabled_tracker);
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("构建 Tauri 应用失败");

    app.run(move |app_handle, event| {
        if let RunEvent::Exit = event {
            if let Some(sup) = app_handle.try_state::<BackendSupervisor>() {
                sup.shutdown(false);
            }
            if let Some(guard) = app_handle.try_state::<SingleInstanceGuard>() {
                guard.release();
            }
        }
    });
}
