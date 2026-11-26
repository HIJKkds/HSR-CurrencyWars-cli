use std::net::TcpStream;
use std::path::PathBuf;
use std::process::{Child, Command};
use std::sync::Mutex;
use std::time::Duration;

use tauri::menu::{Menu, MenuItem};
use tauri::tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};
use tauri::{AppHandle, Emitter, Manager, PhysicalPosition, PhysicalSize, RunEvent};
use tauri_plugin_global_shortcut::{Code, GlobalShortcutExt, Modifiers, Shortcut, ShortcutState};

struct BackendGuard(Mutex<Option<Child>>);

impl BackendGuard {
    fn kill(&self) {
        if let Ok(mut guard) = self.0.lock() {
            if let Some(mut child) = guard.take() {
                let _ = child.kill();
                let _ = child.wait();
            }
        }
    }
}

fn is_api_alive(port: u16) -> bool {
    TcpStream::connect_timeout(
        &format!("127.0.0.1:{}", port).parse().unwrap(),
        Duration::from_millis(250),
    )
    .is_ok()
}

fn resolve_working_root() -> Option<PathBuf> {
    if let Ok(env_dir) = std::env::var("CW_WORKING_DIR") {
        let p = PathBuf::from(env_dir);
        if p.join("api_server.py").exists() {
            return Some(p);
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        for cand in [cwd.clone(), cwd.join(".."), cwd.join("../..")] {
            if cand.join("api_server.py").exists() {
                return cand.canonicalize().ok().or(Some(cand));
            }
        }
    }
    for fallback in [
        PathBuf::from(r"A:\StarRailAutoChess\working"),
        PathBuf::from(r"A:\working"),
    ] {
        if fallback.join("api_server.py").exists() {
            return Some(fallback);
        }
    }
    None
}

fn spawn_python_backend(port: u16) -> Option<Child> {
    if is_api_alive(port) {
        return None;
    }
    let root = resolve_working_root()?;
    let venv_python = root
        .parent()
        .map(|p| p.join("YOLO").join(".venv").join("Scripts").join("python.exe"))
        .filter(|p| p.exists());

    let mut cmd = match venv_python {
        Some(py) => Command::new(py),
        None => Command::new("python"),
    };
    cmd.current_dir(&root)
        .arg(root.join("api_server.py"))
        .arg("--port")
        .arg(port.to_string());

    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    cmd.spawn().ok()
}

#[tauri::command]
fn set_hud_visible(app: AppHandle, visible: bool) -> Result<bool, String> {
    let win = app
        .get_webview_window("hud")
        .ok_or_else(|| "未找到悬浮窗实例".to_string())?;
    let _ = win.set_ignore_cursor_events(true);
    if visible {
        win.show().map_err(|e| e.to_string())?;
    } else {
        win.hide().map_err(|e| e.to_string())?;
    }
    Ok(visible)
}

#[tauri::command]
fn toggle_hud_window(app: AppHandle) -> Result<bool, String> {
    let win = app
        .get_webview_window("hud")
        .ok_or_else(|| "未找到悬浮窗实例".to_string())?;
    let next = !win.is_visible().unwrap_or(false);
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
    win.set_position(PhysicalPosition::new(x, y))
        .map_err(|e| e.to_string())?;
    win.set_size(PhysicalSize::new(width.max(640), height.max(360)))
        .map_err(|e| e.to_string())?;
    let _ = win.set_ignore_cursor_events(true);
    Ok(())
}

fn setup_tray(app: &AppHandle) -> tauri::Result<()> {
    let show_item = MenuItem::with_id(app, "show_main", "打开主界面", true, None::<&str>)?;
    let hud_item = MenuItem::with_id(app, "toggle_hud", "显示 / 隐藏悬浮窗", true, None::<&str>)?;
    let quit_item = MenuItem::with_id(app, "quit", "退出程序", true, None::<&str>)?;
    let menu = Menu::with_items(app, &[&show_item, &hud_item, &quit_item])?;

    let mut builder = TrayIconBuilder::new()
        .menu(&menu)
        .tooltip("货币战争")
        .on_menu_event(|app, event| match event.id.as_ref() {
            "show_main" => {
                if let Some(win) = app.get_webview_window("main") {
                    let _ = win.show();
                    let _ = win.unminimize();
                    let _ = win.set_focus();
                }
            }
            "toggle_hud" => {
                let _ = toggle_hud_window(app.clone());
            }
            "quit" => {
                app.exit(0);
            }
            _ => {}
        })
        .on_tray_icon_event(|tray, event| {
            if let TrayIconEvent::Click {
                button: MouseButton::Left,
                button_state: MouseButtonState::Up,
                ..
            } = event
            {
                let app = tray.app_handle();
                if let Some(win) = app.get_webview_window("main") {
                    let _ = win.show();
                    let _ = win.unminimize();
                    let _ = win.set_focus();
                }
            }
        });

    if let Some(icon) = app.default_window_icon() {
        builder = builder.icon(icon.clone());
    }
    builder.build(app)?;
    Ok(())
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
        let _ = app.global_shortcut().on_shortcut(shortcut, move |app_handle, _sc, state| {
            if state == ShortcutState::Pressed {
                let _ = app_handle.emit(&evt, ());
            }
        });
    }
}

pub fn run() {
    let port: u16 = std::env::var("CW_API_PORT")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(18765);

    let backend_child = spawn_python_backend(port);

    let app = tauri::Builder::default()
        .plugin(tauri_plugin_global_shortcut::Builder::new().build())
        .manage(BackendGuard(Mutex::new(backend_child)))
        .invoke_handler(tauri::generate_handler![
            set_hud_visible,
            toggle_hud_window,
            sync_hud_geometry
        ])
        .setup(|app| {
            if let Some(hud) = app.get_webview_window("hud") {
                let _ = hud.set_ignore_cursor_events(true);
            }
            let _ = setup_tray(app.handle());
            register_global_hotkeys(app.handle());
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("构建 Tauri 应用失败");

    app.run(|app_handle, event| {
        if let RunEvent::Exit = event {
            if let Some(guard) = app_handle.try_state::<BackendGuard>() {
                guard.kill();
            }
        }
    });
}
