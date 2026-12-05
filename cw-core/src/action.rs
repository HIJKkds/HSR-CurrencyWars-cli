//! `action` — human-like input: WindMouse trajectories, hybrid precise sleep, `SendInput`
//! behind a foreground guard, dry-run recording, and the serialized [`ActionActor`].
use std::fmt; use std::time::{Duration, Instant};
use std::sync::atomic::{AtomicBool, Ordering}; use std::sync::Arc;
use rand::rngs::StdRng; use rand::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};
use crate::geometry::{round_even, Point, Rect};
pub const VK_V: u16 = 0x56; pub const VK_ESCAPE: u16 = 0x1B;
pub const VK_SPACE: u16 = 0x20; pub const VK_RETURN: u16 = 0x0D;
pub const VK_PAUSE: u16 = 0x13; // emergency kill switch
pub const VK_SHIFT: u16 = 0x10;
pub const WHEEL_DELTA: i32 = 120; // one wheel notch
/// Keys needing `KEYEVENTF_EXTENDEDKEY` (arrows / edit block / numpad divide).
const EXTENDED_KEYS: [u16; 11] = [0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28, 0x2D, 0x2E, 0x2F];
/// Click working mode (Python `ClickMode` parity).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClickMode { #[default] Physical, FastRestore }
impl ClickMode {
    pub fn as_str(self) -> &'static str { match self { Self::Physical => "physical", Self::FastRestore => "fast_restore" } }
    /// Case-insensitive; removed `background*` modes collapse to real injection + restore.
    pub fn parse(raw: &str) -> ClickMode {
        match raw.trim().to_ascii_lowercase().as_str() {
            "fast_restore" | "fast-restore" | "fast" | "background_msg" | "background" | "post_message" => Self::FastRestore,
            _ => Self::Physical,
        }
    }
}
/// Mouse button.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClickButton { #[default] Left, Right, Middle }
impl ClickButton {
    pub fn as_str(self) -> &'static str { match self { Self::Left => "left", Self::Right => "right", Self::Middle => "middle" } }
}
/// WindMouse physics parameters (`GLOBAL_SETTINGS.mouse`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct WindMouseConfig {
    pub gravity: f64, pub wind: f64, pub max_step: f64, pub damping_dist: f64, pub target_tolerance: f64, pub urgency: f64,
}
impl Default for WindMouseConfig {
    fn default() -> Self { Self { gravity: 9.0, wind: 3.0, max_step: 41.23, damping_dist: 15.0, target_tolerance: 1.5, urgency: 0.5 } }
}
impl WindMouseConfig {
    pub fn new(gravity: f64, wind: f64, max_step: f64) -> Self { Self { gravity, wind, max_step, ..Self::default() } }
    pub fn with_urgency(mut self, urgency: f64) -> Self { self.urgency = urgency; self }
    pub fn with_damping_dist(mut self, damping_dist: f64) -> Self { self.damping_dist = damping_dist; self }
    /// Clamp the physics parameters into a range the trajectory generator can honour (NaN -> default).
    pub fn sanitized(&self) -> Self {
        let d = Self::default();
        Self {
            gravity: clamp_finite(self.gravity, 0.0, 100.0, d.gravity),
            wind: clamp_finite(self.wind, 0.0, 100.0, d.wind),
            max_step: clamp_finite(self.max_step, 5.0, 44.5, d.max_step),
            damping_dist: clamp_finite(self.damping_dist, 1.0, 500.0, d.damping_dist),
            target_tolerance: clamp_finite(self.target_tolerance, 0.5, 50.0, d.target_tolerance),
            urgency: clamp_finite(self.urgency, 0.0, 1.0, d.urgency),
        }
    }
}
/// Input execution configuration (Python `ActionExecutor.__init__` parity).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ActionConfig {
    pub dry_run: bool, pub require_foreground: bool, pub click_mode: ClickMode, pub target_hwnd: Option<isize>,
    pub humanize: bool, pub windmouse: WindMouseConfig,
    pub click_min_delay_ms: f64, pub click_max_delay_ms: f64, pub click_delay_sigma_ms: f64,
    pub move_settle_s: f64, pub key_hold_s: f64, pub drag_duration_s: f64,
    pub park_cursor: bool, pub kill_switch: bool, pub retries: u32,
}
impl Default for ActionConfig {
    fn default() -> Self {
        Self {
            dry_run: false, require_foreground: true, click_mode: ClickMode::Physical, target_hwnd: None,
            humanize: true, windmouse: WindMouseConfig::default(),
            click_min_delay_ms: 45.0, click_max_delay_ms: 85.0, click_delay_sigma_ms: 8.0,
            move_settle_s: 0.02, key_hold_s: 0.05, drag_duration_s: 0.55,
            park_cursor: false, kill_switch: true, retries: 1,
        }
    }
}
/// Clamp one timing value: non-finite (`NaN`/`inf`) input falls back instead of panicking later.
#[inline]
fn clamp_finite(value: f64, lo: f64, hi: f64, fallback: f64) -> f64 {
    if value.is_finite() { value.clamp(lo, hi) } else { fallback }
}
/// Hard bounds for every `ActionConfig` number that reaches a sleep or a Win32 call.
///
/// Without them a negative/`NaN` `drag_duration_s` panics in `Duration::from_secs_f64`, and a huge
/// `key_hold_s`/`move_settle_s` blocks the serial actor thread for minutes.
pub const DRAG_DURATION_RANGE_S: (f64, f64) = (0.05, 3.0);
pub const KEY_HOLD_RANGE_S: (f64, f64) = (0.0, 1.0);
pub const MOVE_SETTLE_RANGE_S: (f64, f64) = (0.0, 2.0);
pub const CLICK_DELAY_RANGE_MS: (f64, f64) = (0.0, 2000.0);
pub const CLICK_DELAY_SIGMA_RANGE_MS: (f64, f64) = (0.0, 1000.0);
pub const MAX_RETRIES: u32 = 5;
impl ActionConfig {
    /// Safe rehearsal config (tests / offline replay).
    pub fn dry_run() -> Self { Self { dry_run: true, require_foreground: false, ..Self::default() } }
    pub fn with_hwnd(mut self, hwnd: isize) -> Self { self.target_hwnd = Some(hwnd); self }
    pub fn with_click_mode(mut self, mode: ClickMode) -> Self { self.click_mode = mode; self }
    #[inline] pub fn live_input_enabled(&self) -> bool { !self.dry_run }
    /// Copy with every timing/motion value clamped into its documented range (NaN -> default).
    pub fn sanitized(&self) -> Self {
        let d = Self::default();
        let (min_lo, min_hi) = CLICK_DELAY_RANGE_MS;
        let click_min_delay_ms = clamp_finite(self.click_min_delay_ms, min_lo, min_hi, d.click_min_delay_ms);
        let click_max_delay_ms = clamp_finite(self.click_max_delay_ms, click_min_delay_ms, 5000.0, d.click_max_delay_ms.max(click_min_delay_ms));
        Self {
            dry_run: self.dry_run,
            require_foreground: self.require_foreground,
            click_mode: self.click_mode,
            target_hwnd: self.target_hwnd,
            humanize: self.humanize,
            windmouse: self.windmouse.sanitized(),
            click_min_delay_ms,
            click_max_delay_ms,
            click_delay_sigma_ms: clamp_finite(self.click_delay_sigma_ms, CLICK_DELAY_SIGMA_RANGE_MS.0, CLICK_DELAY_SIGMA_RANGE_MS.1, d.click_delay_sigma_ms),
            move_settle_s: clamp_finite(self.move_settle_s, MOVE_SETTLE_RANGE_S.0, MOVE_SETTLE_RANGE_S.1, d.move_settle_s),
            key_hold_s: clamp_finite(self.key_hold_s, KEY_HOLD_RANGE_S.0, KEY_HOLD_RANGE_S.1, d.key_hold_s),
            drag_duration_s: clamp_finite(self.drag_duration_s, DRAG_DURATION_RANGE_S.0, DRAG_DURATION_RANGE_S.1, d.drag_duration_s),
            park_cursor: self.park_cursor,
            kill_switch: self.kill_switch,
            retries: self.retries.min(MAX_RETRIES),
        }
    }
    /// In-place [`Self::sanitized`].
    pub fn sanitize(&mut self) { *self = self.sanitized(); }
}
/// Input execution error.
#[derive(Debug, thiserror::Error)]
pub enum ActionError {
    #[error("未找到《崩坏：星穹铁道》游戏窗口")] WindowNotFound,
    #[error("窗口句柄无效: {0}")] WindowInvalid(isize),
    #[error("前台守护拦截: 游戏窗口未处于最上方激活状态，已跳过 {action}")] WindowNotForeground { action: &'static str },
    #[error("应急熔断: {0}")] Aborted(&'static str),
    #[error("SendInput 注入失败: 已发送 {sent}/{requested} (Win32 code={code})")] InputBlocked { sent: u32, requested: u32, code: i32 },
    #[error("当前后端不支持: {0}")] Unsupported(&'static str),
    #[error("参数非法: {0}")] InvalidArgument(String),
    #[error("后端错误: {0}")] Backend(String),
}
/// One structured input action (dry-run / audit / replay).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ActionRecord {
    Move { from: Point, to: Point, steps: usize, duration_ms: f64 },
    Click { pos: Point, button: ClickButton, mode: ClickMode, delay_ms: f64 },
    Drag { from: Point, to: Point, steps: usize, duration_ms: f64 },
    Key { vk: u16, scan: u16, hold_ms: f64 },
    Scroll { delta: i32, pos: Option<Point> },
    Focus { hwnd: isize },
}
impl ActionRecord {
    /// Action name (matches `ActionResponse.action`).
    pub fn action_name(&self) -> &'static str {
        match self {
            Self::Move { .. } => "move", Self::Click { .. } => "click", Self::Drag { .. } => "drag",
            Self::Key { .. } => "key", Self::Scroll { .. } => "scroll", Self::Focus { .. } => "focus",
        }
    }
}
/// Bounded ring-buffer recorder (default 2000 records).
#[derive(Clone, Debug)]
pub struct DryRunRecorder { records: Vec<ActionRecord>, capacity: usize }
impl Default for DryRunRecorder {
    fn default() -> Self { Self::new(2000) }
}
impl DryRunRecorder {
    pub fn new(capacity: usize) -> Self { Self { records: Vec::new(), capacity: capacity.max(1) } }
    /// Record one action (drops the oldest when full).
    pub fn push(&mut self, record: ActionRecord) {
        if self.records.len() >= self.capacity { self.records.remove(0); }
        self.records.push(record);
    }
    pub fn records(&self) -> &[ActionRecord] { &self.records }
    pub fn last(&self) -> Option<&ActionRecord> { self.records.last() }
    pub fn len(&self) -> usize { self.records.len() }
    pub fn is_empty(&self) -> bool { self.records.is_empty() }
    pub fn clear(&mut self) { self.records.clear(); }
    pub fn drain(&mut self) -> Vec<ActionRecord> { std::mem::take(&mut self.records) }
    /// JSON array for the receipt `detail.records`.
    pub fn to_json(&self) -> serde_json::Value { serde_json::to_value(&self.records).unwrap_or(serde_json::Value::Null) }
    pub fn count_of(&self, action_name: &str) -> usize { self.records.iter().filter(|r| r.action_name() == action_name).count() }
}
/// Box–Muller normal sampler (reproducible, no extra crate).
#[derive(Clone, Copy, Debug, Default)]
struct Gaussian { spare: Option<f64> }
impl Gaussian {
    #[inline]
    fn sample<R: Rng + ?Sized>(&mut self, rng: &mut R, sigma: f64) -> f64 {
        if sigma <= 0.0 { return 0.0; }
        if let Some(value) = self.spare.take() { return value * sigma; }
        let (u1, u2) = (1.0 - rng.random::<f64>(), rng.random::<f64>()); let (radius, theta) = ((-2.0 * u1.ln()).sqrt(), std::f64::consts::TAU * u2); self.spare = Some(radius * theta.sin());
        radius * theta.cos() * sigma
    }
}
/// Adaptive-urgency WindMouse generator (port of `AdaptiveWindMouse.generate_path`).
#[derive(Clone, Copy, Debug, Default)]
pub struct WindMouse { pub config: WindMouseConfig }
impl WindMouse {
    pub fn new(config: WindMouseConfig) -> Self { Self { config } }
    pub fn with_defaults() -> Self { Self { config: WindMouseConfig::default() } }
    /// Reproduce one trajectory from a fixed seed.
    pub fn generate_path_seeded(&self, seed: u64, start: Point, end: Point) -> Vec<Point> {
        self.generate_path(&mut StdRng::seed_from_u64(seed), start, end)
    }
    /// `start -> end` trajectory; starts at `start` and lands exactly on `end`.
    pub fn generate_path<R: Rng + ?Sized>(&self, rng: &mut R, start: Point, end: Point) -> Vec<Point> {
        let cfg = &self.config; let (urgency, max_step_cap) = (cfg.urgency.clamp(0.0, 1.0), cfg.max_step.clamp(5.0, 44.5));
        let (arrival_radius, tol_radius) = (cfg.damping_dist.max(1.0), cfg.target_tolerance.max(0.5)); let dist = f64::from(end.x - start.x).hypot(f64::from(end.y - start.y));
        if dist <= tol_radius || dist < 2.0 { return vec![start, end]; }
        let n_steps = ((dist / (18.0 + 36.0 * urgency)) as usize).max(8); let (gravity, wind) = (cfg.gravity.max(0.5) * (1.0 + 2.5 * urgency), cfg.wind.max(0.0) * (1.0 - 0.7 * urgency));
        let max_vel = (dist / n_steps as f64) * (1.3 + 1.2 * urgency);
        let (eff_max_vel, inv_arrival, inv_sqrt3) = (max_step_cap.min(max_vel.max(1.5)), 1.0 / arrival_radius, 1.0 / 1.732_f64); let mut gauss = Gaussian::default();
        let (mut cur_x, mut cur_y) = (f64::from(start.x), f64::from(start.y)); let (mut vx, mut vy, mut wind_x, mut wind_y) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let (mut last, mut path) = (start, vec![start]);
        for _ in 0..(n_steps * 2) {
            let (d_x, d_y) = (f64::from(end.x) - cur_x, f64::from(end.y) - cur_y); let d_mag = d_x.hypot(d_y);
            if d_mag <= tol_radius { break; }
            let (g_eff, w_sigma, damping, v_cap) = if d_mag < arrival_radius {
                let ratio = d_mag * inv_arrival;
                (gravity * ratio, (wind * ratio).max(0.01), 0.5 + 0.3 * ratio, max_step_cap.min((max_vel * ratio).max(1.5)))
            } else { (gravity, wind.max(0.01), inv_sqrt3, eff_max_vel) };
            wind_x = wind_x * inv_sqrt3 + gauss.sample(rng, w_sigma); wind_y = wind_y * inv_sqrt3 + gauss.sample(rng, w_sigma); let inv_d = g_eff / d_mag;
            vx = vx * damping + wind_x + d_x * inv_d; vy = vy * damping + wind_y + d_y * inv_d; let v_mag = vx.hypot(vy);
            if v_mag > v_cap { let s = v_cap / v_mag; vx *= s; vy *= s; }
            cur_x += vx; cur_y += vy; let pt = Point::new(round_even(cur_x), round_even(cur_y));
            if pt != last { path.push(pt); last = pt; }
        }
        // Tail: subdivide below the step cap, then land exactly on `end`.
        let (rem_dx, rem_dy) = (f64::from(end.x - last.x), f64::from(end.y - last.y)); let rem_dist = rem_dx.hypot(rem_dy);
        if rem_dist > max_step_cap {
            let n_sub = (rem_dist / (max_step_cap * 0.85).max(5.0)).ceil() as usize;
            for k in 1..n_sub {
                let t = k as f64 / n_sub as f64; let sub = Point::new(round_even(f64::from(last.x) + rem_dx * t), round_even(f64::from(last.y) + rem_dy * t));
                if sub != last { path.push(sub); last = sub; }
            }
        }
        if last != end { path.push(end); }
        path
    }
    /// Straight-line fallback when humanization is off.
    pub fn generate_linear_path(&self, start: Point, end: Point, steps: usize) -> Vec<Point> {
        let steps = steps.max(1); let (dx, dy) = (f64::from(end.x - start.x), f64::from(end.y - start.y)); let mut path = vec![start];
        for k in 1..steps {
            let t = k as f64 / steps as f64; path.push(Point::new(round_even(f64::from(start.x) + dx * t), round_even(f64::from(start.y) + dy * t)));
        }
        if path.last().copied() != Some(end) { path.push(end); } path
    }
    /// Trajectory bounding box (for `ClipCursor`).
    pub fn path_bounds(path: &[Point]) -> Rect {
        if path.is_empty() { return Rect::default(); }
        let (mut min_x, mut min_y, mut max_x, mut max_y) = (i32::MAX, i32::MAX, i32::MIN, i32::MIN);
        for p in path {
            min_x = min_x.min(p.x); min_y = min_y.min(p.y); max_x = max_x.max(p.x); max_y = max_y.max(p.y);
        }
        Rect::new(min_x, min_y, max_x, max_y)
    }
}
/// 1 ms timer-resolution RAII guard (ref-counted `timeBeginPeriod(1)`).
#[derive(Debug)]
pub struct TimerResolution { _priv: () }
#[cfg(windows)]
mod timer_impl {
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering}; static ACTIVE_REFS: AtomicU32 = AtomicU32::new(0); static RAISED: AtomicBool = AtomicBool::new(false);
    pub(super) fn acquire() -> bool {
        if ACTIVE_REFS.fetch_add(1, Ordering::AcqRel) != 0 { return RAISED.load(Ordering::Acquire); }
        let ok = unsafe { windows::Win32::Media::timeBeginPeriod(1) == 0 }; RAISED.store(ok, Ordering::Release);
        ok
    }
    pub(super) fn release() {
        if ACTIVE_REFS.fetch_sub(1, Ordering::AcqRel) == 1 && RAISED.swap(false, Ordering::AcqRel) { unsafe { windows::Win32::Media::timeEndPeriod(1); } }
    }
    pub(super) fn is_raised() -> bool { RAISED.load(Ordering::Acquire) }
}
#[cfg(not(windows))]
mod timer_impl {
    pub(super) fn acquire() -> bool { false }
    pub(super) fn release() {}
    pub(super) fn is_raised() -> bool { false }
}
impl TimerResolution {
    /// Raise to 1 ms (failure degrades silently).
    pub fn acquire() -> Self { let _ = timer_impl::acquire(); Self { _priv: () } }
    pub fn is_raised() -> bool { timer_impl::is_raised() }
}
impl Drop for TimerResolution {
    fn drop(&mut self) { timer_impl::release(); }
}
/// Hybrid high-precision sleep: `sleep` to 1.5 ms before the deadline, then spin.
pub fn precise_sleep(duration: Duration) {
    if duration.is_zero() { return; }
    let target = Instant::now() + duration;
    if duration > Duration::from_micros(1_500) { std::thread::sleep(duration - Duration::from_micros(1_500)); }
    while Instant::now() < target {
        if target - Instant::now() > Duration::from_micros(250) { std::thread::yield_now(); } else { std::hint::spin_loop(); }
    }
}
/// Seconds-based precise sleep.
#[inline]
pub fn precise_sleep_secs(seconds: f64) {
    if seconds.is_finite() && seconds > 0.0 { precise_sleep(Duration::from_secs_f64(seconds)); }
}
/// Input driver abstraction; coordinates are absolute desktop screen pixels.
pub trait InputDriver: Send {
    fn config(&self) -> &ActionConfig; fn config_mut(&mut self) -> &mut ActionConfig; fn focus(&mut self) -> Result<(), ActionError>; fn move_to(&mut self, target: Point) -> Result<(), ActionError>;
    fn click(&mut self, target: Point, button: ClickButton) -> Result<(), ActionError>; fn drag(&mut self, from: Point, to: Point) -> Result<(), ActionError>;
    fn press_key(&mut self, vk: u16) -> Result<(), ActionError>; fn scroll(&mut self, delta: i32) -> Result<(), ActionError>;
    /// Click in `rect` (real driver adds Gaussian jitter).
    fn click_rect(&mut self, rect: Rect, button: ClickButton) -> Result<(), ActionError> { self.click(rect.center(), button) }
    /// Dry-run records (real driver: empty).
    fn records(&self) -> &[ActionRecord] { &[] }
    /// Clear records (real driver: no-op).
    fn clear_records(&mut self) {}
    /// Install the shared live `dry_run` authority (owned by the data plane / [`ActionActor`]).
    ///
    /// The flag is re-read before *every* action, so tightening `dry_run` after the driver was
    /// built takes effect immediately instead of being frozen at construction time.
    fn attach_dry_run_flag(&mut self, _flag: DryRunFlag) {}
    /// Effective dry-run mode for the next action; the shared flag wins over the launch config.
    fn is_dry_run(&self) -> bool { self.config().dry_run }
}
/// Shared, live `dry_run` authority (single source of truth, see [`ActionActor`]).
pub type DryRunFlag = Arc<AtomicBool>;
/// Resolve the target window: explicit `target_hwnd` or auto-probe by title.
pub fn resolve_target_hwnd(cfg: &ActionConfig) -> Result<isize, ActionError> {
    if let Some(hwnd) = cfg.target_hwnd {
        return if crate::game_window::is_window(hwnd) { Ok(hwnd) } else { Err(ActionError::WindowInvalid(hwnd)) };
    }
    crate::game_window::probe_game_window(&crate::game_window::MatchConfig::default()).hwnd.ok_or(ActionError::WindowNotFound)
}
/// Foreground guard: real injection needs the game window active.
pub fn ensure_foreground(cfg: &ActionConfig, action: &'static str) -> Result<(), ActionError> {
    ensure_foreground_with(cfg, cfg.dry_run, action)
}
/// [`ensure_foreground`] with an explicit effective dry-run state (shared flag already merged).
pub fn ensure_foreground_with(cfg: &ActionConfig, effective_dry_run: bool, action: &'static str) -> Result<(), ActionError> {
    if effective_dry_run || !cfg.require_foreground { return Ok(()); }
    let hwnd = resolve_target_hwnd(cfg)?;
    if crate::game_window::is_game_foreground(hwnd) { Ok(()) } else { Err(ActionError::WindowNotForeground { action }) }
}
/// Dry-run driver: full trajectory/guard simulation, never injects real input.
#[derive(Debug)]
pub struct DryRunInputDriver { cfg: ActionConfig, recorder: DryRunRecorder, windmouse: WindMouse, rng: StdRng, cursor: Point, dry_run_flag: Option<DryRunFlag> }
impl DryRunInputDriver {
    /// Build with `dry_run` forced on (timings clamped via [`ActionConfig::sanitized`]).
    pub fn new(mut cfg: ActionConfig) -> Self {
        cfg.dry_run = true;
        let cfg = cfg.sanitized();
        Self { windmouse: WindMouse::new(cfg.windmouse), recorder: DryRunRecorder::default(), rng: StdRng::seed_from_u64(0xC0FF_EE12_3456_789A), cursor: Point::zero(), cfg, dry_run_flag: None }
    }
    pub fn with_seed(mut self, seed: u64) -> Self { self.rng = StdRng::seed_from_u64(seed); self }
    /// Share the live `dry_run` authority (kept for symmetry with the Win32 driver).
    pub fn with_dry_run_flag(mut self, flag: DryRunFlag) -> Self { self.dry_run_flag = Some(flag); self }
    pub fn recorder(&self) -> &DryRunRecorder { &self.recorder }
    pub fn recorder_mut(&mut self) -> &mut DryRunRecorder { &mut self.recorder }
    pub fn cursor(&self) -> Point { self.cursor }
    /// Default dry-run driver.
    pub fn dry_run() -> Self { Self::new(ActionConfig::dry_run()) }
    /// Click in capture-frame coordinates (converted through window geometry).
    pub fn click_capture(&mut self, cap: Point, geom: &crate::geometry::WindowGeometry, cap_size: Option<(i32, i32)>) -> Result<Point, ActionError> {
        let screen = geom.to_screen(f64::from(cap.x), f64::from(cap.y), cap_size);
        self.click(screen, ClickButton::Left)?; Ok(screen)
    }
    fn plan(&mut self, from: Point, to: Point) -> (Vec<Point>, f64) {
        let path = if self.cfg.humanize { self.windmouse.generate_path(&mut self.rng, from, to) }
                   else { self.windmouse.generate_linear_path(from, to, 16) }; let duration_ms = path.len().max(1) as f64 * 3.0;
        (path, duration_ms)
    }
}
impl InputDriver for DryRunInputDriver {
    fn config(&self) -> &ActionConfig { &self.cfg }
    fn config_mut(&mut self) -> &mut ActionConfig { &mut self.cfg }
    fn focus(&mut self) -> Result<(), ActionError> {
        ensure_foreground(&self.cfg, "focus")?;
        if let Ok(hwnd) = resolve_target_hwnd(&self.cfg) { self.recorder.push(ActionRecord::Focus { hwnd }); }
        Ok(())
    }
    fn move_to(&mut self, target: Point) -> Result<(), ActionError> {
        ensure_foreground(&self.cfg, "move")?; let from = self.cursor; let (path, duration_ms) = self.plan(from, target);
        self.cursor = target; self.recorder.push(ActionRecord::Move { from, to: target, steps: path.len(), duration_ms });
        Ok(())
    }
    fn click(&mut self, target: Point, button: ClickButton) -> Result<(), ActionError> {
        self.move_to(target)?; let (mode, delay_ms) = (self.cfg.click_mode, self.cfg.click_min_delay_ms); self.recorder.push(ActionRecord::Click { pos: target, button, mode, delay_ms });
        Ok(())
    }
    fn drag(&mut self, from: Point, to: Point) -> Result<(), ActionError> {
        ensure_foreground(&self.cfg, "drag")?; let (path, duration_ms) = self.plan(from, to); self.cursor = to; self.recorder.push(ActionRecord::Drag { from, to, steps: path.len(), duration_ms });
        Ok(())
    }
    fn press_key(&mut self, vk: u16) -> Result<(), ActionError> {
        ensure_foreground(&self.cfg, "key")?; self.recorder.push(ActionRecord::Key { vk, scan: 0, hold_ms: self.cfg.key_hold_s * 1000.0 });
        Ok(())
    }
    fn scroll(&mut self, delta: i32) -> Result<(), ActionError> {
        ensure_foreground(&self.cfg, "scroll")?; self.recorder.push(ActionRecord::Scroll { delta, pos: Some(self.cursor) });
        Ok(())
    }
    fn records(&self) -> &[ActionRecord] { self.recorder.records() }
    fn clear_records(&mut self) { self.recorder.clear(); }
    fn attach_dry_run_flag(&mut self, flag: DryRunFlag) { self.dry_run_flag = Some(flag); }
    /// The dry-run driver never injects, whatever the shared flag says.
    fn is_dry_run(&self) -> bool { self.cfg.dry_run || self.dry_run_flag.as_ref().is_some_and(|flag| flag.load(Ordering::Acquire)) }
}
/// Windows `SendInput` driver.
#[cfg(windows)]
pub struct Win32InputDriver { cfg: ActionConfig, recorder: DryRunRecorder, windmouse: WindMouse, rng: StdRng, _timer: TimerResolution, injected_events: u64, abort_flag: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>, dry_run_flag: Option<DryRunFlag> }
#[cfg(windows)]
impl fmt::Debug for Win32InputDriver {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Win32InputDriver").field("dry_run", &self.is_dry_run()).field("hwnd", &self.cfg.target_hwnd).field("injected_events", &self.injected_events).finish()
    }
}
#[cfg(windows)]
mod win_input {
    use super::*; use windows::Win32::Foundation::{GetLastError, POINT};
    use windows::Win32::UI::Input::KeyboardAndMouse::{
        GetAsyncKeyState, MapVirtualKeyW, SendInput, INPUT, INPUT_0, INPUT_KEYBOARD, INPUT_MOUSE,
        KEYBDINPUT, KEYBD_EVENT_FLAGS, KEYEVENTF_EXTENDEDKEY, KEYEVENTF_KEYUP, KEYEVENTF_SCANCODE,
        MAPVK_VK_TO_VSC, MOUSEEVENTF_ABSOLUTE, MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP,
        MOUSEEVENTF_MIDDLEDOWN, MOUSEEVENTF_MIDDLEUP, MOUSEEVENTF_MOVE, MOUSEEVENTF_RIGHTDOWN,
        MOUSEEVENTF_RIGHTUP, MOUSEEVENTF_VIRTUALDESK, MOUSEEVENTF_WHEEL, MOUSEINPUT,
        MOUSE_EVENT_FLAGS, VIRTUAL_KEY,
    };
    use windows::Win32::UI::WindowsAndMessaging::{
        GetCursorPos, GetSystemMetrics, SM_CXSCREEN, SM_CXVIRTUALSCREEN, SM_CYSCREEN,
        SM_CYVIRTUALSCREEN, SM_XVIRTUALSCREEN, SM_YVIRTUALSCREEN,
    };
    /// Virtual-desktop metrics `(vx, vy, vw, vh)`.
    pub(super) fn screen_metrics() -> (i32, i32, i32, i32) {
        unsafe {
            let (mut vx, mut vy) = (GetSystemMetrics(SM_XVIRTUALSCREEN), GetSystemMetrics(SM_YVIRTUALSCREEN));
            let (mut vw, mut vh) = (GetSystemMetrics(SM_CXVIRTUALSCREEN), GetSystemMetrics(SM_CYVIRTUALSCREEN));
            if vw <= 0 || vh <= 0 { vw = GetSystemMetrics(SM_CXSCREEN).max(1); vh = GetSystemMetrics(SM_CYSCREEN).max(1); (vx, vy) = (0, 0); }
            (vx, vy, vw, vh)
        }
    }
    /// Screen pixel -> `SendInput` normalized absolute (`0..=65535`), overflow-safe via `i64`.
    pub(super) fn to_normalized(x: i32, y: i32, (vx, vy, vw, vh): (i32, i32, i32, i32)) -> (i32, i32) {
        let nx = if vw > 1 { (i64::from(x) - i64::from(vx)) * 65535 / i64::from(vw - 1) } else { 0 };
        let ny = if vh > 1 { (i64::from(y) - i64::from(vy)) * 65535 / i64::from(vh - 1) } else { 0 };
        (nx.clamp(0, 65535) as i32, ny.clamp(0, 65535) as i32)
    }
    pub(super) fn cursor_pos() -> Point {
        let mut pt = POINT::default();
        if unsafe { GetCursorPos(&mut pt) }.is_ok() { Point::new(pt.x, pt.y) } else { Point::zero() }
    }
    fn mouse_event(nx: i32, ny: i32, flags: MOUSE_EVENT_FLAGS, data: u32) -> INPUT {
        INPUT { r#type: INPUT_MOUSE, Anonymous: INPUT_0 { mi: MOUSEINPUT { dx: nx, dy: ny, mouseData: data, time: 0, dwExtraInfo: 0, dwFlags: flags | MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK } } }
    }
    pub(super) fn move_event(nx: i32, ny: i32) -> INPUT { mouse_event(nx, ny, MOUSEEVENTF_MOVE, 0) }
    pub(super) fn button_event(nx: i32, ny: i32, down: bool, button: ClickButton) -> INPUT {
        let flag = match (button, down) {
            (ClickButton::Left, true) => MOUSEEVENTF_LEFTDOWN, (ClickButton::Left, false) => MOUSEEVENTF_LEFTUP,
            (ClickButton::Right, true) => MOUSEEVENTF_RIGHTDOWN, (ClickButton::Right, false) => MOUSEEVENTF_RIGHTUP,
            (ClickButton::Middle, true) => MOUSEEVENTF_MIDDLEDOWN, (ClickButton::Middle, false) => MOUSEEVENTF_MIDDLEUP,
        };
        mouse_event(nx, ny, flag, 0)
    }
    pub(super) fn button_up_inplace(button: ClickButton) -> INPUT {
        let flag = match button {
            ClickButton::Left => MOUSEEVENTF_LEFTUP,
            ClickButton::Right => MOUSEEVENTF_RIGHTUP,
            ClickButton::Middle => MOUSEEVENTF_MIDDLEUP,
        };
        INPUT { r#type: INPUT_MOUSE, Anonymous: INPUT_0 { mi: MOUSEINPUT { dx: 0, dy: 0, mouseData: 0, time: 0, dwExtraInfo: 0, dwFlags: flag } } }
    }
    pub(super) fn wheel_event(nx: i32, ny: i32, delta: i32) -> INPUT { mouse_event(nx, ny, MOUSEEVENTF_WHEEL, delta as u32) }
    fn key_input(vk: u16, scan: u16, flags: KEYBD_EVENT_FLAGS) -> INPUT {
        INPUT { r#type: INPUT_KEYBOARD, Anonymous: INPUT_0 { ki: KEYBDINPUT { wVk: VIRTUAL_KEY(vk), wScan: scan, dwFlags: flags, time: 0, dwExtraInfo: 0 } } }
    }
    /// Typed `SendInput` wrapper: events actually delivered.
    pub(super) fn send(inputs: &[INPUT]) -> u32 {
        if inputs.is_empty() { return 0; }
        unsafe { SendInput(inputs, std::mem::size_of::<INPUT>() as i32) }
    }
    pub(super) fn last_error() -> i32 { unsafe { GetLastError().0 as i32 } }
    pub(super) fn key_down(vk: u16) -> bool { (unsafe { GetAsyncKeyState(i32::from(vk)) } & 0x8000u16 as i16) != 0 }
    pub(super) fn scan_code(vk: u16) -> u16 { unsafe { MapVirtualKeyW(u32::from(vk), MAPVK_VK_TO_VSC) as u16 } }
    /// Down/up events (scancode preferred, per `KEYEVENTF_SCANCODE`).
    pub(super) fn key_events(vk: u16) -> (INPUT, INPUT) {
        let scan = scan_code(vk);
        if scan == 0 { return (key_input(vk, 0, KEYBD_EVENT_FLAGS(0)), key_input(vk, 0, KEYEVENTF_KEYUP)); }
        let mut flags = KEYEVENTF_SCANCODE;
        if EXTENDED_KEYS.contains(&vk) { flags |= KEYEVENTF_EXTENDEDKEY; }
        (key_input(0, scan, flags), key_input(0, scan, flags | KEYEVENTF_KEYUP))
    }
}
#[cfg(windows)]
impl Win32InputDriver {
    /// Build for `cfg` (raises the timer resolution, OS-entropy RNG by default).
    pub fn new(cfg: ActionConfig) -> Self {
        let cfg = cfg.sanitized();
        Self { windmouse: WindMouse::new(cfg.windmouse), recorder: DryRunRecorder::new(256), rng: StdRng::from_os_rng(), _timer: TimerResolution::acquire(), injected_events: 0, abort_flag: None, dry_run_flag: None, cfg }
    }
    pub fn with_seed(mut self, seed: u64) -> Self { self.rng = StdRng::seed_from_u64(seed); self }
    pub fn with_abort_flag(mut self, flag: std::sync::Arc<std::sync::atomic::AtomicBool>) -> Self { self.abort_flag = Some(flag); self }
    /// Share the live `dry_run` authority: the flag is re-read before every single action.
    pub fn with_dry_run_flag(mut self, flag: DryRunFlag) -> Self { self.dry_run_flag = Some(flag); self }
    pub fn injected_events(&self) -> u64 { self.injected_events }
    /// Foreground guard that honours the live shared `dry_run` flag.
    fn guard(&self, action: &'static str) -> Result<(), ActionError> { ensure_foreground_with(&self.cfg, self.is_dry_run(), action) }
    /// Kill switch: external FUSED flag, Pause/Break, Shift+ESC, cursor at the extreme top-left.
    pub fn check_kill_switch(&self) -> Result<(), ActionError> {
        if let Some(flag) = &self.abort_flag {
            if flag.load(std::sync::atomic::Ordering::Acquire) {
                return Err(ActionError::Aborted("收到数据面急停信号（FUSED）"));
            }
        }
        if !self.cfg.kill_switch || self.is_dry_run() { return Ok(()); }
        let latch = |reason: &'static str| -> Result<(), ActionError> {
            if let Some(flag) = &self.abort_flag {
                flag.store(true, std::sync::atomic::Ordering::Release);
            }
            Err(ActionError::Aborted(reason))
        };
        if win_input::key_down(VK_PAUSE) { return latch("检测到 Pause/Break 应急键"); }
        if win_input::key_down(VK_SHIFT) && win_input::key_down(VK_ESCAPE) { return latch("检测到 Shift+ESC 应急键"); }
        let (vx, vy, _vw, _vh) = win_input::screen_metrics(); let cursor = win_input::cursor_pos();
        if cursor.x <= vx + 2 && cursor.y <= vy + 2 { return latch("光标处于屏幕极左上角（Fail-Safe）"); }
        Ok(())
    }
    fn send_checked(&mut self, inputs: &[windows::Win32::UI::Input::KeyboardAndMouse::INPUT]) -> Result<(), ActionError> {
        let requested = inputs.len() as u32; let mut sent = 0u32;
        for _ in 0..=self.cfg.retries {
            sent = win_input::send(inputs);
            if sent == requested { self.injected_events += u64::from(sent); return Ok(()); }
        }
        Err(ActionError::InputBlocked { sent, requested, code: win_input::last_error() })
    }
    /// Release `button` in place, retrying: a left button left logically down breaks the session.
    fn release_button_inplace(&mut self, button: ClickButton) {
        let mut last_error = None;
        for attempt in 0..3 {
            match self.send_checked(&[win_input::button_up_inplace(button)]) {
                Ok(()) => {
                    if attempt > 0 {
                        tracing::warn!(target: "cw_core::action", button = button.as_str(), attempt, "按键抬起重试成功");
                    }
                    return;
                }
                Err(error) => {
                    last_error = Some(error);
                    precise_sleep(Duration::from_millis(10));
                }
            }
        }
        tracing::warn!(
            target: "cw_core::action",
            button = button.as_str(),
            error = ?last_error,
            "按键抬起重试 3 次仍失败：按键可能仍处于按下状态"
        );
    }
    fn click_delay_ms(&mut self) -> f64 {
        let min = clamp_finite(self.cfg.click_min_delay_ms, CLICK_DELAY_RANGE_MS.0, CLICK_DELAY_RANGE_MS.1, 45.0);
        let max = clamp_finite(self.cfg.click_max_delay_ms, min, 5000.0, 85.0).max(min); let mut gauss = Gaussian::default();
        ((min + max) / 2.0 + gauss.sample(&mut self.rng, clamp_finite(self.cfg.click_delay_sigma_ms, 0.0, 1000.0, 8.0))).clamp(min, max)
    }
    fn move_raw(&mut self, target: Point) -> Result<(), ActionError> {
        let (nx, ny) = win_input::to_normalized(target.x, target.y, win_input::screen_metrics());
        self.send_checked(&[win_input::move_event(nx, ny)])
    }
    fn humanized_path(&mut self, from: Point, to: Point) -> Vec<Point> {
        if self.cfg.humanize { self.windmouse.generate_path(&mut self.rng, from, to) } else { self.windmouse.generate_linear_path(from, to, 12) }
    }
    fn park_safely(&mut self) {
        if !self.cfg.park_cursor || self.is_dry_run() { return; }
        let Some(geom) = self.cfg.target_hwnd.and_then(crate::game_window::window_geometry) else { return }; let (fx, fy) = crate::geometry::anchors::PARK_CURSOR_SAFE_POS;
        let park = Point::new(geom.client_origin.x + (fx * f64::from(geom.cli_width)) as i32, geom.client_origin.y + (fy * f64::from(geom.cli_height)) as i32); let _ = self.move_raw(park);
    }
}
#[cfg(windows)]
impl InputDriver for Win32InputDriver {
    fn config(&self) -> &ActionConfig { &self.cfg }
    fn config_mut(&mut self) -> &mut ActionConfig { &mut self.cfg }
    fn focus(&mut self) -> Result<(), ActionError> {
        let hwnd = resolve_target_hwnd(&self.cfg)?;
        if !self.is_dry_run() && !crate::game_window::focus_game_window(hwnd) { return Err(ActionError::WindowNotForeground { action: "focus" }); }
        self.recorder.push(ActionRecord::Focus { hwnd }); Ok(())
    }
    fn move_to(&mut self, target: Point) -> Result<(), ActionError> {
        let dry_run = self.is_dry_run();
        self.check_kill_switch()?; self.guard("move")?; let from = win_input::cursor_pos();
        let path = self.humanized_path(from, target); let step = if path.len() > 24 { Duration::from_millis(1) } else { Duration::from_micros(1_500) };
        if !dry_run {
            for p in &path { self.check_kill_switch()?; self.guard("move")?; self.move_raw(*p)?; precise_sleep(step); }
            // Normalized rounding can leave 1 px of error: snap the final point.
            self.check_kill_switch()?; self.guard("move")?;
            self.move_raw(target)?; precise_sleep_secs(clamp_finite(self.cfg.move_settle_s, MOVE_SETTLE_RANGE_S.0, MOVE_SETTLE_RANGE_S.1, 0.02));
        }
        let duration_ms = path.len() as f64 * if dry_run { 3.0 } else { step.as_secs_f64() * 1000.0 };
        self.recorder.push(ActionRecord::Move { from, to: target, steps: path.len(), duration_ms });
        Ok(())
    }
    fn click(&mut self, target: Point, button: ClickButton) -> Result<(), ActionError> {
        self.check_kill_switch()?; self.guard("click")?; let (delay_ms, metrics) = (self.click_delay_ms(), win_input::screen_metrics());
        let (nx, ny) = win_input::to_normalized(target.x, target.y, metrics); let (down, up) = (win_input::button_event(nx, ny, true, button), win_input::button_event(nx, ny, false, button));
        if !self.is_dry_run() {
            if self.cfg.click_mode == ClickMode::FastRestore {
                let origin = win_input::cursor_pos();
                self.move_raw(target)?;
                let down_result = self.send_checked(&[down]);
                precise_sleep(Duration::from_millis(15));
                // Kill switch / focus loss observed after the press must never skip the release.
                let gate = self.check_kill_switch().and_then(|()| self.guard("click"));
                let up_result = self.send_checked(&[up]);
                if up_result.is_err() { self.release_button_inplace(button); }
                let (ox, oy) = win_input::to_normalized(origin.x, origin.y, metrics);
                let restore_result = self.send_checked(&[win_input::move_event(ox, oy)]);
                down_result?;
                up_result?;
                restore_result?;
                gate?;
            } else {
                self.move_to(target)?;
                self.check_kill_switch()?; self.guard("click")?;
                // The button-up event must be delivered whatever happens in between.
                let down_result = self.send_checked(&[down]); precise_sleep_secs(delay_ms / 1000.0); let up_result = self.send_checked(&[up]);
                if up_result.is_err() { self.release_button_inplace(button); }
                down_result?; up_result?;
            }
        }
        self.recorder.push(ActionRecord::Click { pos: target, button, mode: self.cfg.click_mode, delay_ms }); self.park_safely(); self.check_kill_switch()?;
        Ok(())
    }
    fn drag(&mut self, from: Point, to: Point) -> Result<(), ActionError> {
        self.check_kill_switch()?; self.guard("drag")?;
        // `Duration::from_secs_f64` panics on NaN / negative values, so clamp at the use site too
        // (the config can still be mutated through `config_mut` after construction).
        let duration_s = clamp_finite(self.cfg.drag_duration_s, DRAG_DURATION_RANGE_S.0, DRAG_DURATION_RANGE_S.1, 0.55);
        let (path, duration_ms) = (self.humanized_path(from, to), duration_s * 1000.0);
        if self.is_dry_run() { self.recorder.push(ActionRecord::Drag { from, to, steps: path.len(), duration_ms }); return Ok(()); }
        let metrics = win_input::screen_metrics(); let ((sx, sy), (ex, ey)) = (win_input::to_normalized(from.x, from.y, metrics), win_input::to_normalized(to.x, to.y, metrics));
        let interval = Duration::from_secs_f64(duration_s / path.len().max(1) as f64); self.send_checked(&[win_input::move_event(sx, sy)])?; precise_sleep(Duration::from_millis(50));
        self.send_checked(&[win_input::button_event(sx, sy, true, ClickButton::Left)])?; precise_sleep(Duration::from_millis(30)); let mut result = Ok(());
        for p in &path {
            if let Err(err) = self.check_kill_switch().and_then(|()| self.guard("drag")) { result = Err(err); break; }
            let (nx, ny) = win_input::to_normalized(p.x, p.y, metrics);
            if let Err(err) = self.send_checked(&[win_input::move_event(nx, ny)]) { result = Err(err); break; }
            precise_sleep(interval);
        }
        // On abort/unfocus, release left button strictly in-place without teleporting to the endpoint.
        if let Err(err) = result {
            self.release_button_inplace(ClickButton::Left);
            return Err(err);
        }
        let _ = self.send_checked(&[win_input::move_event(ex, ey)]); precise_sleep(Duration::from_millis(120));
        let release = self.send_checked(&[win_input::button_event(ex, ey, false, ClickButton::Left)]); release?;
        self.recorder.push(ActionRecord::Drag { from, to, steps: path.len(), duration_ms });
        self.park_safely(); Ok(())
    }
    fn press_key(&mut self, vk: u16) -> Result<(), ActionError> {
        self.check_kill_switch()?; self.guard("key")?; let (down, up) = win_input::key_events(vk);
        let hold_s = clamp_finite(self.cfg.key_hold_s, KEY_HOLD_RANGE_S.0, KEY_HOLD_RANGE_S.1, 0.05);
        let record = ActionRecord::Key { vk, scan: win_input::scan_code(vk), hold_ms: hold_s * 1000.0 };
        if !self.is_dry_run() {
            let down_result = self.send_checked(&[down]);
            precise_sleep_secs(hold_s);
            let mut up_result = self.send_checked(&[up]);
            if up_result.is_err() {
                for attempt in 1..3 {
                    precise_sleep(Duration::from_millis(10));
                    up_result = self.send_checked(&[up]);
                    if up_result.is_ok() {
                        tracing::warn!(target: "cw_core::action", vk, attempt, "键盘抬起重试成功");
                        break;
                    }
                }
                if let Err(ref error) = up_result {
                    tracing::error!(target: "cw_core::action", vk, %error, "键盘抬起多次重试均失败，按键可能卡死");
                }
            }
            down_result?;
            up_result?;
        }
        self.recorder.push(record); self.check_kill_switch()?;
        Ok(())
    }
    fn scroll(&mut self, delta: i32) -> Result<(), ActionError> {
        self.check_kill_switch()?; self.guard("scroll")?; let cursor = win_input::cursor_pos();
        if !self.is_dry_run() {
            let (nx, ny) = win_input::to_normalized(cursor.x, cursor.y, win_input::screen_metrics()); self.send_checked(&[win_input::wheel_event(nx, ny, delta)])?;
        }
        self.recorder.push(ActionRecord::Scroll { delta, pos: Some(cursor) }); Ok(())
    }
    fn click_rect(&mut self, rect: Rect, button: ClickButton) -> Result<(), ActionError> {
        let mut gauss = Gaussian::default(); let point = crate::geometry::gaussian_roi_point(rect, crate::geometry::RoiJitter::default(), || gauss.sample(&mut self.rng, 1.0));
        self.click(point, button)
    }
    fn records(&self) -> &[ActionRecord] { self.recorder.records() }
    fn attach_dry_run_flag(&mut self, flag: DryRunFlag) { self.dry_run_flag = Some(flag); }
    /// `cfg.dry_run` is a launch-time floor; the shared flag can only tighten it further.
    fn is_dry_run(&self) -> bool {
        self.cfg.dry_run || self.dry_run_flag.as_ref().is_some_and(|flag| flag.load(Ordering::Acquire))
    }
}
/// Command submitted to [`ActionActor`].
#[derive(Clone, Debug, PartialEq)]
pub enum ActionCommand { Focus, MoveTo(Point), Click { target: Point, button: ClickButton }, Drag { from: Point, to: Point }, PressKey(u16), Scroll(i32) }
impl ActionCommand {
    /// Command name (logs / records).
    pub fn name(&self) -> &'static str {
        match self {
            Self::Focus => "focus", Self::MoveTo(_) => "move_to", Self::Click { .. } => "click",
            Self::Drag { .. } => "drag", Self::PressKey(_) => "press_key", Self::Scroll(_) => "scroll",
        }
    }
}
enum ActorMessage {
    Run(ActionCommand, std::sync::mpsc::Sender<Result<(), ActionError>>),
    Shutdown(std::sync::mpsc::Sender<()>),
}
/// Serial action executor: all native input runs on one dedicated OS thread, so tokio
/// workers only send + await receipts and never block an executor thread.
///
/// `dry_run` lives in a shared [`AtomicBool`] owned by the data plane (see
/// [`crate::pipe_service::DataPlaneState`]) and is re-read before **every** command: the state of
/// the safety latch right now wins over whatever [`ActionConfig::dry_run`] said at startup.
pub struct ActionActor { tx: std::sync::mpsc::Sender<ActorMessage>, handle: Option<std::thread::JoinHandle<()>>, shutdown: std::sync::Arc<std::sync::atomic::AtomicBool>, dry_run: DryRunFlag }
impl fmt::Debug for ActionActor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ActionActor").field("alive", &self.is_alive()).field("dry_run", &self.dry_run()).finish()
    }
}
impl ActionActor {
    /// Start the executor thread with `cfg`.
    pub fn spawn(cfg: ActionConfig) -> Self { Self::spawn_with_abort(cfg, None) }
    /// Start the executor thread with an optional external abort/FUSED flag.
    pub fn spawn_with_abort(cfg: ActionConfig, abort_flag: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>) -> Self {
        let dry_run = Arc::new(AtomicBool::new(cfg.dry_run));
        Self::spawn_with_state(cfg, abort_flag, dry_run)
    }
    /// Start the executor thread against the shared `dry_run` authority (single source of truth).
    pub fn spawn_with_state(cfg: ActionConfig, abort_flag: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>, dry_run: DryRunFlag) -> Self {
        let cfg = cfg.sanitized();
        let (tx, rx) = std::sync::mpsc::channel::<ActorMessage>(); let shutdown = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)); let flag = shutdown.clone();
        let actor_dry_run = Arc::clone(&dry_run);
        let handle = std::thread::Builder::new().name("cw-action-actor".to_string()).spawn(move || {
            let mut driver = build_executor_with_dry_run(&cfg, abort_flag, Some(Arc::clone(&actor_dry_run)));
            while let Ok(message) = rx.recv() {
                match message {
                    ActorMessage::Run(command, reply) => {
                        // Do not mutate `driver.config_mut().dry_run`: `Win32InputDriver::is_dry_run`
                        // reads the shared `actor_dry_run` flag directly so subsequent explicit
                        // relaxation via `reset_abort` can take effect without being shadowed.
                        let _ = &actor_dry_run;
                        let result = run_command(driver.as_mut(), &command);
                        let _ = reply.send(result);
                    }
                    ActorMessage::Shutdown(reply) => {
                        flag.store(true, std::sync::atomic::Ordering::Release); let _ = reply.send(()); return;
                    }
                }
            }
            flag.store(true, std::sync::atomic::Ordering::Release);
        }).ok();
        if handle.is_none() { shutdown.store(true, std::sync::atomic::Ordering::Release); }
        Self { tx, handle, shutdown, dry_run }
    }
    /// Live `dry_run` state shared with the data plane.
    pub fn dry_run(&self) -> bool { self.dry_run.load(Ordering::Acquire) }
    /// Clone the shared authority (for receipts / observability).
    pub fn dry_run_flag(&self) -> DryRunFlag { Arc::clone(&self.dry_run) }
    pub fn is_alive(&self) -> bool { !self.shutdown.load(std::sync::atomic::Ordering::Acquire) }
    /// Send a command and wait for its receipt (blocks only the calling task).
    pub fn execute(&self, command: ActionCommand) -> Result<(), ActionError> {
        let (reply, receiver) = std::sync::mpsc::channel(); self.tx.send(ActorMessage::Run(command, reply)).map_err(|_| thread_gone())?;
        receiver.recv().map_err(|_| ActionError::Backend("动作执行线程未回执".to_string()))?
    }
    /// Fire-and-forget.
    pub fn submit(&self, command: ActionCommand) -> Result<(), ActionError> {
        let (reply, _receiver) = std::sync::mpsc::channel();
        self.tx.send(ActorMessage::Run(command, reply)).map_err(|_| thread_gone())
    }
    pub fn click(&self, target: Point, button: ClickButton) -> Result<(), ActionError> { self.execute(ActionCommand::Click { target, button }) }
    pub fn drag(&self, from: Point, to: Point) -> Result<(), ActionError> { self.execute(ActionCommand::Drag { from, to }) }
    /// Stop the executor thread gracefully.
    pub fn shutdown(&mut self) {
        let (reply, receiver) = std::sync::mpsc::channel();
        if self.tx.send(ActorMessage::Shutdown(reply)).is_ok() { let _ = receiver.recv_timeout(Duration::from_millis(2000)); }
        if let Some(handle) = self.handle.take() { let _ = handle.join(); }
        self.shutdown.store(true, std::sync::atomic::Ordering::Release);
    }
}
impl Drop for ActionActor {
    fn drop(&mut self) { if self.handle.is_some() { self.shutdown(); } }
}
fn thread_gone() -> ActionError { ActionError::Backend("动作执行线程已退出".to_string()) }
fn run_command(driver: &mut dyn InputDriver, command: &ActionCommand) -> Result<(), ActionError> {
    match command {
        ActionCommand::Focus => driver.focus(),
        ActionCommand::MoveTo(point) => driver.move_to(*point),
        ActionCommand::Click { target, button } => driver.click(*target, *button),
        ActionCommand::Drag { from, to } => driver.drag(*from, *to),
        ActionCommand::PressKey(vk) => driver.press_key(*vk),
        ActionCommand::Scroll(delta) => driver.scroll(*delta),
    }
}
/// Build the driver for `cfg`: dry-run records only; non-Windows falls back to it.
pub fn build_executor(cfg: &ActionConfig) -> Box<dyn InputDriver> { build_executor_with_abort(cfg, None) }
pub fn build_executor_with_abort(cfg: &ActionConfig, abort_flag: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>) -> Box<dyn InputDriver> {
    build_executor_with_dry_run(cfg, abort_flag, None)
}
/// Build the driver while keeping `dry_run` bound to the shared live authority.
pub fn build_executor_with_dry_run(cfg: &ActionConfig, abort_flag: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>, dry_run_flag: Option<DryRunFlag>) -> Box<dyn InputDriver> {
    let cfg = cfg.sanitized();
    #[cfg(windows)]
    {
        // `cfg.dry_run` is the launch-time floor; runtime tightening/relaxation is governed
        // dynamically by `dry_run_flag` inside `Win32InputDriver::is_dry_run()`.
        let live = !cfg.dry_run;
        if live {
            let mut driver = Win32InputDriver::new(cfg.clone());
            if let Some(flag) = abort_flag { driver = driver.with_abort_flag(flag); }
            if let Some(flag) = dry_run_flag { driver = driver.with_dry_run_flag(flag); }
            return Box::new(driver);
        }
    }
    let _ = abort_flag;
    let mut driver = DryRunInputDriver::new(cfg);
    if let Some(flag) = dry_run_flag { driver = driver.with_dry_run_flag(flag); }
    Box::new(driver)
}
#[cfg(test)]
mod tests {
    use super::*;
    fn wm() -> WindMouse { WindMouse::with_defaults() }
    #[test]
    fn windmouse_trajectory_is_exact_bounded_and_seeded() {
        let (start, end) = (Point::new(100, 100), Point::new(800, 500)); let path = wm().generate_path_seeded(42, start, end);
        assert!(path.len() > 2); assert_eq!((path.first().copied(), path.last().copied()), (Some(start), Some(end)));
        assert_eq!(path, wm().generate_path_seeded(42, start, end)); assert_ne!(path, wm().generate_path_seeded(43, start, end));
        let (origin, far) = (Point::zero(), Point::new(1800, 1000)); let long = wm().generate_path_seeded(7, origin, far);
        assert!(long.windows(2).all(|w| (w[1].x - w[0].x).abs() <= 46 && (w[1].y - w[0].y).abs() <= 46)); assert!(long.last().unwrap().distance_to(far) < long[0].distance_to(far));
    }
    #[test]
    fn windmouse_degenerate_and_linear_fallbacks() {
        let p = Point::new(500, 500); assert_eq!(wm().generate_path_seeded(1, p, p), vec![p, p]);
        let near = Point::new(500, 501); assert_eq!(wm().generate_path_seeded(1, p, near).last().copied(), Some(near)); let line = wm().generate_linear_path(Point::new(0, 0), Point::new(100, 50), 10);
        assert_eq!((line.first().copied(), line.last().copied()), (Some(Point::new(0, 0)), Some(Point::new(100, 50))));
        assert_eq!(WindMouse::path_bounds(&[Point::new(5, 9), Point::new(-3, 40)]), Rect::new(-3, 9, 5, 40)); assert_eq!(WindMouse::path_bounds(&[]), Rect::default());
    }
    #[test]
    fn precise_sleep_and_recorder_are_bounded() {
        let start = Instant::now(); precise_sleep(Duration::from_millis(3)); let elapsed = start.elapsed(); assert!(elapsed >= Duration::from_millis(2) && elapsed < Duration::from_millis(40));
        drop((TimerResolution::acquire(), TimerResolution::acquire())); let mut rec = DryRunRecorder::new(2);
        for vk in 1u16..=3 { rec.push(ActionRecord::Key { vk, scan: 0, hold_ms: 1.0 }); }
        assert_eq!((rec.len(), rec.count_of("key")), (2, 2));
        match rec.last().unwrap() { ActionRecord::Key { vk, .. } => assert_eq!(*vk, 3), other => panic!("unexpected record {other:?}") }
        assert!(rec.to_json().is_array()); assert_eq!(rec.drain().len(), 2); assert!(rec.is_empty());
    }
    #[test]
    fn dry_run_driver_records_without_injection() {
        let mut driver = DryRunInputDriver::new(ActionConfig::dry_run()).with_seed(5); driver.move_to(Point::new(400, 300)).unwrap();
        driver.click(Point::new(410, 310), ClickButton::Left).unwrap(); driver.drag(Point::new(600, 400), Point::new(700, 420)).unwrap();
        driver.press_key(VK_V).unwrap(); driver.scroll(-WHEEL_DELTA).unwrap();
        assert_eq!(driver.records().len(), 6); assert_eq!((driver.recorder().count_of("click"), driver.recorder().count_of("drag")), (1, 1));
        assert_eq!(driver.cursor(), Point::new(700, 420)); assert!(driver.config().dry_run);
    }
    #[test]
    fn click_modes_config_and_foreground_guard() {
        assert_eq!(ClickMode::parse("FAST_RESTORE"), ClickMode::FastRestore); assert_eq!(ClickMode::parse("background"), ClickMode::FastRestore);
        assert_eq!(ClickMode::parse("post_message"), ClickMode::FastRestore); assert_eq!(ClickMode::parse("physical"), ClickMode::Physical);
        assert_eq!(ClickMode::parse("garbage"), ClickMode::Physical); assert_eq!((ClickMode::FastRestore.as_str(), ClickButton::Middle.as_str()), ("fast_restore", "middle"));
        let cfg = ActionConfig::default().with_hwnd(42).with_click_mode(ClickMode::FastRestore); assert_eq!((cfg.target_hwnd, cfg.click_mode), (Some(42), ClickMode::FastRestore));
        assert!(cfg.live_input_enabled() && !ActionConfig::dry_run().live_input_enabled()); assert!(ensure_foreground(&ActionConfig::dry_run(), "click").is_ok());
        let result = ensure_foreground(&ActionConfig::default(), "click"); let exists = crate::game_window::probe_game_window(&crate::game_window::MatchConfig::default()).hwnd.is_some();
        if exists { assert!(matches!(result, Ok(()) | Err(ActionError::WindowNotForeground { .. }))); }
        else { assert!(matches!(result, Err(ActionError::WindowNotFound) | Err(ActionError::WindowInvalid(_)))); }
        let message = ActionError::WindowNotForeground { action: "click" }.to_string(); assert!(message.contains("click") && message.contains("前台"));
    }
    #[test]
    fn numeric_bounds_are_clamped_and_defaults_are_stable() {
        // Defaults must survive clamping untouched, otherwise behaviour silently shifts.
        assert_eq!(ActionConfig::default().sanitized(), ActionConfig::default());
        assert_eq!(WindMouseConfig::default().sanitized(), WindMouseConfig::default());
        let broken = ActionConfig {
            drag_duration_s: f64::NAN, key_hold_s: -5.0, move_settle_s: f64::INFINITY,
            click_min_delay_ms: -1.0, click_max_delay_ms: f64::NAN, click_delay_sigma_ms: f64::NEG_INFINITY,
            retries: 99, windmouse: WindMouseConfig { gravity: f64::NAN, max_step: 1e9, ..WindMouseConfig::default() },
            ..ActionConfig::default()
        };
        let fixed = broken.sanitized();
        assert_eq!(fixed.drag_duration_s, ActionConfig::default().drag_duration_s, "NaN 拖拽时长回落到默认值而不是传给 Duration::from_secs_f64");
        assert_eq!(fixed.key_hold_s, KEY_HOLD_RANGE_S.0);
        assert_eq!(fixed.move_settle_s, 0.02);
        assert_eq!(fixed.click_min_delay_ms, CLICK_DELAY_RANGE_MS.0);
        assert_eq!(fixed.click_max_delay_ms, 85.0);
        assert_eq!(fixed.click_delay_sigma_ms, 8.0);
        assert_eq!(fixed.retries, MAX_RETRIES);
        assert_eq!((fixed.windmouse.gravity, fixed.windmouse.max_step), (9.0, 44.5));
        // A negative drag duration used to panic inside `Duration::from_secs_f64`.
        let clamped = ActionConfig { drag_duration_s: -3.0, ..ActionConfig::default() }.sanitized();
        assert_eq!(clamped.drag_duration_s, DRAG_DURATION_RANGE_S.0);
        assert!(Duration::from_secs_f64(clamped.drag_duration_s / 7.0) > Duration::ZERO);
    }
    #[test]
    fn shared_dry_run_flag_is_the_single_authority() {
        let flag = Arc::new(AtomicBool::new(false));
        let mut driver = DryRunInputDriver::new(ActionConfig::default()).with_dry_run_flag(Arc::clone(&flag));
        assert!(driver.is_dry_run(), "dry-run 驱动器永不注入");
        assert!(driver.config().dry_run);
        driver.click(Point::new(10, 10), ClickButton::Left).expect("dry-run click");
        let shared = Arc::new(AtomicBool::new(true));
        let mut actor = ActionActor::spawn_with_state(ActionConfig::default(), None, Arc::clone(&shared));
        assert!(actor.dry_run(), "外部共享标志为 true 时演员必须处于演练态");
        assert!(Arc::ptr_eq(&actor.dry_run_flag(), &shared), "演员必须持有同一个 dry_run 权威句柄");
        assert!(actor.execute(ActionCommand::MoveTo(Point::new(5, 5))).is_ok(), "演练态下命令仍然回执");
        actor.shutdown();
    }
    #[cfg(windows)]
    #[test]
    fn win32_driver_re_reads_the_shared_dry_run_flag() {
        let flag = Arc::new(AtomicBool::new(false));
        let driver = Win32InputDriver::new(ActionConfig::default()).with_dry_run_flag(Arc::clone(&flag));
        assert!(!driver.is_dry_run(), "未收紧时按配置以实时模式构造");
        flag.store(true, Ordering::Release);
        assert!(driver.is_dry_run(), "启动后收紧 dry_run 必须立即生效（无需重启演员线程）");
        // The launch-time config is a floor: a live config stays dry even if the flag is cleared.
        let pinned = Win32InputDriver::new(ActionConfig::dry_run()).with_dry_run_flag(Arc::new(AtomicBool::new(false)));
        assert!(pinned.is_dry_run());
    }
}
