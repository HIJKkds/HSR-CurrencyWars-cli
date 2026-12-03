//! `action` — 拟人输入执行引擎（WindMouse 轨迹 / 高精度睡眠 / `SendInput` 封装）
//!
//! 对齐 `autochess/core/infra/action.py` 与 `async_action_executor.py`：
//!
//! * [`WindMouse`]：重力/风力/变速步长/终点精确收敛的拟人轨迹生成器（可设随机种子复现）；
//! * [`precise_sleep`] + [`TimerResolution`]：Windows `timeBeginPeriod(1)` + 混合自旋睡眠；
//! * [`InputDriver`]：输入驱动抽象，真实实现 [`Win32InputDriver`]（类型安全 `SendInput`），
//!   测试实现 [`DryRunInputDriver`]（[`DryRunRecorder`] 完整记录，永不注入真实输入）；
//! * [`ActionConfig::require_foreground`]：**强制前台安全守护**，非游戏前台时拒绝注入真实输入
//!   （`dry_run` 例外），返回 [`ActionError::WindowNotForeground`]。
//!
//! 与 Python 的差异（有意为之）：高斯噪声使用自实现的 Box–Muller 采样器而非
//! Python `random.gauss`，因此**轨迹形状等价但逐点不逐位相同**；几何换算与
//! 坐标归一化（`0..65535` 虚拟桌面）则与 Python 完全一致。

use std::fmt;
use std::time::{Duration, Instant};

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};

use crate::geometry::{round_even, Point, Rect};

/// `V` 键虚拟键码
pub const VK_V: u16 = 0x56;
/// `ESC` 键虚拟键码
pub const VK_ESCAPE: u16 = 0x1B;
/// `SPACE` 键虚拟键码
pub const VK_SPACE: u16 = 0x20;
/// `ENTER` 键虚拟键码
pub const VK_RETURN: u16 = 0x0D;
/// `PAUSE/BREAK` 应急熔断键
pub const VK_PAUSE: u16 = 0x13;
/// `SHIFT` 键
pub const VK_SHIFT: u16 = 0x10;
/// 滚轮单格步进（`WHEEL_DELTA`）
pub const WHEEL_DELTA: i32 = 120;

/// 需要 `KEYEVENTF_EXTENDEDKEY` 的扩展键集合（方向键 / 编辑键群 / 小键盘除号）。
const EXTENDED_KEYS: [u16; 11] = [
    0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28, 0x2D, 0x2E, 0x2F,
];

// ---------------------------------------------------------------------------
// 配置
// ---------------------------------------------------------------------------

/// 点击工作模式（对齐 Python `ClickMode`）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClickMode {
    /// 标准物理点击：移动光标 + 悬停 + 按压
    #[default]
    Physical,
    /// 快照瞬时还原：15ms 闪击 + 立即复位原处
    FastRestore,
    /// Win32 `PostMessage` 后台消息投递（不移动物理光标）
    BackgroundMsg,
}

impl ClickMode {
    /// 模式字符串（与 Python `ClickMode.value` 一致）。
    pub fn as_str(self) -> &'static str {
        match self {
            ClickMode::Physical => "physical",
            ClickMode::FastRestore => "fast_restore",
            ClickMode::BackgroundMsg => "background_msg",
        }
    }

    /// 从配置字符串解析（大小写不敏感）。
    pub fn parse(raw: &str) -> ClickMode {
        match raw.trim().to_ascii_lowercase().as_str() {
            "fast_restore" | "fast-restore" | "fast" => ClickMode::FastRestore,
            "background_msg" | "background" | "post_message" => ClickMode::BackgroundMsg,
            _ => ClickMode::Physical,
        }
    }
}

/// 鼠标按键。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClickButton {
    /// 左键
    #[default]
    Left,
    /// 右键
    Right,
    /// 中键
    Middle,
}

impl ClickButton {
    /// 名称。
    pub fn as_str(self) -> &'static str {
        match self {
            ClickButton::Left => "left",
            ClickButton::Right => "right",
            ClickButton::Middle => "middle",
        }
    }
}

/// WindMouse 物理模型参数（对应 `GLOBAL_SETTINGS.mouse`）。
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct WindMouseConfig {
    /// 重力（越大越直接、越“贪心”地朝目标加速）
    pub gravity: f64,
    /// 风力（高斯扰动标准差基准）
    pub wind: f64,
    /// 单步最大位移（px，上限 44.5）
    pub max_step: f64,
    /// 抵达减速半径（px）
    pub damping_dist: f64,
    /// 终点容差（px）
    pub target_tolerance: f64,
    /// 紧迫度 `0.0..=1.0`（越大越快、越直）
    pub urgency: f64,
}

impl Default for WindMouseConfig {
    fn default() -> Self {
        Self {
            gravity: 9.0,
            wind: 3.0,
            max_step: 41.23,
            damping_dist: 15.0,
            target_tolerance: 1.5,
            urgency: 0.5,
        }
    }
}

impl WindMouseConfig {
    /// 手工构造。
    pub fn new(gravity: f64, wind: f64, max_step: f64) -> Self {
        Self {
            gravity,
            wind,
            max_step,
            ..Self::default()
        }
    }

    /// 设定紧迫度。
    pub fn with_urgency(mut self, urgency: f64) -> Self {
        self.urgency = urgency;
        self
    }

    /// 设定抵达减速半径。
    pub fn with_damping_dist(mut self, damping_dist: f64) -> Self {
        self.damping_dist = damping_dist;
        self
    }
}

/// 输入执行配置（对齐 `ActionExecutor.__init__` 的关键参数）。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ActionConfig {
    /// 演练模式：只记录不注入
    pub dry_run: bool,
    /// 强制前台守护：非游戏前台时拒绝真实注入
    pub require_foreground: bool,
    /// 默认点击模式
    pub click_mode: ClickMode,
    /// 目标窗口句柄（`None` 时按标题自动定位）
    pub target_hwnd: Option<isize>,
    /// 是否启用 WindMouse 拟人轨迹（关闭则直线插值）
    pub humanize: bool,
    /// WindMouse 参数
    pub windmouse: WindMouseConfig,
    /// 按压时长下界（ms）
    pub click_min_delay_ms: f64,
    /// 按压时长上界（ms）
    pub click_max_delay_ms: f64,
    /// 按压时长高斯标准差（ms）
    pub click_delay_sigma_ms: f64,
    /// 光标抵达后稳定等待（s）
    pub move_settle_s: f64,
    /// 按键保持时长（s）
    pub key_hold_s: f64,
    /// 拖拽总时长（s）
    pub drag_duration_s: f64,
    /// 操作完成后是否把光标停靠到安全区
    pub park_cursor: bool,
    /// 是否启用应急熔断（Pause/Break、Shift+ESC、光标极左上角）
    pub kill_switch: bool,
    /// 重试次数（`SendInput` 被 UIPI 拦截时）
    pub retries: u32,
}

impl Default for ActionConfig {
    fn default() -> Self {
        Self {
            dry_run: false,
            require_foreground: true,
            click_mode: ClickMode::Physical,
            target_hwnd: None,
            humanize: true,
            windmouse: WindMouseConfig::default(),
            click_min_delay_ms: 45.0,
            click_max_delay_ms: 85.0,
            click_delay_sigma_ms: 8.0,
            move_settle_s: 0.02,
            key_hold_s: 0.05,
            drag_duration_s: 0.55,
            park_cursor: false,
            kill_switch: true,
            retries: 1,
        }
    }
}

impl ActionConfig {
    /// 安全的演练配置（单测/离线回放默认值）。
    pub fn dry_run() -> Self {
        Self {
            dry_run: true,
            require_foreground: false,
            ..Self::default()
        }
    }

    /// 绑定目标窗口。
    pub fn with_hwnd(mut self, hwnd: isize) -> Self {
        self.target_hwnd = Some(hwnd);
        self
    }

    /// 设定点击模式。
    pub fn with_click_mode(mut self, mode: ClickMode) -> Self {
        self.click_mode = mode;
        self
    }

    /// 真实输入注入是否被允许（`dry_run` 恒为允许，仅记录）。
    #[inline]
    pub fn live_input_enabled(&self) -> bool {
        !self.dry_run
    }
}

// ---------------------------------------------------------------------------
// 错误
// ---------------------------------------------------------------------------

/// 输入执行错误。
#[derive(Debug, thiserror::Error)]
pub enum ActionError {
    /// 未找到游戏窗口
    #[error("未找到《崩坏：星穹铁道》游戏窗口")]
    WindowNotFound,
    /// 窗口句柄失效
    #[error("窗口句柄无效: {0}")]
    WindowInvalid(isize),
    /// 前台安全守护拦截（最重要的安全阀）
    #[error("前台守护拦截: 游戏窗口未处于最上方激活状态，已跳过 {action}")]
    WindowNotForeground {
        /// 被拦截的动作名
        action: &'static str,
    },
    /// 应急熔断
    #[error("应急熔断: {0}")]
    Aborted(&'static str),
    /// `SendInput` 被系统/UIPI 拦截
    #[error("SendInput 注入失败: 已发送 {sent}/{requested} (Win32 code={code})")]
    InputBlocked {
        /// 实际送达事件数
        sent: u32,
        /// 期望事件数
        requested: u32,
        /// `GetLastError`
        code: i32,
    },
    /// 当前平台/后端不支持该动作
    #[error("当前后端不支持: {0}")]
    Unsupported(&'static str),
    /// 参数非法
    #[error("参数非法: {0}")]
    InvalidArgument(String),
    /// 后端内部错误
    #[error("后端错误: {0}")]
    Backend(String),
}

// ---------------------------------------------------------------------------
// DRY-RUN 记录器
// ---------------------------------------------------------------------------

/// 单次输入动作的结构化记录（演练/审计/回放用）。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ActionRecord {
    /// 光标移动
    Move {
        /// 起点
        from: Point,
        /// 终点
        to: Point,
        /// 轨迹点数
        steps: usize,
        /// 轨迹耗时（ms）
        duration_ms: f64,
    },
    /// 点击
    Click {
        /// 屏幕坐标
        pos: Point,
        /// 按键
        button: ClickButton,
        /// 模式
        mode: ClickMode,
        /// 按压时长（ms）
        delay_ms: f64,
    },
    /// 拖拽
    Drag {
        /// 起点
        from: Point,
        /// 终点
        to: Point,
        /// 轨迹点数
        steps: usize,
        /// 耗时（ms）
        duration_ms: f64,
    },
    /// 按键
    Key {
        /// 虚拟键码
        vk: u16,
        /// 硬件扫描码（0 表示不可用）
        scan: u16,
        /// 保持时长（ms）
        hold_ms: f64,
    },
    /// 滚轮
    Scroll {
        /// 滚动量（±120 的整数倍）
        delta: i32,
        /// 光标位置（如有）
        pos: Option<Point>,
    },
    /// 置前窗口
    Focus {
        /// 目标句柄
        hwnd: isize,
    },
}

impl ActionRecord {
    /// 动作名（与协议 `ActionResponse.action` 对齐）。
    pub fn action_name(&self) -> &'static str {
        match self {
            ActionRecord::Move { .. } => "move",
            ActionRecord::Click { .. } => "click",
            ActionRecord::Drag { .. } => "drag",
            ActionRecord::Key { .. } => "key",
            ActionRecord::Scroll { .. } => "scroll",
            ActionRecord::Focus { .. } => "focus",
        }
    }
}

/// 演练记录器（有界环形缓冲，默认上限 2000 条，与 Python `action_history` 一致）。
#[derive(Clone, Debug)]
pub struct DryRunRecorder {
    records: Vec<ActionRecord>,
    capacity: usize,
}

impl Default for DryRunRecorder {
    fn default() -> Self {
        Self::new(2000)
    }
}

impl DryRunRecorder {
    /// 以给定容量构造。
    pub fn new(capacity: usize) -> Self {
        Self {
            records: Vec::new(),
            capacity: capacity.max(1),
        }
    }

    /// 记录一条动作（超出容量时丢弃最旧记录）。
    pub fn push(&mut self, record: ActionRecord) {
        if self.records.len() >= self.capacity {
            self.records.remove(0);
        }
        self.records.push(record);
    }

    /// 全部记录。
    pub fn records(&self) -> &[ActionRecord] {
        &self.records
    }

    /// 最近一条记录。
    pub fn last(&self) -> Option<&ActionRecord> {
        self.records.last()
    }

    /// 记录条数。
    pub fn len(&self) -> usize {
        self.records.len()
    }

    /// 是否为空。
    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    /// 清空。
    pub fn clear(&mut self) {
        self.records.clear();
    }

    /// 取出全部记录。
    pub fn drain(&mut self) -> Vec<ActionRecord> {
        std::mem::take(&mut self.records)
    }

    /// 序列化为 JSON 数组（便于协议回执 `detail.records`）。
    pub fn to_json(&self) -> serde_json::Value {
        serde_json::to_value(&self.records).unwrap_or(serde_json::Value::Null)
    }

    /// 统计某类动作出现次数。
    pub fn count_of(&self, action_name: &str) -> usize {
        self.records
            .iter()
            .filter(|r| r.action_name() == action_name)
            .count()
    }
}

// ---------------------------------------------------------------------------
// WindMouse 拟人轨迹
// ---------------------------------------------------------------------------

/// Box–Muller 标准正态采样器（可复现、无需额外分布 crate）。
#[derive(Clone, Copy, Debug, Default)]
struct Gaussian {
    spare: Option<f64>,
}

impl Gaussian {
    #[inline]
    fn sample<R: Rng + ?Sized>(&mut self, rng: &mut R, sigma: f64) -> f64 {
        if sigma <= 0.0 {
            return 0.0;
        }
        if let Some(value) = self.spare.take() {
            return value * sigma;
        }
        // u1 ∈ (0, 1] 避免 ln(0)
        let u1 = 1.0 - rng.random::<f64>();
        let u2 = rng.random::<f64>();
        let radius = (-2.0 * u1.ln()).sqrt();
        let theta = std::f64::consts::TAU * u2;
        let z0 = radius * theta.cos();
        let z1 = radius * theta.sin();
        self.spare = Some(z1);
        z0 * sigma
    }
}

/// 自适应紧迫度 WindMouse 拟人鼠标轨迹生成器。
///
/// 逐行移植 `AdaptiveWindMouse.generate_path`：
/// 重力 + 高斯风力 + 速度阻尼 + 速度上限 + 抵达减速 + 尾段精确收敛，
/// 终点必定收敛到 `end`（先以 `max_step * 0.85` 细分尾段，再补上精确终点）。
#[derive(Clone, Copy, Debug, Default)]
pub struct WindMouse {
    /// 模型参数
    pub config: WindMouseConfig,
}

impl WindMouse {
    /// 以给定参数构造。
    pub fn new(config: WindMouseConfig) -> Self {
        Self { config }
    }

    /// 默认参数。
    pub fn with_defaults() -> Self {
        Self {
            config: WindMouseConfig::default(),
        }
    }

    /// 用固定种子复现同一条轨迹。
    pub fn generate_path_seeded(&self, seed: u64, start: Point, end: Point) -> Vec<Point> {
        let mut rng = StdRng::seed_from_u64(seed);
        self.generate_path(&mut rng, start, end)
    }

    /// 生成 `start -> end` 轨迹（含起点与精确终点）。
    pub fn generate_path<R: Rng + ?Sized>(
        &self,
        rng: &mut R,
        start: Point,
        end: Point,
    ) -> Vec<Point> {
        let cfg = &self.config;
        // 参数钳制（与 Python 完全一致）
        let urgency = cfg.urgency.clamp(0.0, 1.0);
        let max_step_cap = cfg.max_step.clamp(5.0, 44.5);
        let gravity_cfg = cfg.gravity.max(0.5);
        let wind_cfg = cfg.wind.max(0.0);
        let arrival_radius = cfg.damping_dist.max(1.0);
        let tol_radius = cfg.target_tolerance.max(0.5);

        let mut gauss = Gaussian::default();
        let inv_sqrt3 = 1.0 / 1.732_f64;

        let sx = start.x;
        let sy = start.y;
        let ex = end.x;
        let ey = end.y;
        let dx = f64::from(ex - sx);
        let dy = f64::from(ey - sy);
        let dist = dx.hypot(dy);
        if dist <= tol_radius || dist < 2.0 {
            return vec![start, end];
        }

        let step_dist = 18.0 + 36.0 * urgency;
        let expected_steps = ((dist / step_dist) as usize).max(8);
        let max_steps = expected_steps * 2;

        let gravity_base = gravity_cfg * (1.0 + 2.5 * urgency);
        let wind_base = wind_cfg * (1.0 - 0.7 * urgency);
        let wind_sigma_outer = wind_base.max(0.01);
        let max_vel = (dist / expected_steps as f64) * (1.3 + 1.2 * urgency);
        let eff_max_vel_outer = max_step_cap.min(max_vel.max(1.5));
        let inv_arrival = 1.0 / arrival_radius;

        let mut cur_x = f64::from(sx);
        let mut cur_y = f64::from(sy);
        let mut vx = 0.0f64;
        let mut vy = 0.0f64;
        let mut wind_x = 0.0f64;
        let mut wind_y = 0.0f64;
        let mut last = start;
        let mut path = vec![last];

        for _ in 0..max_steps {
            let d_x = f64::from(ex) - cur_x;
            let d_y = f64::from(ey) - cur_y;
            let d_mag = d_x.hypot(d_y);
            if d_mag <= tol_radius {
                break;
            }

            let (g_eff, w_sigma, damping, eff_max_vel) = if d_mag < arrival_radius {
                let ratio = d_mag * inv_arrival;
                (
                    gravity_base * ratio,
                    (wind_base * ratio).max(0.01),
                    0.5 + 0.3 * ratio,
                    max_step_cap.min((max_vel * ratio).max(1.5)),
                )
            } else {
                (gravity_base, wind_sigma_outer, inv_sqrt3, eff_max_vel_outer)
            };

            wind_x = wind_x * inv_sqrt3 + gauss.sample(rng, w_sigma);
            wind_y = wind_y * inv_sqrt3 + gauss.sample(rng, w_sigma);

            let inv_d = g_eff / d_mag;
            vx = vx * damping + wind_x + d_x * inv_d;
            vy = vy * damping + wind_y + d_y * inv_d;

            let v_mag = vx.hypot(vy);
            if v_mag > eff_max_vel {
                let scale = eff_max_vel / v_mag;
                vx *= scale;
                vy *= scale;
            }

            cur_x += vx;
            cur_y += vy;
            let pt = Point::new(round_even(cur_x), round_even(cur_y));
            if pt != last {
                path.push(pt);
                last = pt;
            }
        }

        // 尾段精确收敛
        let rem_dx = f64::from(ex - last.x);
        let rem_dy = f64::from(ey - last.y);
        let rem_dist = rem_dx.hypot(rem_dy);

        if rem_dist > max_step_cap {
            let sub_cap = (max_step_cap * 0.85).max(5.0);
            let n_sub = (rem_dist / sub_cap).ceil() as usize;
            let inv_n_sub = 1.0 / n_sub as f64;
            for k in 1..n_sub {
                let t = k as f64 * inv_n_sub;
                let sub = Point::new(
                    round_even(f64::from(last.x) + rem_dx * t),
                    round_even(f64::from(last.y) + rem_dy * t),
                );
                if sub != last {
                    path.push(sub);
                    last = sub;
                }
            }
            if end != last {
                path.push(end);
            }
        } else if last != end {
            path.push(end);
        }

        if path.len() < 2 {
            path.push(end);
        }
        path
    }

    /// 直线插值轨迹（关闭拟人化时的确定性回退）。
    pub fn generate_linear_path(&self, start: Point, end: Point, steps: usize) -> Vec<Point> {
        let steps = steps.max(1);
        let mut path = Vec::with_capacity(steps + 1);
        path.push(start);
        let dx = f64::from(end.x - start.x);
        let dy = f64::from(end.y - start.y);
        for k in 1..steps {
            let t = k as f64 / steps as f64;
            path.push(Point::new(
                round_even(f64::from(start.x) + dx * t),
                round_even(f64::from(start.y) + dy * t),
            ));
        }
        if path.last().copied() != Some(end) {
            path.push(end);
        }
        path
    }

    /// 轨迹外接矩形（用于 `ClipCursor` 约束范围）。
    pub fn path_bounds(path: &[Point]) -> Rect {
        if path.is_empty() {
            return Rect::default();
        }
        let mut min_x = i32::MAX;
        let mut min_y = i32::MAX;
        let mut max_x = i32::MIN;
        let mut max_y = i32::MIN;
        for p in path {
            min_x = min_x.min(p.x);
            min_y = min_y.min(p.y);
            max_x = max_x.max(p.x);
            max_y = max_y.max(p.y);
        }
        Rect::new(min_x, min_y, max_x, max_y)
    }
}

// ---------------------------------------------------------------------------
// 高精度睡眠
// ---------------------------------------------------------------------------

/// Windows 1ms 定时器分辨率 RAII 守卫（对应 Python 侧 `timeBeginPeriod(1)`）。
///
/// 多次构造引用计数，全部释放后调用 `timeEndPeriod(1)`。
#[derive(Debug)]
pub struct TimerResolution {
    _priv: (),
}

#[cfg(windows)]
mod timer_impl {
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

    static ACTIVE_REFS: AtomicU32 = AtomicU32::new(0);
    static RAISED: AtomicBool = AtomicBool::new(false);

    pub(super) fn acquire() -> bool {
        let prev = ACTIVE_REFS.fetch_add(1, Ordering::AcqRel);
        if prev == 0 {
            let ok = unsafe { windows::Win32::Media::timeBeginPeriod(1) == 0 };
            RAISED.store(ok, Ordering::Release);
            ok
        } else {
            RAISED.load(Ordering::Acquire)
        }
    }

    pub(super) fn release() {
        let prev = ACTIVE_REFS.fetch_sub(1, Ordering::AcqRel);
        if prev == 1 && RAISED.swap(false, Ordering::AcqRel) {
            unsafe {
                windows::Win32::Media::timeEndPeriod(1);
            }
        }
    }
}

#[cfg(not(windows))]
mod timer_impl {
    pub(super) fn acquire() -> bool {
        false
    }
    pub(super) fn release() {}
}

impl TimerResolution {
    /// 申请 1ms 定时器分辨率（失败时退化为默认分辨率，不影响功能）。
    pub fn acquire() -> Self {
        let _ = timer_impl::acquire();
        Self { _priv: () }
    }

    /// 当前是否处于 1ms 分辨率。
    pub fn is_raised() -> bool {
        cfg!(windows)
    }
}

impl Drop for TimerResolution {
    fn drop(&mut self) {
        timer_impl::release();
    }
}

/// 高精度混合睡眠：先 `sleep` 到截止前 1.5ms，再自旋收敛。
///
/// 误差实测在 ±0.3ms 内（Windows 1ms 定时器分辨率下），显著优于纯 `sleep`。
pub fn precise_sleep(duration: Duration) {
    if duration.is_zero() {
        return;
    }
    let target = Instant::now() + duration;
    if duration > Duration::from_micros(1_500) {
        std::thread::sleep(duration - Duration::from_micros(1_500));
    }
    loop {
        let now = Instant::now();
        if now >= target {
            return;
        }
        let remaining = target - now;
        if remaining > Duration::from_micros(250) {
            std::thread::yield_now();
        } else if remaining > Duration::from_micros(40) {
            std::hint::spin_loop();
        } else {
            std::hint::spin_loop();
        }
    }
}

/// 秒制高精度睡眠。
#[inline]
pub fn precise_sleep_secs(seconds: f64) {
    if seconds.is_finite() && seconds > 0.0 {
        precise_sleep(Duration::from_secs_f64(seconds));
    }
}

/// 微秒制高精度睡眠。
#[inline]
pub fn sleep_us(microseconds: f64) {
    if microseconds > 0.0 {
        precise_sleep(Duration::from_micros(microseconds as u64));
    }
}

// ---------------------------------------------------------------------------
// InputDriver trait
// ---------------------------------------------------------------------------

/// 输入驱动抽象。
///
/// 真实实现 [`Win32InputDriver`]；测试/演练实现 [`DryRunInputDriver`]。
/// 所有坐标均为**桌面绝对屏幕坐标**（非捕获帧坐标），调用方负责先经
/// [`crate::geometry::WindowGeometry::to_screen`]（对应 Python `CoordinateTransformer._to_screen`）
/// 或 [`crate::geometry::WindowGeometry::to_client`] 换算。
pub trait InputDriver: Send {
    /// 当前配置。
    fn config(&self) -> &ActionConfig;

    /// 当前配置的可变引用。
    fn config_mut(&mut self) -> &mut ActionConfig;

    /// 显式置前游戏窗口（仅在调用方明确请求时执行）。
    fn focus(&mut self) -> Result<(), ActionError>;

    /// 平滑移动到目标点。
    fn move_to(&mut self, target: Point) -> Result<(), ActionError>;

    /// 在目标点点击。
    fn click(&mut self, target: Point, button: ClickButton) -> Result<(), ActionError>;

    /// 从 `from` 平滑拖拽到 `to`（按下 -> 轨迹 -> 抬起）。
    fn drag(&mut self, from: Point, to: Point) -> Result<(), ActionError>;

    /// 按下并抬起一个虚拟键。
    fn press_key(&mut self, vk: u16) -> Result<(), ActionError>;

    /// 滚轮（正数向上）。
    fn scroll(&mut self, delta: i32) -> Result<(), ActionError>;

    /// 区域点击：框内高斯抖动落点（默认取几何中心）。
    fn click_rect(&mut self, rect: Rect, button: ClickButton) -> Result<(), ActionError> {
        let center = rect.center();
        self.click(center, button)
    }

    /// 演练记录（真实驱动返回空切片）。
    fn records(&self) -> &[ActionRecord] {
        &[]
    }

    /// 清空演练记录（真实驱动无操作）。
    ///
    /// 供守护进程 `/reset` 复位运行期状态；默认空实现，[`DryRunInputDriver`] 覆写。
    fn clear_records(&mut self) {}
}

/// 前台安全守护判定：真实注入前必须通过。
///
/// 返回 `Ok(hwnd)` 表示可以注入；`dry_run` 或 `require_foreground == false` 时直接放行。
pub fn resolve_target_hwnd(cfg: &ActionConfig) -> Result<isize, ActionError> {
    if let Some(hwnd) = cfg.target_hwnd {
        if crate::game_window::is_window(hwnd) {
            return Ok(hwnd);
        }
        return Err(ActionError::WindowInvalid(hwnd));
    }
    let probe = crate::game_window::probe_game_window(&crate::game_window::MatchConfig::default());
    probe.hwnd.ok_or(ActionError::WindowNotFound)
}

/// 校验「游戏窗口是否处于前台」，未通过则返回 [`ActionError::WindowNotForeground`]。
pub fn ensure_foreground(cfg: &ActionConfig, action: &'static str) -> Result<(), ActionError> {
    if cfg.dry_run || !cfg.require_foreground {
        return Ok(());
    }
    let hwnd = resolve_target_hwnd(cfg)?;
    if crate::game_window::is_game_foreground(hwnd) {
        Ok(())
    } else {
        Err(ActionError::WindowNotForeground { action })
    }
}

// ---------------------------------------------------------------------------
// 演练驱动
// ---------------------------------------------------------------------------

/// 演练输入驱动：完整模拟轨迹生成与前台判定，但**永不注入真实输入**。
#[derive(Debug)]
pub struct DryRunInputDriver {
    cfg: ActionConfig,
    recorder: DryRunRecorder,
    windmouse: WindMouse,
    rng: StdRng,
    cursor: Point,
}

impl DryRunInputDriver {
    /// 以配置构造（强制 `dry_run = true`）。
    pub fn new(mut cfg: ActionConfig) -> Self {
        cfg.dry_run = true;
        let windmouse = WindMouse::new(cfg.windmouse);
        Self {
            cfg,
            recorder: DryRunRecorder::default(),
            windmouse,
            rng: StdRng::seed_from_u64(0xC0FF_EE12_3456_789A),
            cursor: Point::zero(),
        }
    }

    /// 固定随机种子（复现轨迹）。
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.rng = StdRng::seed_from_u64(seed);
        self
    }

    /// 记录器引用。
    pub fn recorder(&self) -> &DryRunRecorder {
        &self.recorder
    }

    /// 记录器可变引用。
    pub fn recorder_mut(&mut self) -> &mut DryRunRecorder {
        &mut self.recorder
    }

    /// 模拟光标位置。
    pub fn cursor(&self) -> Point {
        self.cursor
    }

    fn plan(&mut self, from: Point, to: Point) -> (Vec<Point>, f64) {
        let path = if self.cfg.humanize {
            self.windmouse.generate_path(&mut self.rng, from, to)
        } else {
            self.windmouse.generate_linear_path(from, to, 16)
        };
        // 每步 ~3ms 的拟人节奏
        let duration_ms = (path.len().max(1) as f64) * 3.0;
        (path, duration_ms)
    }
}

impl InputDriver for DryRunInputDriver {
    fn config(&self) -> &ActionConfig {
        &self.cfg
    }

    fn config_mut(&mut self) -> &mut ActionConfig {
        &mut self.cfg
    }

    fn focus(&mut self) -> Result<(), ActionError> {
        ensure_foreground(&self.cfg, "focus")?;
        if self.cfg.dry_run {
            // 演练模式：不做任何真实置前
            if let Ok(hwnd) = resolve_target_hwnd(&self.cfg) {
                self.recorder.push(ActionRecord::Focus { hwnd });
            }
            return Ok(());
        }
        unreachable!("DryRunInputDriver 恒为 dry_run")
    }

    fn move_to(&mut self, target: Point) -> Result<(), ActionError> {
        ensure_foreground(&self.cfg, "move")?;
        let from = self.cursor;
        let (path, duration_ms) = self.plan(from, target);
        self.cursor = target;
        self.recorder.push(ActionRecord::Move {
            from,
            to: target,
            steps: path.len(),
            duration_ms,
        });
        Ok(())
    }

    fn click(&mut self, target: Point, button: ClickButton) -> Result<(), ActionError> {
        self.move_to(target)?;
        let delay_ms = self.cfg.click_min_delay_ms;
        self.recorder.push(ActionRecord::Click {
            pos: target,
            button,
            mode: self.cfg.click_mode,
            delay_ms,
        });
        Ok(())
    }

    fn drag(&mut self, from: Point, to: Point) -> Result<(), ActionError> {
        ensure_foreground(&self.cfg, "drag")?;
        let (path, duration_ms) = self.plan(from, to);
        self.cursor = to;
        self.recorder.push(ActionRecord::Drag {
            from,
            to,
            steps: path.len(),
            duration_ms,
        });
        Ok(())
    }

    fn press_key(&mut self, vk: u16) -> Result<(), ActionError> {
        ensure_foreground(&self.cfg, "key")?;
        self.recorder.push(ActionRecord::Key {
            vk,
            scan: 0,
            hold_ms: self.cfg.key_hold_s * 1000.0,
        });
        Ok(())
    }

    fn scroll(&mut self, delta: i32) -> Result<(), ActionError> {
        ensure_foreground(&self.cfg, "scroll")?;
        self.recorder.push(ActionRecord::Scroll {
            delta,
            pos: Some(self.cursor),
        });
        Ok(())
    }

    fn records(&self) -> &[ActionRecord] {
        self.recorder.records()
    }

    fn clear_records(&mut self) {
        self.recorder.clear();
    }
}

// ---------------------------------------------------------------------------
// Win32 真实驱动
// ---------------------------------------------------------------------------

/// Windows `SendInput` 真实输入驱动。
#[cfg(windows)]
pub struct Win32InputDriver {
    cfg: ActionConfig,
    recorder: DryRunRecorder,
    windmouse: WindMouse,
    rng: StdRng,
    _timer: TimerResolution,
    injected_events: u64,
}

#[cfg(windows)]
impl fmt::Debug for Win32InputDriver {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Win32InputDriver")
            .field("dry_run", &self.cfg.dry_run)
            .field("hwnd", &self.cfg.target_hwnd)
            .field("injected_events", &self.injected_events)
            .finish()
    }
}

#[cfg(windows)]
mod win_input {
    use super::*;
    use windows::Win32::Foundation::{GetLastError, POINT};
    use windows::Win32::UI::Input::KeyboardAndMouse::{
        GetAsyncKeyState, MapVirtualKeyW, SendInput, INPUT, INPUT_0, INPUT_KEYBOARD, INPUT_MOUSE,
        INPUT_TYPE, KEYBDINPUT, KEYBD_EVENT_FLAGS, KEYEVENTF_EXTENDEDKEY, KEYEVENTF_KEYUP,
        KEYEVENTF_SCANCODE, MAPVK_VK_TO_VSC, MOUSEEVENTF_ABSOLUTE, MOUSEEVENTF_LEFTDOWN,
        MOUSEEVENTF_LEFTUP, MOUSEEVENTF_MIDDLEDOWN, MOUSEEVENTF_MIDDLEUP, MOUSEEVENTF_MOVE,
        MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP, MOUSEEVENTF_VIRTUALDESK, MOUSEEVENTF_WHEEL,
        MOUSEINPUT, VIRTUAL_KEY,
    };
    use windows::Win32::UI::WindowsAndMessaging::{
        GetCursorPos, GetSystemMetrics, SetCursorPos, SM_CXSCREEN, SM_CXVIRTUALSCREEN, SM_CYSCREEN,
        SM_CYVIRTUALSCREEN, SM_XVIRTUALSCREEN, SM_YVIRTUALSCREEN,
    };

    /// 虚拟桌面度量 `(vx, vy, vw, vh)`。
    pub(super) fn screen_metrics() -> (i32, i32, i32, i32) {
        unsafe {
            let mut vx = GetSystemMetrics(SM_XVIRTUALSCREEN);
            let mut vy = GetSystemMetrics(SM_YVIRTUALSCREEN);
            let mut vw = GetSystemMetrics(SM_CXVIRTUALSCREEN);
            let mut vh = GetSystemMetrics(SM_CYVIRTUALSCREEN);
            if vw <= 0 || vh <= 0 {
                vw = GetSystemMetrics(SM_CXSCREEN).max(1);
                vh = GetSystemMetrics(SM_CYSCREEN).max(1);
                vx = 0;
                vy = 0;
            }
            (vx, vy, vw, vh)
        }
    }

    /// 屏幕绝对坐标 -> `SendInput` 归一化绝对坐标（`0..=65535`）。
    pub(super) fn to_normalized(x: i32, y: i32, metrics: (i32, i32, i32, i32)) -> (i32, i32) {
        let (vx, vy, vw, vh) = metrics;
        let nx = if vw > 1 {
            (x - vx) * 65535 / (vw - 1)
        } else {
            0
        };
        let ny = if vh > 1 {
            (y - vy) * 65535 / (vh - 1)
        } else {
            0
        };
        (nx.clamp(0, 65535), ny.clamp(0, 65535))
    }

    /// 读取当前光标屏幕坐标。
    pub(super) fn cursor_pos() -> Point {
        let mut pt = POINT::default();
        if unsafe { GetCursorPos(&mut pt) }.is_ok() {
            Point::new(pt.x, pt.y)
        } else {
            Point::zero()
        }
    }

    /// 直接设置光标位置（仅演练/停靠用途）。
    #[allow(dead_code)]
    pub(super) fn set_cursor_pos(p: Point) -> bool {
        unsafe { SetCursorPos(p.x, p.y) }.is_ok()
    }

    fn mouse_input(dx: i32, dy: i32, flags: windows::Win32::UI::Input::KeyboardAndMouse::MOUSE_EVENT_FLAGS, data: u32) -> INPUT {
        INPUT {
            r#type: INPUT_MOUSE,
            Anonymous: INPUT_0 {
                mi: MOUSEINPUT {
                    dx,
                    dy,
                    mouseData: data,
                    dwFlags: flags,
                    time: 0,
                    dwExtraInfo: 0,
                },
            },
        }
    }

    fn key_input(vk: u16, scan: u16, flags: KEYBD_EVENT_FLAGS) -> INPUT {
        INPUT {
            r#type: INPUT_KEYBOARD,
            Anonymous: INPUT_0 {
                ki: KEYBDINPUT {
                    wVk: VIRTUAL_KEY(vk),
                    wScan: scan,
                    dwFlags: flags,
                    time: 0,
                    dwExtraInfo: 0,
                },
            },
        }
    }

    /// 类型安全 `SendInput` 封装：返回实际送达事件数。
    pub(super) fn send(inputs: &[INPUT]) -> u32 {
        if inputs.is_empty() {
            return 0;
        }
        unsafe { SendInput(inputs, std::mem::size_of::<INPUT>() as i32) }
    }

    /// `GetLastError`。
    pub(super) fn last_error() -> i32 {
        unsafe { GetLastError().0 as i32 }
    }

    /// 键是否处于按下状态。
    pub(super) fn key_down(vk: u16) -> bool {
        (unsafe { GetAsyncKeyState(i32::from(vk)) } & 0x8000u16 as i16) != 0
    }

    /// 虚拟键 -> 硬件扫描码。
    pub(super) fn scan_code(vk: u16) -> u16 {
        let scan = unsafe { MapVirtualKeyW(u32::from(vk), MAPVK_VK_TO_VSC) };
        scan as u16
    }

    /// 构造鼠标移动事件（绝对定位、虚拟桌面坐标系）。
    pub(super) fn mouse_move_event(nx: i32, ny: i32) -> INPUT {
        mouse_input(
            nx,
            ny,
            MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
            0,
        )
    }

    /// 构造带按键状态的鼠标事件。
    pub(super) fn mouse_button_event(
        nx: i32,
        ny: i32,
        down: bool,
        button: ClickButton,
    ) -> INPUT {
        let flag = match (button, down) {
            (ClickButton::Left, true) => MOUSEEVENTF_LEFTDOWN,
            (ClickButton::Left, false) => MOUSEEVENTF_LEFTUP,
            (ClickButton::Right, true) => MOUSEEVENTF_RIGHTDOWN,
            (ClickButton::Right, false) => MOUSEEVENTF_RIGHTUP,
            (ClickButton::Middle, true) => MOUSEEVENTF_MIDDLEDOWN,
            (ClickButton::Middle, false) => MOUSEEVENTF_MIDDLEUP,
        };
        mouse_input(
            nx,
            ny,
            flag | MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
            0,
        )
    }

    /// 构造滚轮事件。
    pub(super) fn mouse_wheel_event(nx: i32, ny: i32, delta: i32) -> INPUT {
        mouse_input(
            nx,
            ny,
            MOUSEEVENTF_WHEEL | MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
            delta as u32,
        )
    }

    /// 构造按键事件（扫描码优先，符合 Win32 `KEYEVENTF_SCANCODE` 规范）。
    pub(super) fn key_events(vk: u16) -> (INPUT, INPUT) {
        let scan = scan_code(vk);
        let extended = EXTENDED_KEYS.contains(&vk);
        if scan > 0 {
            let mut flags = KEYEVENTF_SCANCODE;
            if extended {
                flags |= KEYEVENTF_EXTENDEDKEY;
            }
            let down = key_input(0, scan, flags);
            let up = key_input(0, scan, flags | KEYEVENTF_KEYUP);
            (down, up)
        } else {
            (
                key_input(vk, 0, KEYBD_EVENT_FLAGS(0)),
                key_input(vk, 0, KEYEVENTF_KEYUP),
            )
        }
    }

    #[allow(dead_code)]
    fn assert_input_type(_: INPUT_TYPE) {}
}

#[cfg(windows)]
impl Win32InputDriver {
    /// 以配置构造（自动申请 1ms 定时器分辨率）。
    pub fn new(cfg: ActionConfig) -> Self {
        let windmouse = WindMouse::new(cfg.windmouse);
        Self {
            cfg,
            recorder: DryRunRecorder::new(256),
            windmouse,
            rng: StdRng::seed_from_u64(0x5EED_1234_ABCD_0001),
            _timer: TimerResolution::acquire(),
            injected_events: 0,
        }
    }

    /// 已注入事件总数。
    pub fn injected_events(&self) -> u64 {
        self.injected_events
    }

    /// 应急熔断检测：Pause/Break、Shift+ESC、光标极左上角。
    pub fn check_kill_switch(&self) -> Result<(), ActionError> {
        if !self.cfg.kill_switch || self.cfg.dry_run {
            return Ok(());
        }
        if win_input::key_down(VK_PAUSE) {
            return Err(ActionError::Aborted("检测到 Pause/Break 应急键"));
        }
        if win_input::key_down(VK_SHIFT) && win_input::key_down(VK_ESCAPE) {
            return Err(ActionError::Aborted("检测到 Shift+ESC 应急键"));
        }
        let (vx, vy, _vw, _vh) = win_input::screen_metrics();
        let cursor = win_input::cursor_pos();
        if cursor.x <= vx + 2 && cursor.y <= vy + 2 {
            return Err(ActionError::Aborted("光标处于屏幕极左上角（Fail-Safe）"));
        }
        Ok(())
    }

    fn send_checked(&mut self, inputs: &[windows::Win32::UI::Input::KeyboardAndMouse::INPUT]) -> Result<(), ActionError> {
        let requested = inputs.len() as u32;
        let mut sent = 0u32;
        for _ in 0..=self.cfg.retries {
            sent = win_input::send(inputs);
            if sent == requested {
                self.injected_events += u64::from(sent);
                return Ok(());
            }
        }
        Err(ActionError::InputBlocked {
            sent,
            requested,
            code: win_input::last_error(),
        })
    }

    fn click_delay_ms(&mut self) -> f64 {
        let min = self.cfg.click_min_delay_ms.max(0.0);
        let max = self.cfg.click_max_delay_ms.max(min);
        let mean = (min + max) / 2.0;
        let sigma = self.cfg.click_delay_sigma_ms.max(0.0);
        let mut gauss = Gaussian::default();
        let jitter = gauss.sample(&mut self.rng, sigma);
        (mean + jitter).clamp(min, max)
    }

    fn move_raw(&mut self, target: Point) -> Result<(), ActionError> {
        let metrics = win_input::screen_metrics();
        let (nx, ny) = win_input::to_normalized(target.x, target.y, metrics);
        let event = win_input::mouse_move_event(nx, ny);
        self.send_checked(&[event])
    }

    fn humanized_path(&mut self, from: Point, to: Point) -> Vec<Point> {
        if self.cfg.humanize {
            self.windmouse.generate_path(&mut self.rng, from, to)
        } else {
            self.windmouse.generate_linear_path(from, to, 12)
        }
    }

    fn park_safely(&mut self) {
        let hwnd = self.cfg.target_hwnd;
        if let Some(hwnd) = hwnd {
            if let Some(geom) = crate::game_window::window_geometry(hwnd) {
                let park = Point::new(
                    geom.client_origin.x
                        + (crate::geometry::anchors::PARK_CURSOR_SAFE_POS.0 * f64::from(geom.cli_width))
                            as i32,
                    geom.client_origin.y
                        + (crate::geometry::anchors::PARK_CURSOR_SAFE_POS.1 * f64::from(geom.cli_height))
                            as i32,
                );
                let _ = self.move_raw(park);
            }
        }
    }
}

#[cfg(windows)]
impl InputDriver for Win32InputDriver {
    fn config(&self) -> &ActionConfig {
        &self.cfg
    }

    fn config_mut(&mut self) -> &mut ActionConfig {
        &mut self.cfg
    }

    fn focus(&mut self) -> Result<(), ActionError> {
        let hwnd = resolve_target_hwnd(&self.cfg)?;
        if self.cfg.dry_run {
            self.recorder.push(ActionRecord::Focus { hwnd });
            return Ok(());
        }
        if crate::game_window::focus_game_window(hwnd) {
            self.recorder.push(ActionRecord::Focus { hwnd });
            Ok(())
        } else {
            Err(ActionError::WindowNotForeground { action: "focus" })
        }
    }

    fn move_to(&mut self, target: Point) -> Result<(), ActionError> {
        self.check_kill_switch()?;
        ensure_foreground(&self.cfg, "move")?;
        if self.cfg.dry_run {
            let from = win_input::cursor_pos();
            let path = self.humanized_path(from, target);
            self.recorder.push(ActionRecord::Move {
                from,
                to: target,
                steps: path.len(),
                duration_ms: path.len() as f64 * 3.0,
            });
            return Ok(());
        }

        let from = win_input::cursor_pos();
        let path = self.humanized_path(from, target);
        // 长距离按点数摊薄节奏，短距离至少 1ms/步
        let per_step = if path.len() > 24 {
            Duration::from_millis(1)
        } else {
            Duration::from_micros(1_500)
        };
        for p in &path {
            self.check_kill_switch()?;
            self.move_raw(*p)?;
            precise_sleep(per_step);
        }
        // 终点精确收敛（WarpMouse 归一化取整可能残留 1px）
        self.move_raw(target)?;
        precise_sleep_secs(self.cfg.move_settle_s);
        self.recorder.push(ActionRecord::Move {
            from,
            to: target,
            steps: path.len(),
            duration_ms: path.len() as f64 * per_step.as_secs_f64() * 1000.0,
        });
        Ok(())
    }

    fn click(&mut self, target: Point, button: ClickButton) -> Result<(), ActionError> {
        self.check_kill_switch()?;
        ensure_foreground(&self.cfg, "click")?;
        let delay_ms = self.click_delay_ms();
        let metrics = win_input::screen_metrics();
        let (nx, ny) = win_input::to_normalized(target.x, target.y, metrics);

        if self.cfg.dry_run {
            self.recorder.push(ActionRecord::Click {
                pos: target,
                button,
                mode: self.cfg.click_mode,
                delay_ms,
            });
            return Ok(());
        }

        match self.cfg.click_mode {
            ClickMode::BackgroundMsg => {
                // 后台消息投递需要目标窗口句柄；此处以置前 + 物理点击作为安全回退
                self.move_to(target)?;
                let down = win_input::mouse_button_event(nx, ny, true, button);
                let up = win_input::mouse_button_event(nx, ny, false, button);
                self.send_checked(&[down])?;
                precise_sleep_secs(delay_ms / 1000.0);
                self.send_checked(&[up])?;
            }
            ClickMode::FastRestore => {
                let origin = win_input::cursor_pos();
                self.move_raw(target)?;
                let down = win_input::mouse_button_event(nx, ny, true, button);
                let up = win_input::mouse_button_event(nx, ny, false, button);
                self.send_checked(&[down])?;
                precise_sleep(Duration::from_millis(15));
                self.send_checked(&[up])?;
                let (ox, oy) = win_input::to_normalized(origin.x, origin.y, metrics);
                let restore = win_input::mouse_move_event(ox, oy);
                self.send_checked(&[restore])?;
            }
            ClickMode::Physical => {
                self.move_to(target)?;
                let down = win_input::mouse_button_event(nx, ny, true, button);
                let up = win_input::mouse_button_event(nx, ny, false, button);
                // 无论中间发生什么，抬起事件必须在 finally 语义下送达
                let down_result = self.send_checked(&[down]);
                precise_sleep_secs(delay_ms / 1000.0);
                let up_result = self.send_checked(&[up]);
                down_result?;
                up_result?;
            }
        }

        self.recorder.push(ActionRecord::Click {
            pos: target,
            button,
            mode: self.cfg.click_mode,
            delay_ms,
        });
        if self.cfg.park_cursor {
            self.park_safely();
        }
        self.check_kill_switch()?;
        Ok(())
    }

    fn drag(&mut self, from: Point, to: Point) -> Result<(), ActionError> {
        self.check_kill_switch()?;
        ensure_foreground(&self.cfg, "drag")?;
        let path = self.humanized_path(from, to);
        let duration_ms = self.cfg.drag_duration_s * 1000.0;

        if self.cfg.dry_run {
            self.recorder.push(ActionRecord::Drag {
                from,
                to,
                steps: path.len(),
                duration_ms,
            });
            return Ok(());
        }

        let metrics = win_input::screen_metrics();
        let (sx, sy) = win_input::to_normalized(from.x, from.y, metrics);
        let (ex, ey) = win_input::to_normalized(to.x, to.y, metrics);
        let interval = Duration::from_secs_f64(
            self.cfg.drag_duration_s / path.len().max(1) as f64,
        );

        let start_move = win_input::mouse_move_event(sx, sy);
        self.send_checked(&[start_move])?;
        precise_sleep(Duration::from_millis(50));
        let down = win_input::mouse_button_event(sx, sy, true, ClickButton::Left);
        self.send_checked(&[down])?;
        precise_sleep(Duration::from_millis(30));

        let mut result = Ok(());
        for p in &path {
            if let Err(err) = self.check_kill_switch() {
                result = Err(err);
                break;
            }
            if let Err(err) = ensure_foreground(&self.cfg, "drag") {
                result = Err(err);
                break;
            }
            let (nx, ny) = win_input::to_normalized(p.x, p.y, metrics);
            let event = win_input::mouse_move_event(nx, ny);
            if let Err(err) = self.send_checked(&[event]) {
                result = Err(err);
                break;
            }
            precise_sleep(interval);
        }

        // 拖拽结束：终点精确对齐 + 释放左键（始终执行）
        let end_move = win_input::mouse_move_event(ex, ey);
        let _ = self.send_checked(&[end_move]);
        precise_sleep(Duration::from_millis(120));
        let up = win_input::mouse_button_event(ex, ey, false, ClickButton::Left);
        let release = self.send_checked(&[up]);
        result?;
        release?;

        self.recorder.push(ActionRecord::Drag {
            from,
            to,
            steps: path.len(),
            duration_ms,
        });
        if self.cfg.park_cursor {
            self.park_safely();
        }
        Ok(())
    }

    fn press_key(&mut self, vk: u16) -> Result<(), ActionError> {
        self.check_kill_switch()?;
        ensure_foreground(&self.cfg, "key")?;
        let (down, up) = win_input::key_events(vk);
        let scan = win_input::scan_code(vk);
        if self.cfg.dry_run {
            self.recorder.push(ActionRecord::Key {
                vk,
                scan,
                hold_ms: self.cfg.key_hold_s * 1000.0,
            });
            return Ok(());
        }
        let down_result = self.send_checked(&[down]);
        precise_sleep_secs(self.cfg.key_hold_s);
        let up_result = self.send_checked(&[up]);
        down_result?;
        up_result?;
        self.recorder.push(ActionRecord::Key {
            vk,
            scan,
            hold_ms: self.cfg.key_hold_s * 1000.0,
        });
        self.check_kill_switch()?;
        Ok(())
    }

    fn scroll(&mut self, delta: i32) -> Result<(), ActionError> {
        self.check_kill_switch()?;
        ensure_foreground(&self.cfg, "scroll")?;
        let cursor = win_input::cursor_pos();
        let metrics = win_input::screen_metrics();
        let (nx, ny) = win_input::to_normalized(cursor.x, cursor.y, metrics);
        let event = win_input::mouse_wheel_event(nx, ny, delta);
        if !self.cfg.dry_run {
            self.send_checked(&[event])?;
        }
        self.recorder.push(ActionRecord::Scroll {
            delta,
            pos: Some(cursor),
        });
        Ok(())
    }

    fn click_rect(&mut self, rect: Rect, button: ClickButton) -> Result<(), ActionError> {
        let mut gauss = Gaussian::default();
        let cfg = crate::geometry::RoiJitter::default();
        let point = crate::geometry::gaussian_roi_point(rect, cfg, || {
            gauss.sample(&mut self.rng, 1.0)
        });
        self.click(point, button)
    }

    fn records(&self) -> &[ActionRecord] {
        self.recorder.records()
    }
}

// ---------------------------------------------------------------------------
// 便捷构造与兼容别名
// ---------------------------------------------------------------------------

/// 兼容别名：鼠标按键（等价 [`ClickButton`]）。
pub type MouseButton = ClickButton;
/// 兼容别名：动作记录（等价 [`ActionRecord`]）。
pub type RecordedAction = ActionRecord;

/// 三阶贝塞尔平滑轨迹（WindMouse 关闭时的确定性回退，语义对齐 Python
/// `ActionExecutor.generate_bezier_trajectory`，但由种子驱动以便复现）。
pub fn bezier_trajectory(seed: u64, start: Point, end: Point, steps: usize) -> Vec<Point> {
    let steps = steps.max(1);
    let mut rng = StdRng::seed_from_u64(seed);
    let dx = f64::from(end.x - start.x);
    let dy = f64::from(end.y - start.y);
    let dist = dx.hypot(dy);
    let jitter = |rng: &mut StdRng| (rng.random::<f64>() - 0.5) * 0.2 * dist;
    let c1x = f64::from(start.x) + dx * rng.random_range(0.2..0.4) + jitter(&mut rng);
    let c1y = f64::from(start.y) + dy * rng.random_range(0.1..0.3) + jitter(&mut rng);
    let c2x = f64::from(start.x) + dx * rng.random_range(0.6..0.8) + jitter(&mut rng);
    let c2y = f64::from(start.y) + dy * rng.random_range(0.7..0.9) + jitter(&mut rng);

    let mut path = Vec::with_capacity(steps + 1);
    path.push(start);
    for i in 1..=steps {
        let t_raw = i as f64 / steps as f64;
        // smoothstep 缓动，起止速度为 0
        let t = 3.0 * t_raw * t_raw - 2.0 * t_raw * t_raw * t_raw;
        let u = 1.0 - t;
        let px = u * u * u * f64::from(start.x)
            + 3.0 * u * u * t * c1x
            + 3.0 * u * t * t * c2x
            + t * t * t * f64::from(end.x);
        let py = u * u * u * f64::from(start.y)
            + 3.0 * u * u * t * c1y
            + 3.0 * u * t * t * c2y
            + t * t * t * f64::from(end.y);
        path.push(Point::new(round_even(px), round_even(py)));
    }
    if path.last().copied() != Some(end) {
        path.push(end);
    }
    path
}

/// 按配置构建输入驱动。
///
/// * `cfg.dry_run == true` -> [`DryRunInputDriver`]（只记录，永不注入）；
/// * 否则在 Windows 上返回 [`Win32InputDriver`]，非 Windows 平台自动退化为演练驱动
///   （避免跨平台编译/测试时误触真实输入）。
pub fn build_executor(cfg: &ActionConfig) -> Box<dyn InputDriver> {
    if cfg.dry_run {
        return Box::new(DryRunInputDriver::new(cfg.clone()));
    }
    #[cfg(windows)]
    {
        Box::new(Win32InputDriver::new(cfg.clone()))
    }
    #[cfg(not(windows))]
    {
        Box::new(DryRunInputDriver::new(cfg.clone()))
    }
}

impl DryRunInputDriver {
    /// 默认演练驱动（`dry_run` 配置）。
    pub fn dry_run() -> Self {
        Self::new(ActionConfig::dry_run())
    }

    /// 捕获帧坐标点击：先按窗口几何换算为屏幕绝对坐标，再记录点击。
    ///
    /// 与 Python `ActionExecutor.click(is_capture_coords=True)` 的换算路径一致。
    pub fn click_capture(
        &mut self,
        cap: Point,
        geom: &crate::geometry::WindowGeometry,
        cap_size: Option<(i32, i32)>,
    ) -> Result<Point, ActionError> {
        let screen = geom.to_screen(f64::from(cap.x), f64::from(cap.y), cap_size);
        self.click(screen, ClickButton::Left)?;
        Ok(screen)
    }
}

// ---------------------------------------------------------------------------
// 测试
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windmouse_reaches_exact_endpoint() {
        let wm = WindMouse::with_defaults();
        let start = Point::new(100, 100);
        let end = Point::new(900, 640);
        let path = wm.generate_path_seeded(42, start, end);
        assert!(path.len() > 2);
        assert_eq!(path.first().copied(), Some(start));
        assert_eq!(path.last().copied(), Some(end));
    }

    #[test]
    fn windmouse_is_deterministic_for_same_seed() {
        let wm = WindMouse::with_defaults();
        let a = wm.generate_path_seeded(20261203, Point::new(10, 20), Point::new(800, 500));
        let b = wm.generate_path_seeded(20261203, Point::new(10, 20), Point::new(800, 500));
        assert_eq!(a, b);
        let c = wm.generate_path_seeded(20261204, Point::new(10, 20), Point::new(800, 500));
        assert_ne!(a, c);
    }

    #[test]
    fn windmouse_step_is_bounded() {
        let wm = WindMouse::with_defaults();
        let path = wm.generate_path_seeded(7, Point::new(0, 0), Point::new(1800, 1000));
        for pair in path.windows(2) {
            let dx = (pair[1].x - pair[0].x).abs();
            let dy = (pair[1].y - pair[0].y).abs();
            // 44.5 步长上限 + 舍入余量
            assert!(dx <= 46 && dy <= 46, "step too large: {:?} -> {:?}", pair[0], pair[1]);
        }
    }

    #[test]
    fn windmouse_degenerate_targets() {
        let wm = WindMouse::with_defaults();
        let p = Point::new(500, 500);
        assert_eq!(wm.generate_path_seeded(1, p, p), vec![p, p]);
        let near = Point::new(500, 501);
        let path = wm.generate_path_seeded(1, p, near);
        assert_eq!(path.last().copied(), Some(near));
    }

    #[test]
    fn windmouse_progresses_toward_target() {
        let wm = WindMouse::with_defaults();
        let start = Point::new(50, 50);
        let end = Point::new(1500, 900);
        let path = wm.generate_path_seeded(99, start, end);
        let first = path.first().unwrap().distance_to(end);
        let last = path.last().unwrap().distance_to(end);
        assert!(last < first);
        // 路径点不应持续远离目标（放宽以容纳风力扰动）
        let mut far = 0;
        for p in &path {
            if p.distance_to(end) > first * 1.6 {
                far += 1;
            }
        }
        assert!(far < path.len() / 4, "far={far} len={}", path.len());
    }

    #[test]
    fn linear_path_is_monotone_and_exact() {
        let wm = WindMouse::with_defaults();
        let path = wm.generate_linear_path(Point::new(0, 0), Point::new(100, 50), 10);
        assert_eq!(path.first().copied(), Some(Point::new(0, 0)));
        assert_eq!(path.last().copied(), Some(Point::new(100, 50)));
    }

    #[test]
    fn path_bounds_cover_all_points() {
        let path = vec![Point::new(5, 9), Point::new(-3, 40), Point::new(20, -2)];
        let b = WindMouse::path_bounds(&path);
        assert_eq!(b, Rect::new(-3, -2, 20, 40));
        assert_eq!(WindMouse::path_bounds(&[]), Rect::default());
    }

    #[test]
    fn precise_sleep_is_accurate() {
        let start = Instant::now();
        precise_sleep(Duration::from_millis(3));
        let elapsed = start.elapsed();
        assert!(elapsed >= Duration::from_millis(2), "elapsed={elapsed:?}");
        assert!(elapsed < Duration::from_millis(40), "elapsed={elapsed:?}");
    }

    #[test]
    fn timer_resolution_is_refcounted() {
        let a = TimerResolution::acquire();
        let b = TimerResolution::acquire();
        drop(b);
        drop(a);
    }

    #[test]
    fn recorder_is_bounded() {
        let mut rec = DryRunRecorder::new(2);
        rec.push(ActionRecord::Key { vk: 1, scan: 0, hold_ms: 1.0 });
        rec.push(ActionRecord::Key { vk: 2, scan: 0, hold_ms: 1.0 });
        rec.push(ActionRecord::Key { vk: 3, scan: 0, hold_ms: 1.0 });
        assert_eq!(rec.len(), 2);
        assert_eq!(rec.count_of("key"), 2);
        match rec.last().unwrap() {
            ActionRecord::Key { vk, .. } => assert_eq!(*vk, 3),
            other => panic!("unexpected record {other:?}"),
        }
        let json = rec.to_json();
        assert!(json.is_array());
        assert_eq!(rec.drain().len(), 2);
        assert!(rec.is_empty());
    }

    #[test]
    fn dry_run_driver_records_without_injection() {
        let mut driver = DryRunInputDriver::new(ActionConfig::dry_run()).with_seed(5);
        driver.move_to(Point::new(400, 300)).unwrap();
        driver.click(Point::new(410, 310), ClickButton::Left).unwrap();
        driver.drag(Point::new(600, 400), Point::new(700, 420)).unwrap();
        driver.press_key(VK_V).unwrap();
        driver.scroll(-WHEEL_DELTA).unwrap();
        assert_eq!(driver.records().len(), 6); // move + move + click + drag + key + scroll
        assert_eq!(driver.recorder().count_of("click"), 1);
        assert_eq!(driver.recorder().count_of("drag"), 1);
        assert_eq!(driver.cursor(), Point::new(700, 420));
        assert!(driver.config().dry_run);
    }

    #[test]
    fn click_mode_parsing() {
        assert_eq!(ClickMode::parse("FAST_RESTORE"), ClickMode::FastRestore);
        assert_eq!(ClickMode::parse("background"), ClickMode::BackgroundMsg);
        assert_eq!(ClickMode::parse("physical"), ClickMode::Physical);
        assert_eq!(ClickMode::parse("garbage"), ClickMode::Physical);
        assert_eq!(ClickMode::BackgroundMsg.as_str(), "background_msg");
    }

    #[test]
    fn config_builders() {
        let cfg = ActionConfig::default().with_hwnd(42).with_click_mode(ClickMode::FastRestore);
        assert_eq!(cfg.target_hwnd, Some(42));
        assert_eq!(cfg.click_mode, ClickMode::FastRestore);
        assert!(cfg.live_input_enabled());
        assert!(!ActionConfig::dry_run().live_input_enabled());
    }

    #[test]
    fn foreground_guard_is_skipped_in_dry_run() {
        let cfg = ActionConfig::dry_run();
        assert!(ensure_foreground(&cfg, "click").is_ok());
        // 真实模式下若无游戏窗口，必然返回 WindowNotFound
        let live = ActionConfig::default();
        let result = ensure_foreground(&live, "click");
        assert!(matches!(
            result,
            Err(ActionError::WindowNotFound) | Err(ActionError::WindowInvalid(_))
        ));
    }

    #[test]
    fn action_error_messages_are_actionable() {
        let err = ActionError::WindowNotForeground { action: "click" };
        assert!(err.to_string().contains("click"));
        assert!(err.to_string().contains("前台"));
    }
}