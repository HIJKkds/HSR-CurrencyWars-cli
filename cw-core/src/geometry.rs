//! `geometry` - 窗口几何属性与多维坐标系转换中枢
//!
//! 与 Python `autochess/core/infra/geometry.py` **1:1 逐行等价**（误差 0 像素，
//! 由 `tests/geometry_vectors.rs` 使用 Python 参考实现生成的金标准向量逐条断言）。
//!
//! 三套坐标空间：
//! 1. 捕获帧空间 (Captured Frame Space)：WGC / BitBlt / PrintWindow 输出的像素矩阵；
//! 2. 客户区空间 (Client Space)：游戏引擎渲染的客户区相对坐标；
//! 3. 桌面绝对空间 (Desktop Screen Space)：Windows 物理显示器坐标（SendInput 注入用）。
//!
//! 关键设计约束：
//! * Python `int(round(x))` 使用 **银行家舍入**（round-half-to-even），因此本模块统一使用
//!   `f64::round_ties_even`，避免 .5 边界与 Python 产生 1px 漂移；
//! * 所有比例均为 `f64` 直译，不做中间取整，保证与 Python IEEE-754 双精度路径逐位一致。

use serde::{Deserialize, Serialize};

/// 参考设计宽度（16:9 基准帧宽）
pub const DESIGN_WIDTH: i32 = 1920;
/// 参考设计高度（16:9 基准帧高）
pub const DESIGN_HEIGHT: i32 = 1080;
/// 目标设计视口宽高比（对应 `GLOBAL_SETTINGS.ui.target_aspect_ratio = 16.0 / 9.0`）
pub const TARGET_ASPECT_RATIO: f64 = 16.0 / 9.0;
/// 视口宽高比判定容差（对应 `abs(current_aspect - eff_aspect) < 0.01`）
pub const ASPECT_EPSILON: f64 = 0.01;
/// 棋盘槽位聚类基准容差（`GLOBAL_SETTINGS.placement.cluster_tolerance`）
pub const CLUSTER_TOLERANCE_BASE: f64 = 60.0;

/// 与 Python `int(round(v))` 完全一致的银行家舍入。
///
/// Python 的 `round()` 对 `f64` 采用 round-half-to-even，Rust 的
/// `f64::round_ties_even` 语义与之逐位一致。
#[inline]
pub fn round_even(v: f64) -> i32 {
    v.round_ties_even() as i32
}

/// 与 Python `int(round(v))` 一致的 f64 版本（保留浮点结果，供后续比较使用）。
#[inline]
pub fn round_even_f64(v: f64) -> f64 {
    v.round_ties_even()
}

/// 二维整型点（屏幕/客户区/帧像素坐标通用）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Point {
    /// x
    pub x: i32,
    /// y
    pub y: i32,
}

impl Point {
    /// new
    #[inline]
    pub const fn new(x: i32, y: i32) -> Self {
        Self { x, y }
    }

    /// zero
    #[inline]
    pub const fn zero() -> Self {
        Self { x: 0, y: 0 }
    }

    /// 欧氏距离。
    #[inline]
    pub fn distance_to(self, other: Point) -> f64 {
        let dx = f64::from(other.x - self.x);
        let dy = f64::from(other.y - self.y);
        dx.hypot(dy)
    }

    /// 与另一点的 L∞（切比雪夫）距离，聚类容差判定使用。
    #[inline]
    pub fn chebyshev_to(self, other: Point) -> i32 {
        (other.x - self.x).abs().max((other.y - self.y).abs())
    }

    /// 加偏移。
    #[inline]
    pub const fn offset(self, dx: i32, dy: i32) -> Self {
        Self {
            x: self.x + dx,
            y: self.y + dy,
        }
    }
}

/// 轴对齐矩形，语义与 Python `(left, top, right, bottom)` 元组一致。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Rect {
    /// left
    pub left: i32,
    /// top
    pub top: i32,
    /// right
    pub right: i32,
    /// bottom
    pub bottom: i32,
}

impl Rect {
    /// new
    #[inline]
    pub const fn new(left: i32, top: i32, right: i32, bottom: i32) -> Self {
        Self {
            left,
            top,
            right,
            bottom,
        }
    }

    /// 由 `(x, y, w, h)` 构造（`w/h` 为尺寸而非右下角坐标）。
    #[inline]
    pub const fn from_xywh(x: i32, y: i32, w: i32, h: i32) -> Self {
        Self {
            left: x,
            top: y,
            right: x + w,
            bottom: y + h,
        }
    }

    /// 由原点 + 尺寸构造。
    #[inline]
    pub const fn from_origin_size(origin: Point, width: i32, height: i32) -> Self {
        Self::from_xywh(origin.x, origin.y, width, height)
    }

    /// 由浮点 `[x1, y1, x2, y2]` 构造（银行家舍入）。
    #[inline]
    pub fn from_box_f64(values: &[f64; 4]) -> Self {
        Self {
            left: round_even(values[0]),
            top: round_even(values[1]),
            right: round_even(values[2]),
            bottom: round_even(values[3]),
        }
    }

    /// 宽度（不裁剪负值，保持 Python `right - left` 语义）。
    #[inline]
    pub const fn width(&self) -> i32 {
        self.right - self.left
    }

    /// 高度（不裁剪负值，保持 Python `bottom - top` 语义）。
    #[inline]
    pub const fn height(&self) -> i32 {
        self.bottom - self.top
    }

    /// 宽高是否为有效的正面积矩形。
    /// valid
    #[inline]
    pub const fn is_valid(&self) -> bool {
        self.right > self.left && self.bottom > self.top
    }

    /// 面积（`i64` 防止大分辨率溢出）。
    #[inline]
    pub const fn area(&self) -> i64 {
        let w = self.width() as i64;
        let h = self.height() as i64;
        if w <= 0 || h <= 0 {
            0
        } else {
            w * h
        }
    }

    /// 几何中心（银行家舍入，等价 Python `int(round((x1+x2)/2.0))`）。
    #[inline]
    pub fn center(&self) -> Point {
        Point::new(
            round_even((f64::from(self.left) + f64::from(self.right)) * 0.5),
            round_even((f64::from(self.top) + f64::from(self.bottom)) * 0.5),
        )
    }

    /// 底部中心吸附点（对应 `get_slot_foot_anchor`）。
    #[inline]
    pub fn foot_anchor(&self) -> Point {
        Point::new(
            round_even((f64::from(self.left) + f64::from(self.right)) / 2.0),
            self.bottom,
        )
    }

    /// 点是否落在矩形内（左闭右开，与 Win32 `PtInRect` 一致）。
    #[inline]
    pub const fn contains(&self, p: Point) -> bool {
        p.x >= self.left && p.x < self.right && p.y >= self.top && p.y < self.bottom
    }

    /// 与另一矩形的交集。
    #[inline]
    pub fn intersect(&self, other: &Rect) -> Option<Rect> {
        let left = self.left.max(other.left);
        let top = self.top.max(other.top);
        let right = self.right.min(other.right);
        let bottom = self.bottom.min(other.bottom);
        if right > left && bottom > top {
            Some(Rect::new(left, top, right, bottom))
        } else {
            None
        }
    }

    /// 转为 `(x, y, width, height)`。
    #[inline]
    pub const fn to_xywh(&self) -> (i32, i32, i32, i32) {
        (self.left, self.top, self.width(), self.height())
    }

    /// 转为 `[x1, y1, x2, y2]`。
    #[inline]
    pub const fn to_array(&self) -> [i32; 4] {
        [self.left, self.top, self.right, self.bottom]
    }
}

/// 16:9 游戏内容有效视口（捕获帧内的黑边补偿结果）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContentViewport {
    /// 内容区在帧内的水平偏移（超宽屏左右黑边）
    pub offset_x: i32,
    /// 内容区在帧内的垂直偏移（16:10 / 带标题栏窗口上下黑边）
    pub offset_y: i32,
    /// 内容区宽度
    pub width: i32,
    /// 内容区高度
    pub height: i32,
}

impl ContentViewport {
    /// valid
    #[inline]
    pub const fn is_valid(&self) -> bool {
        self.width > 0 && self.height > 0
    }

    /// 内容区在帧内的矩形。
    #[inline]
    pub const fn to_rect(&self) -> Rect {
        Rect::from_xywh(self.offset_x, self.offset_y, self.width, self.height)
    }
}

/// 计算 16:9 内容有效区，等价 `UILayoutAnchors.get_content_viewport`。
///
/// * 标准 16:9（1920x1080 / 2560x1440）：零偏移；
/// * 超宽屏（21:9 / 32:9）：左右黑边补偿，`offset_x = (sw - vp_w) // 2`；
/// * 窄高窗口（16:10 / 2562x1479）：上下黑边补偿，`offset_y = (sh - vp_h) // 2`。
#[inline]
pub fn compute_content_rect(screen_w: i32, screen_h: i32) -> ContentViewport {
    compute_content_rect_with_aspect(screen_w, screen_h, TARGET_ASPECT_RATIO)
}

/// `compute_content_rect` 的可显式指定宽高比版本。
pub fn compute_content_rect_with_aspect(
    screen_w: i32,
    screen_h: i32,
    target_aspect: f64,
) -> ContentViewport {
    let sw = screen_w;
    let sh = screen_h;
    if sw <= 0 || sh <= 0 {
        return ContentViewport::default();
    }
    let eff_aspect = if target_aspect.is_finite() && target_aspect > 0.0 {
        target_aspect
    } else {
        TARGET_ASPECT_RATIO
    };
    let current_aspect = f64::from(sw) / f64::from(sh);

    if (current_aspect - eff_aspect).abs() < ASPECT_EPSILON {
        return ContentViewport {
            offset_x: 0,
            offset_y: 0,
            width: sw,
            height: sh,
        };
    }

    if current_aspect > eff_aspect {
        let vp_w = round_even(f64::from(sh) * eff_aspect);
        // Python: (sw - vp_w) // 2 —— 用 div_euclid 保证负数也 floor
        let offset_x = (sw - vp_w).div_euclid(2);
        return ContentViewport {
            offset_x,
            offset_y: 0,
            width: vp_w,
            height: sh,
        };
    }

    let vp_h = round_even(f64::from(sw) / eff_aspect);
    let offset_y = (sh - vp_h).div_euclid(2);
    ContentViewport {
        offset_x: 0,
        offset_y,
        width: sw,
        height: vp_h,
    }
}

/// 归一化锚点 `(norm_x, norm_y)` -> 帧像素坐标，等价 `UILayoutAnchors.get_anchor_pos`。
#[inline]
pub fn get_anchor_pos(anchor: (f64, f64), screen_w: i32, screen_h: i32) -> Point {
    let vp = compute_content_rect(screen_w, screen_h);
    if !vp.is_valid() {
        return Point::zero();
    }
    Point::new(
        vp.offset_x + round_even(anchor.0 * f64::from(vp.width)),
        vp.offset_y + round_even(anchor.1 * f64::from(vp.height)),
    )
}

/// 归一化矩形 `[nx1, ny1, nx2, ny2]` -> 帧像素矩形，等价 `normalized_box_to_pixels`。
#[inline]
pub fn normalized_box_to_pixels(norm_box: &[f64; 4], screen_w: i32, screen_h: i32) -> Rect {
    let p1 = get_anchor_pos((norm_box[0], norm_box[1]), screen_w, screen_h);
    let p2 = get_anchor_pos((norm_box[2], norm_box[3]), screen_w, screen_h);
    Rect::new(
        p1.x.min(p2.x),
        p1.y.min(p2.y),
        p1.x.max(p2.x),
        p1.y.max(p2.y),
    )
}

/// 以锚点为中心的像素矩形（半宽/半高由调用方给定）。
#[inline]
pub fn anchor_box(anchor: (f64, f64), half_w: i32, half_h: i32, w: i32, h: i32) -> Rect {
    let p = get_anchor_pos(anchor, w, h);
    Rect::new(p.x - half_w, p.y - half_h, p.x + half_w, p.y + half_h)
}

/// 标准化 UI 锚点常量（对应 `UILayoutAnchors` / `GLOBAL_SETTINGS.ui`）。
pub mod anchors {
    /// 备战席左侧卖出区锚点
    pub const BENCH_ZONE_SELL_LEFT: (f64, f64) = (0.0475, 0.85);
    /// 备战席右侧卖出区锚点
    pub const BENCH_ZONE_SELL_RIGHT: (f64, f64) = (0.9525, 0.85);
    /// 光标安全停靠点（客户区左侧中部无 UI 响应区）
    pub const PARK_CURSOR_SAFE_POS: (f64, f64) = (0.02, 0.50);
    /// 视口中心
    pub const VIEW_CENTER: (f64, f64) = (0.5, 0.5);
}

/// 窗口几何参数容器，等价 Python `WindowGeometry`。
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WindowGeometry {
    /// hwnd
    pub hwnd: isize,
    /// `GetWindowRect` 结果（含标题栏与非客户区）
    pub win_rect: Rect,
    /// `GetClientRect` 结果（`left/top` 恒为 0）
    pub cli_rect: Rect,
    /// `ClientToScreen(hwnd, (0,0))`，客户区左上角的物理屏幕坐标
    pub client_origin: Point,
    /// 虚拟桌面尺寸 `(SM_CXVIRTUALSCREEN, SM_CYVIRTUALSCREEN)`
    pub desktop_size: (i32, i32),
    /// win_width
    pub win_width: i32,
    /// win_height
    pub win_height: i32,
    /// cli_width
    pub cli_width: i32,
    /// cli_height
    pub cli_height: i32,
    /// border_left
    pub border_left: i32,
    /// title_bar_height
    pub title_bar_height: i32,
    /// border_right
    pub border_right: i32,
    /// border_bottom
    pub border_bottom: i32,
    /// 窗口 DPI（`GetDpiForWindow`，96 = 100% 缩放）
    #[serde(default)]
    pub dpi: u32,
}

impl WindowGeometry {
    /// 按 Python `WindowGeometry.__init__` 的推导规则构造。
    pub fn new(
        hwnd: isize,
        win_rect: Rect,
        cli_rect: Rect,
        client_origin: Point,
        desktop_size: (i32, i32),
    ) -> Self {
        let win_width = win_rect.right - win_rect.left;
        let win_height = win_rect.bottom - win_rect.top;
        let cli_width = cli_rect.right - cli_rect.left;
        let cli_height = cli_rect.bottom - cli_rect.top;

        let border_left = (client_origin.x - win_rect.left).max(0);
        let title_bar_height = (client_origin.y - win_rect.top).max(0);
        let border_right = (win_rect.right - (client_origin.x + cli_width)).max(0);
        let border_bottom = (win_rect.bottom - (client_origin.y + cli_height)).max(0);

        Self {
            hwnd,
            win_rect,
            cli_rect,
            client_origin,
            desktop_size,
            win_width,
            win_height,
            cli_width,
            cli_height,
            border_left,
            title_bar_height,
            border_right,
            border_bottom,
            dpi: 96,
        }
    }

    /// 附 DPI 值（构建期链式调用）。
    #[inline]
    pub fn with_dpi(mut self, dpi: u32) -> Self {
        self.dpi = dpi;
        self
    }

    /// DPI 缩放比率（96 DPI 为 1.0）。
    #[inline]
    pub fn dpi_scale(&self) -> f64 {
        if self.dpi == 0 {
            1.0
        } else {
            f64::from(self.dpi) / 96.0
        }
    }

    /// 客户区在屏幕上的矩形。
    #[inline]
    pub fn client_rect_on_screen(&self) -> Rect {
        Rect::from_origin_size(self.client_origin, self.cli_width, self.cli_height)
    }

    /// 捕获帧坐标 -> 物理屏幕绝对坐标，等价 `CoordinateTransformer._to_screen`。
    ///
    /// `cap` 为 `Some((cap_w, cap_h))` 且为正时按帧尺寸自适应缩放到窗口矩形或客户区矩形；
    /// 为 `None` 或非正时按“窗口是否带边框”做 1:1 偏移。
    pub fn to_screen(&self, cap_x: f64, cap_y: f64, cap: Option<(i32, i32)>) -> Point {
        if let Some((cap_w, cap_h)) = cap {
            if cap_w > 0 && cap_h > 0 {
                let is_window_framed =
                    (cap_h - self.win_height).abs() < (cap_h - self.cli_height).abs();
                if is_window_framed {
                    let scale_x = f64::from(self.win_width) / f64::from(cap_w);
                    let scale_y = f64::from(self.win_height) / f64::from(cap_h);
                    return Point::new(
                        self.win_rect.left + round_even(cap_x * scale_x),
                        self.win_rect.top + round_even(cap_y * scale_y),
                    );
                }
                let scale_x = f64::from(self.cli_width) / f64::from(cap_w);
                let scale_y = f64::from(self.cli_height) / f64::from(cap_h);
                return Point::new(
                    self.client_origin.x + round_even(cap_x * scale_x),
                    self.client_origin.y + round_even(cap_y * scale_y),
                );
            }
        }

        let is_window_framed = self.win_height > self.cli_height + 10;
        let base = if is_window_framed {
            Point::new(self.win_rect.left, self.win_rect.top)
        } else {
            self.client_origin
        };
        Point::new(base.x + round_even(cap_x), base.y + round_even(cap_y))
    }

    /// 捕获帧矩形 -> 物理屏幕矩形，等价 `capture_box_to_screen`。
    pub fn to_screen_box(&self, box_rect: Rect, cap: Option<(i32, i32)>) -> Rect {
        let p1 = self.to_screen(f64::from(box_rect.left), f64::from(box_rect.top), cap);
        let p2 = self.to_screen(f64::from(box_rect.right), f64::from(box_rect.bottom), cap);
        Rect::new(
            p1.x.min(p2.x),
            p1.y.min(p2.y),
            p1.x.max(p2.x),
            p1.y.max(p2.y),
        )
    }

    /// 捕获帧坐标 -> 客户区坐标（DPI/标题栏/边框补偿），等价 `capture_to_client`。
    pub fn to_client(&self, cap_x: f64, cap_y: f64, cap_w: i32, cap_h: i32) -> Point {
        let rel_x = (cap_x - f64::from(self.border_left)).max(0.0);
        let rel_y = (cap_y - f64::from(self.title_bar_height)).max(0.0);

        let valid_w = if cap_w > 0 {
            (cap_w - self.border_left - self.border_right).max(1)
        } else {
            self.cli_width.max(1)
        };
        let valid_h = if cap_h > 0 {
            (cap_h - self.title_bar_height - self.border_bottom).max(1)
        } else {
            self.cli_height.max(1)
        };
        let scale_x = f64::from(self.cli_width.max(1)) / f64::from(valid_w);
        let scale_y = f64::from(self.cli_height.max(1)) / f64::from(valid_h);
        Point::new(round_even(rel_x * scale_x), round_even(rel_y * scale_y))
    }

    /// 客户区坐标 -> 物理屏幕绝对坐标，等价 `client_to_screen`（Python 版本为截断取整）。
    #[inline]
    pub fn client_to_screen(&self, client_x: f64, client_y: f64) -> Point {
        Point::new(
            self.client_origin.x + client_x as i32,
            self.client_origin.y + client_y as i32,
        )
    }
}

/// 两个框的 IoU，逐行复刻
/// `core/perception/_recognizer/yolo_runtime.py::_box_iou_xyxy`。
pub fn box_iou(a: Rect, b: Rect) -> f64 {
    let ix1 = a.left.max(b.left);
    let iy1 = a.top.max(b.top);
    let ix2 = a.right.min(b.right);
    let iy2 = a.bottom.min(b.bottom);
    let iw = (ix2 - ix1).max(0);
    let ih = (iy2 - iy1).max(0);
    if iw <= 0 || ih <= 0 {
        return 0.0;
    }
    let inter = f64::from(iw * ih);
    let area_a = (a.width() * a.height()).max(1) as f64;
    let area_b = (b.width() * b.height()).max(1) as f64;
    let union = area_a + area_b - inter;
    if union > 0.0 {
        inter / union
    } else {
        0.0
    }
}

/// 框中心（银行家舍入），等价 `protocol.round_center(box=...)`。
#[inline]
pub fn box_center(box_rect: Rect) -> Point {
    Point::new(
        round_even((f64::from(box_rect.left) + f64::from(box_rect.right)) * 0.5),
        round_even((f64::from(box_rect.top) + f64::from(box_rect.bottom)) * 0.5),
    )
}

/// 框中心（浮点版本，不取整）。
#[inline]
pub fn box_center_f64(box_rect: Rect) -> (f64, f64) {
    (
        (f64::from(box_rect.left) + f64::from(box_rect.right)) / 2.0,
        (f64::from(box_rect.top) + f64::from(box_rect.bottom)) / 2.0,
    )
}

/// 分辨率缩放系数，等价 `placement_engine`: `max(0.5, screen_h / 1080.0)`。
#[inline]
pub fn resolution_scale(screen_h: i32) -> f64 {
    (f64::from(screen_h) / f64::from(DESIGN_HEIGHT)).max(0.5)
}

/// 按分辨率缩放后的棋盘槽位聚类容差（像素）。
#[inline]
pub fn cluster_tolerance(screen_h: i32) -> f64 {
    cluster_tolerance_with_base(screen_h, CLUSTER_TOLERANCE_BASE)
}

/// 按分辨率缩放后的聚类容差（可自定义基准值）。
#[inline]
pub fn cluster_tolerance_with_base(screen_h: i32, base: f64) -> f64 {
    base * resolution_scale(screen_h)
}

/// 判定 `(dx, dy)` 是否落在容差半径内（同时满足 L∞ 与 L2 约束）。
///
/// 逐行对应 `placement_engine` 的双重判定：
/// `-tol <= dx <= tol && -tol <= dy <= tol && dx*dx + dy*dy <= tol*tol`
#[inline]
pub fn within_cluster_tolerance(dx: i32, dy: i32, tol: f64) -> bool {
    let fdx = f64::from(dx);
    let fdy = f64::from(dy);
    fdx >= -tol && fdx <= tol && fdy >= -tol && fdy <= tol && (fdx * fdx + fdy * fdy) <= tol * tol
}

/// 槽位中心贪心聚类器（与 `placement_engine` 的“首个匹配簇”语义一致）。
#[derive(Clone, Debug)]
pub struct GridClusterer {
    tolerance: f64,
    tolerance_sq: f64,
    centers: Vec<Point>,
    members: Vec<Vec<usize>>,
}

impl GridClusterer {
    /// 以给定容差（像素）构造。
    pub fn new(tolerance: f64) -> Self {
        let tol = tolerance.max(0.0);
        Self {
            tolerance: tol,
            tolerance_sq: tol * tol,
            centers: Vec::new(),
            members: Vec::new(),
        }
    }

    /// 以屏幕高度自动缩放容差构造。
    pub fn for_screen_height(screen_h: i32, base: f64) -> Self {
        Self::new(cluster_tolerance_with_base(screen_h, base))
    }

    /// 当前容差。
    #[inline]
    pub fn tolerance(&self) -> f64 {
        self.tolerance
    }

    /// 簇数量。
    #[inline]
    pub fn len(&self) -> usize {
        self.centers.len()
    }

    /// 是否为空。
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.centers.is_empty()
    }

    /// 簇中心切片。
    #[inline]
    pub fn centers(&self) -> &[Point] {
        &self.centers
    }

    /// 返回包含该索引的簇成员。
    #[inline]
    pub fn members(&self, cluster_idx: usize) -> &[usize] {
        self.members
            .get(cluster_idx)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    /// 插入一个点，返回命中的簇下标（未命中则新建簇）。
    ///
    /// 与 Python 行为一致：按插入顺序取 **第一个** 同时满足 L∞ 与 L2 容差的簇。
    pub fn insert(&mut self, center: Point, item_index: usize) -> usize {
        let tol = self.tolerance;
        let tol_sq = self.tolerance_sq;
        for (idx, cluster_center) in self.centers.iter().enumerate() {
            let dx = center.x - cluster_center.x;
            if f64::from(dx) < -tol || f64::from(dx) > tol {
                continue;
            }
            let dy = center.y - cluster_center.y;
            if f64::from(dy) < -tol || f64::from(dy) > tol {
                continue;
            }
            let dxf = f64::from(dx);
            let dyf = f64::from(dy);
            if dxf * dxf + dyf * dyf <= tol_sq {
                self.members[idx].push(item_index);
                return idx;
            }
        }
        self.centers.push(center);
        self.members.push(vec![item_index]);
        self.centers.len() - 1
    }
}

/// 高斯 ROI 抖动参数（对应 `get_gaussian_roi_point` 的默认实参）。
#[derive(Clone, Copy, Debug)]
pub struct RoiJitter {
    /// 最大抖动像素上限
    pub max_jitter_pixels: f64,
    /// 相对框尺寸的内缩比例
    pub inner_ratio: f64,
    /// 高斯 sigma 相对框尺寸比例
    pub sigma_ratio: f64,
}

impl Default for RoiJitter {
    fn default() -> Self {
        Self {
            max_jitter_pixels: 3.5,
            inner_ratio: 0.08,
            sigma_ratio: 0.025,
        }
    }
}

/// 在框中心施加受约束的高斯微抖动（拟人点击点），等价 `get_gaussian_roi_point`。
///
/// `gauss` 为 `FnMut() -> f64` 的标准正态采样器，便于调用方注入可复现随机源。
pub fn gaussian_roi_point<G>(box_rect: Rect, cfg: RoiJitter, mut gauss: G) -> Point
where
    G: FnMut() -> f64,
{
    let w = (f64::from(box_rect.right) - f64::from(box_rect.left)).max(1.0);
    let h = (f64::from(box_rect.bottom) - f64::from(box_rect.top)).max(1.0);
    let cx = (f64::from(box_rect.left) + f64::from(box_rect.right)) / 2.0;
    let cy = (f64::from(box_rect.top) + f64::from(box_rect.bottom)) / 2.0;

    let max_dx = cfg.max_jitter_pixels.min((w * cfg.inner_ratio) / 2.0);
    let max_dy = cfg.max_jitter_pixels.min((h * cfg.inner_ratio) / 2.0);

    let ratio = cfg.sigma_ratio.max(0.0);
    if ratio <= 0.0 || max_dx <= 0.0 || max_dy <= 0.0 {
        return Point::new(round_even(cx), round_even(cy));
    }

    let sigma_x = max_dx.min(w * ratio);
    let sigma_y = max_dy.min(h * ratio);

    let dx = (gauss() * sigma_x).clamp(-max_dx, max_dx);
    let dy = (gauss() * sigma_y).clamp(-max_dy, max_dy);
    Point::new(round_even(cx + dx), round_even(cy + dy))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn standard_16_9_has_zero_offset() {
        for (w, h) in [(1920, 1080), (2560, 1440), (1280, 720), (3840, 2160)] {
            let vp = compute_content_rect(w, h);
            assert_eq!(
                vp,
                ContentViewport {
                    offset_x: 0,
                    offset_y: 0,
                    width: w,
                    height: h
                }
            );
        }
    }

    #[test]
    fn ultrawide_pillarboxes() {
        let vp = compute_content_rect(2560, 1080);
        assert_eq!(
            vp,
            ContentViewport {
                offset_x: 320,
                offset_y: 0,
                width: 1920,
                height: 1080
            }
        );
        // (3440 - 2560) / 2 = 440 左右黑边
        let vp = compute_content_rect(3440, 1440);
        assert_eq!(
            vp,
            ContentViewport {
                offset_x: 440,
                offset_y: 0,
                width: 2560,
                height: 1440
            }
        );
    }

    #[test]
    fn tall_window_letterboxes() {
        let vp = compute_content_rect(1920, 1200);
        assert_eq!(
            vp,
            ContentViewport {
                offset_x: 0,
                offset_y: 60,
                width: 1920,
                height: 1080
            }
        );
        let vp = compute_content_rect(2562, 1479);
        assert_eq!(vp.width, 2562);
        assert_eq!(vp.height, 1441);
        assert_eq!(vp.offset_y, 19);
    }

    #[test]
    fn degenerate_resolution_is_zeroed() {
        assert_eq!(compute_content_rect(0, 1080), ContentViewport::default());
        assert_eq!(compute_content_rect(1920, -1), ContentViewport::default());
    }

    #[test]
    fn bankers_rounding_matches_python() {
        assert_eq!(round_even(0.5), 0);
        assert_eq!(round_even(1.5), 2);
        assert_eq!(round_even(2.5), 2);
        assert_eq!(round_even(-0.5), 0);
        assert_eq!(round_even(2.4999), 2);
    }

    #[test]
    fn anchor_and_norm_box_roundtrip() {
        let p = get_anchor_pos(anchors::BENCH_ZONE_SELL_LEFT, 1920, 1080);
        assert_eq!(p, Point::new(91, 918));
        let r = normalized_box_to_pixels(&[0.0, 0.0, 1.0, 1.0], 1920, 1080);
        assert_eq!(r, Rect::new(0, 0, 1920, 1080));
    }

    #[test]
    fn iou_self_is_one() {
        let a = Rect::new(0, 0, 100, 100);
        assert!((box_iou(a, a) - 1.0).abs() < 1e-12);
        assert_eq!(box_iou(a, Rect::new(100, 100, 200, 200)), 0.0);
    }

    #[test]
    fn clusterer_matches_first_match_semantics() {
        let mut cl = GridClusterer::new(60.0);
        let i0 = cl.insert(Point::new(100, 100), 0);
        let i1 = cl.insert(Point::new(140, 130), 1);
        let i2 = cl.insert(Point::new(400, 400), 2);
        assert_eq!((i0, i1, i2), (0, 0, 1));
        assert_eq!(cl.members(0), &[0, 1]);
        assert_eq!(cl.members(1), &[2]);
    }

    #[test]
    fn cluster_tolerance_scales_with_height() {
        assert!((cluster_tolerance(1080) - 60.0).abs() < 1e-9);
        assert!((cluster_tolerance(1440) - 80.0).abs() < 1e-9);
        assert!((cluster_tolerance(200) - 30.0).abs() < 1e-9);
    }

    #[test]
    fn gaussian_roi_stays_inside_bounds() {
        let b = Rect::new(100, 100, 200, 200);
        let mut seed = 0.0f64;
        let cfg = RoiJitter::default();
        for _ in 0..200 {
            let p = gaussian_roi_point(b, cfg, || {
                seed += 0.37;
                (seed.sin() * 3.0).clamp(-3.0, 3.0)
            });
            assert!((p.x - 150).abs() <= 4);
            assert!((p.y - 150).abs() <= 4);
        }
    }

    #[test]
    fn geometry_border_derivation() {
        let g = WindowGeometry::new(
            1,
            Rect::new(0, 0, 1936, 1119),
            Rect::new(0, 0, 1920, 1080),
            Point::new(8, 31),
            (1920, 1080),
        );
        assert_eq!(g.border_left, 8);
        assert_eq!(g.title_bar_height, 31);
        assert_eq!(g.border_right, 8);
        assert_eq!(g.border_bottom, 8);
        assert_eq!((g.win_width, g.win_height), (1936, 1119));
        assert_eq!((g.cli_width, g.cli_height), (1920, 1080));
    }

    #[test]
    fn client_to_screen_is_truncating() {
        let g = WindowGeometry::new(
            1,
            Rect::new(0, 0, 1936, 1119),
            Rect::new(0, 0, 1920, 1080),
            Point::new(8, 31),
            (1920, 1080),
        );
        assert_eq!(g.client_to_screen(10.9, 20.1), Point::new(18, 51));
    }
}
