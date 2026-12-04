//! Window geometry and multi-space coordinate transforms (Python parity, 0px drift).
//! Spaces: captured frame <-> client area <-> physical desktop; Python `int(round(x))` is banker's
//! rounding, so every conversion uses `f64::round_ties_even`.
use serde::{Deserialize, Serialize};
pub const DESIGN_WIDTH: i32 = 1920;
pub const DESIGN_HEIGHT: i32 = 1080;
pub const TARGET_ASPECT_RATIO: f64 = 16.0 / 9.0;
pub const ASPECT_EPSILON: f64 = 0.01;
pub const CLUSTER_TOLERANCE_BASE: f64 = 60.0;
/// Python `int(round(v))` parity (round half to even).
#[inline]
pub fn round_even(v: f64) -> i32 { v.round_ties_even() as i32 }
#[inline]
pub fn round_even_f64(v: f64) -> f64 { v.round_ties_even() }
/// Integer 2D point.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Point { pub x: i32, pub y: i32 }
impl Point {
    pub const fn new(x: i32, y: i32) -> Self { Self { x, y } }
    pub const fn zero() -> Self { Self { x: 0, y: 0 } }
    pub fn distance_to(self, other: Point) -> f64 { f64::from(other.x - self.x).hypot(f64::from(other.y - self.y)) }
    pub fn chebyshev_to(self, other: Point) -> i32 { (other.x - self.x).abs().max((other.y - self.y).abs()) }
    pub const fn offset(self, dx: i32, dy: i32) -> Self { Self { x: self.x + dx, y: self.y + dy } }
}
/// Axis-aligned rect `(left, top, right, bottom)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Rect { pub left: i32, pub top: i32, pub right: i32, pub bottom: i32 }
impl Rect {
    pub const fn new(left: i32, top: i32, right: i32, bottom: i32) -> Self { Self { left, top, right, bottom } }
    pub const fn from_xywh(x: i32, y: i32, w: i32, h: i32) -> Self { Self { left: x, top: y, right: x + w, bottom: y + h } }
    pub const fn from_origin_size(origin: Point, width: i32, height: i32) -> Self { Self::from_xywh(origin.x, origin.y, width, height) }
    pub fn from_box_f64(values: &[f64; 4]) -> Self {
        Self { left: round_even(values[0]), top: round_even(values[1]), right: round_even(values[2]), bottom: round_even(values[3]) }
    }
    pub const fn width(&self) -> i32 { self.right - self.left }
    pub const fn height(&self) -> i32 { self.bottom - self.top }
    pub const fn is_valid(&self) -> bool { self.right > self.left && self.bottom > self.top }
    pub const fn area(&self) -> i64 {
        let (w, h) = (self.width() as i64, self.height() as i64);
        if w <= 0 || h <= 0 { 0 } else { w * h }
    }
    pub fn center(&self) -> Point {
        Point::new(round_even((f64::from(self.left) + f64::from(self.right)) * 0.5),
                   round_even((f64::from(self.top) + f64::from(self.bottom)) * 0.5))
    }
    pub fn foot_anchor(&self) -> Point {
        Point::new(round_even((f64::from(self.left) + f64::from(self.right)) / 2.0), self.bottom)
    }
    pub const fn contains(&self, p: Point) -> bool {
        p.x >= self.left && p.x < self.right && p.y >= self.top && p.y < self.bottom
    }
    pub fn intersect(&self, other: &Rect) -> Option<Rect> {
        let (left, top) = (self.left.max(other.left), self.top.max(other.top));
        let (right, bottom) = (self.right.min(other.right), self.bottom.min(other.bottom));
        (right > left && bottom > top).then(|| Rect::new(left, top, right, bottom))
    }
    pub const fn to_xywh(&self) -> (i32, i32, i32, i32) { (self.left, self.top, self.width(), self.height()) }
    pub const fn to_array(&self) -> [i32; 4] { [self.left, self.top, self.right, self.bottom] }
}
/// 16:9 content viewport inside a captured frame (letterbox/pillarbox compensation).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContentViewport { pub offset_x: i32, pub offset_y: i32, pub width: i32, pub height: i32 }
impl ContentViewport {
    pub const fn is_valid(&self) -> bool { self.width > 0 && self.height > 0 }
    pub const fn to_rect(&self) -> Rect { Rect::from_xywh(self.offset_x, self.offset_y, self.width, self.height) }
}
#[inline]
pub fn compute_content_rect(screen_w: i32, screen_h: i32) -> ContentViewport {
    compute_content_rect_with_aspect(screen_w, screen_h, TARGET_ASPECT_RATIO)
}
/// 16:9 content viewport with an explicit aspect ratio.
pub fn compute_content_rect_with_aspect(screen_w: i32, screen_h: i32, target_aspect: f64) -> ContentViewport {
    if screen_w <= 0 || screen_h <= 0 { return ContentViewport::default(); }
    let aspect = if target_aspect.is_finite() && target_aspect > 0.0 { target_aspect } else { TARGET_ASPECT_RATIO };
    let current = f64::from(screen_w) / f64::from(screen_h);
    if (current - aspect).abs() < ASPECT_EPSILON {
        return ContentViewport { offset_x: 0, offset_y: 0, width: screen_w, height: screen_h };
    }
    if current > aspect {
        let vp_w = round_even(f64::from(screen_h) * aspect);
        return ContentViewport { offset_x: (screen_w - vp_w).div_euclid(2), offset_y: 0, width: vp_w, height: screen_h };
    }
    let vp_h = round_even(f64::from(screen_w) / aspect);
    ContentViewport { offset_x: 0, offset_y: (screen_h - vp_h).div_euclid(2), width: screen_w, height: vp_h }
}
/// Normalized anchor -> frame pixel point.
#[inline]
pub fn get_anchor_pos(anchor: (f64, f64), screen_w: i32, screen_h: i32) -> Point {
    let vp = compute_content_rect(screen_w, screen_h);
    if !vp.is_valid() { return Point::zero(); }
    Point::new(vp.offset_x + round_even(anchor.0 * f64::from(vp.width)),
               vp.offset_y + round_even(anchor.1 * f64::from(vp.height)))
}
#[inline]
pub fn normalized_box_to_pixels(norm_box: &[f64; 4], screen_w: i32, screen_h: i32) -> Rect {
    let p1 = get_anchor_pos((norm_box[0], norm_box[1]), screen_w, screen_h);
    let p2 = get_anchor_pos((norm_box[2], norm_box[3]), screen_w, screen_h);
    Rect::new(p1.x.min(p2.x), p1.y.min(p2.y), p1.x.max(p2.x), p1.y.max(p2.y))
}
#[inline]
pub fn anchor_box(anchor: (f64, f64), half_w: i32, half_h: i32, w: i32, h: i32) -> Rect {
    let p = get_anchor_pos(anchor, w, h);
    Rect::new(p.x - half_w, p.y - half_h, p.x + half_w, p.y + half_h)
}
/// Standard UI anchors (mirrors GLOBAL_SETTINGS.ui).
pub mod anchors {
    pub const BENCH_ZONE_SELL_LEFT: (f64, f64) = (0.0475, 0.85);
    pub const BENCH_ZONE_SELL_RIGHT: (f64, f64) = (0.9525, 0.85);
    pub const PARK_CURSOR_SAFE_POS: (f64, f64) = (0.02, 0.50);
    pub const VIEW_CENTER: (f64, f64) = (0.5, 0.5);
}
/// Window geometry snapshot (Python `WindowGeometry` parity).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WindowGeometry {
    pub hwnd: isize,
    pub win_rect: Rect,
    pub cli_rect: Rect,
    pub client_origin: Point,
    pub desktop_size: (i32, i32),
    pub win_width: i32,
    pub win_height: i32,
    pub cli_width: i32,
    pub cli_height: i32,
    pub border_left: i32,
    pub title_bar_height: i32,
    pub border_right: i32,
    pub border_bottom: i32,
    #[serde(default)]
    pub dpi: u32,
}
impl WindowGeometry {
    /// Derives sizes/borders exactly like the Python constructor.
    pub fn new(hwnd: isize, win_rect: Rect, cli_rect: Rect, client_origin: Point, desktop_size: (i32, i32)) -> Self {
        let (cli_width, cli_height) = (cli_rect.right - cli_rect.left, cli_rect.bottom - cli_rect.top);
        Self { hwnd, win_rect, cli_rect, client_origin, desktop_size,
            win_width: win_rect.right - win_rect.left, win_height: win_rect.bottom - win_rect.top,
            cli_width, cli_height,
            border_left: (client_origin.x - win_rect.left).max(0),
            title_bar_height: (client_origin.y - win_rect.top).max(0),
            border_right: (win_rect.right - (client_origin.x + cli_width)).max(0),
            border_bottom: (win_rect.bottom - (client_origin.y + cli_height)).max(0),
            dpi: 96 }
    }
    pub fn with_dpi(mut self, dpi: u32) -> Self { self.dpi = dpi; self }
    pub fn dpi_scale(&self) -> f64 { if self.dpi == 0 { 1.0 } else { f64::from(self.dpi) / 96.0 } }
    pub fn client_rect_on_screen(&self) -> Rect { Rect::from_origin_size(self.client_origin, self.cli_width, self.cli_height) }
    /// Frame pixel -> physical screen pixel (Python `_to_screen`).
    pub fn to_screen(&self, cap_x: f64, cap_y: f64, cap: Option<(i32, i32)>) -> Point {
        if let Some((cap_w, cap_h)) = cap {
            if cap_w > 0 && cap_h > 0 {
                let framed = (cap_h - self.win_height).abs() < (cap_h - self.cli_height).abs();
                let (base, w, h) = if framed {
                    (Point::new(self.win_rect.left, self.win_rect.top), self.win_width, self.win_height)
                } else {
                    (self.client_origin, self.cli_width, self.cli_height)
                };
                return Point::new(base.x + round_even(cap_x * f64::from(w) / f64::from(cap_w)),
                                  base.y + round_even(cap_y * f64::from(h) / f64::from(cap_h)));
            }
        }
        let base = if self.win_height > self.cli_height + 10 {
            Point::new(self.win_rect.left, self.win_rect.top)
        } else {
            self.client_origin
        };
        Point::new(base.x + round_even(cap_x), base.y + round_even(cap_y))
    }
    /// Frame rect -> physical screen rect.
    pub fn to_screen_box(&self, box_rect: Rect, cap: Option<(i32, i32)>) -> Rect {
        let p1 = self.to_screen(f64::from(box_rect.left), f64::from(box_rect.top), cap);
        let p2 = self.to_screen(f64::from(box_rect.right), f64::from(box_rect.bottom), cap);
        Rect::new(p1.x.min(p2.x), p1.y.min(p2.y), p1.x.max(p2.x), p1.y.max(p2.y))
    }
    /// Frame pixel -> client-area pixel (border/title-bar compensation).
    pub fn to_client(&self, cap_x: f64, cap_y: f64, cap_w: i32, cap_h: i32) -> Point {
        let rel_x = (cap_x - f64::from(self.border_left)).max(0.0);
        let rel_y = (cap_y - f64::from(self.title_bar_height)).max(0.0);
        let valid_w = if cap_w > 0 { (cap_w - self.border_left - self.border_right).max(1) } else { self.cli_width.max(1) };
        let valid_h = if cap_h > 0 { (cap_h - self.title_bar_height - self.border_bottom).max(1) } else { self.cli_height.max(1) };
        Point::new(round_even(rel_x * f64::from(self.cli_width.max(1)) / f64::from(valid_w)),
                   round_even(rel_y * f64::from(self.cli_height.max(1)) / f64::from(valid_h)))
    }
    /// Client-area pixel -> physical screen pixel (Python truncates here).
    pub fn client_to_screen(&self, client_x: f64, client_y: f64) -> Point {
        Point::new(self.client_origin.x + client_x as i32, self.client_origin.y + client_y as i32)
    }
}
/// IoU of two boxes (Python `_box_iou_xyxy` parity).
pub fn box_iou(a: Rect, b: Rect) -> f64 {
    let iw = (i64::from(a.right.min(b.right)) - i64::from(a.left.max(b.left))).max(0);
    let ih = (i64::from(a.bottom.min(b.bottom)) - i64::from(a.top.max(b.top))).max(0);
    if iw <= 0 || ih <= 0 { return 0.0; }
    let inter = (iw * ih) as f64;
    let area_a = (i64::from(a.width()) * i64::from(a.height())).max(1) as f64;
    let area_b = (i64::from(b.width()) * i64::from(b.height())).max(1) as f64;
    let union = area_a + area_b - inter;
    if union > 0.0 { inter / union } else { 0.0 }
}
#[inline]
pub fn box_center(box_rect: Rect) -> Point {
    Point::new(round_even((f64::from(box_rect.left) + f64::from(box_rect.right)) * 0.5),
               round_even((f64::from(box_rect.top) + f64::from(box_rect.bottom)) * 0.5))
}
#[inline]
pub fn box_center_f64(box_rect: Rect) -> (f64, f64) {
    ((f64::from(box_rect.left) + f64::from(box_rect.right)) / 2.0,
     (f64::from(box_rect.top) + f64::from(box_rect.bottom)) / 2.0)
}
#[inline]
pub fn resolution_scale(screen_h: i32) -> f64 { (f64::from(screen_h) / f64::from(DESIGN_HEIGHT)).max(0.5) }
#[inline]
pub fn cluster_tolerance(screen_h: i32) -> f64 { cluster_tolerance_with_base(screen_h, CLUSTER_TOLERANCE_BASE) }
#[inline]
pub fn cluster_tolerance_with_base(screen_h: i32, base: f64) -> f64 { base * resolution_scale(screen_h) }
/// L-infinity plus L2 bound check used by the placement engine.
#[inline]
pub fn within_cluster_tolerance(dx: i32, dy: i32, tol: f64) -> bool {
    let (fdx, fdy) = (f64::from(dx), f64::from(dy));
    fdx >= -tol && fdx <= tol && fdy >= -tol && fdy <= tol && fdx * fdx + fdy * fdy <= tol * tol
}
/// Greedy first-match slot clusterer.
#[derive(Clone, Debug)]
pub struct GridClusterer { tolerance: f64, centers: Vec<Point>, members: Vec<Vec<usize>> }
impl GridClusterer {
    pub fn new(tolerance: f64) -> Self { Self { tolerance: tolerance.max(0.0), centers: Vec::new(), members: Vec::new() } }
    pub fn for_screen_height(screen_h: i32, base: f64) -> Self { Self::new(cluster_tolerance_with_base(screen_h, base)) }
    pub fn tolerance(&self) -> f64 { self.tolerance }
    pub fn len(&self) -> usize { self.centers.len() }
    pub fn is_empty(&self) -> bool { self.centers.is_empty() }
    pub fn centers(&self) -> &[Point] { &self.centers }
    pub fn members(&self, cluster_idx: usize) -> &[usize] { self.members.get(cluster_idx).map(Vec::as_slice).unwrap_or(&[]) }
    /// Inserts a point into the first matching cluster (or a new one).
    pub fn insert(&mut self, center: Point, item_index: usize) -> usize {
        for (idx, cluster_center) in self.centers.iter().enumerate() {
            if within_cluster_tolerance(center.x - cluster_center.x, center.y - cluster_center.y, self.tolerance) {
                self.members[idx].push(item_index);
                return idx;
            }
        }
        self.centers.push(center);
        self.members.push(vec![item_index]);
        self.centers.len() - 1
    }
}
/// Gaussian ROI jitter parameters.
#[derive(Clone, Copy, Debug)]
pub struct RoiJitter { pub max_jitter_pixels: f64, pub inner_ratio: f64, pub sigma_ratio: f64 }
impl Default for RoiJitter {
    fn default() -> Self { Self { max_jitter_pixels: 3.5, inner_ratio: 0.08, sigma_ratio: 0.025 } }
}
/// Human-like jittered click point inside a box.
pub fn gaussian_roi_point<G>(box_rect: Rect, cfg: RoiJitter, mut gauss: G) -> Point
where G: FnMut() -> f64 {
    let w = (f64::from(box_rect.right) - f64::from(box_rect.left)).max(1.0);
    let h = (f64::from(box_rect.bottom) - f64::from(box_rect.top)).max(1.0);
    let cx = (f64::from(box_rect.left) + f64::from(box_rect.right)) / 2.0;
    let cy = (f64::from(box_rect.top) + f64::from(box_rect.bottom)) / 2.0;
    let max_dx = cfg.max_jitter_pixels.min((w * cfg.inner_ratio) / 2.0);
    let max_dy = cfg.max_jitter_pixels.min((h * cfg.inner_ratio) / 2.0);
    let ratio = cfg.sigma_ratio.max(0.0);
    if ratio <= 0.0 || max_dx <= 0.0 || max_dy <= 0.0 { return Point::new(round_even(cx), round_even(cy)); }
    let (sigma_x, sigma_y) = (max_dx.min(w * ratio), max_dy.min(h * ratio));
    Point::new(round_even(cx + (gauss() * sigma_x).clamp(-max_dx, max_dx)),
               round_even(cy + (gauss() * sigma_y).clamp(-max_dy, max_dy)))
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn content_viewport_letterbox_and_pillarbox() {
        for (w, h) in [(1920, 1080), (2560, 1440), (3840, 2160)] {
            assert_eq!(compute_content_rect(w, h), ContentViewport { offset_x: 0, offset_y: 0, width: w, height: h });
        }
        assert_eq!(compute_content_rect(2560, 1080), ContentViewport { offset_x: 320, offset_y: 0, width: 1920, height: 1080 });
        assert_eq!(compute_content_rect(3440, 1440), ContentViewport { offset_x: 440, offset_y: 0, width: 2560, height: 1440 });
        assert_eq!(compute_content_rect(1920, 1200), ContentViewport { offset_x: 0, offset_y: 60, width: 1920, height: 1080 });
        let tall = compute_content_rect(2562, 1479);
        assert_eq!((tall.width, tall.height, tall.offset_y), (2562, 1441, 19));
        assert_eq!(compute_content_rect(0, 1080), ContentViewport::default());
    }
    #[test]
    fn rounding_anchors_clusterer_and_jitter() {
        assert_eq!((round_even(0.5), round_even(1.5), round_even(2.5), round_even(-0.5), round_even(2.4999)), (0, 2, 2, 0, 2));
        assert_eq!(get_anchor_pos(anchors::BENCH_ZONE_SELL_LEFT, 1920, 1080), Point::new(91, 918));
        assert_eq!(normalized_box_to_pixels(&[0.0, 0.0, 1.0, 1.0], 1920, 1080), Rect::new(0, 0, 1920, 1080));
        let a = Rect::new(0, 0, 100, 100);
        assert!((box_iou(a, a) - 1.0).abs() < 1e-12);
        assert_eq!(box_iou(a, Rect::new(100, 100, 200, 200)), 0.0);
        assert_eq!((box_center(a), box_center_f64(a)), (Point::new(50, 50), (50.0, 50.0)));
        let mut cl = GridClusterer::new(60.0);
        assert_eq!((cl.insert(Point::new(100, 100), 0), cl.insert(Point::new(140, 130), 1), cl.insert(Point::new(400, 400), 2)), (0, 0, 1));
        assert_eq!((cl.members(0), cl.len(), cl.is_empty()), (&[0usize, 1][..], 2, false));
        assert!((cluster_tolerance(1440) - 80.0).abs() < 1e-9 && (cluster_tolerance(200) - 30.0).abs() < 1e-9);
        let mut seed = 0.0f64;
        for _ in 0..200 {
            let p = gaussian_roi_point(Rect::new(100, 100, 200, 200), RoiJitter::default(), || {
                seed += 0.37;
                (seed.sin() * 3.0).clamp(-3.0, 3.0)
            });
            assert!((p.x - 150).abs() <= 4 && (p.y - 150).abs() <= 4);
        }
    }
    #[test]
    fn window_geometry_borders_and_transforms() {
        let g = WindowGeometry::new(1, Rect::new(0, 0, 1936, 1119), Rect::new(0, 0, 1920, 1080), Point::new(8, 31), (1920, 1080));
        assert_eq!((g.border_left, g.title_bar_height, g.border_right, g.border_bottom), (8, 31, 8, 8));
        assert_eq!((g.win_width, g.win_height, g.cli_width, g.cli_height), (1936, 1119, 1920, 1080));
        assert_eq!(g.client_to_screen(10.9, 20.1), Point::new(18, 51));
        assert_eq!(g.client_rect_on_screen(), Rect::new(8, 31, 1928, 1111));
    }
}
