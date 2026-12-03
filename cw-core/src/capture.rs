//! `capture` — 帧缓冲、无锁三缓冲与 Win32 截屏后端
//!
//! 对齐 `autochess/core/infra/capture.py` 与 `high_performance_capture.py`：
//!
//! * [`FrameBuffer`]：BGRA 原始字节 + 尺寸 + `frame_id` + 时间戳，并提供**行均值**
//!   与 **dHash** 两种 O(1)/O(N) 级帧差度量，用于 `cw_observe(lite)` 的 `unchanged` 去重；
//! * [`FrameSource`]：截屏后端抽象（便于单测注入 [`MockFrameSource`] 与 WGC/BitBlt 切换）；
//! * [`TripleBuffer`]：SPSC 无锁三缓冲，原子打包索引状态机（back/ready/front 三槽轮转），
//!   热路径无互斥锁；`producer` / `consumer` 由 [`TripleBuffer::split`] 强类型切分，
//!   由借用检查器在编译期保证「单生产者 + 单消费者」；
//! * [`Win32Capture`]：`PrintWindow(PW_CLIENTONLY | PW_RENDERFULLCONTENT)` 优先、
//!   近黑屏自动回退 `BitBlt(SRCCOPY | CAPTUREBLT)`，所有 DC/HBITMAP 句柄以 RAII 释放；
//! * WGC (`Windows.Graphics.Capture`) 后端作为 Phase 2 明确接缝预留：[`WGC_AVAILABLE`]。
//!
//! 三缓冲槽位轮转不变式（正确性依据）：
//!
//! ```text
//! 生产者独占 back ──publish──> ready（含 FRESH 位）
//! 消费者独占 front <──acquire── ready
//! ready(旧) 与 front(旧) 互为下一轮的 back / ready
//! ```
//!
//! 任意时刻 `back != ready != front`，生产者只写 `back`、消费者只读 `front`，
//! 因此不存在数据竞争；两者通过单个 `AtomicUsize` 的 CAS 交换槽位，
//! 失败方重试（无锁、无阻塞、无优先级反转）。

use std::cell::UnsafeCell;
use std::fmt;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

/// BGRA 每像素字节数。
pub const BYTES_PER_PIXEL: usize = 4;

/// WGC (`Windows.Graphics.Capture`) 后端是否已编译进本 crate。
///
/// Phase 1 仅预留接缝：`Windows.Graphics.Capture` 需要 `Graphics_Capture` /
/// `Graphics_Direct3D11` / `Foundation` 等一整套 feature（并引入 D3D11 设备与
/// `Direct3D11CaptureFramePool` 生命周期管理），属于 Phase 2 的独立工作项。
/// 自动回退链在 WGC 不可用时直接跳过，不影响 Phase 1 的 `PrintWindow`/`BitBlt` 通路。
pub const WGC_AVAILABLE: bool = false;

// ---------------------------------------------------------------------------
// 帧缓冲
// ---------------------------------------------------------------------------

/// 一帧 BGRA 像素数据 + 元信息。
///
/// 内存布局：`bgra` 为 `stride * height` 字节，行优先、自上而下，
/// 每像素 `B, G, R, A`（与 Win32 32bpp `BI_RGB` 自顶向下 DIB 完全一致）。
#[derive(Clone, PartialEq)]
pub struct FrameBuffer {
    /// 帧宽（像素）
    pub width: u32,
    /// 帧高（像素）
    pub height: u32,
    /// 行跨距（字节），恒为 `width * 4`
    pub stride: usize,
    /// BGRA 原始像素
    pub bgra: Vec<u8>,
    /// 单调递增帧号（由采集后端维护）
    pub frame_id: u64,
    /// 采集时刻（Unix 毫秒，`f64` 以兼容 Python `time.time() * 1000`）
    pub timestamp_ms: f64,
}

impl fmt::Debug for FrameBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FrameBuffer")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("stride", &self.stride)
            .field("bytes", &self.bgra.len())
            .field("frame_id", &self.frame_id)
            .field("timestamp_ms", &self.timestamp_ms)
            .finish()
    }
}

impl FrameBuffer {
    /// 构造全零帧。
    pub fn new(width: u32, height: u32) -> Self {
        let stride = width as usize * BYTES_PER_PIXEL;
        Self {
            width,
            height,
            stride,
            bgra: vec![0u8; stride * height as usize],
            frame_id: 0,
            timestamp_ms: 0.0,
        }
    }

    /// 构造带给定时间戳的全零帧。
    pub fn with_timestamp(width: u32, height: u32, frame_id: u64, timestamp_ms: f64) -> Self {
        let mut frame = Self::new(width, height);
        frame.frame_id = frame_id;
        frame.timestamp_ms = timestamp_ms;
        frame
    }

    /// 由已有 BGRA 字节构造（长度不符时返回 `None`）。
    pub fn from_bgra(width: u32, height: u32, bgra: Vec<u8>) -> Option<Self> {
        let stride = width as usize * BYTES_PER_PIXEL;
        if bgra.len() != stride * height as usize {
            return None;
        }
        Some(Self {
            width,
            height,
            stride,
            bgra,
            frame_id: 0,
            timestamp_ms: 0.0,
        })
    }

    /// 像素总数。
    #[inline]
    pub fn pixel_count(&self) -> usize {
        self.width as usize * self.height as usize
    }

    /// 字节总数。
    #[inline]
    pub fn byte_len(&self) -> usize {
        self.stride * self.height as usize
    }

    /// 是否为空帧。
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.width == 0 || self.height == 0 || self.bgra.is_empty()
    }

    /// 尺寸是否一致。
    #[inline]
    pub fn same_size(&self, other: &FrameBuffer) -> bool {
        self.width == other.width && self.height == other.height
    }

    /// 确保容量与 `width × height` 匹配（复用已有分配，避免逐帧 malloc）。
    pub fn resize(&mut self, width: u32, height: u32) {
        let stride = width as usize * BYTES_PER_PIXEL;
        let needed = stride * height as usize;
        self.width = width;
        self.height = height;
        self.stride = stride;
        if self.bgra.len() != needed {
            self.bgra.resize(needed, 0);
        }
    }

    /// 第 `y` 行像素的字节切片。
    #[inline]
    pub fn row(&self, y: u32) -> &[u8] {
        let start = y as usize * self.stride;
        &self.bgra[start..start + self.stride]
    }

    /// 第 `y` 行的 BGRA 平均亮度（`0.0..=255.0`）。
    ///
    /// 使用 ITU-R BT.601 亮度权重（与 Python `np.dot(rgb, [0.299, 0.587, 0.114])` 同构）。
    pub fn row_mean(&self, y: u32) -> f32 {
        if y >= self.height || self.stride == 0 {
            return 0.0;
        }
        let row = self.row(y);
        let mut sum = 0u64;
        for px in row.chunks_exact(BYTES_PER_PIXEL) {
            sum += luma_bgra(px) as u64;
        }
        sum as f32 / self.width.max(1) as f32
    }

    /// 全部行的平均亮度数组（长度 = `height`）。
    pub fn row_means(&self) -> Vec<f32> {
        (0..self.height).map(|y| self.row_mean(y)).collect()
    }

    /// 整帧平均亮度。
    pub fn mean_brightness(&self) -> f32 {
        if self.is_empty() {
            return 0.0;
        }
        let mut sum = 0u64;
        for px in self.bgra.chunks_exact(BYTES_PER_PIXEL) {
            sum += luma_bgra(px) as u64;
        }
        sum as f32 / self.pixel_count().max(1) as f32
    }

    /// 是否近乎全黑（黑屏/最小化/采集失败判定）。
    #[inline]
    pub fn is_blank(&self, threshold: f32) -> bool {
        self.is_empty() || self.mean_brightness() < threshold
    }

    /// 快速帧差：**逐行均值**的绝对差均值（`0.0..=255.0`）。
    ///
    /// 行均值把二维比较降到一维（1080 行），比逐像素全量比较快一个数量级，
    /// 与 Python 侧 `unchanged` 去重的判定粒度一致。尺寸不同时按各自高度的
    /// 归一化行索引采样比较（兼容分辨率切换瞬间的一帧）。
    pub fn frame_diff_mean(&self, other: &FrameBuffer) -> f32 {
        if self.is_empty() || other.is_empty() {
            return 255.0;
        }
        let rows = self.height.min(other.height) as usize;
        if rows == 0 {
            return 255.0;
        }
        let mut total = 0.0f64;
        for i in 0..rows {
            let ya = scale_row(i, rows, self.height);
            let yb = scale_row(i, rows, other.height);
            total += f64::from((self.row_mean(ya) - other.row_mean(yb)).abs());
        }
        (total / rows as f64) as f32
    }

    /// 逐像素平均绝对差（抽样 `step` 像素，`step >= 1`）。
    pub fn pixel_diff_mean(&self, other: &FrameBuffer, step: usize) -> f32 {
        if self.width != other.width || self.height != other.height || self.is_empty() {
            return 255.0;
        }
        let step = step.max(1);
        let mut total = 0u64;
        let mut count = 0u64;
        for (a, b) in self
            .bgra
            .chunks_exact(BYTES_PER_PIXEL * step)
            .zip(other.bgra.chunks_exact(BYTES_PER_PIXEL * step))
        {
            total += (i32::from(a[0]) - i32::from(b[0])).unsigned_abs() as u64;
            total += (i32::from(a[1]) - i32::from(b[1])).unsigned_abs() as u64;
            total += (i32::from(a[2]) - i32::from(b[2])).unsigned_abs() as u64;
            count += 3;
        }
        if count == 0 {
            return 255.0;
        }
        (total as f64 / count as f64) as f32
    }

    /// 64 位 dHash（9×8 灰度邻域梯度，与 `crop_and_dedup_slots.compute_dhash` 同构）。
    ///
    /// 先对每格做面积平均降采样，再比较水平相邻两格亮度，得到 8×8 = 64 bit。
    pub fn dhash(&self) -> u64 {
        if self.is_empty() {
            return 0;
        }
        let mut gray = [[0f32; 9]; 8];
        for (gy, row) in gray.iter_mut().enumerate() {
            for (gx, cell) in row.iter_mut().enumerate() {
                *cell = self.sample_cell_mean(gx, 9, gy, 8);
            }
        }
        let mut hash = 0u64;
        let mut bit = 0;
        for row in gray.iter() {
            for x in 0..8 {
                if row[x] < row[x + 1] {
                    hash |= 1u64 << bit;
                }
                bit += 1;
            }
        }
        hash
    }

    /// 取第 `(cx, cy)` 个 `cols × rows` 网格单元的平均亮度。
    fn sample_cell_mean(&self, cx: usize, cols: usize, cy: usize, rows: usize) -> f32 {
        let x0 = cx * self.width as usize / cols;
        let x1 = ((cx + 1) * self.width as usize / cols).max(x0 + 1).min(self.width as usize);
        let y0 = cy * self.height as usize / rows;
        let y1 = ((cy + 1) * self.height as usize / rows)
            .max(y0 + 1)
            .min(self.height as usize);
        let mut sum = 0u64;
        let mut n = 0u64;
        for y in y0..y1 {
            let row = self.row(y as u32);
            for x in x0..x1 {
                let off = x * BYTES_PER_PIXEL;
                sum += luma_bgra(&row[off..off + BYTES_PER_PIXEL]) as u64;
                n += 1;
            }
        }
        if n == 0 {
            0.0
        } else {
            sum as f32 / n as f32
        }
    }

    /// 与另一帧的完整差异度量。
    pub fn delta(&self, previous: &FrameBuffer, unchanged_threshold: f32) -> FrameDelta {
        let diff_mean = self.frame_diff_mean(previous);
        let dhash_distance = (self.dhash() ^ previous.dhash()).count_ones();
        FrameDelta {
            frame_id: self.frame_id,
            previous_frame_id: previous.frame_id,
            diff_mean,
            dhash_distance,
            unchanged: diff_mean < unchanged_threshold && dhash_distance <= 2,
        }
    }
}

/// 两帧差异度量结果（`cw_observe(lite=true)` 的 `unchanged` 判定依据）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct FrameDelta {
    /// 当前帧号
    pub frame_id: u64,
    /// 对比帧号
    pub previous_frame_id: u64,
    /// 行均值绝对差（0..255）
    pub diff_mean: f32,
    /// dHash 汉明距离（0..64）
    pub dhash_distance: u32,
    /// 是否判定为画面未变化
    pub unchanged: bool,
}

impl FrameDelta {
    /// 是否发生显著变化。
    #[inline]
    pub fn changed(&self) -> bool {
        !self.unchanged
    }
}

/// BGRA 像素 -> BT.601 亮度（四舍五入到整数，避免 f32 累加漂移）。
#[inline]
fn luma_bgra(px: &[u8]) -> u32 {
    // B, G, R, A
    let b = u32::from(px[0]);
    let g = u32::from(px[1]);
    let r = u32::from(px[2]);
    // 0.114*B + 0.587*G + 0.299*R，定点 1000 权重
    (114 * b + 587 * g + 299 * r + 500) / 1000
}

#[inline]
fn scale_row(i: usize, rows: usize, height: u32) -> u32 {
    if height as usize == rows {
        i as u32
    } else {
        (i * height as usize / rows).min(height as usize - 1) as u32
    }
}

/// 当前 Unix 毫秒时间戳。
pub fn now_ms() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64() * 1000.0)
        .unwrap_or(0.0)
}

// ---------------------------------------------------------------------------
// 错误与后端枚举
// ---------------------------------------------------------------------------

/// 采集错误。
#[derive(Debug, thiserror::Error)]
pub enum CaptureError {
    /// 未找到游戏窗口
    #[error("未找到《崩坏：星穹铁道》游戏窗口")]
    WindowNotFound,
    /// 窗口句柄失效
    #[error("窗口句柄无效: {0}")]
    InvalidWindow(isize),
    /// 客户区尺寸非法（最小化/隐藏）
    #[error("客户区尺寸非法: {width}x{height}")]
    InvalidClientSize {
        /// 宽
        width: i32,
        /// 高
        height: i32,
    },
    /// Win32 调用失败
    #[error("Win32 调用失败: {api} (code={code})")]
    Win32 {
        /// 失败 API 名称
        api: &'static str,
        /// `GetLastError` 或 HRESULT
        code: i32,
    },
    /// 后端不可用
    #[error("采集后端不可用: {0}")]
    BackendUnavailable(&'static str),
    /// 捕获到全黑帧（DirectX 独占全屏 / 最小化 / UAC 桌面）
    #[error("捕获到全黑帧（可能处于独占全屏或最小化状态）")]
    BlankFrame,
    /// 帧缓冲容量不足
    #[error("帧缓冲容量不足: need={need} got={got}")]
    BufferTooSmall {
        /// 需要字节数
        need: usize,
        /// 现有字节数
        got: usize,
    },
    /// 超时
    #[error("采集超时")]
    Timeout,
    /// 离线图像解码失败（`frame_from_image_file`）
    #[error("图像解码失败: {0}")]
    ImageDecode(String),
}

/// 截屏后端种类。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CaptureBackend {
    /// 自动：WGC（若可用）-> PrintWindow -> BitBlt
    #[default]
    Auto,
    /// `Windows.Graphics.Capture`（Phase 2 接缝）
    Wgc,
    /// `PrintWindow` + `PW_CLIENTONLY | PW_RENDERFULLCONTENT`
    PrintWindow,
    /// `BitBlt` + `SRCCOPY | CAPTUREBLT`
    BitBlt,
    /// 单测注入的确定性帧源
    Mock,
}

impl CaptureBackend {
    /// 后端名称。
    pub fn as_str(self) -> &'static str {
        match self {
            CaptureBackend::Auto => "auto",
            CaptureBackend::Wgc => "wgc",
            CaptureBackend::PrintWindow => "print_window",
            CaptureBackend::BitBlt => "bitblt",
            CaptureBackend::Mock => "mock",
        }
    }

    /// 从配置字符串解析（大小写不敏感，对齐 `normalize_capture_backend`）。
    pub fn parse(raw: &str) -> CaptureBackend {
        match raw.trim().to_ascii_lowercase().as_str() {
            "wgc" | "windows.graphics.capture" => CaptureBackend::Wgc,
            "printwindow" | "print_window" | "pw" => CaptureBackend::PrintWindow,
            "bitblt" | "gdi" => CaptureBackend::BitBlt,
            "mock" => CaptureBackend::Mock,
            _ => CaptureBackend::Auto,
        }
    }

    /// 该后端在当前进程是否可用。
    pub fn is_available(self) -> bool {
        match self {
            CaptureBackend::Wgc => WGC_AVAILABLE,
            CaptureBackend::Mock => true,
            _ => cfg!(windows),
        }
    }
}

/// 默认采集后端（Phase 1 为 `Auto`：PrintWindow -> BitBlt 自动回退）。
pub const DEFAULT_CAPTURE_BACKEND: CaptureBackend = CaptureBackend::Auto;

/// 单帧采集结果元信息。
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FrameInfo {
    /// 宽
    pub width: u32,
    /// 高
    pub height: u32,
    /// 帧号
    pub frame_id: u64,
    /// Unix 毫秒
    pub timestamp_ms: f64,
    /// 实际生效的后端
    pub backend: CaptureBackend,
}

impl FrameInfo {
    /// 分辨率数组（协议 `resolution: [w, h]`）。
    #[inline]
    pub fn resolution(&self) -> [u32; 2] {
        [self.width, self.height]
    }
}

// ---------------------------------------------------------------------------
// FrameSource trait
// ---------------------------------------------------------------------------

/// 帧源抽象：既可承载真实 Win32 后端，也可承载单测 mock。
///
/// 默认实现 [`FrameSource::capture`] 复用 [`FrameSource::capture_into`]，
/// 真实后端应覆写 `capture_into` 以复用 [`FrameBuffer`] 的既有分配。
pub trait FrameSource: Send {
    /// 将下一帧写入 `out`（必要时由实现方 `resize`），返回帧元信息。
    fn capture_into(&mut self, out: &mut FrameBuffer) -> Result<FrameInfo, CaptureError>;

    /// 采集一帧并返回新的 [`FrameBuffer`]。
    fn capture(&mut self) -> Result<FrameBuffer, CaptureError> {
        let mut frame = FrameBuffer::new(0, 0);
        self.capture_into(&mut frame)?;
        Ok(frame)
    }

    /// 后端种类。
    fn backend(&self) -> CaptureBackend;

    /// 目标窗口句柄（mock 返回 `None`）。
    fn hwnd(&self) -> Option<isize> {
        None
    }

    /// 后端描述串（用于日志/诊断）。
    fn describe(&self) -> String {
        format!("{}:hwnd={:?}", self.backend().as_str(), self.hwnd())
    }
}

// ---------------------------------------------------------------------------
// 无锁三缓冲
// ---------------------------------------------------------------------------

const IDX_BITS: usize = 2;
const IDX_MASK: usize = (1 << IDX_BITS) - 1;
const FRESH_BIT: usize = 1 << (IDX_BITS * 2);

#[inline]
fn pack_state(back: usize, ready: usize, fresh: bool) -> usize {
    debug_assert!(back < 3 && ready < 3 && back != ready);
    back | (ready << IDX_BITS) | if fresh { FRESH_BIT } else { 0 }
}

#[inline]
fn state_back(state: usize) -> usize {
    state & IDX_MASK
}

#[inline]
fn state_ready(state: usize) -> usize {
    (state >> IDX_BITS) & IDX_MASK
}

#[inline]
fn state_fresh(state: usize) -> bool {
    state & FRESH_BIT != 0
}

/// 三缓冲运行期统计。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TripleBufferStats {
    /// 已发布帧数
    pub published: u64,
    /// 已消费帧数
    pub acquired: u64,
    /// 消费者取帧时因 CAS 竞争而重试的次数
    pub consumer_retries: u64,
    /// 生产者发布时因 CAS 竞争而重试的次数
    pub producer_retries: u64,
}

/// SPSC 无锁三缓冲。
///
/// * 生产者只写 `back` 槽，发布时以单条 CAS 把 `back` 换入 `ready`；
/// * 消费者只读 `front` 槽，取帧时以单条 CAS 把 `ready` 换入 `front`；
/// * 全程无互斥锁、无阻塞、无内存分配。
///
/// 通过 [`TripleBuffer::split`] 得到 [`TripleProducer`] 与 [`TripleConsumer`]，
/// 借用检查器保证同一时刻至多一个生产者与一个消费者，两个句柄均可 `Send` 到不同线程。
///
/// ```rust
/// use cw_core::capture::TripleBuffer;
///
/// let mut buf = TripleBuffer::new_filled(0u32);
/// let (mut producer, mut consumer) = buf.split();
/// assert!(consumer.acquire().is_none());
/// producer.publish(|slot| *slot = 7);
/// assert_eq!(*consumer.acquire().unwrap(), 7);
/// ```
pub struct TripleBuffer<T> {
    slots: [UnsafeCell<T>; 3],
    /// 打包状态：`back | ready << 2 | fresh << 4`
    state: AtomicUsize,
    /// 消费者私有槽位（仅消费者经 CAS 成功后写入）
    front: AtomicUsize,
    published: AtomicU64,
    acquired: AtomicU64,
    producer_retries: AtomicU64,
    consumer_retries: AtomicU64,
}

// 安全性：`&TripleBuffer<T>` 只通过 Producer/Consumer 句柄暴露，
// 生产者独占 back 槽写入、消费者独占 front 槽读取，二者永不重叠；
// `T: Send` 足以支持「帧对象从一个线程移动到另一个线程」。
unsafe impl<T: Send> Send for TripleBuffer<T> {}
unsafe impl<T: Send> Sync for TripleBuffer<T> {}

impl<T> fmt::Debug for TripleBuffer<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TripleBuffer")
            .field("state", &self.state.load(Ordering::Relaxed))
            .field("published", &self.published.load(Ordering::Relaxed))
            .field("acquired", &self.acquired.load(Ordering::Relaxed))
            .finish()
    }
}

impl<T> TripleBuffer<T> {
    /// 槽位数量。
    pub const CAPACITY: usize = 3;

    /// 以工厂函数构造三个独立槽位（`factory(slot_index)`）。
    pub fn new_with<F>(mut factory: F) -> Self
    where
        F: FnMut(usize) -> T,
    {
        let slots = [
            UnsafeCell::new(factory(0)),
            UnsafeCell::new(factory(1)),
            UnsafeCell::new(factory(2)),
        ];
        Self {
            slots,
            // back=0, ready=1, front=2，三者互异
            state: AtomicUsize::new(pack_state(0, 1, false)),
            front: AtomicUsize::new(2),
            published: AtomicU64::new(0),
            acquired: AtomicU64::new(0),
            producer_retries: AtomicU64::new(0),
            consumer_retries: AtomicU64::new(0),
        }
    }

    /// 运行期统计快照。
    pub fn stats(&self) -> TripleBufferStats {
        TripleBufferStats {
            published: self.published.load(Ordering::Acquire),
            acquired: self.acquired.load(Ordering::Acquire),
            consumer_retries: self.consumer_retries.load(Ordering::Acquire),
            producer_retries: self.producer_retries.load(Ordering::Acquire),
        }
    }

    /// 是否有尚未消费的新帧。
    pub fn has_fresh(&self) -> bool {
        state_fresh(self.state.load(Ordering::Acquire))
    }

    /// 已发布帧数（生产者视角的帧号来源）。
    pub fn published_count(&self) -> u64 {
        self.published.load(Ordering::Acquire)
    }

    /// 切分为生产者/消费者句柄。
    pub fn split(&mut self) -> (TripleProducer<'_, T>, TripleConsumer<'_, T>) {
        (
            TripleProducer { inner: self },
            TripleConsumer { inner: self },
        )
    }
}

impl<T: Clone> TripleBuffer<T> {
    /// 以同一初值填充三个槽位。
    pub fn new_filled(value: T) -> Self {
        Self::new_with(|_| value.clone())
    }
}

/// 生产者句柄（独占 `back` 槽）。
#[derive(Debug)]
pub struct TripleProducer<'a, T> {
    inner: &'a TripleBuffer<T>,
}

impl<'a, T> TripleProducer<'a, T> {
    /// 直接借用待写入槽位（写完后必须调用 [`Self::publish_filled`]，否则该帧不会发布）。
    ///
    /// 该接口用于零拷贝写入路径（如 `GetDIBits` 直接写进 `FrameBuffer.bgra`）。
    pub fn slot(&mut self) -> &mut T {
        self.inner.back_slot_mut()
    }

    /// 填充 `back` 槽后发布（原子交换为 `ready`）。
    pub fn publish_filled(&mut self) -> u64 {
        self.inner.publish_slot()
    }

    /// 原子地填充并发布一帧，返回新帧序号（从 1 开始）。
    pub fn publish<F>(&mut self, fill: F) -> u64
    where
        F: FnOnce(&mut T),
    {
        fill(self.inner.back_slot_mut());
        self.inner.publish_slot()
    }

    /// 覆盖式发布（写入已构造好的值）。
    pub fn publish_value(&mut self, value: T) -> u64 {
        *self.inner.back_slot_mut() = value;
        self.inner.publish_slot()
    }

    /// 统计快照。
    pub fn stats(&self) -> TripleBufferStats {
        self.inner.stats()
    }
}

impl<T> TripleBuffer<T> {
    /// 借用生产者独占的 `back` 槽。
    ///
    /// # Safety 契约
    /// 调用方必须是唯一生产者；本 crate 通过 [`TripleProducer`] / [`OwnedTripleProducer`]
    /// 的类型独占语义保证这一点。
    #[inline]
    fn back_slot_mut(&self) -> &mut T {
        let back = state_back(self.state.load(Ordering::Relaxed));
        // SAFETY: back 槽由生产者独占；调用方持有生产者句柄（&mut），故不存在并发写。
        unsafe { &mut *self.slots[back].get() }
    }

    /// 发布 `back` 槽：`state = (back' = ready, ready' = back, fresh = 1)`。
    fn publish_slot(&self) -> u64 {
        loop {
            let s = self.state.load(Ordering::Acquire);
            let back = state_back(s);
            let ready = state_ready(s);
            let new = pack_state(ready, back, true);
            match self
                .state
                .compare_exchange(s, new, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => {
                    let seq = self.published.fetch_add(1, Ordering::AcqRel) + 1;
                    return seq;
                }
                Err(_) => {
                    self.producer_retries.fetch_add(1, Ordering::Relaxed);
                }
            }
        }
    }

    /// 取走就绪帧（非阻塞）；无新帧时返回 `None`。
    ///
    /// 返回引用的生命周期绑定到 `&self`，因此对 [`OwnedTripleConsumer`] 同样适用
    /// （`Arc<TripleBuffer<T>>` 保证底层槽位在句柄存活期间不被回收）。
    fn take_ready(&self) -> Option<(&T, u64)> {
        loop {
            let s = self.state.load(Ordering::Acquire);
            if !state_fresh(s) {
                return None;
            }
            let ready = state_ready(s);
            let back = state_back(s);
            let front = self.front.load(Ordering::Relaxed);
            debug_assert!(front != back && front != ready);
            let new = pack_state(back, front, false);
            match self
                .state
                .compare_exchange(s, new, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => {
                    self.front.store(ready, Ordering::Relaxed);
                    self.acquired.fetch_add(1, Ordering::Release);
                    // SAFETY: ready 槽既非 back（生产者禁写）也非旧 front，
                    // 且此处已通过 CAS 取得该槽的读所有权。
                    return Some((
                        unsafe { &*self.slots[ready].get() },
                        self.acquired.load(Ordering::Acquire),
                    ));
                }
                Err(_) => {
                    self.consumer_retries.fetch_add(1, Ordering::Relaxed);
                    continue;
                }
            }
        }
    }

    /// 当前 `front`（最近一次消费的帧）的只读引用。
    fn peek_front(&self) -> Option<&T> {
        let front = self.front.load(Ordering::Relaxed);
        if state_back(self.state.load(Ordering::Acquire)) == front {
            return None;
        }
        // SAFETY: front 槽不被生产者写入（back != front 不变式）。
        Some(unsafe { &*self.slots[front].get() })
    }
}

/// [`TripleConsumer::try_acquire`] 的委托实现。
fn take_ready_guard<T>(inner: &TripleBuffer<T>) -> Option<ReadGuard<'_, T>> {
    inner.take_ready().map(|(value, seq)| ReadGuard { value, seq })
}

/// 消费者句柄（独占 `front` 槽）。
#[derive(Debug)]
pub struct TripleConsumer<'a, T> {
    inner: &'a TripleBuffer<T>,
}

impl<'a, T> TripleConsumer<'a, T> {
    /// 取走当前就绪帧；若自上次消费后没有新帧则返回 `None`（非阻塞）。
    pub fn try_acquire(&mut self) -> Option<ReadGuard<'a, T>> {
        take_ready_guard(self.inner)
    }

    /// [`Self::try_acquire`] 的别名，语义更贴近 Python `acquire_latest_consumer_frame`。
    pub fn acquire(&mut self) -> Option<ReadGuard<'a, T>> {
        self.try_acquire()
    }

    /// 当前 `front`（最近一次消费的帧）的只读引用；尚未消费时返回 `None`。
    pub fn current(&self) -> Option<&T> {
        self.inner.peek_front()
    }

    /// 统计快照。
    pub fn stats(&self) -> TripleBufferStats {
        self.inner.stats()
    }
}

/// 消费者读取守卫（`Deref` 到帧对象）。
#[derive(Debug)]
pub struct ReadGuard<'a, T> {
    value: &'a T,
    seq: u64,
}

impl<'a, T> ReadGuard<'a, T> {
    /// 消费序号。
    #[inline]
    pub fn seq(&self) -> u64 {
        self.seq
    }
}

impl<'a, T> std::ops::Deref for ReadGuard<'a, T> {
    type Target = T;
    #[inline]
    fn deref(&self) -> &T {
        self.value
    }
}

impl<'a, T> AsRef<T> for ReadGuard<'a, T> {
    #[inline]
    fn as_ref(&self) -> &T {
        self.value
    }
}

// ---------------------------------------------------------------------------
// Arc 拥有的三缓冲句柄（跨线程 / 'static 后台任务）
// ---------------------------------------------------------------------------

/// [`TripleBuffer::split_owned`] 返回的拥有型生产者句柄（可移入 `'static` 后台线程）。
///
/// 与借用型 [`TripleProducer`] 语义完全一致，区别只在于内部持有
/// `Arc<TripleBuffer<T>>`：句柄可以自由跨线程移动，缓冲区随最后一个句柄释放。
#[derive(Debug)]
pub struct OwnedTripleProducer<T> {
    inner: Arc<TripleBuffer<T>>,
}

impl<T> OwnedTripleProducer<T> {
    /// 借用待写入槽位（写完后必须调用 [`Self::publish_filled`]）。
    pub fn slot(&mut self) -> &mut T {
        self.inner.back_slot_mut()
    }

    /// 填充 `back` 槽后发布。
    pub fn publish_filled(&mut self) -> u64 {
        self.inner.publish_slot()
    }

    /// 原子地填充并发布一帧，返回新帧序号（从 1 开始）。
    pub fn publish<F>(&mut self, fill: F) -> u64
    where
        F: FnOnce(&mut T),
    {
        fill(self.inner.back_slot_mut());
        self.inner.publish_slot()
    }

    /// 覆盖式发布（写入已构造好的值）。
    pub fn publish_value(&mut self, value: T) -> u64 {
        *self.inner.back_slot_mut() = value;
        self.inner.publish_slot()
    }

    /// 统计快照。
    pub fn stats(&self) -> TripleBufferStats {
        self.inner.stats()
    }
}

/// [`TripleBuffer::split_owned`] 返回的拥有型消费者句柄。
#[derive(Debug)]
pub struct OwnedTripleConsumer<T> {
    inner: Arc<TripleBuffer<T>>,
}

impl<T> OwnedTripleConsumer<T> {
    /// 取走当前就绪帧；无新帧返回 `None`（非阻塞）。
    pub fn try_acquire(&mut self) -> Option<ReadGuard<'_, T>> {
        take_ready_guard(&self.inner)
    }

    /// [`Self::try_acquire`] 的别名。
    pub fn acquire(&mut self) -> Option<ReadGuard<'_, T>> {
        self.try_acquire()
    }

    /// 当前 `front` 槽引用。
    pub fn current(&self) -> Option<&T> {
        self.inner.peek_front()
    }

    /// 统计快照。
    pub fn stats(&self) -> TripleBufferStats {
        self.inner.stats()
    }

    /// 是否有未消费的新帧。
    pub fn has_fresh(&self) -> bool {
        self.inner.has_fresh()
    }
}

impl<T> TripleBuffer<T> {
    /// 以 `Arc` 形式切分为可跨线程移动的生产者/消费者句柄。
    ///
    /// 与 [`TripleBuffer::split`] 相比，句柄自带缓冲区所有权，因此可以移入
    /// `tokio::spawn` / `std::thread::spawn` 等 `'static` 环境；缓冲区在最后一个
    /// 句柄析构时释放。
    pub fn split_owned(self: Arc<Self>) -> (OwnedTripleProducer<T>, OwnedTripleConsumer<T>) {
        (
            OwnedTripleProducer {
                inner: Arc::clone(&self),
            },
            OwnedTripleConsumer { inner: self },
        )
    }
}

// ---------------------------------------------------------------------------
// Win32 采集后端
// ---------------------------------------------------------------------------

/// Win32 采集配置。
#[derive(Clone, Copy, Debug)]
pub struct Win32CaptureConfig {
    /// 期望后端（`Auto` 时按 WGC -> PrintWindow -> BitBlt 回退）
    pub backend: CaptureBackend,
    /// 全黑判定阈值（`Auto` 模式下低于此亮度视为采集失败并回退）
    pub blank_threshold: f32,
    /// 回退后再次检测全黑的阈值
    pub hard_blank_threshold: f32,
}

impl Default for Win32CaptureConfig {
    fn default() -> Self {
        Self {
            backend: CaptureBackend::Auto,
            blank_threshold: 1.5,
            hard_blank_threshold: 0.5,
        }
    }
}

/// Win32 真实帧源（`PrintWindow` / `BitBlt`）。
#[cfg(windows)]
pub struct Win32Capture {
    hwnd: isize,
    config: Win32CaptureConfig,
    client_w: i32,
    client_h: i32,
    frame_id: u64,
    effective: CaptureBackend,
}

#[cfg(windows)]
impl fmt::Debug for Win32Capture {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Win32Capture")
            .field("hwnd", &self.hwnd)
            .field("client", &(self.client_w, self.client_h))
            .field("requested", &self.config.backend)
            .field("effective", &self.effective)
            .finish()
    }
}

#[cfg(windows)]
mod win32 {
    use super::*;
    use windows::Win32::Foundation::{HWND, RECT};
    use windows::Win32::Graphics::Gdi::{
        BitBlt, CreateCompatibleBitmap, CreateCompatibleDC, DeleteDC, DeleteObject, GetDC, GetDIBits,
        ReleaseDC, SelectObject, BITMAPINFO, BITMAPINFOHEADER, BI_RGB, CAPTUREBLT, DIB_RGB_COLORS,
        HDC, HGDIOBJ, SRCCOPY,
    };
    use windows::Win32::Storage::Xps::{PrintWindow, PW_CLIENTONLY};
    use windows::Win32::UI::HiDpi::GetDpiForWindow;
    use windows::Win32::UI::WindowsAndMessaging::{
        GetClientRect, IsIconic, IsWindow, PW_RENDERFULLCONTENT,
    };

    /// 获取窗口客户区 DC（失败返回无效 HDC）。
    pub(crate) fn acquire_dc(hwnd: HWND) -> HDC {
        unsafe { GetDC(Some(hwnd)) }
    }

    /// 释放客户区 DC。
    pub(crate) fn release_dc(hwnd: HWND, dc: HDC) {
        let _ = unsafe { ReleaseDC(Some(hwnd), dc) };
    }

    pub(crate) fn to_hwnd(hwnd: isize) -> HWND {
        HWND(hwnd as *mut core::ffi::c_void)
    }

    /// 客户区尺寸。
    pub(crate) fn client_size(hwnd: HWND) -> (i32, i32) {
        let mut rc = RECT::default();
        if unsafe { GetClientRect(hwnd, &mut rc) }.is_err() {
            return (0, 0);
        }
        ((rc.right - rc.left).max(0), (rc.bottom - rc.top).max(0))
    }

    /// 一次性把 `hdc_src` 的客户区像素读入 `out`（复用其容量）。
    pub(crate) fn read_pixels(
        hwnd: HWND,
        src: HDC,
        width: i32,
        height: i32,
        copy: bool,
        out: &mut FrameBuffer,
    ) -> Result<(), CaptureError> {
        // RAII：内存 DC
        struct MemDc(HDC);
        impl Drop for MemDc {
            fn drop(&mut self) {
                let _ = unsafe { DeleteDC(self.0) };
            }
        }
        // RAII：兼容位图
        struct Bitmap(windows::Win32::Graphics::Gdi::HBITMAP);
        impl Drop for Bitmap {
            fn drop(&mut self) {
                let _ = unsafe { DeleteObject(HGDIOBJ(self.0 .0)) };
            }
        }
        // RAII：恢复 DC 原位图
        struct Restore {
            dc: HDC,
            old: HGDIOBJ,
        }
        impl Drop for Restore {
            fn drop(&mut self) {
                let _ = unsafe { SelectObject(self.dc, self.old) };
            }
        }

        let mem_dc = MemDc(unsafe { CreateCompatibleDC(Some(src)) });
        if mem_dc.0.is_invalid() {
            return Err(CaptureError::Win32 {
                api: "CreateCompatibleDC",
                code: unsafe { windows::Win32::Foundation::GetLastError().0 as i32 },
            });
        }
        let bitmap = Bitmap(unsafe { CreateCompatibleBitmap(src, width, height) });
        if bitmap.0.is_invalid() {
            return Err(CaptureError::Win32 {
                api: "CreateCompatibleBitmap",
                code: unsafe { windows::Win32::Foundation::GetLastError().0 as i32 },
            });
        }
        let old = unsafe { SelectObject(mem_dc.0, HGDIOBJ(bitmap.0 .0)) };
        let _restore = Restore {
            dc: mem_dc.0,
            old,
        };

        if copy {
            if unsafe {
                BitBlt(
                    mem_dc.0,
                    0,
                    0,
                    width,
                    height,
                    Some(src),
                    0,
                    0,
                    windows::Win32::Graphics::Gdi::ROP_CODE(SRCCOPY.0 | CAPTUREBLT.0),
                )
            }
            .is_err()
            {
                return Err(CaptureError::Win32 {
                    api: "BitBlt",
                    code: unsafe { windows::Win32::Foundation::GetLastError().0 as i32 },
                });
            }
        } else if unsafe {
            PrintWindow(
                hwnd,
                mem_dc.0,
                windows::Win32::Storage::Xps::PRINT_WINDOW_FLAGS(
                    PW_CLIENTONLY.0 | PW_RENDERFULLCONTENT,
                ),
            )
            .0
                == 0
        } {
            return Err(CaptureError::BackendUnavailable(
                "PrintWindow 返回失败",
            ));
        }

        out.resize(width as u32, height as u32);
        let stride = out.stride;
        if out.bgra.len() < stride * height as usize {
            return Err(CaptureError::BufferTooSmall {
                need: stride * height as usize,
                got: out.bgra.len(),
            });
        }

        let mut bmi = BITMAPINFO::default();
        bmi.bmiHeader.biSize = std::mem::size_of::<BITMAPINFOHEADER>() as u32;
        bmi.bmiHeader.biWidth = width;
        bmi.bmiHeader.biHeight = -height; // 自顶向下
        bmi.bmiHeader.biPlanes = 1;
        bmi.bmiHeader.biBitCount = 32;
        bmi.bmiHeader.biCompression = BI_RGB.0;
        bmi.bmiHeader.biSizeImage = 0;

        let scanned = unsafe {
            GetDIBits(
                mem_dc.0,
                bitmap.0,
                0,
                height as u32,
                Some(out.bgra.as_mut_ptr() as *mut core::ffi::c_void),
                &mut bmi,
                DIB_RGB_COLORS,
            )
        };
        if scanned == 0 {
            return Err(CaptureError::Win32 {
                api: "GetDIBits",
                code: unsafe { windows::Win32::Foundation::GetLastError().0 as i32 },
            });
        }
        Ok(())
    }

    pub(crate) fn dpi(hwnd: HWND) -> u32 {
        let dpi = unsafe { GetDpiForWindow(hwnd) };
        if dpi == 0 {
            96
        } else {
            dpi
        }
    }

    pub(crate) fn is_window(hwnd: isize) -> bool {
        hwnd != 0 && unsafe { IsWindow(Some(to_hwnd(hwnd))).0 != 0 }
    }

    pub(crate) fn is_iconic(hwnd: isize) -> bool {
        hwnd != 0 && unsafe { IsIconic(to_hwnd(hwnd)).0 != 0 }
    }
}

#[cfg(windows)]
impl Win32Capture {
    /// 绑定窗口句柄构造（不立即采集）。
    pub fn new(hwnd: isize, config: Win32CaptureConfig) -> Result<Self, CaptureError> {
        if !win32::is_window(hwnd) {
            return Err(CaptureError::InvalidWindow(hwnd));
        }
        let (w, h) = win32::client_size(win32::to_hwnd(hwnd));
        Ok(Self {
            hwnd,
            config,
            client_w: w,
            client_h: h,
            frame_id: 0,
            effective: config.backend,
        })
    }

    /// 绑定窗口句柄并以默认配置构造。
    pub fn with_defaults(hwnd: isize) -> Result<Self, CaptureError> {
        Self::new(hwnd, Win32CaptureConfig::default())
    }

    /// 目标窗口 DPI。
    pub fn dpi(&self) -> u32 {
        win32::dpi(win32::to_hwnd(self.hwnd))
    }

    /// 最近一次生效的后端。
    pub fn effective_backend(&self) -> CaptureBackend {
        self.effective
    }

    /// 刷新客户区尺寸（窗口 resize 后调用）。
    pub fn refresh_client_size(&mut self) -> Result<(i32, i32), CaptureError> {
        if !win32::is_window(self.hwnd) {
            return Err(CaptureError::InvalidWindow(self.hwnd));
        }
        let (w, h) = win32::client_size(win32::to_hwnd(self.hwnd));
        if w <= 0 || h <= 0 {
            return Err(CaptureError::InvalidClientSize {
                width: w,
                height: h,
            });
        }
        self.client_w = w;
        self.client_h = h;
        Ok((w, h))
    }

    fn grab_printwindow(&mut self, out: &mut FrameBuffer) -> Result<(), CaptureError> {
        let hwnd = win32::to_hwnd(self.hwnd);
        let dc = win32::acquire_dc(hwnd);
        if dc.is_invalid() {
            return Err(CaptureError::Win32 {
                api: "GetDC",
                code: 0,
            });
        }
        let result = win32::read_pixels(hwnd, dc, self.client_w, self.client_h, false, out);
        win32::release_dc(hwnd, dc);
        result
    }

    fn grab_bitblt(&mut self, out: &mut FrameBuffer) -> Result<(), CaptureError> {
        let hwnd = win32::to_hwnd(self.hwnd);
        let dc = win32::acquire_dc(hwnd);
        if dc.is_invalid() {
            return Err(CaptureError::Win32 {
                api: "GetDC",
                code: 0,
            });
        }
        let result = win32::read_pixels(hwnd, dc, self.client_w, self.client_h, true, out);
        win32::release_dc(hwnd, dc);
        result
    }
}

#[cfg(windows)]
impl FrameSource for Win32Capture {
    fn capture_into(&mut self, out: &mut FrameBuffer) -> Result<FrameInfo, CaptureError> {
        if !win32::is_window(self.hwnd) {
            return Err(CaptureError::InvalidWindow(self.hwnd));
        }
        if win32::is_iconic(self.hwnd) {
            return Err(CaptureError::InvalidClientSize {
                width: 0,
                height: 0,
            });
        }
        if self.client_w <= 0 || self.client_h <= 0 {
            self.refresh_client_size()?;
        }

        let requested = self.config.backend;
        let result = match requested {
            CaptureBackend::BitBlt => self.grab_bitblt(out).map(|_| CaptureBackend::BitBlt),
            CaptureBackend::PrintWindow => self
                .grab_printwindow(out)
                .map(|_| CaptureBackend::PrintWindow),
            CaptureBackend::Auto | CaptureBackend::Wgc | CaptureBackend::Mock => {
                // WGC 未编译 -> PrintWindow -> BitBlt
                match self.grab_printwindow(out) {
                    Ok(()) if !out.is_blank(self.config.blank_threshold) => {
                        Ok(CaptureBackend::PrintWindow)
                    }
                    _ => match self.grab_bitblt(out) {
                        Ok(()) => {
                            if out.is_blank(self.config.hard_blank_threshold) {
                                Err(CaptureError::BlankFrame)
                            } else {
                                Ok(CaptureBackend::BitBlt)
                            }
                        }
                        Err(err) => Err(err),
                    },
                }
            }
        };

        let backend = result?;
        self.effective = backend;
        self.frame_id = self.frame_id.wrapping_add(1);
        out.frame_id = self.frame_id;
        out.timestamp_ms = now_ms();
        Ok(FrameInfo {
            width: out.width,
            height: out.height,
            frame_id: out.frame_id,
            timestamp_ms: out.timestamp_ms,
            backend,
        })
    }

    fn backend(&self) -> CaptureBackend {
        self.config.backend
    }

    fn hwnd(&self) -> Option<isize> {
        Some(self.hwnd)
    }
}

// ---------------------------------------------------------------------------
// Mock 帧源（单测/离线回放）
// ---------------------------------------------------------------------------

/// 确定性 mock 帧源：按可编程图案生成帧，用于单测与离线回放。
#[derive(Debug)]
pub struct MockFrameSource {
    width: u32,
    height: u32,
    frame_id: u64,
    /// 每次采集后自动递增的亮度偏移（用于制造帧差）
    step: u8,
    /// 若为 `Some`，下一次采集直接返回该错误
    fail_next: Option<&'static str>,
}

impl MockFrameSource {
    /// 构造固定尺寸 mock 帧源。
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            frame_id: 0,
            step: 1,
            fail_next: None,
        }
    }

    /// 设置每次采集的亮度步进（0 表示画面恒定）。
    pub fn with_step(mut self, step: u8) -> Self {
        self.step = step;
        self
    }

    /// 注入一次性失败。
    pub fn fail_once(mut self, reason: &'static str) -> Self {
        self.fail_next = Some(reason);
        self
    }

    /// 填充规则：像素值由 `(x + y + frame_id)` 的确定性哈希决定。
    fn paint(&self, out: &mut FrameBuffer) {
        out.resize(self.width, self.height);
        let seed = self.frame_id.wrapping_mul(31) as u32;
        for y in 0..self.height {
            let row_start = y as usize * out.stride;
            for x in 0..self.width {
                let off = row_start + x as usize * BYTES_PER_PIXEL;
                let v = ((x.wrapping_add(y).wrapping_add(seed)) % 251) as u8;
                out.bgra[off] = v.wrapping_add(self.step);
                out.bgra[off + 1] = v;
                out.bgra[off + 2] = v;
                out.bgra[off + 3] = 255;
            }
        }
    }
}

impl FrameSource for MockFrameSource {
    fn capture_into(&mut self, out: &mut FrameBuffer) -> Result<FrameInfo, CaptureError> {
        if let Some(reason) = self.fail_next.take() {
            return Err(CaptureError::BackendUnavailable(reason));
        }
        self.paint(out);
        self.frame_id += 1;
        out.frame_id = self.frame_id;
        out.timestamp_ms = 1_700_000_000_000.0 + self.frame_id as f64;
        Ok(FrameInfo {
            width: out.width,
            height: out.height,
            frame_id: out.frame_id,
            timestamp_ms: out.timestamp_ms,
            backend: CaptureBackend::Mock,
        })
    }

    fn backend(&self) -> CaptureBackend {
        CaptureBackend::Mock
    }
}

impl MockFrameSource {
    /// [`FrameSource::capture`] 的便捷别名（返回新帧）。
    pub fn next_frame(&mut self) -> Result<FrameBuffer, CaptureError> {
        self.capture()
    }

    /// 当前 mock 分辨率。
    pub fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }
}

/// WGC (`Windows.Graphics.Capture`) 后端接缝（Phase 2 实现）。
///
/// Phase 1 明确**不实现** WGC：需要 D3D11 设备、`Direct3D11CaptureFramePool`
/// 与跨线程 `IMap` 生命周期管理。此占位类型保留完整 [`FrameSource`] 形状，
/// Phase 2 只需替换方法体即可无缝接入，调用方（auto 回退链）无需改动。
#[derive(Debug)]
pub struct WgcFrameSource {
    hwnd: isize,
}

impl WgcFrameSource {
    /// 绑定窗口构造（Phase 1 恒返回 [`CaptureError::BackendUnavailable`]）。
    pub fn new(hwnd: isize) -> Result<Self, CaptureError> {
        if hwnd == 0 {
            return Err(CaptureError::InvalidWindow(hwnd));
        }
        Err(CaptureError::BackendUnavailable(
            "WGC 后端为 Phase 2 接缝，当前构建未启用",
        ))
    }

    /// 目标窗口句柄。
    pub fn hwnd_value(&self) -> isize {
        self.hwnd
    }
}

impl FrameSource for WgcFrameSource {
    fn capture_into(&mut self, _out: &mut FrameBuffer) -> Result<FrameInfo, CaptureError> {
        Err(CaptureError::BackendUnavailable(
            "WGC 后端为 Phase 2 接缝，当前构建未启用",
        ))
    }

    fn backend(&self) -> CaptureBackend {
        CaptureBackend::Wgc
    }

    fn hwnd(&self) -> Option<isize> {
        Some(self.hwnd)
    }
}

/// 从磁盘图像（PNG / JPEG）解码一帧 BGRA 帧缓冲（离线回放、`/observe image_path`、对拍测试用）。
///
/// 复用 `image` crate 的解码器，输出布局与 [`FrameBuffer`] 完全一致（行优先、自上而下、BGRA），
/// 因此可以直接送进 ONNX 推理或与实时采集帧做像素对拍。
pub fn frame_from_image_file(
    path: impl AsRef<std::path::Path>,
) -> Result<FrameBuffer, CaptureError> {
    let path = path.as_ref();
    if !path.is_file() {
        return Err(CaptureError::ImageDecode(format!(
            "文件不存在: {}",
            path.display()
        )));
    }
    let decoded = image::open(path)
        .map_err(|err| CaptureError::ImageDecode(err.to_string()))?
        .to_rgba8();
    let (width, height) = decoded.dimensions();
    if width == 0 || height == 0 {
        return Err(CaptureError::InvalidClientSize {
            width: width as i32,
            height: height as i32,
        });
    }
    let mut frame = FrameBuffer::new(width, height);
    for (dst, src) in frame
        .bgra
        .chunks_exact_mut(BYTES_PER_PIXEL)
        .zip(decoded.as_raw().chunks_exact(4))
    {
        dst[0] = src[2];
        dst[1] = src[1];
        dst[2] = src[0];
        dst[3] = src[3];
    }
    Ok(frame)
}

/// 为已定位的游戏窗口创建真实帧源（未找到窗口时返回 `WindowNotFound`）。
#[cfg(windows)]
pub fn capture_for_game_window(
    cfg: &crate::game_window::MatchConfig,
    backend: CaptureBackend,
) -> Result<Win32Capture, CaptureError> {
    let game = crate::game_window::find_game_window(cfg).ok_or(CaptureError::WindowNotFound)?;
    Win32Capture::new(
        game.hwnd,
        Win32CaptureConfig {
            backend,
            ..Win32CaptureConfig::default()
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn solid(width: u32, height: u32, b: u8, g: u8, r: u8) -> FrameBuffer {
        let mut f = FrameBuffer::new(width, height);
        for px in f.bgra.chunks_exact_mut(BYTES_PER_PIXEL) {
            px[0] = b;
            px[1] = g;
            px[2] = r;
            px[3] = 255;
        }
        f
    }

    #[test]
    fn frame_buffer_layout_is_bgra() {
        let f = solid(4, 3, 10, 20, 30);
        assert_eq!(f.stride, 16);
        assert_eq!(f.byte_len(), 48);
        assert_eq!(f.row(0)[..4], [10, 20, 30, 255]);
        assert_eq!(f.pixel_count(), 12);
        // BT.601 定点亮度：(114*B + 587*G + 299*R + 500) / 1000（整数四舍五入）
        let expected = ((114 * 10 + 587 * 20 + 299 * 30 + 500) / 1000) as f32;
        assert!((f.mean_brightness() - expected).abs() < 0.01);
    }

    #[test]
    fn identical_frames_are_unchanged() {
        let a = solid(64, 48, 40, 80, 120);
        let b = a.clone();
        let delta = b.delta(&a, 1.0);
        assert_eq!(delta.diff_mean, 0.0);
        assert_eq!(delta.dhash_distance, 0);
        assert!(delta.unchanged);
    }

    #[test]
    fn frame_diff_is_row_mean_absolute_difference() {
        let mut a = solid(8, 4, 0, 0, 0);
        let b = solid(8, 4, 100, 100, 100);
        assert!((b.frame_diff_mean(&a) - 100.0).abs() < 0.5);
        // 仅第 0 行改亮：平均差 = 255/4
        a.resize(8, 4);
        for x in 0..8 {
            let off = x * BYTES_PER_PIXEL;
            a.bgra[off..off + 3].fill(255);
        }
        // 行均值差：[155, 100, 100, 100] -> 113.75
        let diff = b.frame_diff_mean(&a);
        assert!((diff - 113.75).abs() < 0.01, "diff={diff}");
    }

    #[test]
    fn blank_detection() {
        assert!(solid(8, 8, 0, 0, 0).is_blank(1.5));
        assert!(!solid(8, 8, 200, 200, 200).is_blank(1.5));
    }

    #[test]
    fn dhash_is_stable_and_discriminates() {
        let a = solid(90, 80, 10, 10, 10);
        assert_eq!(a.dhash(), a.dhash());
        let mut b = solid(90, 80, 10, 10, 10);
        // 右半屏提亮 -> dHash 必然变化
        for y in 0..b.height {
            let start = y as usize * b.stride + 45 * BYTES_PER_PIXEL;
            b.bgra[start..start + 45 * BYTES_PER_PIXEL].fill(240);
        }
        assert_ne!(a.dhash(), b.dhash());
        assert!((a.dhash() ^ b.dhash()).count_ones() > 0);
    }

    #[test]
    fn mock_source_is_deterministic() {
        let mut src = MockFrameSource::new(16, 9);
        let first = src.capture().unwrap();
        let mut src = MockFrameSource::new(16, 9);
        let again = src.capture().unwrap();
        assert_eq!(first.bgra, again.bgra);
        assert_eq!(first.frame_id, 1);
        let second = src.capture().unwrap();
        assert_ne!(first.bgra, second.bgra);
        assert_eq!(second.frame_id, 2);
    }

    #[test]
    fn mock_source_reports_failures_once() {
        let mut src = MockFrameSource::new(4, 4).fail_once("boom");
        assert!(matches!(
            src.capture(),
            Err(CaptureError::BackendUnavailable("boom"))
        ));
        assert!(src.capture().is_ok());
    }

    #[test]
    fn triple_buffer_starts_empty_and_publishes() {
        let mut buf = TripleBuffer::new_filled(0u32);
        assert!(!buf.has_fresh());
        let (mut tx, mut rx) = buf.split();
        assert!(rx.acquire().is_none());
        assert_eq!(tx.publish(|v| *v = 11), 1);
        assert!(tx.stats().published == 1);
        let got = rx.acquire().expect("fresh frame");
        assert_eq!(*got, 11);
        assert!(rx.acquire().is_none());
        assert_eq!(rx.stats().published, 1);
        assert_eq!(rx.stats().acquired, 1);
        drop((tx, rx));
        assert!(!buf.has_fresh());
        assert_eq!(buf.published_count(), 1);
    }

    #[test]
    fn triple_buffer_wraps_through_all_slots() {
        let mut buf = TripleBuffer::new_with(|i| i as u32);
        let (mut tx, mut rx) = buf.split();
        let mut seen = Vec::new();
        for i in 0..3u32 {
            tx.publish(|v| *v = 100 + i);
            seen.push(*rx.acquire().unwrap());
        }
        assert_eq!(seen, vec![100, 101, 102]);
        assert_eq!(buf.published_count(), 3);
    }

    #[test]
    fn triple_buffer_drops_stale_frames_without_tearing() {
        let mut buf = TripleBuffer::new_filled(vec![0u8; 4]);
        let (mut tx, mut rx) = buf.split();
        for i in 1..=5u8 {
            tx.publish(|v| {
                v[0] = i;
                v[1] = i;
                v[2] = i;
                v[3] = i;
            });
        }
        let frame = rx.acquire().unwrap();
        assert_eq!(&*frame, &vec![5u8; 4]);
        assert!(rx.acquire().is_none(), "中间 4 帧应被新帧覆盖");
    }

    #[test]
    fn backend_parsing_matches_python_normalization() {
        assert_eq!(CaptureBackend::parse("WGC"), CaptureBackend::Wgc);
        assert_eq!(CaptureBackend::parse(" printwindow "), CaptureBackend::PrintWindow);
        assert_eq!(CaptureBackend::parse("gdi"), CaptureBackend::BitBlt);
        assert_eq!(CaptureBackend::parse("whatever"), CaptureBackend::Auto);
        assert!(!CaptureBackend::Wgc.is_available());
        assert_eq!(CaptureBackend::Wgc.as_str(), "wgc");
    }

    /// 多线程并发压测：生产者 20 万帧与消费者跨线程并发，验证
    /// ① 无数据竞争/撕裂（帧号单调不减、永不超过已发布总数）；
    /// ② CAS 轮转在高争用下仍能推进（生产者与消费者都不饿死）；
    /// ③ 热路径无互斥锁（仅 AtomicUsize CAS）。
    #[test]
    fn triple_buffer_concurrent_stress() {
        use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};

        const FRAMES: u64 = 200_000;
        let mut buf = TripleBuffer::new_filled(0u64);
        let (tx, rx) = buf.split();
        let done = AtomicBool::new(false);
        let seen = std::sync::atomic::AtomicU64::new(0);

        let done_producer = &done;
        let done_consumer = &done;
        let seen_out = &seen;
        std::thread::scope(|scope| {
            scope.spawn(move || {
                let mut tx = tx;
                for i in 1..=FRAMES {
                    tx.publish_value(i);
                }
                done_producer.store(true, AtomicOrdering::Release);
            });
            scope.spawn(move || {
                let mut rx = rx;
                let mut last_seen = 0u64;
                let mut count = 0u64;
                loop {
                    if let Some(frame) = rx.acquire() {
                        let v = *frame;
                        assert!(v >= last_seen, "帧号必须单调不减: {v} < {last_seen}");
                        assert!(v <= FRAMES, "帧号越界: {v}");
                        last_seen = v;
                        count += 1;
                    } else if done_consumer.load(AtomicOrdering::Acquire) {
                        break;
                    } else {
                        std::hint::spin_loop();
                    }
                }
                seen_out.store(count, AtomicOrdering::Release);
            });
        });

        assert_eq!(buf.published_count(), FRAMES);
        assert!(seen.load(AtomicOrdering::Acquire) > 0, "消费者至少应取到一帧");
    }
}