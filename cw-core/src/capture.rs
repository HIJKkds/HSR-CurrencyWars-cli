//! `capture` — frame buffers, the lock-free triple buffer and Win32 capture backends.
//!
//! Zero-copy `FrameHub` (`Arc` + `tokio::sync::watch`) · SPSC `TripleBuffer` (atomic slot rotation,
//! no mutex on the frame path) · `Win32Capture` (`PrintWindow` -> `BitBlt` fallback) · mock seam.
use std::cell::UnsafeCell;
use std::fmt;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};
use serde::{Deserialize, Serialize};
/// BGRA bytes per pixel.
pub const BYTES_PER_PIXEL: usize = 4;
/// WGC (`Windows.Graphics.Capture`) compiled in? Phase 2 seam, always `false` for now.
pub const WGC_AVAILABLE: bool = false;
/// One BGRA frame: `stride * height` bytes, top-down rows, pixels `B, G, R, A`.
#[derive(Clone, PartialEq)]
pub struct FrameBuffer {
    pub width: u32, pub height: u32, pub stride: usize,
    pub bgra: Vec<u8>, pub frame_id: u64, pub timestamp_ms: f64,
}
impl fmt::Debug for FrameBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "FrameBuffer {}x{} stride={} bytes={} id={} ts={}", self.width, self.height, self.stride, self.bgra.len(), self.frame_id, self.timestamp_ms)
    }
}
impl FrameBuffer {
    pub fn new(width: u32, height: u32) -> Self { Self::with_timestamp(width, height, 0, 0.0) }
    pub fn with_timestamp(width: u32, height: u32, frame_id: u64, timestamp_ms: f64) -> Self {
        let stride = width as usize * BYTES_PER_PIXEL;
        Self { width, height, stride, bgra: vec![0u8; stride * height as usize], frame_id, timestamp_ms }
    }
    /// Build from existing BGRA bytes; `None` when the length does not match.
    pub fn from_bgra(width: u32, height: u32, bgra: Vec<u8>) -> Option<Self> {
        let stride = width as usize * BYTES_PER_PIXEL;
        (bgra.len() == stride * height as usize).then(|| Self { width, height, stride, bgra, frame_id: 0, timestamp_ms: 0.0 })
    }
    #[inline] pub fn pixel_count(&self) -> usize { self.width as usize * self.height as usize }
    #[inline] pub fn byte_len(&self) -> usize { self.stride * self.height as usize }
    #[inline] pub fn is_empty(&self) -> bool { self.width == 0 || self.height == 0 || self.bgra.is_empty() }
    #[inline] pub fn same_size(&self, other: &FrameBuffer) -> bool { self.width == other.width && self.height == other.height }
    /// Resize in place, reusing the allocation.
    pub fn resize(&mut self, width: u32, height: u32) {
        let stride = width as usize * BYTES_PER_PIXEL;
        let needed = stride * height as usize;
        self.width = width; self.height = height; self.stride = stride;
        if self.bgra.len() != needed { self.bgra.resize(needed, 0); }
    }
    #[inline] pub fn row(&self, y: u32) -> &[u8] { let s = y as usize * self.stride; &self.bgra[s..s + self.stride] }
    /// BT.601 mean luma of row `y` (`0.0..=255.0`).
    pub fn row_mean(&self, y: u32) -> f32 {
        if y >= self.height || self.stride == 0 { return 0.0; }
        let sum: u64 = self.row(y).chunks_exact(BYTES_PER_PIXEL).map(|px| u64::from(luma_bgra(px))).sum();
        sum as f32 / self.width.max(1) as f32
    }
    pub fn row_means(&self) -> Vec<f32> { (0..self.height).map(|y| self.row_mean(y)).collect() }
    pub fn mean_brightness(&self) -> f32 {
        if self.is_empty() { return 0.0; }
        let sum: u64 = self.bgra.chunks_exact(BYTES_PER_PIXEL).map(|px| u64::from(luma_bgra(px))).sum();
        sum as f32 / self.pixel_count().max(1) as f32
    }
    #[inline]
    pub fn is_blank(&self, threshold: f32) -> bool {
        if self.is_empty() { return true; }
        let pixels = self.pixel_count();
        if pixels <= 16_384 { return self.mean_brightness() < threshold; }
        // Fast 4x strided luma check on large frames (1080p -> 518k pixels instead of 2.07M).
        let step = BYTES_PER_PIXEL * 4;
        let (mut sum, mut n) = (0u64, 0u64);
        for px in self.bgra.chunks_exact(step) { sum += u64::from(luma_bgra(px)); n += 1; }
        (sum as f32 / n.max(1) as f32) < threshold
    }
    /// Mean absolute difference of per-row luma means (the cheap `unchanged` gate).
    pub fn frame_diff_mean(&self, other: &FrameBuffer) -> f32 {
        let rows = self.height.min(other.height) as usize;
        if rows == 0 || self.is_empty() || other.is_empty() { return 255.0; }
        let mut total = 0.0f64;
        for i in 0..rows {
            let (a, b) = (self.row_mean(scale_row(i, rows, self.height)), other.row_mean(scale_row(i, rows, other.height)));
            total += f64::from((a - b).abs());
        }
        (total / rows as f64) as f32
    }
    /// Per-pixel mean absolute difference, sampling every `step` pixels.
    pub fn pixel_diff_mean(&self, other: &FrameBuffer, step: usize) -> f32 {
        if self.width != other.width || self.height != other.height || self.is_empty() { return 255.0; }
        let step = BYTES_PER_PIXEL * step.max(1);
        let (mut total, mut count) = (0u64, 0u64);
        for (a, b) in self.bgra.chunks_exact(step).zip(other.bgra.chunks_exact(step)) {
            for i in 0..3 { total += u64::from((i32::from(a[i]) - i32::from(b[i])).unsigned_abs()); }
            count += 3;
        }
        if count == 0 { 255.0 } else { (total as f64 / count as f64) as f32 }
    }
    /// 64-bit dHash over a 9x8 luma grid (horizontal neighbour gradient).
    pub fn dhash(&self) -> u64 {
        if self.is_empty() { return 0; }
        let mut gray = [[0f32; 9]; 8];
        for (gy, row) in gray.iter_mut().enumerate() { for (gx, cell) in row.iter_mut().enumerate() { *cell = self.cell_mean(gx, 9, gy, 8); } }
        let mut hash = 0u64;
        for (bit, pair) in gray.iter().flat_map(|r| r.windows(2)).enumerate() { if pair[0] < pair[1] { hash |= 1 << bit; } }
        hash
    }
    /// Mean luma of grid cell `(cx, cy)` of a `cols x rows` layout.
    fn cell_mean(&self, cx: usize, cols: usize, cy: usize, rows: usize) -> f32 {
        let (w, h) = (self.width as usize, self.height as usize);
        let (x0, x1) = (cx * w / cols, (((cx + 1) * w / cols).max(cx * w / cols + 1)).min(w));
        let (y0, y1) = (cy * h / rows, (((cy + 1) * h / rows).max(cy * h / rows + 1)).min(h));
        let sy = if y1.saturating_sub(y0) >= 16 { 4 } else { 1 };
        let sx = if x1.saturating_sub(x0) >= 16 { 4 } else { 1 };
        let (mut sum, mut n) = (0u64, 0u64);
        let mut y = y0;
        while y < y1 {
            let row = self.row(y as u32);
            let mut x = x0;
            while x < x1 {
                let off = x * BYTES_PER_PIXEL;
                sum += u64::from(luma_bgra(&row[off..off + BYTES_PER_PIXEL]));
                n += 1;
                x += sx;
            }
            y += sy;
        }
        if n == 0 { 0.0 } else { sum as f32 / n as f32 }
    }
    /// Frame-to-frame difference (`unchanged` gate for `cw_observe(lite=true)`).
    pub fn delta(&self, previous: &FrameBuffer, unchanged_threshold: f32) -> FrameDelta {
        let diff_mean = self.frame_diff_mean(previous);
        let dhash_distance = (self.dhash() ^ previous.dhash()).count_ones();
        FrameDelta { frame_id: self.frame_id, previous_frame_id: previous.frame_id, diff_mean, dhash_distance, unchanged: diff_mean < unchanged_threshold && dhash_distance <= 2 }
    }
}
/// Frame-to-frame difference metrics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct FrameDelta {
    pub frame_id: u64, pub previous_frame_id: u64, pub diff_mean: f32,
    pub dhash_distance: u32, pub unchanged: bool,
}
impl FrameDelta { #[inline] pub fn changed(&self) -> bool { !self.unchanged } }
/// BGRA pixel -> BT.601 luma, fixed-point rounded.
#[inline] fn luma_bgra(px: &[u8]) -> u32 { (114 * u32::from(px[0]) + 587 * u32::from(px[1]) + 299 * u32::from(px[2]) + 500) / 1000 }
#[inline]
fn scale_row(i: usize, rows: usize, height: u32) -> u32 {
    if height as usize == rows { return i as u32; }
    (i * height as usize / rows).min(height as usize - 1) as u32
}
/// Current Unix time in milliseconds.
pub fn now_ms() -> f64 { SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs_f64() * 1000.0).unwrap_or(0.0) }
/// Capture error.
#[derive(Debug, thiserror::Error)]
pub enum CaptureError {
    #[error("未找到《崩坏：星穹铁道》游戏窗口")] WindowNotFound,
    #[error("窗口句柄无效: {0}")] InvalidWindow(isize),
    #[error("客户区尺寸非法: {width}x{height}")] InvalidClientSize { width: i32, height: i32 },
    #[error("Win32 调用失败: {api} (code={code})")] Win32 { api: &'static str, code: i32 },
    #[error("采集后端不可用: {0}")] BackendUnavailable(&'static str),
    #[error("捕获到全黑帧（可能处于独占全屏或最小化状态）")] BlankFrame,
    #[error("帧缓冲容量不足: need={need} got={got}")] BufferTooSmall { need: usize, got: usize },
    #[error("截断帧: 期望 {expected} 行, 实际 {scanned} 行")] TruncatedFrame { expected: i32, scanned: i32 },
    #[error("采集超时")] Timeout,
    #[error("图像解码失败: {0}")] ImageDecode(String),
}
/// Capture backend kind.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CaptureBackend { #[default] Auto, Wgc, PrintWindow, BitBlt, Mock }
impl CaptureBackend {
    pub fn as_str(self) -> &'static str {
        match self { Self::Auto => "auto", Self::Wgc => "wgc", Self::PrintWindow => "print_window", Self::BitBlt => "bitblt", Self::Mock => "mock" }
    }
    /// Parse a config string (case-insensitive, aligned with `normalize_capture_backend`).
    pub fn parse(raw: &str) -> CaptureBackend {
        match raw.trim().to_ascii_lowercase().as_str() {
            "wgc" | "windows.graphics.capture" => Self::Wgc,
            "printwindow" | "print_window" | "pw" => Self::PrintWindow,
            "bitblt" | "gdi" => Self::BitBlt,
            "mock" => Self::Mock,
            _ => Self::Auto,
        }
    }
    pub fn is_available(self) -> bool { match self { Self::Wgc => WGC_AVAILABLE, Self::Mock => true, _ => cfg!(windows) } }
}
/// Zero-copy frame handle shared through `Arc`.
pub type SharedFrame = Arc<FrameBuffer>;
/// Publish stamp (sequence + capture frame id + time + size).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct FrameStamp { pub seq: u64, pub frame_id: u64, pub timestamp_ms: f64, pub width: u32, pub height: u32 }
/// One published frame: handle + stamp.
#[derive(Clone, Debug)]
pub struct FrameSnapshot { pub frame: SharedFrame, pub stamp: FrameStamp }
impl FrameSnapshot { pub fn seq(&self) -> u64 { self.stamp.seq } }
/// Zero-copy publish hub: every subscriber sees the same `Arc` pixels.
#[cfg(feature = "pipe-service")]
#[derive(Debug)]
pub struct FrameHub { tx: tokio::sync::watch::Sender<Option<FrameSnapshot>>, seq: AtomicU64 }
#[cfg(feature = "pipe-service")]
impl Default for FrameHub { fn default() -> Self { Self::new() } }
#[cfg(feature = "pipe-service")]
impl FrameHub {
    pub fn new() -> Self { let (tx, _rx) = tokio::sync::watch::channel(None); Self { tx, seq: AtomicU64::new(0) } }
    /// Latest publish sequence (0 = never published).
    pub fn seq(&self) -> u64 { self.seq.load(Ordering::Acquire) }
    /// Current snapshot (O(1) `Arc` clone).
    pub fn latest(&self) -> Option<FrameSnapshot> { self.tx.borrow().clone() }
    pub fn subscribe(&self) -> FrameSubscription { FrameSubscription { rx: self.tx.subscribe() } }
    /// Publish an owned buffer (one move, no pixel copy).
    pub fn publish_owned(&self, frame: FrameBuffer) -> FrameStamp { self.publish(Arc::new(frame)) }
    /// Publish an `Arc` frame; no receiver needed and the frame is never dropped when idle.
    pub fn publish(&self, frame: SharedFrame) -> FrameStamp {
        let seq = self.seq.fetch_add(1, Ordering::AcqRel) + 1;
        let stamp = FrameStamp { seq, frame_id: frame.frame_id, timestamp_ms: frame.timestamp_ms, width: frame.width, height: frame.height };
        self.tx.send_replace(Some(FrameSnapshot { frame, stamp }));
        stamp
    }
}
/// Frame subscription end.
#[cfg(feature = "pipe-service")]
#[derive(Debug)]
pub struct FrameSubscription { rx: tokio::sync::watch::Receiver<Option<FrameSnapshot>> }
#[cfg(feature = "pipe-service")]
impl FrameSubscription {
    pub fn latest(&self) -> Option<FrameSnapshot> { self.rx.borrow().clone() }
    /// Freshness gate: only a frame newer than `after_seq`.
    pub fn take_fresh(&self, after_seq: u64) -> Option<FrameSnapshot> {
        let snapshot = self.rx.borrow().clone()?;
        (snapshot.stamp.seq > after_seq).then_some(snapshot)
    }
    /// Event-driven wait for a newer frame (async, no full-frame polling).
    pub async fn wait_fresh(&mut self, after_seq: u64, timeout: std::time::Duration) -> Option<FrameSnapshot> {
        let deadline = tokio::time::Instant::now() + timeout;
        loop {
            if let Some(snapshot) = self.take_fresh(after_seq) { return Some(snapshot); }
            let left = deadline.saturating_duration_since(tokio::time::Instant::now());
            if left.is_zero() || !matches!(tokio::time::timeout(left, self.rx.changed()).await, Ok(Ok(()))) { return None; }
        }
    }
    /// Event-driven wait for a newer frame (sync context, 1 ms sleeps).
    pub fn wait_fresh_blocking(&mut self, after_seq: u64, timeout: std::time::Duration) -> Option<FrameSnapshot> {
        let deadline = std::time::Instant::now() + timeout;
        loop {
            if let Some(snapshot) = self.take_fresh(after_seq) { return Some(snapshot); }
            if std::time::Instant::now() >= deadline { return None; }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }
}
/// Default capture backend (`Auto`: PrintWindow -> BitBlt fallback).
pub const DEFAULT_CAPTURE_BACKEND: CaptureBackend = CaptureBackend::Auto;
/// Per-frame metadata.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FrameInfo { pub width: u32, pub height: u32, pub frame_id: u64, pub timestamp_ms: f64, pub backend: CaptureBackend }
impl FrameInfo { #[inline] pub fn resolution(&self) -> [u32; 2] { [self.width, self.height] } }
/// Frame source abstraction (real Win32 backend or deterministic mock).
pub trait FrameSource: Send {
    /// Capture the next frame into `out` (the implementation resizes when needed).
    fn capture_into(&mut self, out: &mut FrameBuffer) -> Result<FrameInfo, CaptureError>;
    fn capture(&mut self) -> Result<FrameBuffer, CaptureError> {
        let mut frame = FrameBuffer::new(0, 0);
        self.capture_into(&mut frame)?;
        Ok(frame)
    }
    fn backend(&self) -> CaptureBackend;
    fn hwnd(&self) -> Option<isize> { None }
    fn describe(&self) -> String { format!("{}:hwnd={:?}", self.backend().as_str(), self.hwnd()) }
}
const IDX_BITS: usize = 2;
const IDX_MASK: usize = (1 << IDX_BITS) - 1;
const FRESH_BIT: usize = 1 << (IDX_BITS * 2);
/// Pack `back | ready << 2 | fresh << 4`.
#[inline]
fn pack_state(back: usize, ready: usize, fresh: bool) -> usize {
    debug_assert!(back < 3 && ready < 3 && back != ready);
    back | (ready << IDX_BITS) | if fresh { FRESH_BIT } else { 0 }
}
#[inline] fn state_back(s: usize) -> usize { s & IDX_MASK }
#[inline] fn state_ready(s: usize) -> usize { (s >> IDX_BITS) & IDX_MASK }
#[inline] fn state_fresh(s: usize) -> bool { s & FRESH_BIT != 0 }
/// Runtime counters of a triple buffer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TripleBufferStats { pub published: u64, pub acquired: u64, pub consumer_retries: u64, pub producer_retries: u64 }
/// SPSC lock-free triple buffer over `back` / `ready` / `front`.
///
/// The producer owns `back`, the consumer owns `front`; one CAS on the packed
/// `AtomicUsize` rotates the slots, so the frame path never takes a mutex.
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
    /// Packed slot state (see [`pack_state`]).
    state: AtomicUsize,
    /// Consumer-private slot (written after this consumer's CAS).
    front: AtomicUsize,
    published: AtomicU64, acquired: AtomicU64,
    producer_retries: AtomicU64, consumer_retries: AtomicU64,
}
// SAFETY: the producer only writes `back`, the consumer only reads `front`; the two never
// overlap, so `T: Send` is enough to move frames between threads.
unsafe impl<T: Send> Send for TripleBuffer<T> {}
unsafe impl<T: Send> Sync for TripleBuffer<T> {}
impl<T> fmt::Debug for TripleBuffer<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "TripleBuffer state={} published={} acquired={}", self.state.load(Ordering::Relaxed), self.published.load(Ordering::Relaxed), self.acquired.load(Ordering::Relaxed))
    }
}
impl<T> TripleBuffer<T> {
    pub const CAPACITY: usize = 3;
    /// Build the three slots with `factory(slot_index)`.
    pub fn new_with<F: FnMut(usize) -> T>(mut factory: F) -> Self {
        Self {
            slots: [UnsafeCell::new(factory(0)), UnsafeCell::new(factory(1)), UnsafeCell::new(factory(2))],
            state: AtomicUsize::new(pack_state(0, 1, false)), front: AtomicUsize::new(2),
            published: AtomicU64::new(0), acquired: AtomicU64::new(0),
            producer_retries: AtomicU64::new(0), consumer_retries: AtomicU64::new(0),
        }
    }
    pub fn stats(&self) -> TripleBufferStats {
        TripleBufferStats { published: self.published.load(Ordering::Acquire), acquired: self.acquired.load(Ordering::Acquire), consumer_retries: self.consumer_retries.load(Ordering::Acquire), producer_retries: self.producer_retries.load(Ordering::Acquire) }
    }
    pub fn has_fresh(&self) -> bool { state_fresh(self.state.load(Ordering::Acquire)) }
    pub fn published_count(&self) -> u64 { self.published.load(Ordering::Acquire) }
    /// Split into single-producer / single-consumer handles.
    pub fn split(&mut self) -> (TripleProducer<'_, T>, TripleConsumer<'_, T>) {
        (TripleProducer { inner: self }, TripleConsumer { inner: self })
    }
    /// Borrow the producer-owned `back` slot.
    #[inline]
    fn back_slot_mut(&self) -> &mut T {
        let back = state_back(self.state.load(Ordering::Relaxed));
        // SAFETY: the caller holds the producer handle, so no concurrent write exists.
        unsafe { &mut *self.slots[back].get() }
    }
    /// Publish `back`: `(back' = ready, ready' = back, fresh = 1)`.
    fn publish_slot(&self) -> u64 {
        loop {
            let s = self.state.load(Ordering::Acquire);
            let new = pack_state(state_ready(s), state_back(s), true);
            if self.state.compare_exchange(s, new, Ordering::AcqRel, Ordering::Acquire).is_ok() { return self.published.fetch_add(1, Ordering::AcqRel) + 1; }
            self.producer_retries.fetch_add(1, Ordering::Relaxed);
        }
    }
    /// Take the ready frame (non-blocking).
    fn take_ready(&self) -> Option<(&T, u64)> {
        loop {
            let s = self.state.load(Ordering::Acquire);
            if !state_fresh(s) { return None; }
            let (ready, back, front) = (state_ready(s), state_back(s), self.front.load(Ordering::Relaxed));
            debug_assert!(front != back && front != ready);
            let new = pack_state(back, front, false);
            if self.state.compare_exchange(s, new, Ordering::AcqRel, Ordering::Acquire).is_err() { self.consumer_retries.fetch_add(1, Ordering::Relaxed); continue; }
            self.front.store(ready, Ordering::Relaxed);
            let seq = self.acquired.fetch_add(1, Ordering::AcqRel) + 1;
            // SAFETY: `ready` is neither `back` nor the old `front`; this CAS owns it.
            return Some((unsafe { &*self.slots[ready].get() }, seq));
        }
    }
    /// Current `front` frame (last consumed).
    fn peek_front(&self) -> Option<&T> {
        let front = self.front.load(Ordering::Relaxed);
        if state_back(self.state.load(Ordering::Acquire)) == front { return None; }
        // SAFETY: `front != back`, so the producer never writes this slot.
        Some(unsafe { &*self.slots[front].get() })
    }
}
impl<T: Clone> TripleBuffer<T> {
    /// Fill all three slots with the same value.
    pub fn new_filled(value: T) -> Self { Self::new_with(|_| value.clone()) }
}
/// Producer handle (owns the `back` slot).
#[derive(Debug)]
pub struct TripleProducer<'a, T> { inner: &'a TripleBuffer<T> }
impl<'a, T> TripleProducer<'a, T> {
    /// Borrow the writable slot; call [`Self::publish_filled`] afterwards.
    pub fn slot(&mut self) -> &mut T { self.inner.back_slot_mut() }
    pub fn publish_filled(&mut self) -> u64 { self.inner.publish_slot() }
    /// Fill and publish; returns the new frame sequence (from 1).
    pub fn publish<F: FnOnce(&mut T)>(&mut self, fill: F) -> u64 { fill(self.inner.back_slot_mut()); self.inner.publish_slot() }
    pub fn publish_value(&mut self, value: T) -> u64 { *self.inner.back_slot_mut() = value; self.inner.publish_slot() }
    pub fn stats(&self) -> TripleBufferStats { self.inner.stats() }
}
/// Consumer handle (owns the `front` slot).
#[derive(Debug)]
pub struct TripleConsumer<'a, T> { inner: &'a TripleBuffer<T> }
impl<'a, T> TripleConsumer<'a, T> {
    /// Take the ready frame; `None` when nothing was published since the last take.
    pub fn try_acquire(&mut self) -> Option<ReadGuard<'_, T>> { self.inner.take_ready().map(|(value, seq)| ReadGuard { value, seq }) }
    /// Alias of [`Self::try_acquire`].
    pub fn acquire(&mut self) -> Option<ReadGuard<'_, T>> { self.try_acquire() }
    pub fn current(&self) -> Option<&T> { self.inner.peek_front() }
    pub fn stats(&self) -> TripleBufferStats { self.inner.stats() }
}
/// Consumer read guard (`Deref` to the frame).
#[derive(Debug)]
pub struct ReadGuard<'a, T> { value: &'a T, seq: u64 }
impl<'a, T> ReadGuard<'a, T> { #[inline] pub fn seq(&self) -> u64 { self.seq } }
impl<'a, T> std::ops::Deref for ReadGuard<'a, T> {
    type Target = T;
    #[inline] fn deref(&self) -> &T { self.value }
}
impl<'a, T> AsRef<T> for ReadGuard<'a, T> { #[inline] fn as_ref(&self) -> &T { self.value } }
/// Win32 capture configuration.
#[derive(Clone, Copy, Debug)]
pub struct Win32CaptureConfig { pub backend: CaptureBackend, pub blank_threshold: f32, pub hard_blank_threshold: f32 }
impl Default for Win32CaptureConfig {
    fn default() -> Self { Self { backend: CaptureBackend::Auto, blank_threshold: 1.5, hard_blank_threshold: 0.5 } }
}
/// Real Win32 frame source (`PrintWindow` / `BitBlt`).
#[cfg(windows)]
pub struct Win32Capture { hwnd: isize, config: Win32CaptureConfig, client_w: i32, client_h: i32, frame_id: u64, effective: CaptureBackend, gdi_cache: Option<win32::GdiSurface> }
#[cfg(windows)]
impl fmt::Debug for Win32Capture {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Win32Capture hwnd={} client={}x{} requested={:?} effective={:?}", self.hwnd, self.client_w, self.client_h, self.config.backend, self.effective)
    }
}
#[cfg(windows)]
mod win32 {
    use super::*;
    use windows::Win32::Foundation::{GetLastError, HWND, RECT};
    use windows::Win32::Graphics::Gdi::*;
    use windows::Win32::Storage::Xps::{PrintWindow, PRINT_WINDOW_FLAGS, PW_CLIENTONLY};
    use windows::Win32::UI::HiDpi::GetDpiForWindow;
    use windows::Win32::UI::WindowsAndMessaging::{GetClientRect, IsIconic, IsWindow, PW_RENDERFULLCONTENT};
    fn last_error(api: &'static str) -> CaptureError { CaptureError::Win32 { api, code: unsafe { GetLastError().0 as i32 } } }
    pub(crate) fn to_hwnd(hwnd: isize) -> HWND { HWND(hwnd as *mut core::ffi::c_void) }
    pub(crate) fn acquire_dc(hwnd: HWND) -> HDC { unsafe { GetDC(Some(hwnd)) } }
    pub(crate) fn release_dc(hwnd: HWND, dc: HDC) { let _ = unsafe { ReleaseDC(Some(hwnd), dc) }; }
    pub(crate) fn is_window(hwnd: isize) -> bool { hwnd != 0 && unsafe { IsWindow(Some(to_hwnd(hwnd))).0 != 0 } }
    pub(crate) fn is_iconic(hwnd: isize) -> bool { hwnd != 0 && unsafe { IsIconic(to_hwnd(hwnd)).0 != 0 } }
    pub(crate) fn client_size(hwnd: HWND) -> (i32, i32) {
        let mut rc = RECT::default();
        if unsafe { GetClientRect(hwnd, &mut rc) }.is_err() { return (0, 0); }
        ((rc.right - rc.left).max(0), (rc.bottom - rc.top).max(0))
    }
    pub(crate) fn dpi(hwnd: HWND) -> u32 { match unsafe { GetDpiForWindow(hwnd) } { 0 => 96, dpi => dpi } }
    /// Reusable memory DC + bitmap surface (avoids allocating/freeing an 8.3 MB GDI bitmap every frame).
    pub(crate) struct GdiSurface { dc: HDC, bmp: HBITMAP, width: i32, height: i32 }
    // SAFETY: GdiSurface is exclusively owned by Win32Capture (accessed via &mut self) and never shared concurrently.
    unsafe impl Send for GdiSurface {}
    impl GdiSurface {
        fn new(src: HDC, width: i32, height: i32) -> Result<Self, CaptureError> {
            unsafe {
                let dc = CreateCompatibleDC(Some(src));
                if dc.is_invalid() { return Err(last_error("CreateCompatibleDC")); }
                let bmp = CreateCompatibleBitmap(src, width, height);
                if bmp.is_invalid() { let _ = DeleteDC(dc); return Err(last_error("CreateCompatibleBitmap")); }
                Ok(Self { dc, bmp, width, height })
            }
        }
    }
    impl Drop for GdiSurface {
        fn drop(&mut self) {
            unsafe { let _ = DeleteObject(HGDIOBJ(self.bmp.0)); let _ = DeleteDC(self.dc); }
        }
    }
    /// Copy the client area of `src` into `out` (reusing both the GDI surface and `out`'s buffer).
    ///
    /// Any failure drops the cached surface: a bitmap still selected into the memory DC would
    /// poison every later frame (and silently lose the original selection).
    pub(crate) fn read_pixels(hwnd: HWND, src: HDC, width: i32, height: i32, copy: bool, cache: &mut Option<GdiSurface>, out: &mut FrameBuffer) -> Result<(), CaptureError> {
        let need_new = cache.as_ref().map(|g| g.width != width || g.height != height).unwrap_or(true);
        if need_new {
            *cache = None;
            *cache = Some(GdiSurface::new(src, width, height)?);
        }
        let outcome = {
            let gdi = cache.as_ref().expect("gdi surface populated");
            // SAFETY: `gdi` owns a private memory DC + bitmap pair with exactly this size.
            unsafe { blit_into(gdi, hwnd, src, width, height, copy, out) }
        };
        if outcome.is_err() {
            *cache = None;
        }
        outcome
    }

    /// Select the cached bitmap, copy pixels into `out`, then always deselect it again.
    unsafe fn blit_into(gdi: &GdiSurface, hwnd: HWND, src: HDC, width: i32, height: i32, copy: bool, out: &mut FrameBuffer) -> Result<(), CaptureError> {
        unsafe {
            let old = SelectObject(gdi.dc, HGDIOBJ(gdi.bmp.0));
            if old.is_invalid() {
                return Err(last_error("SelectObject"));
            }
            let capture_res = if copy {
                BitBlt(gdi.dc, 0, 0, width, height, Some(src), 0, 0, ROP_CODE(SRCCOPY.0 | CAPTUREBLT.0)).map_err(|_| last_error("BitBlt"))
            } else if PrintWindow(hwnd, gdi.dc, PRINT_WINDOW_FLAGS(PW_CLIENTONLY.0 | PW_RENDERFULLCONTENT)).0 == 0 {
                Err(CaptureError::BackendUnavailable("PrintWindow 返回失败"))
            } else {
                Ok(())
            };
            // GetDIBits requires the bitmap to be selected out of the DC first (always deselect even on error).
            let restore = SelectObject(gdi.dc, old);
            capture_res?;
            if restore.is_invalid() {
                return Err(last_error("SelectObject"));
            }
            out.resize(width as u32, height as u32);
            let mut bmi = BITMAPINFO::default();
            bmi.bmiHeader.biSize = std::mem::size_of::<BITMAPINFOHEADER>() as u32;
            bmi.bmiHeader.biWidth = width; bmi.bmiHeader.biHeight = -height;
            bmi.bmiHeader.biPlanes = 1; bmi.bmiHeader.biBitCount = 32; bmi.bmiHeader.biCompression = BI_RGB.0;
            let pixels = out.bgra.as_mut_ptr() as *mut core::ffi::c_void;
            let scanned = GetDIBits(gdi.dc, gdi.bmp, 0, height as u32, Some(pixels), &mut bmi, DIB_RGB_COLORS);
            if scanned == 0 { return Err(last_error("GetDIBits")); }
            // Partial scans are truncated frames and must never reach inference.
            if scanned != height { return Err(CaptureError::TruncatedFrame { expected: height, scanned }); }
            Ok(())
        }
    }
}
#[cfg(windows)]
impl Win32Capture {
    /// Bind a window handle (no capture yet).
    pub fn new(hwnd: isize, config: Win32CaptureConfig) -> Result<Self, CaptureError> {
        if !win32::is_window(hwnd) { return Err(CaptureError::InvalidWindow(hwnd)); }
        let (client_w, client_h) = win32::client_size(win32::to_hwnd(hwnd));
        Ok(Self { hwnd, config, client_w, client_h, frame_id: 0, effective: config.backend, gdi_cache: None })
    }
    pub fn with_defaults(hwnd: isize) -> Result<Self, CaptureError> { Self::new(hwnd, Win32CaptureConfig::default()) }
    pub fn dpi(&self) -> u32 { win32::dpi(win32::to_hwnd(self.hwnd)) }
    pub fn effective_backend(&self) -> CaptureBackend { self.effective }
    /// Refresh the client size (window resize / DPI change).
    pub fn refresh_client_size(&mut self) -> Result<(i32, i32), CaptureError> {
        if !win32::is_window(self.hwnd) { return Err(CaptureError::InvalidWindow(self.hwnd)); }
        let (w, h) = win32::client_size(win32::to_hwnd(self.hwnd));
        if w <= 0 || h <= 0 { return Err(CaptureError::InvalidClientSize { width: w, height: h }); }
        self.client_w = w; self.client_h = h;
        Ok((w, h))
    }
    fn grab(&mut self, out: &mut FrameBuffer, copy: bool) -> Result<(), CaptureError> {
        let hwnd = win32::to_hwnd(self.hwnd);
        let dc = win32::acquire_dc(hwnd);
        if dc.is_invalid() { return Err(CaptureError::Win32 { api: "GetDC", code: 0 }); }
        let result = win32::read_pixels(hwnd, dc, self.client_w, self.client_h, copy, &mut self.gdi_cache, out);
        win32::release_dc(hwnd, dc);
        result
    }
}
#[cfg(windows)]
impl FrameSource for Win32Capture {
    fn capture_into(&mut self, out: &mut FrameBuffer) -> Result<FrameInfo, CaptureError> {
        if !win32::is_window(self.hwnd) { return Err(CaptureError::InvalidWindow(self.hwnd)); }
        if win32::is_iconic(self.hwnd) { return Err(CaptureError::InvalidClientSize { width: 0, height: 0 }); }
        self.refresh_client_size()?; // size and DPI change at runtime
        out.resize(self.client_w as u32, self.client_h as u32);
        let backend = match self.config.backend {
            CaptureBackend::BitBlt => { self.grab(out, true)?; CaptureBackend::BitBlt }
            CaptureBackend::PrintWindow => { self.grab(out, false)?; CaptureBackend::PrintWindow }
            // WGC is not compiled in: PrintWindow first, BitBlt on blank/failure.
            CaptureBackend::Auto | CaptureBackend::Wgc | CaptureBackend::Mock => {
                if self.grab(out, false).is_ok() && !out.is_blank(self.config.blank_threshold) { CaptureBackend::PrintWindow } else {
                    self.grab(out, true)?;
                    if out.is_blank(self.config.hard_blank_threshold) { return Err(CaptureError::BlankFrame); }
                    CaptureBackend::BitBlt
                }
            }
        };
        self.effective = backend; self.frame_id = self.frame_id.wrapping_add(1);
        out.frame_id = self.frame_id; out.timestamp_ms = now_ms();
        Ok(FrameInfo { width: out.width, height: out.height, frame_id: out.frame_id, timestamp_ms: out.timestamp_ms, backend })
    }
    fn backend(&self) -> CaptureBackend { self.effective }
    fn hwnd(&self) -> Option<isize> { Some(self.hwnd) }
}
/// Deterministic mock frame source (tests / offline replay).
#[derive(Debug)]
pub struct MockFrameSource { width: u32, height: u32, frame_id: u64, step: u8, fail_next: Option<&'static str> }
impl MockFrameSource {
    pub fn new(width: u32, height: u32) -> Self { Self { width, height, frame_id: 0, step: 1, fail_next: None } }
    /// Brightness delta added on every capture (0 = static picture).
    pub fn with_step(mut self, step: u8) -> Self { self.step = step; self }
    /// Inject a one-shot failure.
    pub fn fail_once(mut self, reason: &'static str) -> Self { self.fail_next = Some(reason); self }
    pub fn size(&self) -> (u32, u32) { (self.width, self.height) }
    /// Alias of [`FrameSource::capture`].
    pub fn next_frame(&mut self) -> Result<FrameBuffer, CaptureError> { self.capture() }
    /// Deterministic pattern: `(x + y + frame_id)` hash, blue channel stepped.
    fn paint(&self, out: &mut FrameBuffer) {
        out.resize(self.width, self.height);
        let seed = self.frame_id.wrapping_mul(31) as u32;
        for y in 0..self.height {
            let row_start = y as usize * out.stride;
            for x in 0..self.width {
                let off = row_start + x as usize * BYTES_PER_PIXEL;
                let v = ((x.wrapping_add(y).wrapping_add(seed)) % 251) as u8;
                out.bgra[off..off + 4].copy_from_slice(&[v.wrapping_add(self.step), v, v, 255]);
            }
        }
    }
}
impl FrameSource for MockFrameSource {
    fn capture_into(&mut self, out: &mut FrameBuffer) -> Result<FrameInfo, CaptureError> {
        if let Some(reason) = self.fail_next.take() { return Err(CaptureError::BackendUnavailable(reason)); }
        self.paint(out);
        self.frame_id += 1;
        out.frame_id = self.frame_id;
        out.timestamp_ms = 1_700_000_000_000.0 + self.frame_id as f64;
        Ok(FrameInfo { width: out.width, height: out.height, frame_id: out.frame_id, timestamp_ms: out.timestamp_ms, backend: CaptureBackend::Mock })
    }
    fn backend(&self) -> CaptureBackend { CaptureBackend::Mock }
}
/// WGC (`Windows.Graphics.Capture`) seam: Phase 2 only, unavailable in this build.
#[derive(Debug)]
pub struct WgcFrameSource { hwnd: isize }
impl WgcFrameSource {
    pub fn new(hwnd: isize) -> Result<Self, CaptureError> {
        if hwnd == 0 { return Err(CaptureError::InvalidWindow(hwnd)); }
        Err(CaptureError::BackendUnavailable("WGC 后端为 Phase 2 接缝，当前构建未启用"))
    }
    pub fn hwnd_value(&self) -> isize { self.hwnd }
}
impl FrameSource for WgcFrameSource {
    fn capture_into(&mut self, _out: &mut FrameBuffer) -> Result<FrameInfo, CaptureError> {
        Err(CaptureError::BackendUnavailable("WGC 后端为 Phase 2 接缝，当前构建未启用"))
    }
    fn backend(&self) -> CaptureBackend { CaptureBackend::Wgc }
    fn hwnd(&self) -> Option<isize> { Some(self.hwnd) }
}
/// Decode a PNG/JPEG frame from disk into BGRA (offline replay / `image_path`).
#[cfg(feature = "vision")]
pub fn frame_from_image_file(path: impl AsRef<std::path::Path>) -> Result<FrameBuffer, CaptureError> {
    let path = path.as_ref();
    if !path.is_file() { return Err(CaptureError::ImageDecode(format!("文件不存在: {}", path.display()))); }
    let decoded = image::open(path).map_err(|err| CaptureError::ImageDecode(err.to_string()))?.to_rgba8();
    let (width, height) = decoded.dimensions();
    if width == 0 || height == 0 { return Err(CaptureError::InvalidClientSize { width: width as i32, height: height as i32 }); }
    let mut frame = FrameBuffer::new(width, height);
    for (dst, src) in frame.bgra.chunks_exact_mut(4).zip(decoded.as_raw().chunks_exact(4)) { dst.copy_from_slice(&[src[2], src[1], src[0], src[3]]); }
    Ok(frame)
}
/// Build a real frame source for the located game window.
#[cfg(windows)]
pub fn capture_for_game_window(cfg: &crate::game_window::MatchConfig, backend: CaptureBackend) -> Result<Win32Capture, CaptureError> {
    let game = crate::game_window::find_game_window(cfg).ok_or(CaptureError::WindowNotFound)?;
    Win32Capture::new(game.hwnd, Win32CaptureConfig { backend, ..Win32CaptureConfig::default() })
}
#[cfg(test)]
mod tests {
    use super::*;
    fn solid(w: u32, h: u32, b: u8, g: u8, r: u8) -> FrameBuffer {
        let mut f = FrameBuffer::new(w, h);
        for px in f.bgra.chunks_exact_mut(BYTES_PER_PIXEL) { px.copy_from_slice(&[b, g, r, 255]); }
        f
    }
    #[test]
    fn frame_buffer_layout_and_metrics() {
        let f = solid(4, 3, 10, 20, 30);
        assert_eq!((f.stride, f.byte_len(), f.pixel_count()), (16, 48, 12)); assert_eq!(f.row(0)[..4], [10, 20, 30, 255]);
        let expected = ((114 * 10 + 587 * 20 + 299 * 30 + 500) / 1000) as f32; assert!((f.mean_brightness() - expected).abs() < 0.01);
        assert!(f.same_size(&f) && !f.is_empty() && f.row_means().len() == 3); assert_eq!(FrameBuffer::from_bgra(4, 3, vec![0; 48]).unwrap().stride, 16); assert!(FrameBuffer::from_bgra(4, 3, vec![0; 47]).is_none());
    }
    #[test]
    fn delta_diff_dhash_and_blank_detection() {
        let a = solid(64, 48, 40, 80, 120); let delta = a.delta(&a, 1.0);
        assert_eq!((delta.diff_mean, delta.dhash_distance), (0.0, 0));
        assert!(delta.unchanged && !delta.changed()); let (dark, bright) = (solid(8, 4, 0, 0, 0), solid(8, 4, 100, 100, 100));
        assert!((bright.frame_diff_mean(&dark) - 100.0).abs() < 0.5);
        assert!((bright.pixel_diff_mean(&dark, 1) - 100.0).abs() < 0.5);
        let mut half = dark.clone(); for x in 0..8 { let off = x * BYTES_PER_PIXEL; half.bgra[off..off + 3].fill(255); }
        assert!((bright.frame_diff_mean(&half) - 113.75).abs() < 0.01);
        assert!(dark.is_blank(1.5) && !solid(8, 8, 200, 200, 200).is_blank(1.5));
        // Right half brightened -> the dHash must change.
        let mut b = solid(90, 80, 10, 10, 10); for y in 0..b.height { let start = y as usize * b.stride + 45 * BYTES_PER_PIXEL; b.bgra[start..start + 45 * BYTES_PER_PIXEL].fill(240); }
        assert_ne!(solid(90, 80, 10, 10, 10).dhash(), b.dhash());
    }
    #[test]
    fn mock_source_is_deterministic_and_fails_once() {
        let mut src = MockFrameSource::new(16, 9); let first = src.capture().unwrap();
        assert_eq!((first.frame_id, src.size()), (1, (16, 9)));
        assert_eq!(first.bgra, MockFrameSource::new(16, 9).capture().unwrap().bgra);
        let second = src.next_frame().unwrap();
        assert_ne!(first.bgra, second.bgra);
        assert_eq!(second.frame_id, 2); let mut flaky = MockFrameSource::new(4, 4).fail_once("boom");
        assert!(matches!(flaky.capture(), Err(CaptureError::BackendUnavailable("boom"))));
        assert!(flaky.capture().is_ok());
    }
    #[test]
    fn triple_buffer_cycles_slots_and_drops_stale_frames() {
        let mut buf = TripleBuffer::new_with(|i| i as u32);
        assert!(!buf.has_fresh());
        let (mut tx, mut rx) = buf.split();
        assert!(rx.acquire().is_none()); let mut seen = Vec::new(); for i in 0..3u32 { tx.publish(|v| *v = 100 + i); seen.push(*rx.acquire().unwrap()); }
        assert_eq!(seen, vec![100, 101, 102]);
        assert!(rx.acquire().is_none());
        assert_eq!((tx.stats().published, rx.stats().acquired), (3, 3));
        drop((tx, rx)); assert_eq!(buf.published_count(), 3);
        // Four more publishes without consuming: only the newest survives.
        let mut buf = TripleBuffer::new_filled(vec![0u8; 4]); let (mut tx, mut rx) = buf.split();
        for i in 1..=5u8 { tx.publish_value(vec![i; 4]); }
        assert_eq!(&*rx.acquire().unwrap(), &vec![5u8; 4]);
        assert!(rx.acquire().is_none());
    }
    #[test]
    fn triple_buffer_concurrent_stress() {
        use std::sync::atomic::{AtomicBool, AtomicU64, Ordering as AtomicOrdering};
        const FRAMES: u64 = 50_000;
        let mut buf = TripleBuffer::new_filled(0u64); let (tx, rx) = buf.split();
        let done = AtomicBool::new(false); let seen = AtomicU64::new(0);
        let (done_p, done_c, seen_out) = (&done, &done, &seen);
        std::thread::scope(|scope| {
            scope.spawn(move || {
                let mut tx = tx;
                for i in 1..=FRAMES { tx.publish_value(i); }
                done_p.store(true, AtomicOrdering::Release);
            });
            scope.spawn(move || {
                let mut rx = rx;
                let (mut last, mut count) = (0u64, 0u64);
                loop {
                    if let Some(frame) = rx.acquire() {
                        let v = *frame;
                        assert!(v >= last && v <= FRAMES, "frame id out of order: {v}");
                        last = v; count += 1;
                    } else if done_c.load(AtomicOrdering::Acquire) { break; } else { std::hint::spin_loop(); }
                }
                seen_out.store(count, AtomicOrdering::Release);
            });
        });
        assert_eq!(buf.published_count(), FRAMES);
        assert!(seen.load(AtomicOrdering::Acquire) > 0);
    }
    #[test]
    fn backend_parsing_matches_python_normalization() {
        assert_eq!(CaptureBackend::parse("WGC"), CaptureBackend::Wgc); assert_eq!(CaptureBackend::parse(" printwindow "), CaptureBackend::PrintWindow);
        assert_eq!(CaptureBackend::parse("gdi"), CaptureBackend::BitBlt);
        assert_eq!(CaptureBackend::parse("whatever"), CaptureBackend::Auto);
        assert!(!CaptureBackend::Wgc.is_available() && CaptureBackend::Mock.is_available());
        assert_eq!(CaptureBackend::Wgc.as_str(), "wgc");
    }
    #[test]
    fn frame_hub_publishes_zero_copy_and_gates_on_freshness() {
        use std::time::Duration;
        let hub = FrameHub::new(); assert_eq!((hub.seq(), hub.latest().is_none()), (0, true));
        let stamp = hub.publish(Arc::new(FrameBuffer::new(8, 4)));
        assert_eq!((stamp.seq, stamp.width, stamp.height), (1, 8, 4));
        let (a, b) = (hub.latest().unwrap(), hub.latest().unwrap()); assert!(Arc::ptr_eq(&a.frame, &b.frame));
        let mut sub = hub.subscribe(); assert!(sub.take_fresh(1).is_none());
        assert_eq!(hub.publish_owned(FrameBuffer::new(16, 9)).seq, 2); assert_eq!(sub.wait_fresh_blocking(1, Duration::from_millis(50)).unwrap().seq(), 2);
        assert!(sub.wait_fresh_blocking(2, Duration::from_millis(10)).is_none());
        // Async wait wakes up on publish.
        let hub = Arc::new(FrameHub::new());
        let mut sub = hub.subscribe();
        let producer = Arc::clone(&hub);
        let worker = std::thread::spawn(move || { std::thread::sleep(Duration::from_millis(10)); producer.publish(Arc::new(FrameBuffer::new(2, 2))); });
        let rt = tokio::runtime::Builder::new_current_thread().enable_time().build().unwrap();
        let snapshot = rt.block_on(sub.wait_fresh(0, Duration::from_millis(500)));
        worker.join().unwrap();
        assert_eq!(snapshot.unwrap().seq(), 1);
    }
}
