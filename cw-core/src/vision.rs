//! §vision§ — §ort§ ONNX 热路径（YOLO / ArcFace / 空槽头 / 阵容排序）+ 纯 f32 Gallery 余弦检索；预处理对齐 Python 参考实现。
use std::collections::BTreeMap; use std::path::{Path, PathBuf}; use std::sync::{Mutex, OnceLock}; use serde_json::{json, Value};
use crate::capture::FrameBuffer; use crate::geometry::{round_even, Rect}; use crate::protocol::{Detection, InferRequest, ModelSpec, VisionBackend, VisionError};
/// Lock one ONNX session, recovering from poisoning.
///
/// A panic inside one inference must not brick the whole pipeline for the rest of the match, so a
/// poisoned mutex is logged and its guard recovered instead of turning every later call into an
/// error.
fn lock_session<'a>(session: &'a Mutex<ort::session::Session>, label: &'static str) -> std::sync::MutexGuard<'a, ort::session::Session> {
    session.lock().unwrap_or_else(|poisoned| {
        tracing::warn!(target: "cw_core::vision", model = label, "ONNX 会话锁中毒，恢复内部会话继续推理");
        poisoned.into_inner()
    })
}
/// Non-panicking positional access to output #0.
///
/// `SessionOutputs` only exposes a *keyed* `get`, and `outputs[0]` panics when a model returns no
/// tensor at all; `values().next()` is the safe equivalent of `get(0)`.
fn first_output<'a>(outputs: &'a ort::session::SessionOutputs<'_>) -> Option<ort::value::ValueRef<'a>> { outputs.values().next() }
/// Same as [`first_output`] for output #1 (used by the two-headed ArcFace model).
fn nth_output<'a>(outputs: &'a ort::session::SessionOutputs<'_>, index: usize) -> Option<ort::value::ValueRef<'a>> { outputs.values().nth(index) }
pub const ENV_ORT_DYLIB: &str = "CW_ORT_DYLIB"; const YOLO_CLASS_NAMES: [&str; 15] = [
    "btn_battle", "btn_refresh", "btn_buy_exp", "num_gold", "num_pop", "slot_front", "slot_bench",
    "slot_shop", "slot_item", "drop_mineral", "num_hp", "num_stage", "slot_partner", "btn_auto_battle", "slot_special_shop", ];
pub fn default_yolo_class_names() -> BTreeMap<u32, String> {
    YOLO_CLASS_NAMES.into_iter().enumerate().map(|(id, name)| (id as u32, name.to_string())).collect()
}
pub fn default_class_conf_thresholds() -> BTreeMap<String, f32> {
    [("btn_battle", 0.45f32), ("slot_front", 0.40), ("slot_item", 0.20), ("num_gold", 0.30), ("num_pop", 0.30), ("num_hp", 0.30), ("num_stage", 0.30)].into_iter().map(|(name, value)| (name.to_string(), value)).collect()
}
pub fn default_class_iou_thresholds() -> BTreeMap<String, f32> {
    [("slot_item", 0.55f32), ("slot_front", 0.60), ("slot_bench", 0.60), ("slot_shop", 0.60)].into_iter().map(|(name, value)| (name.to_string(), value)).collect()
}
#[derive(Clone, Debug, Default, PartialEq, Eq)] pub struct OrtRuntime { pub ready: bool, pub attempts: u32, pub last_error: Option<String>, pub dylib: Option<String> }
impl OrtRuntime {
    pub fn status() -> Self {
        let guard = ort_lock().lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.clone()
    }
    pub fn reset() -> Self { let mut guard = ort_lock().lock().unwrap_or_else(|err| err.into_inner());
        if !guard.ready { let attempts = guard.attempts; *guard = OrtRuntime { attempts, ..OrtRuntime::default() }; }
        guard.clone()
    }
}
fn ort_lock() -> &'static Mutex<OrtRuntime> {
    static ORT: OnceLock<Mutex<OrtRuntime>> = OnceLock::new(); ORT.get_or_init(|| Mutex::new(OrtRuntime::default()))
}
pub fn default_ort_dylib_candidates() -> Vec<PathBuf> {
    const RELATIVE: [&str; 3] = [
        "YOLO/.venv/Lib/site-packages/onnxruntime/capi/onnxruntime.dll", "YOLO/.venv/lib/python3.11/site-packages/onnxruntime/capi/libonnxruntime.so",
        "YOLO/.venv/lib64/python3.11/site-packages/onnxruntime/capi/libonnxruntime.so", ]; let mut out: Vec<PathBuf> = [ENV_ORT_DYLIB, "ORT_DYLIB_PATH"].into_iter()
        .filter_map(|key| std::env::var(key).ok()).map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty()).map(PathBuf::from).collect(); for root in [".", "..", "../.."] { out.extend(RELATIVE.iter().map(|rel| Path::new(root).join(rel))); }
    out
}
pub fn ensure_ort_initialized(explicit: Option<&Path>) -> Result<(), String> {
    let mut state = ort_lock().lock().unwrap_or_else(|err| err.into_inner()); if state.ready { return Ok(()); }
    let candidate = explicit.filter(|path| path.is_file()).map(Path::to_path_buf)
        .or_else(|| default_ort_dylib_candidates().into_iter().find(|path| path.is_file()));
    let builder = match &candidate { Some(path) => ort::init_from(path.display().to_string()), None => ort::init() };
    // ort 加载动态库失败会 panic，这里转成 Err 便于守护进程优雅降级。
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| builder.with_name("cw_core").commit().map(|_| ()))); let result = match caught {
        Ok(Ok(())) => Ok(()), Ok(Err(err)) => Err(err.to_string()), Err(_) => Err("加载 onnxruntime 动态库失败（未找到或架构不匹配）".to_string()),
    }; state.attempts = state.attempts.saturating_add(1); state.ready = result.is_ok(); state.last_error = result.as_ref().err().cloned(); if result.is_ok() { state.dylib = candidate.as_ref().map(|p| p.display().to_string()); } result
}
fn axis_samples(src: usize, dst: usize) -> (Vec<usize>, Vec<usize>, Vec<f32>) {
    let scale = src as f64 / dst as f64; let (mut lo, mut hi, mut weight) = (Vec::with_capacity(dst), Vec::with_capacity(dst), Vec::with_capacity(dst)); for index in 0..dst {
        let position = ((index as f64 + 0.5) * scale - 0.5).max(0.0); let base = position.floor() as usize; lo.push(base.min(src - 1)); hi.push((base + 1).min(src - 1));
        weight.push((position - base as f64) as f32);
    }
    (lo, hi, weight)
}
fn resize_rgb_planar(frame: &FrameBuffer, dst_w: u32, dst_h: u32) -> Vec<f32> {
    let (src_w, src_h) = (frame.width as usize, frame.height as usize); let (out_w, out_h) = (dst_w as usize, dst_h as usize);
    let plane = out_w * out_h; let mut out = vec![0f32; 3 * plane];
    if src_w == 0 || src_h == 0 || out_w == 0 || out_h == 0 || frame.stride < src_w * 4 || frame.bgra.len() < src_h * frame.stride { return out; }
    if (src_w, src_h) == (out_w, out_h) {
        for y in 0..src_h {
            let row = &frame.bgra[y * frame.stride..y * frame.stride + src_w * 4];
            for (x, pixel) in row.chunks_exact(4).enumerate() {
                let index = y * out_w + x;
                out[index] = f32::from(pixel[2]); out[plane + index] = f32::from(pixel[1]); out[2 * plane + index] = f32::from(pixel[0]);
            }
        }
        return out;
    }
    // Separable 2-pass bilinear resize with cached horizontal rows.
    let (x_lo, x_hi, x_w) = axis_samples(src_w, out_w); let (y_lo, y_hi, y_w) = axis_samples(src_h, out_h);
    let pixel = &frame.bgra;
    let x0_off: Vec<usize> = x_lo.iter().map(|&x| x * 4).collect();
    let x1_off: Vec<usize> = x_hi.iter().map(|&x| x * 4).collect();
    let mut row_cache: [(usize, Vec<f32>); 2] = [(usize::MAX, vec![0f32; out_w * 3]), (usize::MAX, vec![0f32; out_w * 3])];
    let fill_row = |sy: usize, dst: &mut [f32]| {
        let base = sy * frame.stride;
        for dx in 0..out_w {
            let (p0, p1, wx) = (base + x0_off[dx], base + x1_off[dx], x_w[dx]);
            let inv_wx = 1.0 - wx;
            let o = dx * 3;
            dst[o]     = f32::from(pixel[p0 + 2]) * inv_wx + f32::from(pixel[p1 + 2]) * wx;
            dst[o + 1] = f32::from(pixel[p0 + 1]) * inv_wx + f32::from(pixel[p1 + 1]) * wx;
            dst[o + 2] = f32::from(pixel[p0])     * inv_wx + f32::from(pixel[p1])     * wx;
        }
    };
    let (r_plane, gb_planes) = out.split_at_mut(plane);
    let (g_plane, b_plane) = gb_planes.split_at_mut(plane);
    for dy in 0..out_h {
        let (sy0, sy1, wy) = (y_lo[dy], y_hi[dy], y_w[dy]);
        let inv_wy = 1.0 - wy;
        if row_cache[0].0 != sy0 {
            if row_cache[1].0 == sy0 { row_cache.swap(0, 1); } else { fill_row(sy0, &mut row_cache[0].1); row_cache[0].0 = sy0; }
        }
        let dst_row = dy * out_w;
        if sy0 == sy1 {
            let r0 = &row_cache[0].1;
            for dx in 0..out_w {
                let o = dx * 3;
                r_plane[dst_row + dx] = r0[o]; g_plane[dst_row + dx] = r0[o + 1]; b_plane[dst_row + dx] = r0[o + 2];
            }
        } else {
            if row_cache[1].0 != sy1 { fill_row(sy1, &mut row_cache[1].1); row_cache[1].0 = sy1; }
            let (r0, r1) = (&row_cache[0].1, &row_cache[1].1);
            for dx in 0..out_w {
                let o = dx * 3;
                r_plane[dst_row + dx] = r0[o] * inv_wy + r1[o] * wy;
                g_plane[dst_row + dx] = r0[o + 1] * inv_wy + r1[o + 1] * wy;
                b_plane[dst_row + dx] = r0[o + 2] * inv_wy + r1[o + 2] * wy;
            }
        }
    }
    out
}
#[derive(Clone, Copy, Debug, PartialEq)] pub struct LetterboxInfo { pub scale: f32, pub pad_x: i32, pub pad_y: i32, pub width: u32, pub height: u32 }
fn compose_nchw(frame: &FrameBuffer, new_w: u32, new_h: u32, canvas_w: u32, canvas_h: u32, left: i32, top: i32) -> Vec<f32> {
    let resized = resize_rgb_planar(frame, new_w, new_h); let (cw, nw, nh) = (canvas_w as usize, new_w as usize, new_h as usize);
    let (left, top) = (left.max(0) as usize, top.max(0) as usize); let plane = cw * canvas_h as usize;
    let mut tensor = vec![114.0f32 / 255.0; 3 * plane]; for channel in 0..3usize { for y in 0..nh {
        let (dst_row, src_row) = (channel * plane + (top + y) * cw + left, channel * nw * nh + y * nw);
        for x in 0..nw { if dst_row + x < tensor.len() && src_row + x < resized.len() { tensor[dst_row + x] = resized[src_row + x] / 255.0; } }
    } }
    tensor
}
pub fn letterbox_nchw(frame: &FrameBuffer, target_w: u32, target_h: u32) -> (Vec<f32>, LetterboxInfo) {
    // A non-square canvas (e.g. 640x384) must keep the aspect ratio on *both* axes: the scale is the
    // smaller of the two ratios and the letterbox padding is centred independently per axis.
    let (target_w, target_h) = (target_w.max(1), target_h.max(1));
    let (src_w, src_h) = (frame.width.max(1) as f64, frame.height.max(1) as f64);
    let ratio = (f64::from(target_h) / src_h).min(f64::from(target_w) / src_w);
    let new_w = (round_even(src_w * ratio).max(1) as u32).min(target_w); let new_h = (round_even(src_h * ratio).max(1) as u32).min(target_h);
    let (left, top) = (((target_w - new_w) / 2) as i32, ((target_h - new_h) / 2) as i32); let tensor = compose_nchw(frame, new_w, new_h, target_w, target_h, left, top);
    (tensor, LetterboxInfo { scale: ratio as f32, pad_x: left, pad_y: top, width: target_w, height: target_h })
}
pub fn letterbox_nchw_imgsz(frame: &FrameBuffer, imgsz: u32) -> (Vec<f32>, LetterboxInfo) {
    let imgsz = imgsz.max(320) as f64; let (src_w, src_h) = (frame.width.max(1) as f64, frame.height.max(1) as f64);
    let ratio = (imgsz / src_h).min(imgsz / src_w); let (scaled_w, scaled_h) = (round_even(src_w * ratio).max(1) as u32, round_even(src_h * ratio).max(1) as u32);
    let (pad_w, pad_h) = ((32 - (scaled_w % 32)) % 32, (32 - (scaled_h % 32)) % 32); let (canvas_w, canvas_h) = (scaled_w + pad_w, scaled_h + pad_h);
    let (left, top) = ((pad_w / 2) as i32, (pad_h / 2) as i32); let tensor = compose_nchw(frame, scaled_w, scaled_h, canvas_w, canvas_h, left, top);
    (tensor, LetterboxInfo { scale: ratio as f32, pad_x: left, pad_y: top, width: canvas_w, height: canvas_h })
}
#[derive(Clone, Debug, PartialEq)] pub struct GalleryEntry { pub index: usize, pub label: String, pub code: String, pub category: String }
#[derive(Clone, Debug, PartialEq)] pub struct GalleryHit { pub entry: GalleryEntry, pub similarity: f32 }
#[derive(Clone, Debug)] pub struct GalleryIndex { dim: usize, entries: Vec<GalleryEntry>, vectors: Vec<f32> }
impl GalleryIndex {
    pub fn from_parts(dim: usize, entries: Vec<GalleryEntry>, mut vectors: Vec<f32>) -> Result<Self, String> {
        if dim == 0 { return Err("gallery 维度不能为 0".to_string()); }
        if vectors.len() != dim * entries.len() { return Err(format!("gallery 向量数量不匹配: dim={dim} rows={} got={}", entries.len(), vectors.len())); }
        for row in vectors.chunks_exact_mut(dim) {
            let norm = row.iter().map(|value| value * value).sum::<f32>().sqrt(); if norm > 1e-12 { for value in row.iter_mut() { *value /= norm; } }
        }
        Ok(Self { dim, entries, vectors })
    }
    pub fn load(meta_path: impl AsRef<Path>, vec_path: impl AsRef<Path>) -> Result<Self, String> {
        let (meta_path, vec_path) = (meta_path.as_ref(), vec_path.as_ref());
        let text = std::fs::read_to_string(meta_path).map_err(|err| format!("读取 gallery 元数据失败 ({}): {err}", meta_path.display()))?;
        let meta: Value = serde_json::from_str(&text).map_err(|err| format!("解析 gallery 元数据失败: {err}"))?;
        let dim = meta.get("dim").and_then(Value::as_u64).ok_or("gallery 元数据缺少 dim")? as usize;
        let raw = meta.get("entries").and_then(Value::as_array).ok_or("gallery 元数据缺少 entries")?;
        let text_of = |item: &Value, key: &str, fallback: &str| item.get(key).and_then(Value::as_str).unwrap_or(fallback).to_string();
        let entries: Vec<GalleryEntry> = raw.iter().enumerate().map(|(position, item)| GalleryEntry {
            index: item.get("index").and_then(Value::as_u64).unwrap_or(position as u64) as usize, label: text_of(item, "label", ""),
            code: text_of(item, "code", ""), category: text_of(item, "category", "characters"),
        }).collect(); let bytes = std::fs::read(vec_path).map_err(|err| format!("读取 gallery 向量失败 ({}): {err}", vec_path.display()))?;
        let expected = dim.checked_mul(entries.len()).and_then(|value| value.checked_mul(4)).ok_or("gallery 尺寸溢出")?;
        if bytes.len() != expected { return Err(format!("gallery 向量文件大小不匹配: 期望 {expected} 字节, 实际 {}", bytes.len())); }
        let vectors = bytes.chunks_exact(4).map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]])).collect(); Self::from_parts(dim, entries, vectors)
    }
    pub fn load_dir(dir: impl AsRef<Path>) -> Result<Self, String> {
        let dir = dir.as_ref(); Self::load(dir.join("gallery_meta.json"), dir.join("gallery_vecs.bin"))
    }
    pub fn dim(&self) -> usize { self.dim }
    pub fn len(&self) -> usize { self.entries.len() }
    pub fn is_empty(&self) -> bool { self.entries.is_empty() }
    pub fn entries(&self) -> &[GalleryEntry] { &self.entries }
    pub fn search(&self, query: &[f32], top_k: usize, min_similarity: f32) -> Vec<GalleryHit> {
        if query.len() != self.dim || self.entries.is_empty() || top_k == 0 { return Vec::new(); }
        let norm = query.iter().map(|value| value * value).sum::<f32>().sqrt(); if norm <= 1e-12 { return Vec::new(); }
        let normalized: Vec<f32> = query.iter().map(|value| value / norm).collect();
        let mut hits: Vec<GalleryHit> = self.vectors.chunks_exact(self.dim).zip(self.entries.iter())
            .map(|(row, entry)| GalleryHit { entry: entry.clone(), similarity: row.iter().zip(normalized.iter()).map(|(a, b)| a * b).sum() })
            .filter(|hit| hit.similarity >= min_similarity).collect(); hits.sort_by(|a, b| b.similarity.total_cmp(&a.similarity)); hits.truncate(top_k); hits
    }
    pub fn hits_to_value(hits: &[GalleryHit]) -> Value {
        Value::Array(hits.iter().map(|hit| json!({
            "label": hit.entry.label, "code": hit.entry.code, "category": hit.entry.category, "index": hit.entry.index, "similarity": f64::from(hit.similarity),
        })).collect())
    }
}
#[derive(Clone, Debug)] pub struct YoloOptions {
    pub imgsz: u32, pub conf_threshold: f32, pub iou_threshold: f32, pub class_names: BTreeMap<u32, String>, pub class_conf: BTreeMap<String, f32>,
    pub class_iou: BTreeMap<String, f32>, pub max_detections: usize, }
impl Default for YoloOptions {
    fn default() -> Self {
        Self { imgsz: 800, conf_threshold: 0.25, iou_threshold: 0.45, class_names: default_yolo_class_names(),
            class_conf: default_class_conf_thresholds(), class_iou: default_class_iou_thresholds(), max_detections: 0 }
    }
}
#[derive(Clone, Copy, Debug)] struct Candidate { class_id: u32, score: f32, cx: f32, cy: f32, w: f32, h: f32 }
/// `ort` ONNX YOLO 检测器（纯 Rust letterbox + 逐类 NMS + 坐标反映射）。
pub struct YoloOnnxDetector {
    session: Mutex<ort::session::Session>, input_name: String, output_name: String, fixed_net: Option<(u32, u32)>,
    /// Caller-requested canvas for models with a dynamic input shape; keeps `input_width != input_height`.
    preferred_net: Option<(u32, u32)>,
    options: YoloOptions, class_list: Vec<String>,
    class_conf_vec: Vec<Option<f32>>, class_iou_vec: Vec<Option<f32>>, }
impl std::fmt::Debug for YoloOnnxDetector {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("YoloOnnxDetector").field("input", &self.input_name).field("output", &self.output_name)
            .field("fixed_net", &self.fixed_net).field("preferred_net", &self.preferred_net).field("classes", &self.class_list.len()).finish()
    }
}
fn ort_session(path: &Path, intra_threads: usize) -> Result<ort::session::Session, VisionError> {
    ort::session::Session::builder()
        .and_then(|builder| builder.with_intra_threads(intra_threads))
        .and_then(|builder| builder.with_inter_threads(1))
        .and_then(|builder| builder.commit_from_file(path))
        .map_err(|err| VisionError::Backend(err.to_string()))
}
fn default_intra_threads() -> usize { std::thread::available_parallelism().map(|value| value.get()).unwrap_or(4).clamp(1, 8) }
impl YoloOnnxDetector {
    pub fn load(path: impl AsRef<Path>, options: YoloOptions) -> Result<Self, VisionError> {
        let path = path.as_ref(); if !path.is_file() { return Err(VisionError::ModelNotFound(path.display().to_string())); }
        ensure_ort_initialized(None).map_err(VisionError::Backend)?; let session = ort::session::Session::builder()
            .and_then(|builder| builder.with_optimization_level(ort::session::builder::GraphOptimizationLevel::Level3).map_err(Into::into))
            .and_then(|builder| builder.with_intra_threads(default_intra_threads()))
            .and_then(|builder| builder.with_inter_threads(1))
            .and_then(|builder| builder.commit_from_file(path))
            .map_err(|err| VisionError::Backend(err.to_string()))?; let input = session.inputs.first().ok_or_else(|| VisionError::Backend("模型没有输入张量".to_string()))?;
        let output = session.outputs.first().ok_or_else(|| VisionError::Backend("模型没有输出张量".to_string()))?; let fixed_net = match &input.input_type {
            ort::value::ValueType::Tensor { shape, .. } if shape.len() >= 4 && shape[2] > 0 && shape[3] > 0 => Some((shape[3] as u32, shape[2] as u32)), _ => None, };
        // 严格按 class_id 升序建下标表；BTreeMap 顺序不可再排序，否则标签全部错位。
        let class_list: Vec<String> = match options.class_names.keys().copied().max() {
            Some(max_id) => (0..=max_id).map(|class_id| options.class_names.get(&class_id).cloned().unwrap_or_else(|| "object".to_string())).collect(),
            None => Vec::new(),
        };
        let class_conf_vec: Vec<Option<f32>> = class_list.iter().map(|name| options.class_conf.get(name).copied()).collect();
        let class_iou_vec: Vec<Option<f32>> = class_list.iter().map(|name| options.class_iou.get(name).copied()).collect();
        Ok(Self { input_name: input.name.clone(), output_name: output.name.clone(), session: Mutex::new(session), fixed_net, preferred_net: None, options, class_list, class_conf_vec, class_iou_vec })
    }
    /// Preprocessing canvas: the model's static shape, else the caller-requested size (which may be
    /// non-square), else the square `imgsz` option.
    pub fn net_size(&self) -> (u32, u32) {
        self.fixed_net.or(self.preferred_net).unwrap_or((self.options.imgsz.max(320), self.options.imgsz.max(320)))
    }
    pub fn is_static(&self) -> bool { self.fixed_net.is_some() }
    pub fn output_name(&self) -> &str { &self.output_name }
    fn class_name(&self, class_id: u32) -> String {
        self.options.class_names.get(&class_id).cloned().unwrap_or_else(|| format!("class_{class_id}"))
    }
    #[inline]
    fn fast_class_conf(&self, class_id: u32, base: f32) -> f32 {
        self.class_conf_vec.get(class_id as usize).and_then(|v| *v).unwrap_or(base)
    }
    #[inline]
    fn fast_class_iou(&self, class_id: u32, base: f32) -> f32 {
        self.class_iou_vec.get(class_id as usize).and_then(|v| *v).unwrap_or(base)
    }
    /// Run a single zero-tensor warmup pass to initialize ONNX memory arenas and kernels before live frames arrive.
    pub fn warmup(&self) -> Result<f64, VisionError> {
        let (w, h) = self.net_size();
        let tensor = vec![0f32; 3 * (w as usize) * (h as usize)];
        let input = ort::value::Tensor::from_array(([1usize, 3, h as usize, w as usize], tensor))
            .map_err(|err| VisionError::Inference(err.to_string()))?;
        let started = std::time::Instant::now();
        let mut session = lock_session(&self.session, "yolo");
        let _ = session.run(ort::inputs![self.input_name.as_str() => input])
            .map_err(|err| VisionError::Inference(err.to_string()))?;
        Ok(started.elapsed().as_secs_f64() * 1000.0)
    }
    fn prepare(&self, frame: &FrameBuffer) -> (Vec<f32>, LetterboxInfo) {
        match self.fixed_net.or(self.preferred_net) {
            Some((width, height)) => letterbox_nchw(frame, width, height), None => letterbox_nchw_imgsz(frame, self.options.imgsz.max(320)), }
    }
    pub fn detect(&self, frame: &FrameBuffer, request: &InferRequest) -> Result<Vec<Detection>, VisionError> {
        if frame.width == 0 || frame.height == 0 || frame.is_empty() { return Err(VisionError::InvalidFrame(frame.width, frame.height)); }
        let (tensor, info) = self.prepare(frame); let (width, height) = (info.width as usize, info.height as usize);
        let expected_input = 3usize.checked_mul(width).and_then(|plane| plane.checked_mul(height))
            .ok_or_else(|| VisionError::Inference(format!("输入画布尺寸溢出: {width}x{height}")))?;
        if tensor.len() != expected_input {
            return Err(VisionError::Inference(format!("预处理张量长度异常: {} (期望 {expected_input})", tensor.len())));
        }
        let input = ort::value::Tensor::from_array(([1usize, 3, height, width], tensor)).map_err(|err| VisionError::Inference(err.to_string()))?;
        let mut session = lock_session(&self.session, "yolo");
        let outputs = session.run(ort::inputs![self.input_name.as_str() => input]).map_err(|err| VisionError::Inference(err.to_string()))?;
        let Some(output) = first_output(&outputs) else {
            return Err(VisionError::Inference("YOLO 模型没有返回任何输出张量".to_string()));
        };
        let (shape, data) = output.try_extract_tensor::<f32>().map_err(|err| VisionError::Inference(err.to_string()))?;
        let dims: Vec<usize> = shape.iter().map(|dim| (*dim).max(0) as usize).collect();
        if dims.len() != 3 { return Err(VisionError::Inference(format!("不支持的输出形状: {dims:?}（需要 [1, C, N] 或 [1, N, C]）"))); }
        let (dim_a, dim_b) = (dims[1], dims[2]); let channel_first = dim_a < dim_b && dim_a <= 128;
        let (anchors, channels) = if channel_first { (dim_b, dim_a) } else { (dim_a, dim_b) };
        if channels <= 4 { return Err(VisionError::Inference(format!("输出通道数非法: {channels}"))); }
        // Validate the tensor length before touching any element: `value_at` indexes a flattened
        // `[anchors, channels]` view, so a short tensor must be an error, never a panic (or OOB read).
        let needed = anchors.checked_mul(channels).ok_or_else(|| VisionError::Inference(format!("输出张量尺寸溢出: {dims:?}")))?;
        if anchors == 0 || needed == 0 || data.len() < needed {
            return Err(VisionError::Inference(format!("输出张量长度不足: {dims:?} 需要 {needed}, 实际 {}", data.len())));
        }
        let value_at = |anchor: usize, channel: usize| -> f32 {
            if channel_first { data[channel * anchors + anchor] } else { data[anchor * channels + channel] }
        }; let base_conf = request.conf_threshold.unwrap_or(self.options.conf_threshold);
        let base_iou = request.iou_threshold.unwrap_or(self.options.iou_threshold); let class_filter = (!request.classes.is_empty()).then(|| request.classes.clone());
        let min_possible = self.options.class_conf.values().copied().fold(base_conf, f32::min); let mut candidates: Vec<Candidate> = Vec::new(); for anchor in 0..anchors {
            let mut best = (0u32, f32::NEG_INFINITY); for class_index in 4..channels {
                let score = value_at(anchor, class_index); if score > best.1 { best = ((class_index - 4) as u32, score); }
            }
            let (best_class, best_score) = best;
            if !best_score.is_finite() || best_score < min_possible || best_score < self.fast_class_conf(best_class, base_conf) { continue; }
            if let Some(filter) = &class_filter {
                if !filter.iter().any(|name| *name == self.class_name(best_class)) { continue; }
            }
            candidates.push(Candidate { class_id: best_class, score: best_score,
                cx: value_at(anchor, 0), cy: value_at(anchor, 1), w: value_at(anchor, 2), h: value_at(anchor, 3) });
        }
        if candidates.is_empty() { return Ok(Vec::new()); }
        let kept = class_aware_nms(&candidates, |class_id| self.fast_class_iou(class_id, base_iou));
        let (frame_w, frame_h) = (frame.width as i64, frame.height as i64); let inv_scale = 1.0 / f64::from(info.scale.max(1e-6));
        let mut detections: Vec<Detection> = Vec::with_capacity(kept.len()); for candidate in kept { let label = self.class_name(candidate.class_id);
            let (left, top) = (f64::from(candidate.cx) - f64::from(candidate.w) * 0.5, f64::from(candidate.cy) - f64::from(candidate.h) * 0.5);
            let (right, bottom) = (left + f64::from(candidate.w), top + f64::from(candidate.h));
            let x1 = (round_even((left - f64::from(info.pad_x)) * inv_scale) as i64).clamp(0, frame_w - 1);
            let y1 = (round_even((top - f64::from(info.pad_y)) * inv_scale) as i64).clamp(0, frame_h - 1);
            let x2 = (round_even((right - f64::from(info.pad_x)) * inv_scale) as i64).max(x1 + 1).min(frame_w);
            let y2 = (round_even((bottom - f64::from(info.pad_y)) * inv_scale) as i64).max(y1 + 1).min(frame_h);
            let (x1, y1, x2, y2) = (x1 as i32, y1 as i32, x2 as i32, y2 as i32); if is_degenerate_box(&label, x1, y1, x2, y2) { continue; }
            detections.push(Detection { class_id: candidate.class_id, label, confidence: candidate.score, bbox: Rect::new(x1, y1, x2, y2) });
        }
        detections.sort_by(|a, b| b.confidence.total_cmp(&a.confidence).then_with(|| a.class_id.cmp(&b.class_id))
            .then_with(|| a.bbox.top.cmp(&b.bbox.top)).then_with(|| a.bbox.left.cmp(&b.bbox.left)));
        let limit = request.max_detections.unwrap_or(self.options.max_detections); if limit > 0 { detections.truncate(limit); }
        Ok(detections)
    }
}
fn box_iou(a: &Candidate, b: &Candidate) -> f32 {
    let inter_w = ((a.cx + a.w * 0.5).min(b.cx + b.w * 0.5) - (a.cx - a.w * 0.5).max(b.cx - b.w * 0.5)).max(0.0);
    let inter_h = ((a.cy + a.h * 0.5).min(b.cy + b.h * 0.5) - (a.cy - a.h * 0.5).max(b.cy - b.h * 0.5)).max(0.0); let inter = inter_w * inter_h;
    if inter <= 0.0 { return 0.0; }
    let union = (a.w * a.h).max(1.0) + (b.w * b.h).max(1.0) - inter; if union <= 0.0 { 0.0 } else { inter / union }
}
fn class_aware_nms(candidates: &[Candidate], iou_of: impl Fn(u32) -> f32) -> Vec<Candidate> {
    let mut order: Vec<usize> = (0..candidates.len()).collect(); order.sort_by(|a, b| candidates[*b].score.total_cmp(&candidates[*a].score));
    let mut suppressed = vec![false; candidates.len()]; let mut kept = Vec::new(); for (position, &index) in order.iter().enumerate() {
        if suppressed[index] { continue; }
        let threshold = iou_of(candidates[index].class_id); for &other in &order[position + 1..] {
            if !suppressed[other] && candidates[other].class_id == candidates[index].class_id
                && box_iou(&candidates[index], &candidates[other]) > threshold { suppressed[other] = true; }
        }
        kept.push(candidates[index]);
    }
    kept
}
pub fn is_degenerate_box(label: &str, x1: i32, y1: i32, x2: i32, y2: i32) -> bool {
    let (width, height) = (x2 - x1, y2 - y1); if width <= 0 || height <= 0 { return true; }
    if label != "slot_item" { return false; }
    width < 12 || height < 12 || !(0.42..=2.35).contains(&(f64::from(width) / f64::from(height)))
}
impl VisionBackend for YoloOnnxDetector {
    fn name(&self) -> &str { "ort-yolo" }
    fn load(&mut self, spec: &ModelSpec) -> Result<(), VisionError> {
        let mut options = self.options.clone(); options.conf_threshold = spec.conf_threshold; options.iou_threshold = spec.iou_threshold; if !spec.class_names.is_empty() {
            options.class_names = spec.class_names.iter().enumerate().map(|(index, name)| (index as u32, name.clone())).collect();
        }
        if spec.input_width >= 320 && spec.input_height >= 320 { options.imgsz = spec.input_width.max(spec.input_height); }
        // A dynamic-input model has no shape of its own: remember the requested canvas, otherwise a
        // non-square `input_width x input_height` would be collapsed to the square `imgsz`.
        let (want_w, want_h) = (spec.input_width.max(1), spec.input_height.max(1));
        let mut reloaded = Self::load(&spec.path, options)?;
        if reloaded.fixed_net.is_none() && want_w >= 320 && want_h >= 320 { reloaded.preferred_net = Some((want_w, want_h)); }
        *self = reloaded; Ok(())
    }
    fn infer(&self, frame: &FrameBuffer, request: &InferRequest) -> Result<Vec<Detection>, VisionError> { self.detect(frame, request) }
    fn class_names(&self) -> &[String] { &self.class_list }
    fn is_ready(&self) -> bool { true }
}
pub fn crop_frame(frame: &FrameBuffer, rect: Rect) -> FrameBuffer {
    let (frame_w, frame_h) = (frame.width as i32, frame.height as i32); let (left, top) = (rect.left.clamp(0, frame_w), rect.top.clamp(0, frame_h));
    let (right, bottom) = (rect.right.clamp(0, frame_w), rect.bottom.clamp(0, frame_h));
    let (width, height) = ((right - left).max(0) as u32, (bottom - top).max(0) as u32); let mut out = FrameBuffer::new(width, height);
    if width == 0 || height == 0 { return out; }
    let len = width as usize * 4; for row in 0..height as usize { let start = (top as usize + row) * frame.stride + left as usize * 4;
        out.bgra[row * out.stride..row * out.stride + len].copy_from_slice(&frame.bgra[start..start + len]);
    }
    out
}
fn resize_area_planar(frame: &FrameBuffer, dst_w: u32, dst_h: u32) -> Vec<f32> {
    let (src_w, src_h) = (frame.width as usize, frame.height as usize); let (out_w, out_h) = (dst_w as usize, dst_h as usize);
    let plane = out_w * out_h; let mut out = vec![0f32; 3 * plane]; if src_w == 0 || src_h == 0 || out_w == 0 || out_h == 0 { return out; }
    let (scale_x, scale_y) = (src_w as f32 / out_w as f32, src_h as f32 / out_h as f32); for dy in 0..out_h {
        let (y_start, y_end) = (dy as f32 * scale_y, ((dy + 1) as f32 * scale_y).min(src_h as f32));
        let (y0, y1) = (y_start.floor() as usize, (y_end.ceil() as usize).min(src_h)); for dx in 0..out_w {
            let (x_start, x_end) = (dx as f32 * scale_x, ((dx + 1) as f32 * scale_x).min(src_w as f32));
            let (x0, x1) = (x_start.floor() as usize, (x_end.ceil() as usize).min(src_w)); let (mut accum, mut weight_sum) = ([0f32; 3], 0f32); for sy in y0..y1 {
                let wy = ((sy as f32 + 1.0).min(y_end) - (sy as f32).max(y_start)).max(0.0); if wy <= 0.0 { continue; }
                for sx in x0..x1 {
                    let wx = ((sx as f32 + 1.0).min(x_end) - (sx as f32).max(x_start)).max(0.0); if wx <= 0.0 { continue; }
                    let (weight, offset) = (wx * wy, sy * frame.stride + sx * 4); accum[0] += f32::from(frame.bgra[offset + 2]) * weight;
                    accum[1] += f32::from(frame.bgra[offset + 1]) * weight; accum[2] += f32::from(frame.bgra[offset]) * weight; weight_sum += weight;
                }
            }
            let index = dy * out_w + dx; if weight_sum > 0.0 { for (channel, value) in accum.iter().enumerate() { out[channel * plane + index] = value / weight_sum; } }
        }
    }
    out
}
fn preprocess_crops(crops: &[&FrameBuffer], size: u32, mean: [f32; 3], std: [f32; 3]) -> Vec<f32> {
    let plane = (size * size) as usize; let mut batch = vec![0f32; crops.len() * 3 * plane]; for (index, crop) in crops.iter().enumerate() {
        if crop.width == 0 || crop.height == 0 { continue; }
        let resized = if crop.width.min(crop.height) as f32 > size as f32 { resize_area_planar(crop, size, size) } else { resize_rgb_planar(crop, size, size) };
        for channel in 0..3usize {
            let (scale, bias) = (1.0 / (255.0 * std[channel]), -mean[channel] / std[channel]); let base = index * 3 * plane + channel * plane;
            for pixel in 0..plane { batch[base + pixel] = resized[channel * plane + pixel] * scale + bias; }
        }
    }
    batch
}
#[derive(Clone, Debug)] pub struct ArcFaceMeta {
    pub input_size: u32, pub mean: [f32; 3], pub std: [f32; 3], pub class_names: Vec<String>,
    pub class_display: Vec<String>, pub class_category: Vec<String>, pub class_roster: Vec<Option<String>>,
    pub slices: BTreeMap<String, Vec<usize>>, pub embedding_dim: usize, pub num_classes: usize, pub arcface_scale: f32, }
impl ArcFaceMeta {
    pub fn load(path: impl AsRef<Path>) -> Result<Self, VisionError> {
        let path = path.as_ref(); let text = std::fs::read_to_string(path).map_err(|err| VisionError::ModelNotFound(format!("{}: {err}", path.display())))?;
        let value: Value = serde_json::from_str(&text).map_err(|err| VisionError::Backend(format!("解析 ArcFace 元数据失败: {err}")))?; Self::from_value(&value)
    }
    pub fn from_value(value: &Value) -> Result<Self, VisionError> {
        let triplet = |key: &str, fallback: [f32; 3]| -> [f32; 3] {
            value.get(key).and_then(Value::as_array).filter(|items| items.len() >= 3)
                .map(|items| [0, 1, 2].map(|k| items[k].as_f64().unwrap_or(f64::from(fallback[k])) as f32)).unwrap_or(fallback)
        }; let strings = |key: &str| -> Vec<String> { value.get(key).and_then(Value::as_array)
            .map(|items| items.iter().map(|item| item.as_str().unwrap_or_default().to_string()).collect()).unwrap_or_default() };
        let input_size = value.get("input_size").and_then(Value::as_array).and_then(|items| items.first()).and_then(Value::as_u64).unwrap_or(192) as u32;
        let class_names = strings("class_names"); let class_roster = value.get("class_roster_ids").and_then(Value::as_array)
            .map(|items| items.iter().map(|item| item.as_str().map(str::to_string)).collect()).unwrap_or_default();
        let mut slices: BTreeMap<String, Vec<usize>> = BTreeMap::new(); if let Some(map) = value.get("category_slices").and_then(Value::as_object) {
            for (key, items) in map {
                slices.insert(key.clone(), items.as_array().map(|items| items.iter().filter_map(Value::as_u64).map(|index| index as usize).collect()).unwrap_or_default());
            }
        }
        let num_classes = value.get("num_classes").and_then(Value::as_u64).unwrap_or(class_names.len() as u64) as usize;
        if num_classes == 0 { return Err(VisionError::Backend("ArcFace 元数据缺少 num_classes".to_string())); }
        Ok(Self { input_size, mean: triplet("mean", [0.485, 0.456, 0.406]), std: triplet("std", [0.229, 0.224, 0.225]),
            class_names, class_display: strings("class_display_names"), class_category: strings("class_categories"),
            class_roster, slices, embedding_dim: value.get("embedding_dim").and_then(Value::as_u64).unwrap_or(256) as usize,
            num_classes, arcface_scale: value.get("arcface").and_then(|arc| arc.get("s")).and_then(Value::as_f64).unwrap_or(32.0) as f32 })
    }
    pub fn allowed_indices(&self, slot_class: &str) -> Vec<usize> {
        let keys: &[&str] = match slot_class {
            "slot_front" | "slot_bench" => &["characters", "specials"], "slot_shop" | "slot_special_shop" => &["characters"],
            "slot_item" => &["items", "specials"], "slot_partner" => &["partners"],
            _ => &["all"], }; let mut indices: Vec<usize> = keys.iter().filter_map(|key| self.slices.get(*key)).flatten().copied().collect();
        if indices.is_empty() { indices.extend(self.slices.get("all").cloned().unwrap_or_else(|| (0..self.num_classes).collect())); }
        if keys.iter().any(|key| matches!(*key, "characters" | "items" | "partners" | "specials")) {
            if let Some(items) = self.slices.get("empty") { indices.extend_from_slice(items); }
        }
        indices.sort_unstable(); indices.dedup(); indices
    }
}
#[derive(Clone, Copy, Debug, PartialEq)] pub struct OpenSetCalibration {
    pub a: f32, pub b: f32, pub c: f32, pub d: f32, pub accept_prob: f32, pub reject_prob: f32, pub reject_cos_floor: f32, }
impl OpenSetCalibration {
    pub fn load(path: impl AsRef<Path>) -> Option<Self> {
        let value: Value = serde_json::from_str(&std::fs::read_to_string(path.as_ref()).ok()?).ok()?; for key in ["a", "b", "c", "d"] { value.get(key)?; }
        let get = |key: &str, fallback: f32| value.get(key).and_then(Value::as_f64).map(|v| v as f32).unwrap_or(fallback);
        Some(Self { a: get("a", 0.0), b: get("b", 0.0), c: get("c", 0.0), d: get("d", 0.0),
            accept_prob: get("accept_prob", 0.85), reject_prob: get("reject_prob", 0.40), reject_cos_floor: get("reject_cos_floor", 0.38) })
    }
    fn sigmoid(z: f32) -> f32 { 1.0 / (1.0 + (-z.clamp(-60.0, 60.0)).exp()) }
    pub fn calibrated_prob(&self, cos_top1: f32, cos_gap: f32, softmax_prob: f32) -> f32 {
        Self::sigmoid(self.a * cos_top1 + self.b * cos_gap + self.c * softmax_prob.clamp(1e-8, 1.0).ln() + self.d)
    }
    pub fn decision(&self, cos_top1: f32, _softmax_prob: f32, calibrated: f32) -> &'static str {
        if calibrated >= self.accept_prob && cos_top1 >= self.reject_cos_floor { "accept" }
        else if calibrated >= self.reject_prob { "uncertain" } else { "reject" }
    }
}
#[derive(Clone, Debug, PartialEq)] pub struct SlotPrediction {
    pub code: String, pub name: String, pub category: String, pub roster_id: Option<String>, pub prob: f32, pub cos: f32, pub cos_top1: f32, pub cos_gap: f32,
    pub calibrated_prob: Option<f32>, pub decision: &'static str, pub empty_prob: Option<f32>, pub empty_head_empty: Option<bool>, }
impl SlotPrediction {
    pub fn to_value(&self) -> Value {
        json!({ "code": self.code, "name": self.name, "category": self.category, "roster_id": self.roster_id,
            "prob": f64::from(self.prob), "cos": f64::from(self.cos), "cos_top1": f64::from(self.cos_top1),
            "cos_gap": f64::from(self.cos_gap), "calibrated_prob": self.calibrated_prob.map(f64::from),
            "decision": self.decision, "empty_prob": self.empty_prob.map(f64::from), "empty_head_empty": self.empty_head_empty })
    }
}
/// 独立空槽二分类头（`empty_slot_head.onnx`）。
pub struct EmptySlotHeadOnnx {
    session: Mutex<ort::session::Session>, input_name: String, input_size: u32, mean: [f32; 3], std: [f32; 3], empty_index: usize, threshold: f32, }
impl std::fmt::Debug for EmptySlotHeadOnnx {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EmptySlotHeadOnnx").field("input_size", &self.input_size).field("threshold", &self.threshold).finish()
    }
}
impl EmptySlotHeadOnnx {
    pub fn load(onnx_path: impl AsRef<Path>, meta_path: Option<&Path>) -> Result<Self, VisionError> {
        let onnx_path = onnx_path.as_ref(); if !onnx_path.is_file() { return Err(VisionError::ModelNotFound(onnx_path.display().to_string())); }
        ensure_ort_initialized(None).map_err(VisionError::Backend)?; let (mut input_size, mut mean, mut std, mut empty_index, mut threshold) =
            (64u32, [0.485f32, 0.456, 0.406], [0.229f32, 0.224, 0.225], 1usize, 0.50f32);
        let parsed = meta_path.and_then(|path| std::fs::read_to_string(path).ok()).and_then(|text| serde_json::from_str::<Value>(&text).ok()); if let Some(value) = parsed {
            if let Some(size) = value.get("input_size").and_then(Value::as_array).and_then(|items| items.first()).and_then(Value::as_u64) { input_size = size as u32; }
            let triplet = |key: &str, fallback: [f32; 3]| -> [f32; 3] { value.get(key).and_then(Value::as_array)
                .filter(|items| items.len() >= 3).map(|items| [0, 1, 2].map(|k| items[k].as_f64().unwrap_or(0.0) as f32)).unwrap_or(fallback) };
            mean = triplet("mean", mean); std = triplet("std", std); empty_index = value.get("empty_index").and_then(Value::as_u64).unwrap_or(1) as usize;
            threshold = value.get("empty_threshold").and_then(Value::as_f64).unwrap_or(0.5) as f32;
        }
        let session = ort_session(onnx_path, 4)?;
        let input_name = session.inputs.first().map(|input| input.name.clone()).ok_or_else(|| VisionError::Backend("空槽头没有输入".to_string()))?;
        Ok(Self { session: Mutex::new(session), input_name, input_size, mean, std, empty_index, threshold })
    }
    pub fn threshold(&self) -> f32 { self.threshold }
    pub fn preprocess_batch(&self, crops: &[&FrameBuffer]) -> Vec<f32> { preprocess_crops(crops, self.input_size, self.mean, self.std) }
    pub fn predict(&self, crops: &[&FrameBuffer]) -> Result<Vec<f32>, VisionError> {
        if crops.is_empty() { return Ok(Vec::new()); }
        let (batch, count) = (self.preprocess_batch(crops), crops.len());
        let input = ort::value::Tensor::from_array(([count, 3, self.input_size as usize, self.input_size as usize], batch))
            .map_err(|err| VisionError::Inference(err.to_string()))?; let mut session = lock_session(&self.session, "empty_head");
        let outputs = session.run(ort::inputs![self.input_name.as_str() => input]).map_err(|err| VisionError::Inference(err.to_string()))?;
        let Some(output) = first_output(&outputs) else {
            return Err(VisionError::Inference("空槽头模型没有返回输出张量".to_string()));
        };
        let (shape, data) = output.try_extract_tensor::<f32>().map_err(|err| VisionError::Inference(err.to_string()))?;
        let dims: Vec<usize> = shape.iter().map(|dim| (*dim).max(0) as usize).collect(); let elements = data.to_vec();
        let mut probabilities = Vec::with_capacity(count); if dims.len() >= 2 && dims[1] > 1 {
            let classes = dims[1]; let index = self.empty_index.min(classes - 1); for row in 0..count.min(elements.len() / classes.max(1)) {
                let slice = &elements[row * classes..(row + 1) * classes]; let max = slice.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let exps: Vec<f32> = slice.iter().map(|value| (value - max).exp()).collect(); let sum: f32 = exps.iter().sum();
                probabilities.push(if sum > 0.0 { exps[index] / sum } else { 0.0 });
            }
        } else { probabilities.extend(elements.iter().take(count).map(|value| 1.0 / (1.0 + (-value.clamp(-60.0, 60.0)).exp()))); }
        Ok(probabilities)
    }
}
/// ArcFace 槽位分类器（`arcface_slot_classifier.onnx`）。
pub struct ArcFaceOnnxClassifier {
    session: Mutex<ort::session::Session>, input_name: String, meta: ArcFaceMeta, empty_head: Option<EmptySlotHeadOnnx>, calibration: Option<OpenSetCalibration>, }
impl std::fmt::Debug for ArcFaceOnnxClassifier {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ArcFaceOnnxClassifier").field("classes", &self.meta.num_classes)
            .field("embedding_dim", &self.meta.embedding_dim).field("input_size", &self.meta.input_size).finish()
    }
}
impl ArcFaceOnnxClassifier {
    pub fn load(onnx_path: impl AsRef<Path>, meta_path: impl AsRef<Path>) -> Result<Self, VisionError> {
        let onnx_path = onnx_path.as_ref(); if !onnx_path.is_file() { return Err(VisionError::ModelNotFound(onnx_path.display().to_string())); }
        ensure_ort_initialized(None).map_err(VisionError::Backend)?; let meta = ArcFaceMeta::load(meta_path)?; let session = ort_session(onnx_path, 4)?;
        let input_name = session.inputs.first().map(|input| input.name.clone()).ok_or_else(|| VisionError::Backend("ArcFace 模型没有输入".to_string()))?;
        let dir = onnx_path.parent().unwrap_or_else(|| Path::new(".")); let head = dir.join("empty_slot_head.onnx");
        let empty_head = head.is_file().then(|| EmptySlotHeadOnnx::load(&head, Some(&dir.join("empty_slot_head_meta.json"))).ok()).flatten();
        let calibration = OpenSetCalibration::load(dir.join("arcface_calibration.json")); Ok(Self { session: Mutex::new(session), input_name, meta, empty_head, calibration })
    }
    pub fn meta(&self) -> &ArcFaceMeta { &self.meta }
    pub fn preprocess_batch(&self, crops: &[&FrameBuffer]) -> Vec<f32> { preprocess_crops(crops, self.meta.input_size, self.meta.mean, self.meta.std) }
    pub fn has_empty_head(&self) -> bool { self.empty_head.is_some() }
    pub fn calibration(&self) -> Option<&OpenSetCalibration> { self.calibration.as_ref() }
    pub fn forward(&self, crops: &[&FrameBuffer]) -> Result<(Vec<f32>, Vec<f32>), VisionError> {
        if crops.is_empty() { return Ok((Vec::new(), Vec::new())); }
        let (count, side) = (crops.len(), self.meta.input_size as usize); let input = ort::value::Tensor::from_array(([count, 3, side, side], self.preprocess_batch(crops)))
            .map_err(|err| VisionError::Inference(err.to_string()))?; let mut session = lock_session(&self.session, "arcface");
        let outputs = session.run(ort::inputs![self.input_name.as_str() => input]).map_err(|err| VisionError::Inference(err.to_string()))?;
        let Some(logits_output) = first_output(&outputs) else {
            return Err(VisionError::Inference("ArcFace 模型没有返回 logits 张量".to_string()));
        };
        let logits = logits_output.try_extract_tensor::<f32>().map_err(|err| VisionError::Inference(err.to_string()))?.1.to_vec();
        let embedding = match nth_output(&outputs, 1) {
            Some(output) => output.try_extract_tensor::<f32>().map(|(_, data)| data.to_vec()).map_err(|err| VisionError::Inference(err.to_string()))?,
            None => Vec::new(),
        }; Ok((logits, embedding))
    }
    pub fn embed(&self, crops: &[&FrameBuffer]) -> Result<Vec<f32>, VisionError> {
        let (_, mut out) = self.forward(crops)?; for row in out.chunks_exact_mut(self.meta.embedding_dim.max(1)) {
            let norm = row.iter().map(|value| value * value).sum::<f32>().sqrt(); if norm > 1e-12 { for value in row.iter_mut() { *value /= norm; } }
        }
        Ok(out)
    }
    pub fn classify_batch(&self, crops: &[&FrameBuffer], slot_classes: &[&str], top_k: usize) -> Result<Vec<Vec<SlotPrediction>>, VisionError> {
        if crops.is_empty() { return Ok(Vec::new()); }
        if slot_classes.len() != crops.len() { return Err(VisionError::Inference(format!("slot_classes 长度 ({}) 与 crops ({}) 不匹配", slot_classes.len(), crops.len()))); }
        let (logits, _) = self.forward(crops)?; let empty_probs = match &self.empty_head { Some(head) => Some(head.predict(crops)?), None => None };
        let (classes, scale) = (self.meta.num_classes, self.meta.arcface_scale.max(1e-6)); let mut results = Vec::with_capacity(crops.len());
        for (row, slot_class) in slot_classes.iter().enumerate() {
            let start = row * classes; if start + classes > logits.len() { results.push(Vec::new()); continue; }
            let row_logits = &logits[start..start + classes]; let mut masked: Vec<f32> = vec![f32::NEG_INFINITY; classes];
            for index in self.meta.allowed_indices(slot_class) { if index < classes { masked[index] = row_logits[index]; } }
            let max = masked.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = masked.iter().map(|value| if value.is_finite() { (value - max).exp() } else { 0.0 }).collect(); let sum: f32 = exps.iter().sum();
            let probs: Vec<f32> = exps.iter().map(|value| if sum > 0.0 { value / sum } else { 0.0 }).collect(); let mut order: Vec<usize> = (0..classes).collect();
            order.sort_by(|a, b| probs[*b].total_cmp(&probs[*a])); order.truncate(top_k.max(1).min(classes));
            let cos_top1 = order.first().map(|i| masked[*i] / scale).filter(|v| v.is_finite()).unwrap_or(0.0);
            let cos_top2 = order.get(1).map(|i| masked[*i] / scale).filter(|v| v.is_finite()).unwrap_or(-1.0);
            let (cos_gap, prob_top1) = (cos_top1 - cos_top2, order.first().map(|i| probs[*i]).unwrap_or(0.0));
            let calibrated = self.calibration.map(|calibration| calibration.calibrated_prob(cos_top1, cos_gap, prob_top1));
            let decision = match (&self.calibration, calibrated) {
                (Some(calibration), Some(value)) => calibration.decision(cos_top1, prob_top1, value),
                _ => if cos_top1 >= 0.52 && cos_gap >= 0.10 && prob_top1 >= 0.90 { "accept" }
                    else if cos_top1 >= 0.38 && prob_top1 >= 0.55 { "uncertain" } else { "reject" },
            }; let empty_prob = empty_probs.as_ref().and_then(|items| items.get(row).copied());
            let empty_flag = empty_prob.map(|value| value >= self.empty_head.as_ref().map(EmptySlotHeadOnnx::threshold).unwrap_or(0.5));
            let mut predictions = Vec::with_capacity(order.len()); for (rank, index) in order.iter().copied().enumerate() {
                let cos_value = masked[index] / scale; predictions.push(SlotPrediction {
                    code: self.meta.class_names.get(index).cloned().unwrap_or_else(|| format!("class_{index}")),
                    name: self.meta.class_display.get(index).cloned().unwrap_or_default(), category: self.meta.class_category.get(index).cloned().unwrap_or_default(),
                    roster_id: self.meta.class_roster.get(index).cloned().flatten(), prob: probs[index], cos: cos_value,
                    cos_top1: if rank == 0 { cos_top1 } else { cos_value }, cos_gap: if rank == 0 { cos_gap } else { 0.0 },
                    calibrated_prob: calibrated, decision, empty_prob, empty_head_empty: empty_flag, });
            }
            results.push(predictions);
        }
        Ok(results)
    }
}
pub struct LineupRankerOnnx {
    session: Mutex<ort::session::Session>,
    input_name: String,
    output_name: String,
    feature_dim: usize,
    macro_input_name: Option<String>,
    macro_dim: usize,
    economy_output_name: Option<String>,
}
impl std::fmt::Debug for LineupRankerOnnx {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LineupRankerOnnx")
            .field("feature_dim", &self.feature_dim)
            .field("macro_dim", &self.macro_dim)
            .finish()
    }
}
impl LineupRankerOnnx {
    pub fn load(path: impl AsRef<Path>, expected_dim: Option<usize>) -> Result<Self, VisionError> {
        let path = path.as_ref(); if !path.is_file() { return Err(VisionError::ModelNotFound(path.display().to_string())); }
        ensure_ort_initialized(None).map_err(VisionError::Backend)?; let session = ort_session(path, 1)?;
        let input = session.inputs.first().ok_or_else(|| VisionError::Backend("阵容模型没有输入".to_string()))?; let model_dim = match &input.input_type {
            ort::value::ValueType::Tensor { shape, .. } if shape.len() >= 2 && shape[1] > 0 => Some(shape[1] as usize), _ => None,
        }; let (feature_dim, input_name) = (model_dim.or(expected_dim).unwrap_or(40), input.name.clone());
        let output_name = session.outputs.first().map(|output| output.name.clone()).unwrap_or_else(|| "scores".to_string());
        let (macro_input_name, macro_dim) = if let Some(m_in) = session.inputs.get(1) {
            let m_dim = match &m_in.input_type {
                ort::value::ValueType::Tensor { shape, .. } if shape.len() >= 2 && shape[1] > 0 => shape[1] as usize,
                _ => 26,
            };
            (Some(m_in.name.clone()), m_dim)
        } else {
            (None, 0)
        };
        let economy_output_name = session.outputs.get(1).map(|o| o.name.clone());
        Ok(Self { session: Mutex::new(session), input_name, output_name, feature_dim, macro_input_name, macro_dim, economy_output_name })
    }
    pub fn feature_dim(&self) -> usize { self.feature_dim }
    pub fn macro_dim(&self) -> usize { self.macro_dim }
    pub fn supports_economy_head(&self) -> bool { self.macro_input_name.is_some() && self.economy_output_name.is_some() }
    pub fn predict(&self, features: &[f32]) -> Result<Vec<f32>, VisionError> {
        if self.feature_dim == 0 || features.len() % self.feature_dim != 0 {
            return Err(VisionError::Inference(format!("特征长度 {} 不是维度 {} 的整数倍", features.len(), self.feature_dim)));
        }
        let rows = features.len() / self.feature_dim; if rows == 0 { return Ok(Vec::new()); }
        let input = ort::value::Tensor::from_array(([rows, self.feature_dim], features.to_vec())).map_err(|err| VisionError::Inference(err.to_string()))?;
        let mut session = lock_session(&self.session, "lineup_ranker");
        let outputs = if let Some(ref m_name) = self.macro_input_name {
            let m_dim = self.macro_dim.max(1);
            let macro_input = ort::value::Tensor::from_array(([1usize, m_dim], vec![0.0f32; m_dim])).map_err(|err| VisionError::Inference(err.to_string()))?;
            session.run(ort::inputs![self.input_name.as_str() => input, m_name.as_str() => macro_input]).map_err(|err| VisionError::Inference(err.to_string()))?
        } else {
            session.run(ort::inputs![self.input_name.as_str() => input]).map_err(|err| VisionError::Inference(err.to_string()))?
        };
        let Some(output) = first_output(&outputs) else {
            return Err(VisionError::Inference("阵容排序模型没有返回输出张量".to_string()));
        };
        let (shape, data) = output.try_extract_tensor::<f32>().map_err(|err| VisionError::Inference(err.to_string()))?;
        let dims: Vec<usize> = shape.iter().map(|d| (*d).max(0) as usize).collect();
        let cols = if dims.len() >= 2 { dims[1] } else { 1 };
        if cols != 1 || data.len() < rows {
            return Err(VisionError::Inference(format!("阵容模型输出形状异常: {dims:?} (rows={rows}, len={})", data.len())));
        }
        Ok(data.iter().copied().take(rows).collect())
    }
    pub fn output_name(&self) -> &str { &self.output_name }
}
pub struct OrtVisionBackend { detector: YoloOnnxDetector }
impl std::fmt::Debug for OrtVisionBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OrtVisionBackend").field("detector", &self.detector).finish()
    }
}
impl OrtVisionBackend {
    pub fn load(path: impl AsRef<Path>, options: YoloOptions) -> Result<Self, VisionError> {
        Ok(Self { detector: YoloOnnxDetector::load(path, options)? })
    }
    pub fn with_defaults(path: impl AsRef<Path>) -> Result<Self, VisionError> { Self::load(path, YoloOptions::default()) }
    pub fn detector(&self) -> &YoloOnnxDetector { &self.detector }
}
impl VisionBackend for OrtVisionBackend {
    fn name(&self) -> &str { "ort-yolo" }
    fn load(&mut self, spec: &ModelSpec) -> Result<(), VisionError> { self.detector.load(spec) }
    fn infer(&self, frame: &FrameBuffer, request: &InferRequest) -> Result<Vec<Detection>, VisionError> { self.detector.detect(frame, request) }
    fn warmup(&mut self, frame: &FrameBuffer) -> Result<(), VisionError> { self.detector.detect(frame, &InferRequest::default()).map(|_| ()) }
    fn class_names(&self) -> &[String] { self.detector.class_names() }
    fn is_ready(&self) -> bool { true }
}
#[derive(Clone, Debug, Default)] pub struct SnapshotInference {
    pub detections: Vec<Detection>, pub slot_logits: Vec<Vec<f32>>, pub embeddings: Vec<Vec<f32>>,
    pub gallery_hits: Vec<Vec<GalleryHit>>, pub latency_ms: Vec<(&'static str, f64)>, }
impl SnapshotInference {
    pub fn len(&self) -> usize { self.detections.len() }
    pub fn is_empty(&self) -> bool { self.detections.is_empty() }
    pub fn to_value(&self) -> Value {
        let mut map = serde_json::Map::new(); map.insert("detections".to_string(), Value::Array(self.detections.iter().map(Detection::to_value).collect()));
        map.insert("gallery".to_string(), Value::Array(self.gallery_hits.iter().map(|hits| GalleryIndex::hits_to_value(hits)).collect()));
        map.insert("detection_count".to_string(), Value::from(self.len())); Value::Object(map)
    }
}
/// 统一批量推理管线：YOLO -> 批量裁剪 -> ArcFace 批量前向 -> 逐框 Gallery 检索。
pub struct VisionPipeline {
    detector: YoloOnnxDetector, arcface: Option<ArcFaceOnnxClassifier>, gallery: Option<std::sync::Arc<GalleryIndex>>, gallery_top_k: usize, gallery_min_similarity: f32,
}
impl std::fmt::Debug for VisionPipeline {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VisionPipeline").field("detector", &self.detector)
            .field("arcface", &self.arcface.as_ref().map(|_| "loaded"))
            .field("gallery", &self.gallery.as_ref().map(|index| index.len())).finish()
    }
}
impl VisionPipeline {
    pub fn new(detector: YoloOnnxDetector) -> Self {
        Self { detector, arcface: None, gallery: None, gallery_top_k: 3, gallery_min_similarity: 0.5 }
    }
    pub fn with_arcface(mut self, arcface: ArcFaceOnnxClassifier) -> Self { self.arcface = Some(arcface); self }
    pub fn with_gallery(mut self, gallery: GalleryIndex) -> Self { self.gallery = Some(std::sync::Arc::new(gallery)); self }
    pub fn with_gallery_params(mut self, top_k: usize, min_similarity: f32) -> Self {
        self.gallery_top_k = top_k.max(1); self.gallery_min_similarity = min_similarity; self
    }
    pub fn detector(&self) -> &YoloOnnxDetector { &self.detector }
    pub fn has_arcface(&self) -> bool { self.arcface.is_some() }
    pub fn has_gallery(&self) -> bool { self.gallery.is_some() }
    pub fn infer_snapshot(&self, frame: &FrameBuffer, request: &InferRequest) -> Result<SnapshotInference, VisionError> {
        let mut out = SnapshotInference::default(); let started = std::time::Instant::now();
        let detections = self.detector.detect(frame, request)?; out.latency_ms.push(("yolo", started.elapsed().as_secs_f64() * 1000.0));
        // Filter detections and crops together so indices stay 1:1 aligned across detections / logits / embeddings / gallery_hits.
        let mut valid_detections = Vec::with_capacity(detections.len());
        let mut crops = Vec::with_capacity(detections.len());
        for det in detections {
            let crop = crop_frame(frame, det.bbox);
            if !crop.is_empty() {
                valid_detections.push(det);
                crops.push(crop);
            }
        }
        if let Some(arcface) = self.arcface.as_ref() { let started = std::time::Instant::now(); let refs: Vec<&FrameBuffer> = crops.iter().collect();
            let (logits, embeddings) = arcface.forward(&refs)?; let (num_classes, dim) = (arcface.meta().num_classes, arcface.meta().embedding_dim);
            if num_classes > 0 { out.slot_logits = logits.chunks(num_classes).map(|chunk| chunk.to_vec()).collect(); }
            if dim > 0 { out.embeddings = embeddings.chunks(dim).map(|chunk| chunk.to_vec()).collect(); }
            out.latency_ms.push(("arcface", started.elapsed().as_secs_f64() * 1000.0)); if let Some(gallery) = self.gallery.as_ref() {
                let started = std::time::Instant::now();
                out.gallery_hits = out.embeddings.iter().map(|embedding| gallery.search(embedding, self.gallery_top_k, self.gallery_min_similarity)).collect();
                out.latency_ms.push(("gallery", started.elapsed().as_secs_f64() * 1000.0));
            }
        }
        out.detections = valid_detections; Ok(out)
    }
}
pub struct ObserveWorker { pipeline: std::sync::Arc<VisionPipeline> }
impl std::fmt::Debug for ObserveWorker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ObserveWorker").field("pipeline", &self.pipeline).finish()
    }
}
impl ObserveWorker {
    pub fn new(pipeline: VisionPipeline) -> Self { Self { pipeline: std::sync::Arc::new(pipeline) } }
    pub fn from_shared(pipeline: std::sync::Arc<VisionPipeline>) -> Self { Self { pipeline } }
    pub fn pipeline(&self) -> &VisionPipeline { &self.pipeline }
    pub async fn infer(&self, frame: FrameBuffer, request: InferRequest) -> Result<SnapshotInference, VisionError> {
        let pipeline = std::sync::Arc::clone(&self.pipeline); tokio::task::spawn_blocking(move || pipeline.infer_snapshot(&frame, &request))
            .await
            .map_err(|err| VisionError::Backend(format!("推理线程退出: {err}")))?
    }
    pub fn infer_blocking(&self, frame: &FrameBuffer, request: &InferRequest) -> Result<SnapshotInference, VisionError> {
        self.pipeline.infer_snapshot(frame, request)
    }
}
#[derive(Debug, thiserror::Error)] pub enum ImageDecodeError {
    #[error("图片文件不存在: {0}")] NotFound(String),
    #[error("读取图片失败: {0}: {1}")] Io(String, std::io::Error),
    #[error("解码图片失败: {0}: {1}")] Decode(String, image::ImageError), }
impl ImageDecodeError {
    pub fn is_not_found(&self) -> bool { matches!(self, ImageDecodeError::NotFound(_)) }
}
pub fn load_frame_file(path: impl AsRef<Path>) -> Result<FrameBuffer, ImageDecodeError> {
    let path = path.as_ref(); if !path.is_file() { return Err(ImageDecodeError::NotFound(path.display().to_string())); }
    let label = path.display().to_string(); let bytes = std::fs::read(path).map_err(|err| ImageDecodeError::Io(label.clone(), err))?;
    let rgba = image::load_from_memory(&bytes).map_err(|err| ImageDecodeError::Decode(label.clone(), err))?.to_rgba8();
    let (width, height) = (rgba.width(), rgba.height()); let mut bgra = Vec::with_capacity(rgba.as_raw().len());
    for px in rgba.as_raw().chunks_exact(4) { bgra.extend_from_slice(&[px[2], px[1], px[0], px[3]]); }
    FrameBuffer::from_bgra(width, height, bgra).ok_or_else(|| {
        let err = std::io::Error::new(std::io::ErrorKind::InvalidData, "BGRA 缓冲尺寸不符"); ImageDecodeError::Decode(label, image::ImageError::IoError(err))
    })
}
#[cfg(test)] mod tests { use super::*; fn solid(width: u32, height: u32, b: u8, g: u8, r: u8) -> FrameBuffer {
        let mut frame = FrameBuffer::new(width, height); for pixel in frame.bgra.chunks_exact_mut(4) { pixel.copy_from_slice(&[b, g, r, 255]); }
        frame
    }
    #[test] fn letterbox_keeps_aspect_and_centers_padding() {
        let (tensor, info) = letterbox_nchw(&solid(1920, 1080, 10, 20, 30), 960, 544); assert_eq!((info.width, info.height, info.pad_x, info.pad_y), (960, 544, 0, 2));
        assert!((info.scale - 0.5).abs() < 1e-6); assert_eq!(tensor.len(), 3 * 544 * 960);
        assert!((tensor[0] - 114.0 / 255.0).abs() < 1e-6); let (plane, offset) = (960 * 544, 100 * 960 + 100);
        assert!((tensor[offset] - 30.0 / 255.0).abs() < 1e-3); assert!((tensor[plane + offset] - 20.0 / 255.0).abs() < 1e-3);
        assert!((tensor[2 * plane + offset] - 10.0 / 255.0).abs() < 1e-3);
    }
    #[test] fn letterbox_imgsz_aligns_to_32() {
        let (tensor, info) = letterbox_nchw_imgsz(&solid(1920, 1080, 1, 2, 3), 640); assert_eq!((info.width % 32, info.height % 32), (0, 0));
        assert_eq!(tensor.len(), 3 * info.height as usize * info.width as usize);
    }
    #[test] fn letterbox_supports_non_square_canvases() {
        // Landscape source into a non-square canvas: padding only on the vertical axis.
        let (tensor, info) = letterbox_nchw(&solid(1920, 1080, 10, 20, 30), 640, 384);
        assert_eq!((info.width, info.height, info.pad_x, info.pad_y), (640, 384, 0, 12));
        assert!((info.scale - 1.0 / 3.0).abs() < 1e-6);
        assert_eq!(tensor.len(), 3 * 640 * 384, "非方形画布必须得到 3*H*W 的张量");
        assert!((tensor[0] - 114.0 / 255.0).abs() < 1e-6, "顶部留白必须是 padding 灰");
        let (plane, offset) = (640 * 384, (12 + 100) * 640 + 100);
        assert!((tensor[offset] - 30.0 / 255.0).abs() < 1e-3);
        assert!((tensor[plane + offset] - 20.0 / 255.0).abs() < 1e-3);
        assert!((tensor[2 * plane + offset] - 10.0 / 255.0).abs() < 1e-3);
        // Portrait source into the same canvas: padding only on the horizontal axis.
        let (_, tall) = letterbox_nchw(&solid(1080, 1920, 1, 2, 3), 640, 384);
        assert_eq!((tall.pad_x, tall.pad_y, tall.width, tall.height), (212, 0, 640, 384));
        // Degenerate canvas must not produce a zero-length tensor.
        let (empty, guard) = letterbox_nchw(&solid(64, 64, 0, 0, 0), 0, 0);
        assert_eq!((guard.width, guard.height), (1, 1));
        assert_eq!(empty.len(), 3);
    }
    #[test] fn crop_frame_clamps_to_bounds() { let frame = solid(100, 50, 1, 2, 3); let crop = crop_frame(&frame, Rect::new(10, 5, 60, 25));
        assert_eq!((crop.width, crop.height), (50, 20)); let clamped = crop_frame(&frame, Rect::new(-10, -10, 500, 500));
        assert_eq!((clamped.width, clamped.height), (100, 50)); assert!(crop_frame(&frame, Rect::new(80, 10, 20, 30)).is_empty());
    }
    #[test] fn preprocess_crops_normalizes_imagenet() {
        let batch = preprocess_crops(&[&solid(64, 64, 255, 255, 255)], 32, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]); assert_eq!(batch.len(), 3 * 32 * 32);
        assert!((batch[0] - (1.0 - 0.485) / 0.229).abs() < 1e-3);
    }
    #[test] fn degenerate_box_rules_match_python() {
        assert!(is_degenerate_box("slot_item", 0, 0, 0, 10)); assert!(is_degenerate_box("slot_item", 0, 0, 5, 40));
        assert!(!is_degenerate_box("slot_item", 0, 0, 40, 40)); assert!(is_degenerate_box("slot_item", 0, 0, 100, 20));
        assert!(!is_degenerate_box("btn_battle", 0, 0, 3, 100));
    }
    #[test] fn class_aware_nms_suppresses_same_class_only() {
        let candidate = |class_id, score, cx| Candidate { class_id, score, cx, cy: 100.0, w: 50.0, h: 50.0 };
        let kept = class_aware_nms(&[candidate(0, 0.9, 100.0), candidate(0, 0.8, 104.0), candidate(1, 0.7, 100.0)], |_| 0.45); assert_eq!(kept.len(), 2);
        assert_eq!((kept[0].class_id, kept[1].class_id), (0, 1));
    }
    #[test] fn virtual_gallery_search_orders_by_similarity() {
        let entries = vec![
            GalleryEntry { index: 0, label: "阿哈".to_string(), code: "C01".to_string(), category: "characters".to_string() },
            GalleryEntry { index: 1, label: "雪衣".to_string(), code: "C02".to_string(), category: "characters".to_string() },
        ]; let index = GalleryIndex::from_parts(3, entries, vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0]).expect("构建 gallery");
        let hits = index.search(&[0.9, 0.1, 0.0], 2, 0.0); assert_eq!((hits.len(), hits[0].entry.code.as_str()), (2, "C01"));
        assert!(hits[0].similarity > hits[1].similarity && index.search(&[1.0, 0.0], 2, 0.0).is_empty());
    }
    #[test] fn arcface_allowed_indices_follow_slot_class() {
        let meta = ArcFaceMeta {
            input_size: 192, mean: [0.485, 0.456, 0.406], std: [0.229, 0.224, 0.225], class_names: vec!["a".into(), "b".into(), "c".into()],
            class_display: vec!["A".into(), "B".into(), "C".into()], class_category: vec!["characters".into(), "items".into(), "partners".into()],
            class_roster: vec![Some("C01".into()), None, None], slices: [("characters".to_string(), vec![0usize]), ("items".to_string(), vec![1]),
                ("partners".to_string(), vec![2]), ("all".to_string(), vec![0, 1, 2]), ("empty".to_string(), Vec::new())].into_iter().collect(),
            embedding_dim: 256, num_classes: 3, arcface_scale: 32.0, }; assert_eq!(meta.allowed_indices("slot_shop"), vec![0]);
        assert_eq!(meta.allowed_indices("slot_item"), vec![1]); assert_eq!(meta.allowed_indices("slot_partner"), vec![2]);
        assert_eq!(meta.allowed_indices("slot_front"), vec![0]);
    }
    #[test] fn calibration_sigmoid_is_stable() {
        let calibration = OpenSetCalibration { a: 1.0, b: 0.5, c: 0.2, d: -1.0, accept_prob: 0.85, reject_prob: 0.4, reject_cos_floor: 0.38 };
        assert!((0.0..=1.0).contains(&calibration.calibrated_prob(0.9, 0.2, 0.95))); assert_eq!(calibration.decision(0.9, 0.95, 0.95), "accept");
        assert_eq!(calibration.decision(0.1, 0.1, 0.05), "reject");
    }
    #[test] fn ort_candidates_include_known_venv_path() { assert!(default_ort_dylib_candidates().iter().any(|path| path.to_string_lossy().contains("onnxruntime"))); }
}
