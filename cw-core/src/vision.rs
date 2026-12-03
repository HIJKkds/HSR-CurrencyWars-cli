//! `vision` — Phase 3：`ort` ONNX 热路径推理 + 纯 f32 Gallery 余弦检索
//!
//! 零 Python 运行时、零 PyTorch/Ultralytics、零 FAISS：
//!
//! | 组件 | 对应 Python 参考 | 说明 |
//! |------|------------------|------|
//! | [`YoloOnnxDetector`] | `perception/_recognizer/direct_onnx_yolo.py` | 双线性 letterbox + BGR->RGB NCHW `[0,1]` + 按类分档置信度/IoU + 类别感知 NMS + 坐标反映射 |
//! | [`ArcFaceOnnxClassifier`] | `YOLO/deep_metric/arcface_onnx.py` | 192x192 裁剪缩放 + ImageNet 归一化 + masked softmax + Open-Set 三级决策 + k-center 多原型 |
//! | [`EmptySlotHeadOnnx`] | 同上（`empty_slot_head.onnx`） | 64x64 独立空槽二分类头，输出 P(empty) 并做空槽门禁 |
//! | [`LineupRankerOnnx`] | `decision/lineup_model_scorer.py` | `features [N,40]` -> `scores [N]`（feature_dim 从 meta 校验） |
//! | [`GalleryIndex`] | `metric_engine.py` 的 gallery 检索 | 扁平 JSON 元数据 + `.bin` f32 矩阵，暴力余弦 Top-K，无 FAISS/pickle |
//! | [`OrtVisionBackend`] | 插件 `cw_observe` 的推理通路 | 实现 [`crate::protocol::VisionBackend`]，可直接挂进 `daemon::VisionSnapshotBuilder` |
//!
//! ## ONNX Runtime 加载策略
//!
//! 启用 `ort` 的 `load-dynamic`：**链接期不依赖 `onnxruntime`**（`cargo build`/`cargo test` 零链接错误），
//! 运行时按以下优先级寻找动态库并 `ort::init_from` 初始化（幂等，多线程安全）：
//!
//! 1. 显式参数（`--ort-dylib`）或环境变量 `CW_ORT_DYLIB` / `ORT_DYLIB_PATH`；
//! 2. `YOLO/.venv/Lib/site-packages/onnxruntime/capi/onnxruntime.dll`（本机实际路径）；
//! 3. 进程 `PATH` 中的 `onnxruntime.dll`。
//!
//! ## 数值对齐
//!
//! 所有预处理逐行对齐 Python：letterbox 用 `min(th/h, tw/w)` 等比缩放（静态导出模型直接使用
//! 模型输入尺寸，与 `direct_onnx_yolo.py` 的 `_fixed_hw` 分支一致），`int(round(x))` 用
//! [`crate::geometry::round_even`]（银行家舍入）保持 0 像素漂移；双线性缩放采用
//! 半像素中心 `(dst+0.5)*scale-0.5` + 边缘钳制，与 `cv2.INTER_LINEAR` 同构。

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use serde_json::{json, Value};

use crate::capture::FrameBuffer;
use crate::geometry::{round_even, Rect};
use crate::protocol::{Detection, InferRequest, ModelSpec, VisionBackend, VisionError};

/// ONNX Runtime 动态库环境变量（优先级最高）。
pub const ENV_ORT_DYLIB: &str = "CW_ORT_DYLIB";

/// 与 `yolo_runtime.CLASS_NAMES` 完全一致的 15 类检测类别表。
pub fn default_yolo_class_names() -> BTreeMap<u32, String> {
    [
        (0u32, "btn_battle"),
        (1, "btn_refresh"),
        (2, "btn_buy_exp"),
        (3, "num_gold"),
        (4, "num_pop"),
        (5, "slot_front"),
        (6, "slot_bench"),
        (7, "slot_shop"),
        (8, "slot_item"),
        (9, "drop_mineral"),
        (10, "num_hp"),
        (11, "num_stage"),
        (12, "slot_partner"),
        (13, "btn_auto_battle"),
        (14, "slot_special_shop"),
    ]
    .into_iter()
    .map(|(id, name)| (id, name.to_string()))
    .collect()
}

/// 与 `DEFAULT_CLASS_CONF_THRESHOLDS` 一致的按类置信度档位。
pub fn default_class_conf_thresholds() -> BTreeMap<String, f32> {
    [
        ("btn_battle", 0.45f32),
        ("slot_front", 0.40),
        ("slot_item", 0.20),
        ("num_gold", 0.30),
        ("num_pop", 0.30),
        ("num_hp", 0.30),
        ("num_stage", 0.30),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_string(), v))
    .collect()
}

/// 与 `DEFAULT_CLASS_IOU_THRESHOLDS` 一致的按类 NMS IoU 档位。
pub fn default_class_iou_thresholds() -> BTreeMap<String, f32> {
    [
        ("slot_item", 0.55f32),
        ("slot_front", 0.60),
        ("slot_bench", 0.60),
        ("slot_shop", 0.60),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_string(), v))
    .collect()
}

// ---------------------------------------------------------------------------
// ONNX Runtime 动态加载
// ---------------------------------------------------------------------------

static ORT_INIT: OnceLock<Result<(), String>> = OnceLock::new();

/// 候选 `onnxruntime` 动态库路径（按优先级，全部为「存在才算命中」的候选）。
pub fn default_ort_dylib_candidates() -> Vec<PathBuf> {
    let mut candidates = Vec::new();
    for key in [ENV_ORT_DYLIB, "ORT_DYLIB_PATH"] {
        if let Ok(value) = std::env::var(key) {
            if !value.trim().is_empty() {
                candidates.push(PathBuf::from(value.trim()));
            }
        }
    }
    let relative = [
        "YOLO/.venv/Lib/site-packages/onnxruntime/capi/onnxruntime.dll",
        "YOLO/.venv/lib/python3.11/site-packages/onnxruntime/capi/libonnxruntime.so",
        "YOLO/.venv/lib64/python3.11/site-packages/onnxruntime/capi/libonnxruntime.so",
    ];
    for root in [".", "..", "../.."] {
        for rel in relative {
            candidates.push(Path::new(root).join(rel));
        }
    }
    candidates
}

/// 幂等初始化 ONNX Runtime 环境（`load-dynamic`）。
///
/// * 首次调用时按 [`default_ort_dylib_candidates`] 解析动态库并 `commit`；
/// * 失败（找不到库 / 架构不符 / 版本不兼容）返回可读错误，**不 panic**；
/// * 后续调用复用同一结果（`OnceLock`），避免重复加载。
pub fn ensure_ort_initialized(explicit: Option<&Path>) -> Result<(), String> {
    let result = ORT_INIT.get_or_init(|| {
        let candidate = explicit
            .filter(|path| path.is_file())
            .map(Path::to_path_buf)
            .or_else(|| {
                default_ort_dylib_candidates()
                    .into_iter()
                    .find(|path| path.is_file())
            });
        let builder = match &candidate {
            Some(path) => ort::init_from(path.display().to_string()),
            None => ort::init(),
        };
        // ort 在动态库加载失败时会 panic，这里转成 Err 便于守护进程优雅降级。
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            builder.with_name("cw_core").commit().map(|_| ())
        }));
        match outcome {
            Ok(Ok(())) => Ok(()),
            Ok(Err(err)) => Err(err.to_string()),
            Err(_) => Err("加载 onnxruntime 动态库失败（未找到或架构不匹配）".to_string()),
        }
    });
    result.clone()
}

// ---------------------------------------------------------------------------
// 预处理：双线性缩放 + letterbox
// ---------------------------------------------------------------------------

/// 双线性缩放的单轴采样表（`src = (dst + 0.5) * scale - 0.5`，边缘钳制）。
fn axis_samples(src: usize, dst: usize) -> (Vec<usize>, Vec<usize>, Vec<f32>) {
    let scale = src as f64 / dst as f64;
    let mut lo = Vec::with_capacity(dst);
    let mut hi = Vec::with_capacity(dst);
    let mut weight = Vec::with_capacity(dst);
    for index in 0..dst {
        let position = ((index as f64 + 0.5) * scale - 0.5).max(0.0);
        let base = position.floor() as usize;
        let frac = (position - base as f64) as f32;
        lo.push(base.min(src - 1));
        hi.push((base + 1).min(src - 1));
        weight.push(frac);
    }
    (lo, hi, weight)
}

/// BGRA 帧 -> 双线性缩放后的 RGB 平面缓冲（3 平面，值域 0..255）。
fn resize_rgb_planar(frame: &FrameBuffer, dst_w: u32, dst_h: u32) -> Vec<f32> {
    let src_w = frame.width as usize;
    let src_h = frame.height as usize;
    let out_w = dst_w as usize;
    let out_h = dst_h as usize;
    let mut out = vec![0f32; 3 * out_w * out_h];
    if src_w == 0 || src_h == 0 || out_w == 0 || out_h == 0 {
        return out;
    }
    if src_w == out_w && src_h == out_h {
        for (index, pixel) in frame.bgra.chunks_exact(4).take(out_w * out_h).enumerate() {
            out[index] = f32::from(pixel[2]);
            out[out_w * out_h + index] = f32::from(pixel[1]);
            out[2 * out_w * out_h + index] = f32::from(pixel[0]);
        }
        return out;
    }
    let (x_lo, x_hi, x_w) = axis_samples(src_w, out_w);
    let (y_lo, y_hi, y_w) = axis_samples(src_h, out_h);
    let plane = out_w * out_h;
    for (dy, _) in (0..out_h).enumerate() {
        let y0 = y_lo[dy];
        let y1 = y_hi[dy];
        let wy = y_w[dy];
        let row0 = y0 * frame.stride;
        let row1 = y1 * frame.stride;
        for dx in 0..out_w {
            let x0 = x_lo[dx];
            let x1 = x_hi[dx];
            let wx = x_w[dx];
            let p00 = row0 + x0 * 4;
            let p01 = row0 + x1 * 4;
            let p10 = row1 + x0 * 4;
            let p11 = row1 + x1 * 4;
            let pixel = &frame.bgra;
            for (channel, offset) in [(0usize, 2usize), (1, 1), (2, 0)] {
                let top = f32::from(pixel[p00 + offset]) * (1.0 - wx)
                    + f32::from(pixel[p01 + offset]) * wx;
                let bottom = f32::from(pixel[p10 + offset]) * (1.0 - wx)
                    + f32::from(pixel[p11 + offset]) * wx;
                let value = top * (1.0 - wy) + bottom * wy;
                out[channel * plane + dy * out_w + dx] = value;
            }
        }
    }
    out
}

/// letterbox 参数（与 Python `_preprocess` 同源）。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LetterboxInfo {
    /// 等比缩放比例
    pub scale: f32,
    /// 左侧填充
    pub pad_x: i32,
    /// 顶部填充
    pub pad_y: i32,
    /// 网络输入宽
    pub width: u32,
    /// 网络输入高
    pub height: u32,
}

/// 把已缩放的 RGB 平面缓冲粘贴到 `canvas_w x canvas_h` 的 NCHW `[0,1]` 画布（填充 114/255）。
fn compose_nchw(
    frame: &FrameBuffer,
    new_w: u32,
    new_h: u32,
    canvas_w: u32,
    canvas_h: u32,
    left: i32,
    top: i32,
) -> Vec<f32> {
    let resized = resize_rgb_planar(frame, new_w, new_h);
    let plane = (canvas_w * canvas_h) as usize;
    let mut tensor = vec![114.0f32 / 255.0; 3 * plane];
    for channel in 0..3usize {
        for y in 0..new_h as usize {
            let dst_row = (top.max(0) as usize + y) * canvas_w as usize;
            let src_row = channel * (new_w * new_h) as usize + y * new_w as usize;
            for x in 0..new_w as usize {
                let dst_index = channel * plane + dst_row + left.max(0) as usize + x;
                if dst_index < tensor.len() && src_row + x < resized.len() {
                    tensor[dst_index] = resized[src_row + x] / 255.0;
                }
            }
        }
    }
    tensor
}

/// 构建 letterbox 后的 NCHW `[0,1]` 张量（**静态导出模型**分支）。
///
/// 对齐 `direct_onnx_yolo.py::_preprocess` 的 `_fixed_hw` 分支：等比缩放到
/// `min(th/h, tw/w)`，再居中填充 114 到模型输入尺寸。
pub fn letterbox_nchw(
    frame: &FrameBuffer,
    target_w: u32,
    target_h: u32,
) -> (Vec<f32>, LetterboxInfo) {
    let src_h = frame.height.max(1) as f64;
    let src_w = frame.width.max(1) as f64;
    let ratio = (f64::from(target_h) / src_h).min(f64::from(target_w) / src_w);
    let new_w = (round_even(src_w * ratio).max(1) as u32).min(target_w);
    let new_h = (round_even(src_h * ratio).max(1) as u32).min(target_h);
    let left = ((target_w - new_w) / 2) as i32;
    let top = ((target_h - new_h) / 2) as i32;
    let tensor = compose_nchw(frame, new_w, new_h, target_w, target_h, left, top);
    (
        tensor,
        LetterboxInfo {
            scale: ratio as f32,
            pad_x: left,
            pad_y: top,
            width: target_w,
            height: target_h,
        },
    )
}

/// 构建 letterbox 后的 NCHW 张量（**动态导出模型**分支，对齐 32 的倍数）。
pub fn letterbox_nchw_imgsz(frame: &FrameBuffer, imgsz: u32) -> (Vec<f32>, LetterboxInfo) {
    let imgsz = imgsz.max(320) as f64;
    let src_h = frame.height.max(1) as f64;
    let src_w = frame.width.max(1) as f64;
    let ratio = (imgsz / src_h).min(imgsz / src_w);
    let scaled_w = round_even(src_w * ratio).max(1) as u32;
    let scaled_h = round_even(src_h * ratio).max(1) as u32;
    let pad_w = (32 - (scaled_w % 32)) % 32;
    let pad_h = (32 - (scaled_h % 32)) % 32;
    let canvas_w = scaled_w + pad_w;
    let canvas_h = scaled_h + pad_h;
    let left = (pad_w / 2) as i32;
    let top = (pad_h / 2) as i32;
    let tensor = compose_nchw(frame, scaled_w, scaled_h, canvas_w, canvas_h, left, top);
    (
        tensor,
        LetterboxInfo {
            scale: ratio as f32,
            pad_x: left,
            pad_y: top,
            width: canvas_w,
            height: canvas_h,
        },
    )
}

// ---------------------------------------------------------------------------
// Gallery：纯 f32 模板向量库
// ---------------------------------------------------------------------------

/// gallery 元数据条目（`gallery_meta.json` 的 `entries` 元素）。
#[derive(Clone, Debug, PartialEq)]
pub struct GalleryEntry {
    /// 原始行下标（与 `.bin` 行号一致）
    pub index: usize,
    /// 展示名（角色/装备名）
    pub label: String,
    /// 槽位编码（如 `C01` /`equip_xx`）
    pub code: String,
    /// 分类（`characters` / `items` / `partners` / `specials`）
    pub category: String,
}

/// 单条检索命中。
#[derive(Clone, Debug, PartialEq)]
pub struct GalleryHit {
    /// 命中条目
    pub entry: GalleryEntry,
    /// 余弦相似度（-1..1）
    pub similarity: f32,
}

/// 纯 Rust f32 余弦检索库（替代 FAISS + pickle）。
///
/// 载入时对每行做 L2 归一化（导出端已归一化则为幂等操作），之后检索退化为一次点积扫描，
/// 无索引结构、无第三方依赖，10k 行 x 256 维在单核上约 2.5M 次乘加。
#[derive(Clone, Debug)]
pub struct GalleryIndex {
    dim: usize,
    entries: Vec<GalleryEntry>,
    vectors: Vec<f32>,
}

impl GalleryIndex {
    /// 从内存数据构造（`vectors` 行主序、行数必须等于 `entries.len()`）。
    pub fn from_parts(
        dim: usize,
        entries: Vec<GalleryEntry>,
        mut vectors: Vec<f32>,
    ) -> Result<Self, String> {
        if dim == 0 {
            return Err("gallery 维度不能为 0".to_string());
        }
        if vectors.len() != dim * entries.len() {
            return Err(format!(
                "gallery 向量数量不匹配: dim={dim} rows={} got={}",
                entries.len(),
                vectors.len()
            ));
        }
        for row in vectors.chunks_exact_mut(dim) {
            let norm = row.iter().map(|v| v * v).sum::<f32>().sqrt();
            if norm > 1e-12 {
                for value in row.iter_mut() {
                    *value /= norm;
                }
            }
        }
        Ok(Self {
            dim,
            entries,
            vectors,
        })
    }

    /// 载入 `meta.json` + `vecs.bin`（f32 little-endian，行主序）。
    pub fn load(meta_path: impl AsRef<Path>, vec_path: impl AsRef<Path>) -> Result<Self, String> {
        let meta_path = meta_path.as_ref();
        let vec_path = vec_path.as_ref();
        let text = std::fs::read_to_string(meta_path)
            .map_err(|err| format!("读取 gallery 元数据失败 ({}): {err}", meta_path.display()))?;
        let meta: Value = serde_json::from_str(&text)
            .map_err(|err| format!("解析 gallery 元数据失败: {err}"))?;
        let dim = meta
            .get("dim")
            .and_then(Value::as_u64)
            .ok_or_else(|| "gallery 元数据缺少 dim".to_string())? as usize;
        let raw_entries = meta
            .get("entries")
            .and_then(Value::as_array)
            .ok_or_else(|| "gallery 元数据缺少 entries".to_string())?;
        let mut entries = Vec::with_capacity(raw_entries.len());
        for (position, item) in raw_entries.iter().enumerate() {
            entries.push(GalleryEntry {
                index: item
                    .get("index")
                    .and_then(Value::as_u64)
                    .unwrap_or(position as u64) as usize,
                label: item
                    .get("label")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string(),
                code: item
                    .get("code")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string(),
                category: item
                    .get("category")
                    .and_then(Value::as_str)
                    .unwrap_or("characters")
                    .to_string(),
            });
        }
        let bytes = std::fs::read(vec_path)
            .map_err(|err| format!("读取 gallery 向量失败 ({}): {err}", vec_path.display()))?;
        let expected = dim
            .checked_mul(entries.len())
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| "gallery 尺寸溢出".to_string())?;
        if bytes.len() != expected {
            return Err(format!(
                "gallery 向量文件大小不匹配: 期望 {expected} 字节, 实际 {}",
                bytes.len()
            ));
        }
        let vectors: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect();
        Self::from_parts(dim, entries, vectors)
    }

    /// 载入目录下的 `gallery_meta.json` + `gallery_vecs.bin`。
    pub fn load_dir(dir: impl AsRef<Path>) -> Result<Self, String> {
        let dir = dir.as_ref();
        Self::load(
            dir.join("gallery_meta.json"),
            dir.join("gallery_vecs.bin"),
        )
    }

    /// 特征维度。
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// 条目数。
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// 是否为空库。
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// 条目列表。
    pub fn entries(&self) -> &[GalleryEntry] {
        &self.entries
    }

    /// 暴力余弦 Top-K（`query` 需已 L2 归一化或自带范数，内部会归一化）。
    pub fn search(&self, query: &[f32], top_k: usize, min_similarity: f32) -> Vec<GalleryHit> {
        if query.len() != self.dim || self.entries.is_empty() || top_k == 0 {
            return Vec::new();
        }
        let norm = query.iter().map(|v| v * v).sum::<f32>().sqrt();
        if norm <= 1e-12 {
            return Vec::new();
        }
        let normalized: Vec<f32> = query.iter().map(|v| v / norm).collect();
        let mut hits: Vec<GalleryHit> = self
            .vectors
            .chunks_exact(self.dim)
            .zip(self.entries.iter())
            .map(|(row, entry)| GalleryHit {
                entry: entry.clone(),
                similarity: row
                    .iter()
                    .zip(normalized.iter())
                    .map(|(a, b)| a * b)
                    .sum::<f32>(),
            })
            .filter(|hit| hit.similarity >= min_similarity)
            .collect();
        hits.sort_by(|a, b| b.similarity.total_cmp(&a.similarity));
        hits.truncate(top_k);
        hits
    }

    /// 命中列表转 JSON（`{label, code, category, similarity}`）。
    pub fn hits_to_value(hits: &[GalleryHit]) -> Value {
        Value::Array(
            hits.iter()
                .map(|hit| {
                    json!({
                        "label": hit.entry.label,
                        "code": hit.entry.code,
                        "category": hit.entry.category,
                        "index": hit.entry.index,
                        "similarity": f64::from(hit.similarity),
                    })
                })
                .collect(),
        )
    }
}
// ---------------------------------------------------------------------------
// YOLO 检测器
// ---------------------------------------------------------------------------

/// YOLO 检测器配置（对齐 `DirectOnnxYoloRunner` 的构造参数）。
#[derive(Clone, Debug)]
pub struct YoloOptions {
    /// 动态模型的对齐基准尺寸（静态导出模型忽略）
    pub imgsz: u32,
    /// 基础置信度阈值
    pub conf_threshold: f32,
    /// 基础 NMS IoU 阈值
    pub iou_threshold: f32,
    /// 类别表（下标 -> 名称）
    pub class_names: BTreeMap<u32, String>,
    /// 按类置信度档位
    pub class_conf: BTreeMap<String, f32>,
    /// 按类 IoU 档位
    pub class_iou: BTreeMap<String, f32>,
    /// 最大返回框数（0 = 不限制）
    pub max_detections: usize,
}

impl Default for YoloOptions {
    fn default() -> Self {
        Self {
            imgsz: 800,
            conf_threshold: 0.25,
            iou_threshold: 0.45,
            class_names: default_yolo_class_names(),
            class_conf: default_class_conf_thresholds(),
            class_iou: default_class_iou_thresholds(),
            max_detections: 0,
        }
    }
}

/// 网络坐标系下的候选框（中心宽高）。
#[derive(Clone, Copy, Debug)]
struct Candidate {
    class_id: u32,
    score: f32,
    cx: f32,
    cy: f32,
    w: f32,
    h: f32,
}

/// `ort` ONNX YOLO 检测器（纯 Rust 预处理 + NMS，无 Ultralytics/PyTorch）。
pub struct YoloOnnxDetector {
    session: Mutex<ort::session::Session>,
    input_name: String,
    output_name: String,
    fixed_net: Option<(u32, u32)>,
    options: YoloOptions,
    class_list: Vec<String>,
}

impl std::fmt::Debug for YoloOnnxDetector {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("YoloOnnxDetector")
            .field("input", &self.input_name)
            .field("output", &self.output_name)
            .field("fixed_net", &self.fixed_net)
            .field("classes", &self.class_list.len())
            .finish()
    }
}

impl YoloOnnxDetector {
    /// 加载模型（自动初始化 ONNX Runtime）。
    pub fn load(path: impl AsRef<Path>, options: YoloOptions) -> Result<Self, VisionError> {
        let path = path.as_ref();
        if !path.is_file() {
            return Err(VisionError::ModelNotFound(path.display().to_string()));
        }
        ensure_ort_initialized(None).map_err(VisionError::Backend)?;
        let session = ort::session::Session::builder()
            .and_then(|builder| {
                builder
                    .with_optimization_level(ort::session::builder::GraphOptimizationLevel::Level3)
                    .map_err(Into::into)
            })
            .and_then(|builder| builder.with_intra_threads(default_intra_threads()))
            .and_then(|builder| builder.with_inter_threads(1))
            .and_then(|builder| builder.commit_from_file(path))
            .map_err(|err| VisionError::Backend(err.to_string()))?;

        let input = session
            .inputs
            .first()
            .ok_or_else(|| VisionError::Backend("模型没有输入张量".to_string()))?;
        let output = session
            .outputs
            .first()
            .ok_or_else(|| VisionError::Backend("模型没有输出张量".to_string()))?;
        let fixed_net = match &input.input_type {
            ort::value::ValueType::Tensor { shape, .. } if shape.len() >= 4 => {
                let height = shape[2];
                let width = shape[3];
                if height > 0 && width > 0 {
                    Some((width as u32, height as u32))
                } else {
                    None
                }
            }
            _ => None,
        };
        let mut class_list: Vec<String> = options
            .class_names
            .values()
            .cloned()
            .collect::<Vec<String>>();
        class_list.sort();
        Ok(Self {
            input_name: input.name.clone(),
            output_name: output.name.clone(),
            session: Mutex::new(session),
            fixed_net,
            options,
            class_list,
        })
    }

    /// 网络输入尺寸（`(宽, 高)`）。
    pub fn net_size(&self) -> (u32, u32) {
        match self.fixed_net {
            Some((width, height)) => (width, height),
            None => (self.options.imgsz.max(320), self.options.imgsz.max(320)),
        }
    }

    /// 是否为静态导出模型（输入尺寸固定）。
    pub fn is_static(&self) -> bool {
        self.fixed_net.is_some()
    }

    /// 模型输出名。
    pub fn output_name(&self) -> &str {
        &self.output_name
    }

    fn class_name(&self, class_id: u32) -> String {
        self.options
            .class_names
            .get(&class_id)
            .cloned()
            .unwrap_or_else(|| format!("class_{class_id}"))
    }

    fn class_conf(&self, class_id: u32, base: f32) -> f32 {
        self.options
            .class_conf
            .get(&self.class_name(class_id))
            .copied()
            .unwrap_or(base)
    }

    fn class_iou(&self, class_id: u32, base: f32) -> f32 {
        self.options
            .class_iou
            .get(&self.class_name(class_id))
            .copied()
            .unwrap_or(base)
    }

    fn prepare(&self, frame: &FrameBuffer) -> (Vec<f32>, LetterboxInfo) {
        match self.fixed_net {
            Some((width, height)) => letterbox_nchw(frame, width, height),
            None => letterbox_nchw_imgsz(frame, self.options.imgsz.max(320)),
        }
    }

    /// 端到端检测（`request` 可覆盖阈值 / 类别过滤 / 最大框数）。
    pub fn detect(
        &self,
        frame: &FrameBuffer,
        request: &InferRequest,
    ) -> Result<Vec<Detection>, VisionError> {
        if frame.width == 0 || frame.height == 0 || frame.is_empty() {
            return Err(VisionError::InvalidFrame(frame.width, frame.height));
        }
        let (tensor, info) = self.prepare(frame);
        let width = info.width as usize;
        let height = info.height as usize;
        let input = ort::value::Tensor::from_array(([1usize, 3, height, width], tensor))
            .map_err(|err| VisionError::Inference(err.to_string()))?;
        let mut session = self
            .session
            .lock()
            .map_err(|_| VisionError::Inference("ONNX 会话锁中毒".to_string()))?;
        let outputs = session
            .run(ort::inputs![self.input_name.as_str() => input])
            .map_err(|err| VisionError::Inference(err.to_string()))?;
        let (shape, data) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|err| VisionError::Inference(err.to_string()))?;
        let dims: Vec<usize> = shape.iter().map(|d| (*d).max(0) as usize).collect();
        if dims.len() != 3 {
            return Err(VisionError::Inference(format!(
                "不支持的输出形状: {dims:?}（需要 [1, C, N] 或 [1, N, C]）"
            )));
        }
        let (dim_a, dim_b) = (dims[1], dims[2]);
        let channel_first = dim_a < dim_b && dim_a <= 128;
        let (anchors, channels) = if channel_first {
            (dim_b, dim_a)
        } else {
            (dim_a, dim_b)
        };
        if channels <= 4 {
            return Err(VisionError::Inference(format!(
                "输出通道数非法: {channels}"
            )));
        }
        let value_at = |anchor: usize, channel: usize| -> f32 {
            if channel_first {
                data[channel * anchors + anchor]
            } else {
                data[anchor * channels + channel]
            }
        };

        let base_conf = request.conf_threshold.unwrap_or(self.options.conf_threshold);
        let base_iou = request.iou_threshold.unwrap_or(self.options.iou_threshold);
        let class_filter: Option<Vec<String>> = if request.classes.is_empty() {
            None
        } else {
            Some(request.classes.clone())
        };

        let mut min_possible = base_conf;
        for value in self.options.class_conf.values() {
            if *value < min_possible {
                min_possible = *value;
            }
        }

        let mut candidates: Vec<Candidate> = Vec::new();
        for anchor in 0..anchors {
            let mut best_class = 0u32;
            let mut best_score = f32::NEG_INFINITY;
            for class_index in 4..channels {
                let score = value_at(anchor, class_index);
                if score > best_score {
                    best_score = score;
                    best_class = (class_index - 4) as u32;
                }
            }
            if !best_score.is_finite() || best_score < min_possible {
                continue;
            }
            if best_score < self.class_conf(best_class, base_conf) {
                continue;
            }
            if let Some(filter) = &class_filter {
                if !filter.iter().any(|name| *name == self.class_name(best_class)) {
                    continue;
                }
            }
            candidates.push(Candidate {
                class_id: best_class,
                score: best_score,
                cx: value_at(anchor, 0),
                cy: value_at(anchor, 1),
                w: value_at(anchor, 2),
                h: value_at(anchor, 3),
            });
        }
        if candidates.is_empty() {
            return Ok(Vec::new());
        }

        let kept = class_aware_nms(&candidates, |class_id| self.class_iou(class_id, base_iou));
        let frame_w = frame.width as i64;
        let frame_h = frame.height as i64;
        let inv_scale = 1.0 / f64::from(info.scale.max(1e-6));
        let mut detections: Vec<Detection> = Vec::with_capacity(kept.len());
        for candidate in kept {
            let label = self.class_name(candidate.class_id);
            let left = f64::from(candidate.cx) - f64::from(candidate.w) * 0.5;
            let top = f64::from(candidate.cy) - f64::from(candidate.h) * 0.5;
            let right = left + f64::from(candidate.w);
            let bottom = top + f64::from(candidate.h);
            let x1 = (round_even((left - f64::from(info.pad_x)) * inv_scale) as i64)
                .clamp(0, frame_w - 1);
            let y1 = (round_even((top - f64::from(info.pad_y)) * inv_scale) as i64)
                .clamp(0, frame_h - 1);
            let x2 = (round_even((right - f64::from(info.pad_x)) * inv_scale) as i64)
                .max(x1 + 1)
                .min(frame_w);
            let y2 = (round_even((bottom - f64::from(info.pad_y)) * inv_scale) as i64)
                .max(y1 + 1)
                .min(frame_h);
            let (x1, y1, x2, y2) = (x1 as i32, y1 as i32, x2 as i32, y2 as i32);
            if is_degenerate_box(&label, x1, y1, x2, y2) {
                continue;
            }
            detections.push(Detection {
                class_id: candidate.class_id,
                label,
                confidence: candidate.score,
                bbox: Rect::new(x1, y1, x2, y2),
            });
        }
        detections.sort_by(|a, b| {
            b.confidence
                .total_cmp(&a.confidence)
                .then_with(|| a.class_id.cmp(&b.class_id))
                .then_with(|| a.bbox.top.cmp(&b.bbox.top))
                .then_with(|| a.bbox.left.cmp(&b.bbox.left))
        });
        let limit = request.max_detections.unwrap_or(self.options.max_detections);
        if limit > 0 {
            detections.truncate(limit);
        }
        Ok(detections)
    }
}

fn default_intra_threads() -> usize {
    let cores = std::thread::available_parallelism()
        .map(|value| value.get())
        .unwrap_or(4);
    cores.clamp(1, 8)
}

fn box_iou(a: &Candidate, b: &Candidate) -> f32 {
    let ax1 = a.cx - a.w * 0.5;
    let ay1 = a.cy - a.h * 0.5;
    let ax2 = a.cx + a.w * 0.5;
    let ay2 = a.cy + a.h * 0.5;
    let bx1 = b.cx - b.w * 0.5;
    let by1 = b.cy - b.h * 0.5;
    let bx2 = b.cx + b.w * 0.5;
    let by2 = b.cy + b.h * 0.5;
    let inter_w = (ax2.min(bx2) - ax1.max(bx1)).max(0.0);
    let inter_h = (ay2.min(by2) - ay1.max(by1)).max(0.0);
    let inter = inter_w * inter_h;
    if inter <= 0.0 {
        return 0.0;
    }
    let area_a = (a.w * a.h).max(1.0);
    let area_b = (b.w * b.h).max(1.0);
    let union = area_a + area_b - inter;
    if union <= 0.0 {
        0.0
    } else {
        inter / union
    }
}

/// 等价 `cv2.dnn.NMSBoxesBatched`：按类贪心抑制（类内 IoU 超过阈值即抑制）。
fn class_aware_nms(
    candidates: &[Candidate],
    iou_of: impl Fn(u32) -> f32,
) -> Vec<Candidate> {
    let mut order: Vec<usize> = (0..candidates.len()).collect();
    order.sort_by(|a, b| candidates[*b].score.total_cmp(&candidates[*a].score));
    let mut suppressed = vec![false; candidates.len()];
    let mut kept = Vec::new();
    for (position, &index) in order.iter().enumerate() {
        if suppressed[index] {
            continue;
        }
        let threshold = iou_of(candidates[index].class_id);
        for &other in &order[position + 1..] {
            if suppressed[other] {
                continue;
            }
            if candidates[other].class_id != candidates[index].class_id {
                continue;
            }
            if box_iou(&candidates[index], &candidates[other]) > threshold {
                suppressed[other] = true;
            }
        }
        kept.push(candidates[index]);
    }
    kept
}

/// 过滤违反几何先验的畸形框（对齐 `is_degenerate_yolo_box`）。
pub fn is_degenerate_box(label: &str, x1: i32, y1: i32, x2: i32, y2: i32) -> bool {
    let width = x2 - x1;
    let height = y2 - y1;
    if width <= 0 || height <= 0 {
        return true;
    }
    if label == "slot_item" {
        if width < 12 || height < 12 {
            return true;
        }
        let ratio = f64::from(width) / f64::from(height);
        if !(0.42..=2.35).contains(&ratio) {
            return true;
        }
    }
    false
}

impl VisionBackend for YoloOnnxDetector {
    fn name(&self) -> &str {
        "ort-yolo"
    }

    fn load(&mut self, spec: &ModelSpec) -> Result<(), VisionError> {
        let mut options = self.options.clone();
        options.conf_threshold = spec.conf_threshold;
        options.iou_threshold = spec.iou_threshold;
        if !spec.class_names.is_empty() {
            options.class_names = spec
                .class_names
                .iter()
                .enumerate()
                .map(|(index, name)| (index as u32, name.clone()))
                .collect();
        }
        if spec.input_width >= 320 && spec.input_height >= 320 {
            options.imgsz = spec.input_width.max(spec.input_height);
        }
        *self = Self::load(&spec.path, options)?;
        Ok(())
    }

    fn infer(
        &self,
        frame: &FrameBuffer,
        request: &InferRequest,
    ) -> Result<Vec<Detection>, VisionError> {
        self.detect(frame, request)
    }

    fn class_names(&self) -> &[String] {
        &self.class_list
    }

    fn is_ready(&self) -> bool {
        true
    }
}
// ---------------------------------------------------------------------------
// 槽位裁剪与缩放
// ---------------------------------------------------------------------------

/// 从整帧裁剪一块 BGRA 子图（越界自动钳制；退化框返回空帧）。
pub fn crop_frame(frame: &FrameBuffer, rect: Rect) -> FrameBuffer {
    let left = rect.left.clamp(0, frame.width as i32);
    let top = rect.top.clamp(0, frame.height as i32);
    let right = rect.right.clamp(0, frame.width as i32);
    let bottom = rect.bottom.clamp(0, frame.height as i32);
    let width = (right - left).max(0) as u32;
    let height = (bottom - top).max(0) as u32;
    let mut out = FrameBuffer::new(width, height);
    if width == 0 || height == 0 {
        return out;
    }
    for row in 0..height as usize {
        let src_start = (top as usize + row) * frame.stride + left as usize * 4;
        let dst_start = row * out.stride;
        let len = width as usize * 4;
        out.bgra[dst_start..dst_start + len]
            .copy_from_slice(&frame.bgra[src_start..src_start + len]);
    }
    out
}

/// 面积平均缩放（等价 `cv2.INTER_AREA` 的下采样语义），输出 RGB 平面缓冲。
fn resize_area_planar(frame: &FrameBuffer, dst_w: u32, dst_h: u32) -> Vec<f32> {
    let src_w = frame.width as usize;
    let src_h = frame.height as usize;
    let out_w = dst_w as usize;
    let out_h = dst_h as usize;
    let mut out = vec![0f32; 3 * out_w * out_h];
    if src_w == 0 || src_h == 0 || out_w == 0 || out_h == 0 {
        return out;
    }
    let scale_x = src_w as f32 / out_w as f32;
    let scale_y = src_h as f32 / out_h as f32;
    let plane = out_w * out_h;
    for dy in 0..out_h {
        let y_start = dy as f32 * scale_y;
        let y_end = ((dy + 1) as f32 * scale_y).min(src_h as f32);
        let y0 = y_start.floor() as usize;
        let y1 = (y_end.ceil() as usize).min(src_h);
        for dx in 0..out_w {
            let x_start = dx as f32 * scale_x;
            let x_end = ((dx + 1) as f32 * scale_x).min(src_w as f32);
            let x0 = x_start.floor() as usize;
            let x1 = (x_end.ceil() as usize).min(src_w);
            let mut accum = [0f32; 3];
            let mut weight_sum = 0f32;
            for sy in y0..y1 {
                let wy = ((sy as f32 + 1.0).min(y_end) - (sy as f32).max(y_start)).max(0.0);
                if wy <= 0.0 {
                    continue;
                }
                let row = sy * frame.stride;
                for sx in x0..x1 {
                    let wx = ((sx as f32 + 1.0).min(x_end) - (sx as f32).max(x_start)).max(0.0);
                    if wx <= 0.0 {
                        continue;
                    }
                    let weight = wx * wy;
                    let offset = row + sx * 4;
                    accum[0] += f32::from(frame.bgra[offset + 2]) * weight;
                    accum[1] += f32::from(frame.bgra[offset + 1]) * weight;
                    accum[2] += f32::from(frame.bgra[offset]) * weight;
                    weight_sum += weight;
                }
            }
            let index = dy * out_w + dx;
            if weight_sum > 0.0 {
                out[index] = accum[0] / weight_sum;
                out[plane + index] = accum[1] / weight_sum;
                out[2 * plane + index] = accum[2] / weight_sum;
            }
        }
    }
    out
}

/// 槽位裁剪缩放 + 归一化 -> NCHW 批量张量（对齐 `ArcFaceSlotClassifier._preprocess_batch`）。
fn preprocess_crops(crops: &[&FrameBuffer], size: u32, mean: [f32; 3], std: [f32; 3]) -> Vec<f32> {
    let plane = (size * size) as usize;
    let mut batch = vec![0f32; crops.len() * 3 * plane];
    for (index, crop) in crops.iter().enumerate() {
        if crop.width == 0 || crop.height == 0 {
            continue;
        }
        let smaller = crop.width.min(crop.height) as f32;
        let resized = if smaller > size as f32 {
            resize_area_planar(crop, size, size)
        } else {
            resize_rgb_planar(crop, size, size)
        };
        let base = index * 3 * plane;
        for channel in 0..3usize {
            let scale = 1.0 / (255.0 * std[channel]);
            let bias = -mean[channel] / std[channel];
            for pixel in 0..plane {
                batch[base + channel * plane + pixel] = resized[channel * plane + pixel] * scale + bias;
            }
        }
    }
    batch
}

// ---------------------------------------------------------------------------
// ArcFace 槽位分类器
// ---------------------------------------------------------------------------

/// ArcFace 模型元数据（`arcface_slot_classifier_meta.json`）。
#[derive(Clone, Debug)]
pub struct ArcFaceMeta {
    /// 输入边长
    pub input_size: u32,
    /// 每通道均值
    pub mean: [f32; 3],
    /// 每通道标准差
    pub std: [f32; 3],
    /// 类别编码
    pub class_names: Vec<String>,
    /// 类别展示名
    pub class_display: Vec<String>,
    /// 类别所属分类
    pub class_category: Vec<String>,
    /// 类别映射的角色 ID
    pub class_roster: Vec<Option<String>>,
    /// 分类切片（characters/items/partners/specials/empty/all）
    pub slices: BTreeMap<String, Vec<usize>>,
    /// 特征维度
    pub embedding_dim: usize,
    /// 类别数
    pub num_classes: usize,
    /// ArcFace scale（cos = logit / s）
    pub arcface_scale: f32,
}

impl ArcFaceMeta {
    /// 从 JSON 文件加载。
    pub fn load(path: impl AsRef<Path>) -> Result<Self, VisionError> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path)
            .map_err(|err| VisionError::ModelNotFound(format!("{}: {err}", path.display())))?;
        let value: Value = serde_json::from_str(&text)
            .map_err(|err| VisionError::Backend(format!("解析 ArcFace 元数据失败: {err}")))?;
        Self::from_value(&value)
    }

    /// 从 JSON 值解析（容错缺省）。
    pub fn from_value(value: &Value) -> Result<Self, VisionError> {
        let read_triplet = |key: &str, fallback: [f32; 3]| -> [f32; 3] {
            value
                .get(key)
                .and_then(Value::as_array)
                .filter(|items| items.len() >= 3)
                .map(|items| {
                    [
                        items[0].as_f64().unwrap_or(f64::from(fallback[0])) as f32,
                        items[1].as_f64().unwrap_or(f64::from(fallback[1])) as f32,
                        items[2].as_f64().unwrap_or(f64::from(fallback[2])) as f32,
                    ]
                })
                .unwrap_or(fallback)
        };
        let read_strings = |key: &str| -> Vec<String> {
            value
                .get(key)
                .and_then(Value::as_array)
                .map(|items| {
                    items
                        .iter()
                        .map(|item| item.as_str().unwrap_or_default().to_string())
                        .collect()
                })
                .unwrap_or_default()
        };
        let input_size = value
            .get("input_size")
            .and_then(Value::as_array)
            .and_then(|items| items.first())
            .and_then(Value::as_u64)
            .unwrap_or(192) as u32;
        let class_names = read_strings("class_names");
        let class_display = read_strings("class_display_names");
        let class_category = read_strings("class_categories");
        let class_roster = value
            .get("class_roster_ids")
            .and_then(Value::as_array)
            .map(|items| {
                items
                    .iter()
                    .map(|item| item.as_str().map(str::to_string))
                    .collect()
            })
            .unwrap_or_default();
        let mut slices: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        if let Some(map) = value.get("category_slices").and_then(Value::as_object) {
            for (key, items) in map {
                let indices = items
                    .as_array()
                    .map(|items| {
                        items
                            .iter()
                            .filter_map(Value::as_u64)
                            .map(|index| index as usize)
                            .collect()
                    })
                    .unwrap_or_default();
                slices.insert(key.clone(), indices);
            }
        }
        let num_classes = value
            .get("num_classes")
            .and_then(Value::as_u64)
            .unwrap_or(class_names.len() as u64) as usize;
        if num_classes == 0 {
            return Err(VisionError::Backend("ArcFace 元数据缺少 num_classes".to_string()));
        }
        Ok(Self {
            input_size,
            mean: read_triplet("mean", [0.485, 0.456, 0.406]),
            std: read_triplet("std", [0.229, 0.224, 0.225]),
            class_names,
            class_display,
            class_category,
            class_roster,
            slices,
            embedding_dim: value
                .get("embedding_dim")
                .and_then(Value::as_u64)
                .unwrap_or(256) as usize,
            num_classes,
            arcface_scale: value
                .get("arcface")
                .and_then(|arc| arc.get("s"))
                .and_then(Value::as_f64)
                .unwrap_or(32.0) as f32,
        })
    }

    /// 该槽位类别允许的类别下标（对齐 `allowed_indices`）。
    pub fn allowed_indices(&self, slot_class: &str) -> Vec<usize> {
        let slice_keys: &[&str] = match slot_class {
            "slot_front" | "slot_bench" => &["characters", "specials"],
            "slot_shop" | "slot_special_shop" => &["characters"],
            "slot_item" => &["items", "specials"],
            "slot_partner" => &["partners"],
            _ => &["all"],
        };
        let mut indices: Vec<usize> = Vec::new();
        for key in slice_keys {
            if let Some(items) = self.slices.get(*key) {
                indices.extend_from_slice(items);
            }
        }
        if indices.is_empty() {
            if let Some(items) = self.slices.get("all") {
                indices.extend_from_slice(items);
            } else {
                indices.extend(0..self.num_classes);
            }
        }
        if slice_keys.iter().any(|key| {
            matches!(*key, "characters" | "items" | "partners" | "specials")
        }) {
            if let Some(items) = self.slices.get("empty") {
                indices.extend_from_slice(items);
            }
        }
        indices.sort_unstable();
        indices.dedup();
        indices
    }
}

/// Open-Set 逻辑回归校准参数（`arcface_calibration.json`）。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OpenSetCalibration {
    /// 权重 a（cos_top1）
    pub a: f32,
    /// 权重 b（cos_gap）
    pub b: f32,
    /// 权重 c（log softmax_prob）
    pub c: f32,
    /// 偏置 d
    pub d: f32,
    /// accept 阈值
    pub accept_prob: f32,
    /// uncertain 阈值
    pub reject_prob: f32,
    /// cos 下限
    pub reject_cos_floor: f32,
}

impl OpenSetCalibration {
    /// 从 JSON 文件加载（缺 a/b/c/d 任一字段返回 None）。
    pub fn load(path: impl AsRef<Path>) -> Option<Self> {
        let text = std::fs::read_to_string(path.as_ref()).ok()?;
        let value: Value = serde_json::from_str(&text).ok()?;
        let get = |key: &str, fallback: f32| -> f32 {
            value
                .get(key)
                .and_then(Value::as_f64)
                .map(|v| v as f32)
                .unwrap_or(fallback)
        };
        for key in ["a", "b", "c", "d"] {
            if value.get(key).is_none() {
                return None;
            }
        }
        Some(Self {
            a: get("a", 0.0),
            b: get("b", 0.0),
            c: get("c", 0.0),
            d: get("d", 0.0),
            accept_prob: get("accept_prob", 0.85),
            reject_prob: get("reject_prob", 0.40),
            reject_cos_floor: get("reject_cos_floor", 0.38),
        })
    }

    fn sigmoid(z: f32) -> f32 {
        let clamped = z.clamp(-60.0, 60.0);
        1.0 / (1.0 + (-clamped).exp())
    }

    /// 校准概率 P(accept)。
    pub fn calibrated_prob(&self, cos_top1: f32, cos_gap: f32, softmax_prob: f32) -> f32 {
        let log_p = softmax_prob.clamp(1e-8, 1.0).ln();
        Self::sigmoid(self.a * cos_top1 + self.b * cos_gap + self.c * log_p + self.d)
    }

    /// 三级决策（accept / uncertain / reject）。
    ///
    /// 与 Python `compute_decision` 的**有校准**分支一致：只看校准概率与 cos 下限，
    /// 不使用 softmax（无校准时的 softmax 回退逻辑在 `classify_batch` 内）。
    pub fn decision(&self, cos_top1: f32, _softmax_prob: f32, calibrated: f32) -> &'static str {
        if calibrated >= self.accept_prob && cos_top1 >= self.reject_cos_floor {
            "accept"
        } else if calibrated >= self.reject_prob {
            "uncertain"
        } else {
            "reject"
        }
    }
}

/// 单槽位分类结果（对齐 Python `_postprocess_rows` 的字典字段）。
#[derive(Clone, Debug, PartialEq)]
pub struct SlotPrediction {
    /// 类别编码
    pub code: String,
    /// 展示名
    pub name: String,
    /// 分类
    pub category: String,
    /// 角色 ID
    pub roster_id: Option<String>,
    /// 软最大概率
    pub prob: f32,
    /// 余弦相似度（logit / s）
    pub cos: f32,
    /// Top-1 余弦
    pub cos_top1: f32,
    /// Top1-Top2 余弦间隔
    pub cos_gap: f32,
    /// 校准概率
    pub calibrated_prob: Option<f32>,
    /// 三级决策
    pub decision: &'static str,
    /// 空槽概率
    pub empty_prob: Option<f32>,
    /// 空槽门禁
    pub empty_head_empty: Option<bool>,
}

impl SlotPrediction {
    /// 转协议 JSON。
    pub fn to_value(&self) -> Value {
        json!({
            "code": self.code,
            "name": self.name,
            "category": self.category,
            "roster_id": self.roster_id,
            "prob": f64::from(self.prob),
            "cos": f64::from(self.cos),
            "cos_top1": f64::from(self.cos_top1),
            "cos_gap": f64::from(self.cos_gap),
            "calibrated_prob": self.calibrated_prob.map(f64::from),
            "decision": self.decision,
            "empty_prob": self.empty_prob.map(f64::from),
            "empty_head_empty": self.empty_head_empty,
        })
    }
}

/// 独立空槽二分类头（`empty_slot_head.onnx`）。
pub struct EmptySlotHeadOnnx {
    session: Mutex<ort::session::Session>,
    input_name: String,
    input_size: u32,
    mean: [f32; 3],
    std: [f32; 3],
    empty_index: usize,
    threshold: f32,
}

impl std::fmt::Debug for EmptySlotHeadOnnx {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EmptySlotHeadOnnx")
            .field("input_size", &self.input_size)
            .field("threshold", &self.threshold)
            .finish()
    }
}

impl EmptySlotHeadOnnx {
    /// 加载空槽头（缺失 meta 时使用 64x64 + ImageNet 归一化缺省值）。
    pub fn load(
        onnx_path: impl AsRef<Path>,
        meta_path: Option<&Path>,
    ) -> Result<Self, VisionError> {
        let onnx_path = onnx_path.as_ref();
        if !onnx_path.is_file() {
            return Err(VisionError::ModelNotFound(onnx_path.display().to_string()));
        }
        ensure_ort_initialized(None).map_err(VisionError::Backend)?;
        let mut input_size = 64u32;
        let mut mean = [0.485f32, 0.456, 0.406];
        let mut std = [0.229f32, 0.224, 0.225];
        let mut empty_index = 1usize;
        let mut threshold = 0.50f32;
        if let Some(path) = meta_path {
            if let Ok(text) = std::fs::read_to_string(path) {
                if let Ok(value) = serde_json::from_str::<Value>(&text) {
                    if let Some(size) = value
                        .get("input_size")
                        .and_then(Value::as_array)
                        .and_then(|items| items.first())
                        .and_then(Value::as_u64)
                    {
                        input_size = size as u32;
                    }
                    let read_triplet = |key: &str, fallback: [f32; 3]| -> [f32; 3] {
                        value
                            .get(key)
                            .and_then(Value::as_array)
                            .filter(|items| items.len() >= 3)
                            .map(|items| {
                                [
                                    items[0].as_f64().unwrap_or(0.0) as f32,
                                    items[1].as_f64().unwrap_or(0.0) as f32,
                                    items[2].as_f64().unwrap_or(0.0) as f32,
                                ]
                            })
                            .unwrap_or(fallback)
                    };
                    mean = read_triplet("mean", mean);
                    std = read_triplet("std", std);
                    empty_index = value
                        .get("empty_index")
                        .and_then(Value::as_u64)
                        .unwrap_or(1) as usize;
                    threshold = value
                        .get("empty_threshold")
                        .and_then(Value::as_f64)
                        .unwrap_or(0.5) as f32;
                }
            }
        }
        let session = ort::session::Session::builder()
            .and_then(|builder| builder.with_intra_threads(4))
            .and_then(|builder| builder.with_inter_threads(1))
            .and_then(|builder| builder.commit_from_file(onnx_path))
            .map_err(|err| VisionError::Backend(err.to_string()))?;
        let input_name = session
            .inputs
            .first()
            .map(|input| input.name.clone())
            .ok_or_else(|| VisionError::Backend("空槽头没有输入".to_string()))?;
        Ok(Self {
            session: Mutex::new(session),
            input_name,
            input_size,
            mean,
            std,
            empty_index,
            threshold,
        })
    }

    /// 空槽判定阈值。
    pub fn threshold(&self) -> f32 {
        self.threshold
    }

    /// 批量预处理（NCHW `[N,3,S,S]` 归一化张量），供数值对拍与调试使用。
    pub fn preprocess_batch(&self, crops: &[&FrameBuffer]) -> Vec<f32> {
        preprocess_crops(crops, self.input_size, self.mean, self.std)
    }

    /// 批量 P(empty)。
    pub fn predict(&self, crops: &[&FrameBuffer]) -> Result<Vec<f32>, VisionError> {
        if crops.is_empty() {
            return Ok(Vec::new());
        }
        let batch = preprocess_crops(crops, self.input_size, self.mean, self.std);
        let count = crops.len();
        let input = ort::value::Tensor::from_array((
            [count, 3, self.input_size as usize, self.input_size as usize],
            batch,
        ))
        .map_err(|err| VisionError::Inference(err.to_string()))?;
        let mut session = self
            .session
            .lock()
            .map_err(|_| VisionError::Inference("空槽头会话锁中毒".to_string()))?;
        let outputs = session
            .run(ort::inputs![self.input_name.as_str() => input])
            .map_err(|err| VisionError::Inference(err.to_string()))?;
        let (shape, data) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|err| VisionError::Inference(err.to_string()))?;
        let dims: Vec<usize> = shape.iter().map(|d| (*d).max(0) as usize).collect();
        let elements = data.to_vec();
        let mut probabilities = Vec::with_capacity(count);
        if dims.len() >= 2 && dims[1] > 1 {
            let classes = dims[1];
            for row in 0..count.min(elements.len() / classes.max(1)) {
                let slice = &elements[row * classes..(row + 1) * classes];
                let max = slice.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let exps: Vec<f32> = slice.iter().map(|value| (value - max).exp()).collect();
                let sum: f32 = exps.iter().sum();
                let index = self.empty_index.min(classes - 1);
                probabilities.push(if sum > 0.0 { exps[index] / sum } else { 0.0 });
            }
        } else {
            for value in elements.iter().take(count) {
                probabilities.push(1.0 / (1.0 + (-value.clamp(-60.0, 60.0)).exp()));
            }
        }
        Ok(probabilities)
    }
}

/// ArcFace 槽位分类器（`arcface_slot_classifier.onnx`）。
pub struct ArcFaceOnnxClassifier {
    session: Mutex<ort::session::Session>,
    input_name: String,
    meta: ArcFaceMeta,
    empty_head: Option<EmptySlotHeadOnnx>,
    calibration: Option<OpenSetCalibration>,
}

impl std::fmt::Debug for ArcFaceOnnxClassifier {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ArcFaceOnnxClassifier")
            .field("classes", &self.meta.num_classes)
            .field("embedding_dim", &self.meta.embedding_dim)
            .field("input_size", &self.meta.input_size)
            .finish()
    }
}

impl ArcFaceOnnxClassifier {
    /// 加载分类器（自动探测同目录的 `empty_slot_head.onnx` 与 `arcface_calibration.json`）。
    pub fn load(
        onnx_path: impl AsRef<Path>,
        meta_path: impl AsRef<Path>,
    ) -> Result<Self, VisionError> {
        let onnx_path = onnx_path.as_ref();
        if !onnx_path.is_file() {
            return Err(VisionError::ModelNotFound(onnx_path.display().to_string()));
        }
        ensure_ort_initialized(None).map_err(VisionError::Backend)?;
        let meta = ArcFaceMeta::load(meta_path)?;
        let session = ort::session::Session::builder()
            .and_then(|builder| builder.with_intra_threads(4))
            .and_then(|builder| builder.with_inter_threads(1))
            .and_then(|builder| builder.commit_from_file(onnx_path))
            .map_err(|err| VisionError::Backend(err.to_string()))?;
        let input_name = session
            .inputs
            .first()
            .map(|input| input.name.clone())
            .ok_or_else(|| VisionError::Backend("ArcFace 模型没有输入".to_string()))?;
        let dir = onnx_path.parent().unwrap_or_else(|| Path::new("."));
        let empty_head = dir
            .join("empty_slot_head.onnx")
            .is_file()
            .then(|| {
                Self::load_optional_empty_head(
                    &dir.join("empty_slot_head.onnx"),
                    &dir.join("empty_slot_head_meta.json"),
                )
            })
            .flatten();
        let calibration = OpenSetCalibration::load(dir.join("arcface_calibration.json"));
        Ok(Self {
            session: Mutex::new(session),
            input_name,
            meta,
            empty_head,
            calibration,
        })
    }

    fn load_optional_empty_head(onnx: &Path, meta: &Path) -> Option<EmptySlotHeadOnnx> {
        EmptySlotHeadOnnx::load(onnx, Some(meta)).ok()
    }

    /// 元数据。
    pub fn meta(&self) -> &ArcFaceMeta {
        &self.meta
    }

    /// 批量预处理（NCHW `[N,3,S,S]` 归一化张量），供数值对拍与调试使用。
    pub fn preprocess_batch(&self, crops: &[&FrameBuffer]) -> Vec<f32> {
        preprocess_crops(crops, self.meta.input_size, self.meta.mean, self.meta.std)
    }

    /// 是否挂载了空槽头。
    pub fn has_empty_head(&self) -> bool {
        self.empty_head.is_some()
    }

    /// 校准参数。
    pub fn calibration(&self) -> Option<&OpenSetCalibration> {
        self.calibration.as_ref()
    }

    /// 单次批量前向：返回 `(logits [N, num_classes], embedding [N, dim])`。
    pub fn forward(&self, crops: &[&FrameBuffer]) -> Result<(Vec<f32>, Vec<f32>), VisionError> {
        if crops.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        let count = crops.len();
        let side = self.meta.input_size as usize;
        let batch = preprocess_crops(crops, self.meta.input_size, self.meta.mean, self.meta.std);
        let input = ort::value::Tensor::from_array(([count, 3, side, side], batch))
            .map_err(|err| VisionError::Inference(err.to_string()))?;
        let mut session = self
            .session
            .lock()
            .map_err(|_| VisionError::Inference("ArcFace 会话锁中毒".to_string()))?;
        let outputs = session
            .run(ort::inputs![self.input_name.as_str() => input])
            .map_err(|err| VisionError::Inference(err.to_string()))?;
        let (_, logits) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|err| VisionError::Inference(err.to_string()))?;
        let logits_vec = logits.to_vec();
        let embedding_vec = if outputs.len() > 1 {
            outputs[1]
                .try_extract_tensor::<f32>()
                .map(|(_, data)| data.to_vec())
                .map_err(|err| VisionError::Inference(err.to_string()))?
        } else {
            Vec::new()
        };
        Ok((logits_vec, embedding_vec))
    }

    /// L2 归一化 ArcFace 特征（供 [`GalleryIndex`] 检索）。
    pub fn embed(&self, crops: &[&FrameBuffer]) -> Result<Vec<f32>, VisionError> {
        let (_, embedding) = self.forward(crops)?;
        let dim = self.meta.embedding_dim.max(1);
        let mut out = embedding;
        for row in out.chunks_exact_mut(dim) {
            let norm = row.iter().map(|value| value * value).sum::<f32>().sqrt();
            if norm > 1e-12 {
                for value in row.iter_mut() {
                    *value /= norm;
                }
            }
        }
        Ok(out)
    }

    /// 批量分类（异构槽位共享一次前向）。
    pub fn classify_batch(
        &self,
        crops: &[&FrameBuffer],
        slot_classes: &[&str],
        top_k: usize,
    ) -> Result<Vec<Vec<SlotPrediction>>, VisionError> {
        if crops.is_empty() {
            return Ok(Vec::new());
        }
        if slot_classes.len() != crops.len() {
            return Err(VisionError::Inference(format!(
                "slot_classes 长度 ({}) 与 crops ({}) 不匹配",
                slot_classes.len(),
                crops.len()
            )));
        }
        let (logits, _) = self.forward(crops)?;
        let empty_probs = match &self.empty_head {
            Some(head) => Some(head.predict(crops)?),
            None => None,
        };
        let classes = self.meta.num_classes;
        let mut results = Vec::with_capacity(crops.len());
        for (row, slot_class) in slot_classes.iter().enumerate() {
            let start = row * classes;
            if start + classes > logits.len() {
                results.push(Vec::new());
                continue;
            }
            let row_logits = &logits[start..start + classes];
            let allowed = self.meta.allowed_indices(slot_class);
            let mut masked: Vec<f32> = vec![f32::NEG_INFINITY; classes];
            for index in &allowed {
                if *index < classes {
                    masked[*index] = row_logits[*index];
                }
            }
            let max = masked.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = masked
                .iter()
                .map(|value| {
                    if value.is_finite() {
                        (value - max).exp()
                    } else {
                        0.0
                    }
                })
                .collect();
            let sum: f32 = exps.iter().sum();
            let probs: Vec<f32> = exps
                .iter()
                .map(|value| if sum > 0.0 { value / sum } else { 0.0 })
                .collect();
            let mut order: Vec<usize> = (0..classes).collect();
            order.sort_by(|a, b| probs[*b].total_cmp(&probs[*a]));
            let topk = top_k.max(1).min(classes);
            order.truncate(topk);
            let scale = self.meta.arcface_scale.max(1e-6);
            let cos_top1 = order
                .first()
                .map(|index| masked[*index] / scale)
                .unwrap_or(0.0);
            let cos_top2 = order
                .get(1)
                .map(|index| masked[*index] / scale)
                .unwrap_or(-1.0);
            let cos_gap = cos_top1 - cos_top2;
            let prob_top1 = order.first().map(|index| probs[*index]).unwrap_or(0.0);
            let calibrated = self
                .calibration
                .map(|calibration| calibration.calibrated_prob(cos_top1, cos_gap, prob_top1));
            let decision = match (&self.calibration, calibrated) {
                (Some(calibration), Some(value)) => calibration.decision(cos_top1, prob_top1, value),
                _ => {
                    if cos_top1 >= 0.52 && cos_gap >= 0.10 && prob_top1 >= 0.90 {
                        "accept"
                    } else if cos_top1 >= 0.38 && prob_top1 >= 0.55 {
                        "uncertain"
                    } else {
                        "reject"
                    }
                }
            };
            let empty_prob = empty_probs.as_ref().and_then(|items| items.get(row).copied());
            let empty_flag = empty_prob.map(|value| {
                value
                    >= self
                        .empty_head
                        .as_ref()
                        .map(EmptySlotHeadOnnx::threshold)
                        .unwrap_or(0.5)
            });
            let mut predictions = Vec::with_capacity(order.len());
            for (rank, index) in order.iter().copied().enumerate() {
                let prob = probs[index];
                let cos_value = masked[index] / scale;
                predictions.push(SlotPrediction {
                    code: self
                        .meta
                        .class_names
                        .get(index)
                        .cloned()
                        .unwrap_or_else(|| format!("class_{index}")),
                    name: self
                        .meta
                        .class_display
                        .get(index)
                        .cloned()
                        .unwrap_or_default(),
                    category: self
                        .meta
                        .class_category
                        .get(index)
                        .cloned()
                        .unwrap_or_default(),
                    roster_id: self.meta.class_roster.get(index).cloned().flatten(),
                    prob,
                    cos: cos_value,
                    cos_top1: if rank == 0 { cos_top1 } else { cos_value },
                    cos_gap: if rank == 0 { cos_gap } else { 0.0 },
                    calibrated_prob: calibrated,
                    decision,
                    empty_prob,
                    empty_head_empty: empty_flag,
                });
            }
            results.push(predictions);
        }
        Ok(results)
    }
}


// ---------------------------------------------------------------------------
// 阵容排序模型
// ---------------------------------------------------------------------------

/// `lineup_ranker.onnx` 推理封装（`features [N,40] -> scores [N]`）。
pub struct LineupRankerOnnx {
    session: Mutex<ort::session::Session>,
    input_name: String,
    output_name: String,
    feature_dim: usize,
}

impl std::fmt::Debug for LineupRankerOnnx {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LineupRankerOnnx")
            .field("feature_dim", &self.feature_dim)
            .finish()
    }
}

impl LineupRankerOnnx {
    /// 加载模型（`expected_dim` 缺省 40，与 `lineup_ranker.meta.json` 的 `feature_dim` 一致）。
    pub fn load(path: impl AsRef<Path>, expected_dim: Option<usize>) -> Result<Self, VisionError> {
        let path = path.as_ref();
        if !path.is_file() {
            return Err(VisionError::ModelNotFound(path.display().to_string()));
        }
        ensure_ort_initialized(None).map_err(VisionError::Backend)?;
        let session = ort::session::Session::builder()
            .and_then(|builder| builder.with_intra_threads(1))
            .and_then(|builder| builder.with_inter_threads(1))
            .and_then(|builder| builder.commit_from_file(path))
            .map_err(|err| VisionError::Backend(err.to_string()))?;
        let input = session
            .inputs
            .first()
            .ok_or_else(|| VisionError::Backend("阵容模型没有输入".to_string()))?;
        let model_dim = match &input.input_type {
            ort::value::ValueType::Tensor { shape, .. } if shape.len() >= 2 && shape[1] > 0 => {
                Some(shape[1] as usize)
            }
            _ => None,
        };
        let feature_dim = model_dim.or(expected_dim).unwrap_or(40);
        let input_name = input.name.clone();
        let output_name = session
            .outputs
            .first()
            .map(|output| output.name.clone())
            .unwrap_or_else(|| "scores".to_string());
        Ok(Self {
            session: Mutex::new(session),
            input_name,
            output_name,
            feature_dim,
        })
    }

    /// 特征维度。
    pub fn feature_dim(&self) -> usize {
        self.feature_dim
    }

    /// 批量打分：`features` 长度必须为 `N * feature_dim`。
    pub fn predict(&self, features: &[f32]) -> Result<Vec<f32>, VisionError> {
        if self.feature_dim == 0 || features.len() % self.feature_dim != 0 {
            return Err(VisionError::Inference(format!(
                "特征长度 {} 不是维度 {} 的整数倍",
                features.len(),
                self.feature_dim
            )));
        }
        let rows = features.len() / self.feature_dim;
        if rows == 0 {
            return Ok(Vec::new());
        }
        let input =
            ort::value::Tensor::from_array(([rows, self.feature_dim], features.to_vec()))
                .map_err(|err| VisionError::Inference(err.to_string()))?;
        let mut session = self
            .session
            .lock()
            .map_err(|_| VisionError::Inference("阵容模型会话锁中毒".to_string()))?;
        let outputs = session
            .run(ort::inputs![self.input_name.as_str() => input])
            .map_err(|err| VisionError::Inference(err.to_string()))?;
        let (_, data) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|err| VisionError::Inference(err.to_string()))?;
        Ok(data.iter().copied().take(rows).collect())
    }

    /// 输出张量名。
    pub fn output_name(&self) -> &str {
        &self.output_name
    }
}

// ---------------------------------------------------------------------------
// 推理后端（可直接挂进 daemon）
// ---------------------------------------------------------------------------

/// `ort` ONNX 推理后端：实现 [`VisionBackend`]，可直接交给
/// [`crate::daemon::VisionSnapshotBuilder`] 使用。
pub struct OrtVisionBackend {
    detector: YoloOnnxDetector,
}

impl std::fmt::Debug for OrtVisionBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OrtVisionBackend")
            .field("detector", &self.detector)
            .finish()
    }
}

impl OrtVisionBackend {
    /// 以 YOLO 模型路径构造。
    pub fn load(path: impl AsRef<Path>, options: YoloOptions) -> Result<Self, VisionError> {
        Ok(Self {
            detector: YoloOnnxDetector::load(path, options)?,
        })
    }

    /// 以默认选项构造。
    pub fn with_defaults(path: impl AsRef<Path>) -> Result<Self, VisionError> {
        Self::load(path, YoloOptions::default())
    }

    /// 底层检测器。
    pub fn detector(&self) -> &YoloOnnxDetector {
        &self.detector
    }
}

impl VisionBackend for OrtVisionBackend {
    fn name(&self) -> &str {
        "ort-yolo"
    }

    fn load(&mut self, spec: &ModelSpec) -> Result<(), VisionError> {
        self.detector.load(spec)
    }

    fn infer(
        &self,
        frame: &FrameBuffer,
        request: &InferRequest,
    ) -> Result<Vec<Detection>, VisionError> {
        self.detector.detect(frame, request)
    }

    fn warmup(&mut self, frame: &FrameBuffer) -> Result<(), VisionError> {
        let _ = self.detector.detect(frame, &InferRequest::default())?;
        Ok(())
    }

    fn class_names(&self) -> &[String] {
        self.detector.class_names()
    }

    fn is_ready(&self) -> bool {
        true
    }
}

// ---------------------------------------------------------------------------
// 单元测试
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn solid_frame(width: u32, height: u32, b: u8, g: u8, r: u8) -> FrameBuffer {
        let mut frame = FrameBuffer::new(width, height);
        for pixel in frame.bgra.chunks_exact_mut(4) {
            pixel[0] = b;
            pixel[1] = g;
            pixel[2] = r;
            pixel[3] = 255;
        }
        frame
    }

    #[test]
    fn letterbox_keeps_aspect_and_centers_padding() {
        let frame = solid_frame(1920, 1080, 10, 20, 30);
        let (tensor, info) = letterbox_nchw(&frame, 960, 544);
        assert_eq!(info.width, 960);
        assert_eq!(info.height, 544);
        assert!((info.scale - 0.5).abs() < 1e-6);
        assert_eq!(info.pad_x, 0);
        assert_eq!(info.pad_y, 2);
        assert_eq!(tensor.len(), 3 * 544 * 960);
        // 顶部 2 行是 114/255 的灰边
        let gray = 114.0 / 255.0;
        assert!((tensor[0] - gray).abs() < 1e-6);
        // NCHW 通道序为 RGB：channel0=R(30)/255, channel1=G(20)/255, channel2=B(10)/255
        let plane = 960 * 544;
        let offset = 100 * 960 + 100;
        assert!((tensor[offset] - 30.0 / 255.0).abs() < 1e-3);
        assert!((tensor[plane + offset] - 20.0 / 255.0).abs() < 1e-3);
        assert!((tensor[2 * plane + offset] - 10.0 / 255.0).abs() < 1e-3);
    }

    #[test]
    fn letterbox_imgsz_aligns_to_32() {
        let frame = solid_frame(1920, 1080, 1, 2, 3);
        let (tensor, info) = letterbox_nchw_imgsz(&frame, 640);
        assert_eq!(info.width % 32, 0);
        assert_eq!(info.height % 32, 0);
        assert_eq!(tensor.len(), 3 * info.height as usize * info.width as usize);
    }

    #[test]
    fn crop_frame_clamps_to_bounds() {
        let frame = solid_frame(100, 50, 1, 2, 3);
        let crop = crop_frame(&frame, Rect::new(10, 5, 60, 25));
        assert_eq!((crop.width, crop.height), (50, 20));
        let clamped = crop_frame(&frame, Rect::new(-10, -10, 500, 500));
        assert_eq!((clamped.width, clamped.height), (100, 50));
        let degenerate = crop_frame(&frame, Rect::new(80, 10, 20, 30));
        assert!(degenerate.is_empty());
    }

    #[test]
    fn preprocess_crops_normalizes_imagenet() {
        let frame = solid_frame(64, 64, 255, 255, 255);
        let batch = preprocess_crops(&[&frame], 32, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]);
        assert_eq!(batch.len(), 3 * 32 * 32);
        // 白色 255 -> (255/255 - mean) / std
        let expected_r = (1.0 - 0.485) / 0.229;
        assert!((batch[0] - expected_r).abs() < 1e-3);
    }

    #[test]
    fn degenerate_box_rules_match_python() {
        assert!(is_degenerate_box("slot_item", 0, 0, 0, 10));
        assert!(is_degenerate_box("slot_item", 0, 0, 5, 40));
        assert!(!is_degenerate_box("slot_item", 0, 0, 40, 40));
        assert!(is_degenerate_box("slot_item", 0, 0, 100, 20));
        // 非 slot_item 只检查退化
        assert!(!is_degenerate_box("btn_battle", 0, 0, 3, 100));
    }

    #[test]
    fn class_aware_nms_suppresses_same_class_only() {
        let candidates = vec![
            Candidate {
                class_id: 0,
                score: 0.9,
                cx: 100.0,
                cy: 100.0,
                w: 50.0,
                h: 50.0,
            },
            Candidate {
                class_id: 0,
                score: 0.8,
                cx: 104.0,
                cy: 100.0,
                w: 50.0,
                h: 50.0,
            },
            Candidate {
                class_id: 1,
                score: 0.7,
                cx: 100.0,
                cy: 100.0,
                w: 50.0,
                h: 50.0,
            },
        ];
        let kept = class_aware_nms(&candidates, |_| 0.45);
        assert_eq!(kept.len(), 2);
        assert_eq!(kept[0].class_id, 0);
        assert_eq!(kept[1].class_id, 1);
    }

    #[test]
    fn virtual_gallery_search_orders_by_similarity() {
        let entries = vec![
            GalleryEntry {
                index: 0,
                label: "阿哈".to_string(),
                code: "C01".to_string(),
                category: "characters".to_string(),
            },
            GalleryEntry {
                index: 1,
                label: "雪衣".to_string(),
                code: "C02".to_string(),
                category: "characters".to_string(),
            },
        ];
        let index = GalleryIndex::from_parts(
            3,
            entries,
            vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        )
        .expect("构建 gallery");
        let hits = index.search(&[0.9, 0.1, 0.0], 2, 0.0);
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].entry.code, "C01");
        assert!(hits[0].similarity > hits[1].similarity);
        // 维度不匹配时安全返回空
        assert!(index.search(&[1.0, 0.0], 2, 0.0).is_empty());
    }

    #[test]
    fn arcface_allowed_indices_follow_slot_class() {
        let meta = ArcFaceMeta {
            input_size: 192,
            mean: [0.485, 0.456, 0.406],
            std: [0.229, 0.224, 0.225],
            class_names: vec!["a".into(), "b".into(), "c".into()],
            class_display: vec!["A".into(), "B".into(), "C".into()],
            class_category: vec!["characters".into(), "items".into(), "partners".into()],
            class_roster: vec![Some("C01".into()), None, None],
            slices: [
                ("characters".to_string(), vec![0usize]),
                ("items".to_string(), vec![1]),
                ("partners".to_string(), vec![2]),
                ("all".to_string(), vec![0, 1, 2]),
                ("empty".to_string(), Vec::new()),
            ]
            .into_iter()
            .collect(),
            embedding_dim: 256,
            num_classes: 3,
            arcface_scale: 32.0,
        };
        assert_eq!(meta.allowed_indices("slot_shop"), vec![0]);
        assert_eq!(meta.allowed_indices("slot_item"), vec![1]);
        assert_eq!(meta.allowed_indices("slot_partner"), vec![2]);
        assert_eq!(meta.allowed_indices("slot_front"), vec![0]);
    }

    #[test]
    fn calibration_sigmoid_is_stable() {
        let calibration = OpenSetCalibration {
            a: 1.0,
            b: 0.5,
            c: 0.2,
            d: -1.0,
            accept_prob: 0.85,
            reject_prob: 0.4,
            reject_cos_floor: 0.38,
        };
        let prob = calibration.calibrated_prob(0.9, 0.2, 0.95);
        assert!((0.0..=1.0).contains(&prob));
        assert_eq!(calibration.decision(0.9, 0.95, 0.95), "accept");
        assert_eq!(calibration.decision(0.1, 0.1, 0.05), "reject");
    }

    #[test]
    fn ort_candidates_include_known_venv_path() {
        let candidates = default_ort_dylib_candidates();
        assert!(candidates
            .iter()
            .any(|path| path.to_string_lossy().contains("onnxruntime")));
    }
}

// ---------------------------------------------------------------------------
// 离线图像解码（离线回放 / 对拍 / `--image` 模式）
// ---------------------------------------------------------------------------

/// 离线图像解码错误。
#[derive(Debug, thiserror::Error)]
pub enum ImageDecodeError {
    /// 文件不存在
    #[error("图片文件不存在: {0}")]
    NotFound(String),
    /// 读取失败
    #[error("读取图片失败: {0}: {1}")]
    Io(String, std::io::Error),
    /// 解码失败
    #[error("解码图片失败: {0}: {1}")]
    Decode(String, image::ImageError),
}

impl ImageDecodeError {
    /// 该错误是否源于文件缺失（守护进程据此选择「无帧」而非「错误」）。
    pub fn is_not_found(&self) -> bool {
        matches!(self, ImageDecodeError::NotFound(_))
    }
}

/// 从磁盘读取 PNG/JPEG 并解码为 BGRA [`FrameBuffer`]（对齐 `cv2.imdecode` 语义）。
///
/// 与 [`crate::capture::frame_from_image_file`] 等价，额外提供更细的错误分类，
/// 供离线对拍与守护进程 `/observe image_path` 使用。
pub fn load_frame_file(path: impl AsRef<Path>) -> Result<FrameBuffer, ImageDecodeError> {
    let path = path.as_ref();
    if !path.is_file() {
        return Err(ImageDecodeError::NotFound(path.display().to_string()));
    }
    let bytes = std::fs::read(path)
        .map_err(|err| ImageDecodeError::Io(path.display().to_string(), err))?;
    let decoded = image::load_from_memory(&bytes)
        .map_err(|err| ImageDecodeError::Decode(path.display().to_string(), err))?;
    let rgba = decoded.to_rgba8();
    let (width, height) = (rgba.width(), rgba.height());
    let mut bgra = Vec::with_capacity(rgba.as_raw().len());
    for px in rgba.as_raw().chunks_exact(4) {
        bgra.extend_from_slice(&[px[2], px[1], px[0], px[3]]);
    }
    let label = path.display().to_string();
    FrameBuffer::from_bgra(width, height, bgra).ok_or_else(|| {
        ImageDecodeError::Decode(
            label,
            image::ImageError::IoError(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "BGRA 缓冲尺寸不匹配",
            )),
        )
    })
}
