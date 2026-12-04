//! Rust `ort` 推理 vs Python onnxruntime 参考输出的数值对拍（参考数据由 `tools/gen_onnx_parity_golden.py` 生成）。
use std::collections::BTreeMap; use std::path::{Path, PathBuf};
use cw_core::capture::{frame_from_image_file, FrameBuffer}; use cw_core::geometry::Rect; use cw_core::protocol::{InferRequest, VisionBackend}; use cw_core::vision::{crop_frame, ArcFaceOnnxClassifier, EmptySlotHeadOnnx, GalleryEntry, GalleryIndex, LineupRankerOnnx, OrtVisionBackend, YoloOnnxDetector, YoloOptions,}; use serde_json::{json, Value}; const TOP1_DECIDABLE_MARGIN: f32 = 1e-5;
fn repo_root() -> PathBuf { PathBuf::from(env!("CARGO_MANIFEST_DIR")).parent().expect("cw-core 应有上级目录").to_path_buf() }
fn data_path(name: &str) -> PathBuf { PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data").join(name) }
fn load_json(name: &str) -> Option<Value> {
    let path = data_path(name); if !path.is_file() { eprintln!("跳过：缺少参考数据 {}", path.display()); return None; }
    Some(serde_json::from_str(&std::fs::read_to_string(&path).expect("读取参考 JSON")).expect("解析参考 JSON")) }
fn f32_map(value: &Value) -> BTreeMap<String, f32> { value.as_object().map(|map| map.iter().filter_map(|(k, v)| v.as_f64().map(|v| (k.clone(), v as f32))).collect()).unwrap_or_default() }
fn load_image(relative: &str) -> Option<FrameBuffer> {
    let path = repo_root().join(relative); if !path.is_file() { eprintln!("跳过：缺少图像 {}", path.display()); return None; }
    Some(frame_from_image_file(&path).expect("解码图像"))
}
fn load_crop(case: &Value) -> Option<FrameBuffer> {
    let crop = &case["crop"]; if let Some(relative) = crop["image"].as_str() {
        let frame = load_image(relative)?; let b = crop["box"].as_array()?;
        let rect = Rect::new(b[0].as_i64()? as i32, b[1].as_i64()? as i32, b[2].as_i64()? as i32, b[3].as_i64()? as i32); return Some(crop_frame(&frame, rect));
    }
    let mut frame = FrameBuffer::new(100, 100); for px in frame.bgra.chunks_exact_mut(4) { px.copy_from_slice(&[128, 128, 128, 255]); }
    Some(frame)
}
fn read_bin(path: impl AsRef<Path>) -> Vec<f32> { std::fs::read(path.as_ref()).expect("读取 f32 bin").chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect() }
fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 { a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max) }
fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum(); let (na, nb) = (a.iter().map(|x| x * x).sum::<f32>().sqrt(), b.iter().map(|x| x * x).sum::<f32>().sqrt());
    if na <= 1e-12 || nb <= 1e-12 { 0.0 } else { dot / (na * nb) }
}
fn iou(a: Rect, b: Rect) -> f32 {
    let inter = ((a.right.min(b.right) - a.left.max(b.left)).max(0) * (a.bottom.min(b.bottom) - a.top.max(b.top)).max(0)) as f32; if inter <= 0.0 { return 0.0; }
    inter / ((a.width() * a.height()) as f32 + (b.width() * b.height()) as f32 - inter)
}
fn rect_of(value: &Value) -> Rect { let b = value.as_array().unwrap(); Rect::new(b[0].as_i64().unwrap() as i32, b[1].as_i64().unwrap() as i32, b[2].as_i64().unwrap() as i32, b[3].as_i64().unwrap() as i32) }
fn model_of(golden: &Value, key: &str) -> Option<PathBuf> { let path = repo_root().join(golden[key].as_str().unwrap()); if path.is_file() { Some(path) } else { eprintln!("跳过：缺少模型 {}", path.display()); None } }
#[test] fn yolo_detections_match_python_reference() {
    let Some(golden) = load_json("yolo_parity.json") else { return }; let Some(model) = model_of(&golden, "model") else { return };
    let mut class_names = BTreeMap::new(); match &golden["class_names"] {
        Value::Array(items) => items.iter().enumerate().for_each(|(i, v)| { class_names.insert(i as u32, v.as_str().unwrap().to_string()); }),
        Value::Object(map) => map.iter().for_each(|(k, v)| { class_names.insert(k.parse().unwrap(), v.as_str().unwrap().to_string()); }),
        other => panic!("class_names 结构非法: {other}"), }
    assert_eq!(class_names.len(), 15); let options = YoloOptions {
        imgsz: golden["imgsz"].as_u64().unwrap_or(800) as u32, conf_threshold: golden["conf_thresh"].as_f64().unwrap() as f32,
        iou_threshold: golden["iou_thresh"].as_f64().unwrap() as f32, class_names, class_conf: f32_map(&golden["class_conf_thresholds"]),
        class_iou: f32_map(&golden["class_iou_thresholds"]), max_detections: 0,
    }; let detector = YoloOnnxDetector::load(&model, options).expect("加载 YOLO 模型"); assert!(detector.is_static(), "best_cpu.onnx 应为静态输入模型"); let mut total_refs = 0usize;
    for image in golden["images"].as_array().unwrap() {
        let path = image["path"].as_str().unwrap(); let Some(frame) = load_image(path) else { return };
        assert_eq!((frame.width, frame.height), (image["width"].as_u64().unwrap() as u32, image["height"].as_u64().unwrap() as u32));
        let detections = detector.detect(&frame, &InferRequest::default()).expect("Rust YOLO 推理"); let reference = image["detections"].as_array().unwrap();
        assert_eq!(detections.len(), reference.len(), "检测数量不一致"); let mut used = vec![false; detections.len()]; for reference_box in reference {
            let (class_id, label) = (reference_box["class_id"].as_u64().unwrap() as u32, reference_box["label"].as_str().unwrap());
            let expected = rect_of(&reference_box["box"]); let confidence = reference_box["confidence"].as_f64().unwrap() as f32;
            let mut best: Option<(usize, f32)> = None; for (index, detection) in detections.iter().enumerate() {
                if used[index] || detection.class_id != class_id { continue; }
                let score = iou(detection.bbox, expected); if best.map(|(_, value)| score > value).unwrap_or(true) { best = Some((index, score)); }
            }
            let (index, score) = best.unwrap_or_else(|| panic!("参考框 {label} {expected:?} 在 Rust 结果中没有同类匹配")); used[index] = true;
            assert!(score >= 0.99, "框 {label} IoU={score:.4} < 0.99"); assert!((detections[index].confidence - confidence).abs() < 5e-3, "框 {label} 置信度偏差过大"); total_refs += 1;
        }
    }
    assert!(total_refs > 0, "参考数据为空"); let frame = load_image(golden["images"][0]["path"].as_str().unwrap()).unwrap(); let mut timings = Vec::new(); for _ in 0..5 {
        let started = std::time::Instant::now(); detector.detect(&frame, &InferRequest::default()).expect("Rust YOLO 推理");
        timings.push(started.elapsed().as_secs_f64() * 1000.0);
    }
    timings.sort_by(|a, b| a.partial_cmp(b).unwrap()); assert!(timings[0] < 2000.0, "单帧推理耗时异常: {:.1}ms", timings[0]);
}
#[test] fn lineup_ranker_scores_match_python_reference() {
    let Some(golden) = load_json("lineup_ranker_parity.json") else { return }; let Some(model) = model_of(&golden, "model") else { return };
    let feature_dim = golden["feature_dim"].as_u64().unwrap_or(40) as usize; let ranker = LineupRankerOnnx::load(&model, Some(feature_dim)).expect("加载阵容排序模型");
    assert_eq!(ranker.feature_dim(), feature_dim);
    let read = |case: &Value| -> Vec<f32> { case["features"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect() };
    for case in golden["cases"].as_array().unwrap() {
        let features = read(case); assert_eq!(features.len(), feature_dim); let scores = ranker.predict(&features).expect("阵容排序推理"); assert_eq!(scores.len(), 1);
        let diff = (scores[0] - case["score"].as_f64().unwrap() as f32).abs(); assert!(diff < 1e-4, "score 对拍失败: rust={} diff={diff}", scores[0]);
    }
    let mut batched = Vec::new(); for _ in 0..4 { batched.extend_from_slice(&read(&golden["cases"][0])); }
    let scores = ranker.predict(&batched).expect("批量推理"); assert_eq!(scores.len(), 4);
    assert!(scores.iter().all(|score| (score - scores[0]).abs() < 1e-6)); assert!(ranker.predict(&[0.0; 7]).is_err(), "非法维度必须报错而不是 panic");
}
#[test] fn arcface_preprocess_logits_and_embedding_match_python() {
    let Some(golden) = load_json("arcface_parity.json") else { return }; let arc = &golden["arcface"];
    let (Some(model), Some(meta)) = (model_of(arc, "model"), model_of(arc, "meta")) else { return };
    let classifier = ArcFaceOnnxClassifier::load(&model, &meta).expect("加载 ArcFace"); assert_eq!((classifier.meta().num_classes, classifier.meta().embedding_dim), (180, 256));
    let (mut max_tensor_diff, mut max_logit_diff, mut min_cosine, mut checked_count) = (0.0f32, 0.0f32, 1.0f32, 0usize);
    let slot_class = arc["slot_class"].as_str().unwrap_or("slot_bench"); let allowed = classifier.meta().allowed_indices(slot_class);
    assert!(!allowed.is_empty()); for case in arc["cases"].as_array().unwrap() {
        let Some(crop) = load_crop(case) else { return }; let tensor = classifier.preprocess_batch(&[&crop]);
        let expected_tensor = read_bin(data_path(case["tensor_bin"].as_str().unwrap())); assert_eq!(tensor.len(), expected_tensor.len());
        max_tensor_diff = max_tensor_diff.max(max_abs_diff(&tensor, &expected_tensor)); let (logits, embedding) = classifier.forward(&[&crop]).expect("ArcFace 前向");
        let expected_logits: Vec<f32> = case["logits"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
        assert_eq!(logits.len(), expected_logits.len()); max_logit_diff = max_logit_diff.max(max_abs_diff(&logits, &expected_logits));
        let expected_embedding: Vec<f32> = case["embedding"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
        assert_eq!(embedding.len(), expected_embedding.len()); min_cosine = min_cosine.min(cosine(&embedding, &expected_embedding));
        let mut masked: Vec<(usize, f32)> = allowed.iter().map(|index| (*index, expected_logits[*index])).collect(); masked.sort_by(|a, b| b.1.total_cmp(&a.1));
        let python_margin = masked[0].1 - masked[1].1; let rust_top1 = allowed.iter().copied().max_by(|a, b| logits[*a].total_cmp(&logits[*b])).unwrap();
        if python_margin > TOP1_DECIDABLE_MARGIN {
            checked_count += 1; assert_eq!(rust_top1, masked[0].0, "margin={python_margin:.6} 时掩码 Top-1 不一致");
            assert_eq!(classifier.meta().class_names[rust_top1], case["top1_code"].as_str().unwrap());
        }
    }
    assert!(max_tensor_diff < 2e-2, "预处理误差过大: {max_tensor_diff}"); assert!(max_logit_diff < 1e-1, "logits 误差过大: {max_logit_diff}");
    assert!(min_cosine > 0.999, "embedding 余弦过低: {min_cosine}"); assert!(checked_count > 0, "掩码 Top-1 校验执行了 0 次（margin 门限设置过高？）");
}
#[test] fn empty_slot_head_matches_python_reference() {
    let Some(golden) = load_json("arcface_parity.json") else { return }; let empty = &golden["empty_head"];
    let Some(model) = model_of(empty, "model") else { return }; let meta_path = repo_root().join(empty["meta"].as_str().unwrap());
    let head = EmptySlotHeadOnnx::load(&model, Some(meta_path.as_path())).expect("加载空槽头"); let (mut max_diff, mut tensor_diff) = (0.0f32, 0.0f32);
    for case in empty["cases"].as_array().unwrap() {
        let Some(crop) = load_crop(case) else { return }; let tensor = head.preprocess_batch(&[&crop]);
        let expected_tensor = read_bin(data_path(case["tensor_bin"].as_str().unwrap())); assert_eq!(tensor.len(), expected_tensor.len());
        tensor_diff = tensor_diff.max(max_abs_diff(&tensor, &expected_tensor)); let probs = head.predict(&[&crop]).expect("空槽头推理");
        assert_eq!(probs.len(), 1); let expected = case["empty_prob"].as_f64().unwrap() as f32;
        max_diff = max_diff.max((probs[0] - expected).abs()); assert_eq!(probs[0] >= head.threshold(), case["is_empty"].as_bool().unwrap(), "空槽判定不一致");
    }
    assert!(tensor_diff < 2e-2, "空槽预处理误差过大: {tensor_diff}"); assert!(max_diff < 1e-2, "P(empty) 误差过大: {max_diff}");
}
#[test] fn ort_vision_backend_plugs_into_detection_pipeline() {
    let model = repo_root().join("YOLO/runs/my_model/weights/best_cpu.onnx"); if !model.is_file() { eprintln!("跳过：缺少 YOLO 模型"); return; }
    let mut backend = OrtVisionBackend::with_defaults(&model).expect("加载推理后端"); let Some(frame) = load_image("autochess/captures/bad_cases/special_unknown_20261203_161557.png") else { return }; backend.warmup(&frame).expect("预热");
    assert!(backend.is_ready()); assert_eq!((backend.name(), backend.class_names().len()), ("ort-yolo", 15));
    let detections = backend.infer(&frame, &InferRequest::default()).expect("推理"); assert!(!detections.is_empty(), "真实截图应至少检出战斗按钮/槽位");
    let (buttons, slots) = (detections.iter().filter(|d| d.label.starts_with("btn_")).count(), detections.iter().filter(|d| d.label.starts_with("slot_")).count());
    assert!(buttons >= 1 && slots >= 1);
    let request = InferRequest { classes: vec!["slot_front".to_string(), "slot_bench".to_string()], max_detections: Some(2), ..InferRequest::default() };
    let filtered = backend.infer(&frame, &request).expect("过滤推理"); assert!(filtered.len() <= 2);
    assert!(filtered.iter().all(|d| d.label == "slot_front" || d.label == "slot_bench"));
}
#[test] fn gallery_index_supports_f32_cosine_topk_and_flat_layout() {
    let entry = |index, label: &str, code: &str, category: &str| GalleryEntry { index, label: label.to_string(), code: code.to_string(), category: category.to_string(), }; let entries = vec![entry(0, "星神★阿哈", "C01", "characters"), entry(1, "银狼", "C02", "characters"), entry(2, "胜利之旗", "eq_flag", "items")];
    let dim = 8usize; let mut vectors = vec![0f32; 3 * dim]; for (row, slot) in vectors.chunks_exact_mut(dim).enumerate() { slot[row] = 1.0; }
    let index = GalleryIndex::from_parts(dim, entries.clone(), vectors).expect("构建 gallery"); assert_eq!((index.len(), index.dim()), (3, dim));
    let hits = index.search(&[0.7, 0.6, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0], 2, 0.0); assert_eq!(hits.len(), 2);
    assert!(hits[0].similarity >= hits[1].similarity); assert!(GalleryIndex::hits_to_value(&hits)[0]["similarity"].is_number());
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/test-tmp").join(format!("gallery-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("创建测试临时目录"); let meta = json!({ "schema_version": "1.0", "dim": dim, "count": entries.len(), "dtype": "f32", "entries": entries.iter().map(|e| json!({ "index": e.index, "label": e.label, "code": e.code, "category": e.category })).collect::<Vec<_>>() });
    std::fs::write(dir.join("gallery_meta.json"), meta.to_string()).unwrap(); let mut bytes = Vec::new();
    for value in [1.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0] { bytes.extend_from_slice(&value.to_le_bytes()); }
    std::fs::write(dir.join("gallery_vecs.bin"), &bytes).unwrap(); let loaded = GalleryIndex::load_dir(&dir).expect("加载 gallery 目录");
    assert_eq!(loaded.len(), 3); let hits = loaded.search(&[0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 1, 0.0);
    assert_eq!(hits[0].entry.code, "C02"); std::fs::write(dir.join("gallery_vecs.bin"), [0u8; 8]).unwrap();
    assert!(GalleryIndex::load_dir(&dir).is_err(), "损坏文件必须报错而不是 panic"); let _ = std::fs::remove_dir_all(&dir);
}
#[test] fn gallery_index_loads_exported_f32_fixture() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/gallery_f32");
    if !dir.join("gallery_meta.json").is_file() { eprintln!("跳过：缺少 gallery 导出样本"); return; }
    let index = GalleryIndex::load_dir(&dir).expect("载入导出的 gallery"); assert_eq!((index.dim(), index.len()), (256, 24));
    let categories: std::collections::BTreeSet<&str> = index.entries().iter().map(|e| e.category.as_str()).collect();
    assert!(categories.contains("characters") && categories.contains("items")); let bytes = std::fs::read(dir.join("gallery_vecs.bin")).unwrap();
    let row: Vec<f32> = bytes.chunks_exact(4).take(index.dim()).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    assert!(GalleryIndex::hits_to_value(&index.search(&[0.0; 256], 1, -1.0)).is_array()); let hits = index.search(&row, 1, -1.0);
    assert_eq!((hits.len(), hits[0].entry.label.as_str()), (1, index.entries()[0].label.as_str())); assert!((hits[0].similarity - 1.0).abs() < 1e-4);
}
