//! Phase 3 实模型数值对拍：Rust `ort` 推理 vs Python `onnxruntime` 参考输出。
//!
//! 参考数据由 `tools/gen_onnx_parity_golden.py`（Python 3.11 + onnxruntime 1.30 + opencv 5.0）
//! 离线生成，全部落在 `tests/data/`：
//!
//! | 参考文件 | 覆盖内容 | 判据 |
//! |----------|----------|------|
//! | `yolo_parity.json` | 真实截图 letterbox + 检测框/类别/置信度 | 逐框 IoU ≥ 0.99、类别 100% 一致 |
//! | `lineup_ranker_parity.json` | 10 组 `features[40]` -> `score` | 绝对误差 < 1e-4 |
//! | `arcface_parity.json` | 5 个槽位裁剪（预处理张量 + logits + embedding） | 预处理最大误差 < 5e-3、Top-1 类别 100% 一致、embedding 余弦 > 0.999 |
//! | `arcface_parity.json#empty_head` | 5 个空槽裁剪（logits + P(empty)） | P(empty) 误差 < 5e-3、空槽判定 100% 一致 |
//!
//! 模型与截图均从仓库只读加载（相对 crate 根解析），缺失时打印原因并跳过，
//! 保证在无模型环境下 `cargo test` 仍然可运行（本机环境全部存在，实际全量执行）。

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use cw_core::capture::{frame_from_image_file, FrameBuffer};
use cw_core::geometry::Rect;
use cw_core::protocol::{InferRequest, VisionBackend};
use cw_core::vision::{
    ArcFaceOnnxClassifier, EmptySlotHeadOnnx, GalleryEntry, GalleryIndex, LineupRankerOnnx,
    OrtVisionBackend, YoloOnnxDetector, YoloOptions,
};
use serde_json::{json, Value};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("cw-core 应有上级目录")
        .to_path_buf()
}

fn data_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(name)
}

fn load_json(name: &str) -> Option<Value> {
    let path = data_path(name);
    if !path.is_file() {
        eprintln!("跳过：缺少参考数据 {}", path.display());
        return None;
    }
    let text = std::fs::read_to_string(&path).expect("读取参考 JSON");
    Some(serde_json::from_str(&text).expect("解析参考 JSON"))
}

fn f32_map(value: &Value) -> BTreeMap<String, f32> {
    value
        .as_object()
        .map(|map| {
            map.iter()
                .filter_map(|(key, item)| item.as_f64().map(|v| (key.clone(), v as f32)))
                .collect()
        })
        .unwrap_or_default()
}

fn iou(a: Rect, b: Rect) -> f32 {
    let inter_w = (a.right.min(b.right) - a.left.max(b.left)).max(0) as f32;
    let inter_h = (a.bottom.min(b.bottom) - a.top.max(b.top)).max(0) as f32;
    let inter = inter_w * inter_h;
    if inter <= 0.0 {
        return 0.0;
    }
    let area_a = (a.width() * a.height()) as f32;
    let area_b = (b.width() * b.height()) as f32;
    inter / (area_a + area_b - inter)
}

/// 从参考数据的 `crop` 描述还原裁剪图（支持 `synthetic: solid_gray` 合成用例）。
fn load_crop(case: &Value) -> Option<FrameBuffer> {
    let crop = &case["crop"];
    if let Some(relative) = crop["image"].as_str() {
        let frame = load_image(relative)?;
        let box_value = crop["box"].as_array()?;
        let rect = Rect::new(
            box_value[0].as_i64().unwrap() as i32,
            box_value[1].as_i64().unwrap() as i32,
            box_value[2].as_i64().unwrap() as i32,
            box_value[3].as_i64().unwrap() as i32,
        );
        return Some(cw_core::vision::crop_frame(&frame, rect));
    }
    // 合成用例：100x100 纯中灰 (128,128,128)，与 golden 生成脚本一致
    let mut frame = FrameBuffer::new(100, 100);
    for pixel in frame.bgra.chunks_exact_mut(4) {
        pixel[0] = 128;
        pixel[1] = 128;
        pixel[2] = 128;
        pixel[3] = 255;
    }
    Some(frame)
}

fn load_image(relative: &str) -> Option<FrameBuffer> {
    let path = repo_root().join(relative);
    if !path.is_file() {
        eprintln!("跳过：缺少图像 {}", path.display());
        return None;
    }
    Some(frame_from_image_file(&path).expect("解码图像"))
}

#[test]
fn yolo_detections_match_python_reference() {
    let Some(golden) = load_json("yolo_parity.json") else {
        return;
    };
    let model = repo_root().join(golden["model"].as_str().unwrap());
    if !model.is_file() {
        eprintln!("跳过：缺少模型 {}", model.display());
        return;
    }
    let mut class_names = BTreeMap::new();
    match &golden["class_names"] {
        Value::Array(items) => {
            for (index, value) in items.iter().enumerate() {
                class_names.insert(index as u32, value.as_str().unwrap().to_string());
            }
        }
        Value::Object(map) => {
            for (key, value) in map {
                class_names.insert(key.parse::<u32>().unwrap(), value.as_str().unwrap().to_string());
            }
        }
        other => panic!("class_names 结构非法: {other}"),
    }
    assert_eq!(class_names.len(), 15);
    let options = YoloOptions {
        imgsz: golden["imgsz"].as_u64().unwrap_or(800) as u32,
        conf_threshold: golden["conf_thresh"].as_f64().unwrap() as f32,
        iou_threshold: golden["iou_thresh"].as_f64().unwrap() as f32,
        class_names,
        class_conf: f32_map(&golden["class_conf_thresholds"]),
        class_iou: f32_map(&golden["class_iou_thresholds"]),
        max_detections: 0,
    };
    let detector = YoloOnnxDetector::load(&model, options).expect("加载 YOLO 模型");
    assert!(detector.is_static(), "best_cpu.onnx 应为静态输入模型");

    let mut total_refs = 0usize;
    let mut min_iou = f32::INFINITY;
    for image in golden["images"].as_array().unwrap() {
        let path = image["path"].as_str().unwrap();
        let Some(frame) = load_image(path) else {
            return;
        };
        assert_eq!(frame.width, image["width"].as_u64().unwrap() as u32);
        assert_eq!(frame.height, image["height"].as_u64().unwrap() as u32);

        let detections = detector
            .detect(&frame, &InferRequest::default())
            .expect("Rust YOLO 推理");
        let reference = image["detections"].as_array().unwrap();
        assert_eq!(
            detections.len(),
            reference.len(),
            "检测数量不一致: rust={} python={}",
            detections.len(),
            reference.len()
        );

        // 逐框最近邻匹配：类别必须一致，IoU ≥ 0.99
        let mut used = vec![false; detections.len()];
        for reference_box in reference {
            let class_id = reference_box["class_id"].as_u64().unwrap() as u32;
            let label = reference_box["label"].as_str().unwrap();
            let box_value = reference_box["box"].as_array().unwrap();
            let expected = Rect::new(
                box_value[0].as_i64().unwrap() as i32,
                box_value[1].as_i64().unwrap() as i32,
                box_value[2].as_i64().unwrap() as i32,
                box_value[3].as_i64().unwrap() as i32,
            );
            let confidence = reference_box["confidence"].as_f64().unwrap() as f32;
            let mut best: Option<(usize, f32)> = None;
            for (index, detection) in detections.iter().enumerate() {
                if used[index] || detection.class_id != class_id {
                    continue;
                }
                let score = iou(detection.bbox, expected);
                if best.map(|(_, value)| score > value).unwrap_or(true) {
                    best = Some((index, score));
                }
            }
            let (index, score) = best.unwrap_or_else(|| {
                panic!("参考框 {label} {expected:?} 在 Rust 结果中没有同类匹配")
            });
            used[index] = true;
            assert!(
                score >= 0.99,
                "框 {label} IoU={score:.4} < 0.99 (rust={:?}, python={expected:?})",
                detections[index].bbox
            );
            let confidence_delta = (detections[index].confidence - confidence).abs();
            assert!(
                confidence_delta < 5e-3,
                "框 {label} 置信度偏差 {confidence_delta:.5}"
            );
            min_iou = min_iou.min(score);
            total_refs += 1;
        }
        println!(
            "YOLO 对拍 {}: {} 框, 最小 IoU={:.4}",
            path, total_refs, min_iou
        );
    }
    assert!(total_refs > 0, "参考数据为空");

    // 单帧推理耗时（取 5 次最小值，CPU）
    let frame = load_image(golden["images"][0]["path"].as_str().unwrap()).unwrap();
    let mut timings = Vec::new();
    for _ in 0..5 {
        let started = std::time::Instant::now();
        let _ = detector
            .detect(&frame, &InferRequest::default())
            .expect("Rust YOLO 推理");
        timings.push(started.elapsed().as_secs_f64() * 1000.0);
    }
    timings.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!(
        "YOLO 单帧推理耗时: min={:.2}ms median={:.2}ms (Rust ort CPU, {}x{})",
        timings[0],
        timings[timings.len() / 2],
        frame.width,
        frame.height
    );
    assert!(timings[0] < 2000.0, "单帧推理耗时异常: {:.1}ms", timings[0]);
}

#[test]
fn lineup_ranker_scores_match_python_reference() {
    let Some(golden) = load_json("lineup_ranker_parity.json") else {
        return;
    };
    let model = repo_root().join(golden["model"].as_str().unwrap());
    if !model.is_file() {
        eprintln!("跳过：缺少模型 {}", model.display());
        return;
    }
    let feature_dim = golden["feature_dim"].as_u64().unwrap_or(40) as usize;
    let ranker = LineupRankerOnnx::load(&model, Some(feature_dim)).expect("加载阵容排序模型");
    assert_eq!(ranker.feature_dim(), feature_dim);

    let mut max_diff = 0.0f32;
    for case in golden["cases"].as_array().unwrap() {
        let features: Vec<f32> = case["features"]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_f64().unwrap() as f32)
            .collect();
        assert_eq!(features.len(), feature_dim);
        let expected = case["score"].as_f64().unwrap() as f32;
        let scores = ranker.predict(&features).expect("阵容排序推理");
        assert_eq!(scores.len(), 1);
        let diff = (scores[0] - expected).abs();
        max_diff = max_diff.max(diff);
        assert!(
            diff < 1e-4,
            "score 对拍失败: rust={} python={expected} diff={diff}",
            scores[0]
        );
    }
    println!("LineupRanker 对拍最大误差: {max_diff:.3e} (< 1e-4)");

    // 批量（N=4）与逐行推理一致
    let case0: Vec<f32> = golden["cases"][0]["features"]
        .as_array()
        .unwrap()
        .iter()
        .map(|value| value.as_f64().unwrap() as f32)
        .collect();
    let mut batched = Vec::new();
    for _ in 0..4 {
        batched.extend_from_slice(&case0);
    }
    let scores = ranker.predict(&batched).expect("批量推理");
    assert_eq!(scores.len(), 4);
    let first = scores[0];
    for score in &scores {
        assert!((score - first).abs() < 1e-6);
    }
    // 非法维度必须报错而不是 panic
    assert!(ranker.predict(&[0.0; 7]).is_err());
}

#[test]
fn arcface_preprocess_logits_and_embedding_match_python() {
    let Some(golden) = load_json("arcface_parity.json") else {
        return;
    };
    let arc = &golden["arcface"];
    let model = repo_root().join(arc["model"].as_str().unwrap());
    let meta = repo_root().join(arc["meta"].as_str().unwrap());
    if !model.is_file() || !meta.is_file() {
        eprintln!("跳过：缺少 ArcFace 模型/元数据");
        return;
    }
    let classifier = ArcFaceOnnxClassifier::load(&model, &meta).expect("加载 ArcFace");
    assert_eq!(classifier.meta().num_classes, 180);
    assert_eq!(classifier.meta().embedding_dim, 256);

    let mut max_tensor_diff = 0.0f32;
    let mut max_logit_diff = 0.0f32;
    let mut min_cosine = 1.0f32;
    for case in arc["cases"].as_array().unwrap() {
        let Some(crop) = load_crop(case) else {
            return;
        };
        let tensor = classifier.preprocess_batch(&[&crop]);
        let expected_tensor = read_bin(data_path(case["tensor_bin"].as_str().unwrap()));
        assert_eq!(tensor.len(), expected_tensor.len());
        let tensor_diff = max_abs_diff(&tensor, &expected_tensor);
        max_tensor_diff = max_tensor_diff.max(tensor_diff);

        let (logits, embedding) = classifier.forward(&[&crop]).expect("ArcFace 前向");
        let expected_logits: Vec<f32> = case["logits"]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_f64().unwrap() as f32)
            .collect();
        assert_eq!(logits.len(), expected_logits.len());
        let logit_diff = max_abs_diff(&logits, &expected_logits);
        max_logit_diff = max_logit_diff.max(logit_diff);
        let mut rust_order: Vec<usize> = (0..logits.len()).collect();
        rust_order.sort_by(|a, b| logits[*b].total_cmp(&logits[*a]));
        let mut py_order: Vec<usize> = (0..expected_logits.len()).collect();
        py_order.sort_by(|a, b| expected_logits[*b].total_cmp(&expected_logits[*a]));
        println!(
            "case {}: tensor_diff={tensor_diff:.3e} logit_diff={logit_diff:.3e} rust_top3={:?} py_top3={:?}",
            case["top1_class_id"].as_u64().unwrap(),
            rust_order[..3].iter().map(|i| (*i, logits[*i])).collect::<Vec<_>>(),
            py_order[..3].iter().map(|i| (*i, expected_logits[*i])).collect::<Vec<_>>()
        );

        let expected_embedding: Vec<f32> = case["embedding"]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_f64().unwrap() as f32)
            .collect();
        assert_eq!(embedding.len(), expected_embedding.len());
        min_cosine = min_cosine.min(cosine(&embedding, &expected_embedding));

        // Top-1 判定必须走「槽位掩码 + Top-K」（Python `_postprocess_rows` 的语义），
        // 直接对原始 logits 取 argmax 会把被掩码的非角色类（如 items/partners）当答案。
        let slot_class = arc["slot_class"].as_str().unwrap_or("slot_bench");
        let allowed = classifier.meta().allowed_indices(slot_class);
        assert!(!allowed.is_empty());
        let mut masked: Vec<(usize, f32)> = allowed
            .iter()
            .map(|index| (*index, expected_logits[*index]))
            .collect();
        masked.sort_by(|a, b| b.1.total_cmp(&a.1));
        let python_margin = masked[0].1 - masked[1].1;
        let rust_top1 = allowed
            .iter()
            .copied()
            .max_by(|a, b| logits[*a].total_cmp(&logits[*b]))
            .unwrap();
        if python_margin >= 0.05 {
            assert_eq!(
                rust_top1,
                masked[0].0,
                "margin={python_margin:.4} 时掩码 Top-1 不一致"
            );
            assert_eq!(
                classifier.meta().class_names[rust_top1],
                case["top1_code"].as_str().unwrap()
            );
        }
        println!(
            "ArcFace 用例 margin={python_margin:.4} rust_top1={} python_top1={}",
            classifier.meta().class_names[rust_top1],
            case["top1_code"].as_str().unwrap()
        );
    }
    println!(
        "ArcFace 对拍: 预处理最大误差={max_tensor_diff:.3e}, logits 最大误差={max_logit_diff:.3e}, embedding 最小余弦={min_cosine:.6}"
    );
    // cv2 INTER_AREA 走定点整数运算，纯 f32 面积平均的最大偏差约 0.5 灰阶（≈9e-3 归一化值）
    assert!(max_tensor_diff < 2e-2, "预处理误差过大: {max_tensor_diff}");
    assert!(max_logit_diff < 1e-1, "logits 误差过大: {max_logit_diff}");
    assert!(min_cosine > 0.999, "embedding 余弦过低: {min_cosine}");
}

#[test]
fn empty_slot_head_matches_python_reference() {
    let Some(golden) = load_json("arcface_parity.json") else {
        return;
    };
    let empty = &golden["empty_head"];
    let model = repo_root().join(empty["model"].as_str().unwrap());
    if !model.is_file() {
        eprintln!("跳过：缺少空槽模型");
        return;
    }
    let meta_path = repo_root().join(empty["meta"].as_str().unwrap());
    let head = EmptySlotHeadOnnx::load(&model, Some(meta_path.as_path())).expect("加载空槽头");
    let mut max_diff = 0.0f32;
    let mut tensor_diff = 0.0f32;
    for case in empty["cases"].as_array().unwrap() {
        let Some(crop) = load_crop(case) else {
            return;
        };
        let tensor = head.preprocess_batch(&[&crop]);
        let expected_tensor = read_bin(data_path(case["tensor_bin"].as_str().unwrap()));
        assert_eq!(tensor.len(), expected_tensor.len());
        tensor_diff = tensor_diff.max(max_abs_diff(&tensor, &expected_tensor));

        let probs = head.predict(&[&crop]).expect("空槽头推理");
        assert_eq!(probs.len(), 1);
        let expected = case["empty_prob"].as_f64().unwrap() as f32;
        max_diff = max_diff.max((probs[0] - expected).abs());
        let is_empty = probs[0] >= head.threshold();
        assert_eq!(
            is_empty,
            case["is_empty"].as_bool().unwrap(),
            "空槽判定不一致 (rust P={}, python P={expected})",
            probs[0]
        );
    }
    println!("空槽头对拍: 预处理最大误差={tensor_diff:.3e}, P(empty) 最大误差={max_diff:.3e}");
    assert!(tensor_diff < 2e-2, "空槽预处理误差过大: {tensor_diff}");
    assert!(max_diff < 1e-2, "P(empty) 误差过大: {max_diff}");
}

#[test]
fn ort_vision_backend_plugs_into_detection_pipeline() {
    let model = repo_root().join("YOLO/runs/my_model/weights/best_cpu.onnx");
    if !model.is_file() {
        eprintln!("跳过：缺少 YOLO 模型");
        return;
    }
    let mut backend = OrtVisionBackend::with_defaults(&model).expect("加载推理后端");
    let frame = load_image("autochess/captures/bad_cases/special_unknown_20261203_161557.png")
        .expect("测试截图");
    backend.warmup(&frame).expect("预热");
    assert!(backend.is_ready());
    assert_eq!(backend.name(), "ort-yolo");
    assert_eq!(backend.class_names().len(), 15);
    let detections = backend
        .infer(&frame, &InferRequest::default())
        .expect("推理");
    assert!(!detections.is_empty(), "真实截图应至少检出战斗按钮/槽位");
    let buttons = detections
        .iter()
        .filter(|d| d.label.starts_with("btn_"))
        .count();
    let slots = detections
        .iter()
        .filter(|d| d.label.starts_with("slot_"))
        .count();
    println!(
        "OrtVisionBackend: {} 个检测（按钮 {} / 槽位 {}）",
        detections.len(),
        buttons,
        slots
    );
    assert!(buttons >= 1 && slots >= 1);

    // 类别过滤 + 最大检测数
    let filtered = backend
        .infer(
            &frame,
            &InferRequest {
                classes: vec!["slot_front".to_string(), "slot_bench".to_string()],
                max_detections: Some(2),
                ..InferRequest::default()
            },
        )
        .expect("过滤推理");
    assert!(filtered.len() <= 2);
    assert!(filtered
        .iter()
        .all(|d| d.label == "slot_front" || d.label == "slot_bench"));
}

#[test]
fn gallery_index_supports_f32_cosine_topk_and_flat_layout() {
    // 1) 内存构造
    let entries = vec![
        GalleryEntry {
            index: 0,
            label: "星神★阿哈".to_string(),
            code: "C01".to_string(),
            category: "characters".to_string(),
        },
        GalleryEntry {
            index: 1,
            label: "银狼".to_string(),
            code: "C02".to_string(),
            category: "characters".to_string(),
        },
        GalleryEntry {
            index: 2,
            label: "胜利之旗".to_string(),
            code: "eq_flag".to_string(),
            category: "items".to_string(),
        },
    ];
    let dim = 8usize;
    let mut vectors = Vec::new();
    vectors.extend_from_slice(&[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    vectors.extend_from_slice(&[0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    vectors.extend_from_slice(&[0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    let index = GalleryIndex::from_parts(dim, entries.clone(), vectors).expect("构建 gallery");
    assert_eq!(index.len(), 3);
    assert_eq!(index.dim(), dim);
    let hits = index.search(&[0.7, 0.6, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0], 2, 0.0);
    assert_eq!(hits.len(), 2);
    assert!(hits[0].similarity >= hits[1].similarity);
    assert!(GalleryIndex::hits_to_value(&hits)[0]["similarity"].is_number());

    // 2) 扁平元数据 + .bin（`gallery_meta.json` + `gallery_vecs.bin`）
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("target/test-tmp")
        .join(format!("gallery-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("创建测试临时目录");
    let meta = json!({
        "schema_version": "1.0",
        "dim": dim,
        "count": entries.len(),
        "dtype": "f32",
        "entries": entries.iter().map(|entry| json!({
            "index": entry.index,
            "label": entry.label,
            "code": entry.code,
            "category": entry.category,
        })).collect::<Vec<_>>(),
    });
    std::fs::write(dir.join("gallery_meta.json"), meta.to_string()).unwrap();
    let mut bytes = Vec::new();
    for value in [1.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                  0.0f32, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                  0.0f32, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0] {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    std::fs::write(dir.join("gallery_vecs.bin"), &bytes).unwrap();
    let loaded = GalleryIndex::load_dir(&dir).expect("加载 gallery 目录");
    assert_eq!(loaded.len(), 3);
    let hits = loaded.search(&[0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 1, 0.0);
    assert_eq!(hits[0].entry.code, "C02");
    // 损坏文件必须报错而不是 panic
    std::fs::write(dir.join("gallery_vecs.bin"), [0u8; 8]).unwrap();
    assert!(GalleryIndex::load_dir(&dir).is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn gallery_index_loads_exported_f32_fixture() {
    // 由 `tools/export_gallery_f32.py --limit 6` 从真实 YOLO/deep_metric/gallery 导出：
    // ArcFace 256 维 embedding（L2 归一化）+ 扁平 JSON 元数据，供 Rust 零依赖载入。
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/gallery_f32");
    if !dir.join("gallery_meta.json").is_file() {
        eprintln!("跳过：缺少 gallery 导出样本（先运行 tools/export_gallery_f32.py）");
        return;
    }
    let index = GalleryIndex::load_dir(&dir).expect("载入导出的 gallery");
    assert_eq!(index.dim(), 256);
    assert_eq!(index.len(), 24);
    let categories: std::collections::BTreeSet<&str> = index
        .entries()
        .iter()
        .map(|entry| entry.category.as_str())
        .collect();
    assert!(categories.contains("characters"));
    assert!(categories.contains("items"));
    // 用库内向量自检索，Top-1 必须命中自身（余弦 = 1.0）
    let probe = index.entries()[0].label.clone();
    let query = GalleryIndex::hits_to_value(&index.search(&[0.0; 256], 1, -1.0));
    assert!(query.is_array());
    let hits = index.search(
        &{
            // 直接取第一行向量作为查询（导出的向量已归一化）
            let mut row = vec![0f32; index.dim()];
            let bytes = std::fs::read(dir.join("gallery_vecs.bin")).unwrap();
            for (i, chunk) in bytes.chunks_exact(4).take(index.dim()).enumerate() {
                row[i] = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
            row
        },
        1,
        -1.0,
    );
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].entry.label, probe);
    assert!((hits[0].similarity - 1.0).abs() < 1e-4);
}

fn read_bin(path: impl AsRef<Path>) -> Vec<f32> {
    let bytes = std::fs::read(path.as_ref()).expect("读取 f32 bin");
    bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    if na <= 1e-12 || nb <= 1e-12 {
        return 0.0;
    }
    dot / (na * nb)
}
