//! Python <-> Rust 几何对拍测试（金标准向量由 tools/gen_geometry_vectors.py 生成）
//!
//! 数据来源：
//! * autochess/core/infra/geometry.py（get_content_viewport / get_anchor_pos /
//!   normalized_box_to_pixels / WindowGeometry / CoordinateTransformer._to_screen /
//!   capture_to_client）
//! * autochess/core/agent_bridge/protocol.py（round_box / round_center）
//! * autochess/core/perception/_recognizer/yolo_runtime.py::_box_iou_xyxy（逐行复刻）
//!
//! 断言口径：**误差 0 像素 / 0.0 浮点差**。任何一条不满足即视为坐标契约破坏，
//! 因为 1px 漂移会在 1080p 网格点击上放大成点错格子。

use std::collections::HashMap;

use serde_json::Value;

use cw_core::geometry::{
    box_center, box_iou, compute_content_rect, get_anchor_pos, normalized_box_to_pixels, Point,
    Rect, WindowGeometry,
};
use cw_core::protocol::{round_box, round_center};

fn vectors() -> Value {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("data")
        .join("geometry_vectors.json");
    let raw = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("无法读取金标准向量 {}: {e}", path.display()));
    serde_json::from_str(&raw).expect("金标准向量 JSON 解析失败")
}

fn i32_at(v: &Value, key: &str) -> i32 {
    v[key].as_i64().unwrap_or_else(|| panic!("字段 {key} 非整数: {v}")) as i32
}

fn f64_at(v: &Value, key: &str) -> f64 {
    v[key].as_f64().unwrap_or_else(|| panic!("字段 {key} 非浮点: {v}"))
}

fn rect_from_array(v: &Value) -> Rect {
    let arr = v.as_array().expect("矩形应为数组");
    Rect::new(
        arr[0].as_i64().unwrap() as i32,
        arr[1].as_i64().unwrap() as i32,
        arr[2].as_i64().unwrap() as i32,
        arr[3].as_i64().unwrap() as i32,
    )
}

fn f64_array(v: &Value) -> Vec<f64> {
    v.as_array()
        .expect("应为浮点数组")
        .iter()
        .map(|x| x.as_f64().expect("元素应为浮点"))
        .collect()
}

fn geometry_table(doc: &Value) -> HashMap<isize, WindowGeometry> {
    let mut map = HashMap::new();
    for g in doc["geometries"].as_array().expect("geometries") {
        let hwnd = g["hwnd"].as_i64().unwrap() as isize;
        let win = rect_from_array(&g["win_rect"]);
        let cli = Rect::new(0, 0, i32_at(g, "cli_w"), i32_at(g, "cli_h"));
        let origin = {
            let arr = g["client_origin"].as_array().unwrap();
            Point::new(arr[0].as_i64().unwrap() as i32, arr[1].as_i64().unwrap() as i32)
        };
        let desktop = {
            let arr = g["desktop"].as_array().unwrap();
            (
                arr[0].as_i64().unwrap() as i32,
                arr[1].as_i64().unwrap() as i32,
            )
        };
        let geom = WindowGeometry::new(hwnd, win, cli, origin, desktop);
        // 边框推导也必须与 Python 完全一致
        assert_eq!(geom.border_left, i32_at(g, "border_left"), "border_left @{hwnd}");
        assert_eq!(
            geom.title_bar_height,
            i32_at(g, "title_bar_height"),
            "title_bar_height @{hwnd}"
        );
        assert_eq!(geom.border_right, i32_at(g, "border_right"), "border_right @{hwnd}");
        assert_eq!(
            geom.border_bottom,
            i32_at(g, "border_bottom"),
            "border_bottom @{hwnd}"
        );
        assert_eq!(geom.win_width, i32_at(g, "win_w"), "win_w @{hwnd}");
        assert_eq!(geom.win_height, i32_at(g, "win_h"), "win_h @{hwnd}");
        assert_eq!(geom.cli_width, i32_at(g, "cli_width"), "cli_width @{hwnd}");
        assert_eq!(geom.cli_height, i32_at(g, "cli_height"), "cli_height @{hwnd}");
        map.insert(hwnd, geom);
    }
    map
}

#[test]
fn content_viewport_matches_python_exactly() {
    let doc = vectors();
    let cases = doc["viewports"].as_array().expect("viewports");
    assert!(cases.len() >= 15, "对拍用例过少: {}", cases.len());
    for case in cases {
        let w = i32_at(case, "screen_w");
        let h = i32_at(case, "screen_h");
        let vp = compute_content_rect(w, h);
        assert_eq!(vp.offset_x, i32_at(case, "offset_x"), "{w}x{h} offset_x");
        assert_eq!(vp.offset_y, i32_at(case, "offset_y"), "{w}x{h} offset_y");
        assert_eq!(vp.width, i32_at(case, "vp_w"), "{w}x{h} vp_w");
        assert_eq!(vp.height, i32_at(case, "vp_h"), "{w}x{h} vp_h");
    }
}

#[test]
fn anchor_positions_match_python_exactly() {
    let doc = vectors();
    let cases = doc["anchors"].as_array().expect("anchors");
    assert!(cases.len() >= 100, "锚点用例过少: {}", cases.len());
    for case in cases {
        let w = i32_at(case, "screen_w");
        let h = i32_at(case, "screen_h");
        let anchor = (f64_at(case, "ax"), f64_at(case, "ay"));
        let p = get_anchor_pos(anchor, w, h);
        assert_eq!(p.x, i32_at(case, "x"), "anchor {anchor:?} @{w}x{h} x");
        assert_eq!(p.y, i32_at(case, "y"), "anchor {anchor:?} @{w}x{h} y");
    }
}

#[test]
fn normalized_boxes_match_python_exactly() {
    let doc = vectors();
    let cases = doc["norm_boxes"].as_array().expect("norm_boxes");
    for case in cases {
        let w = i32_at(case, "screen_w");
        let h = i32_at(case, "screen_h");
        let norm = f64_array(&case["norm"]);
        let norm: [f64; 4] = [norm[0], norm[1], norm[2], norm[3]];
        let r = normalized_box_to_pixels(&norm, w, h);
        assert_eq!(r.to_array().to_vec(), {
            let expected = case["box"].as_array().unwrap();
            expected.iter().map(|v| v.as_i64().unwrap() as i32).collect::<Vec<_>>()
        });
    }
}

#[test]
fn capture_to_client_matches_python_exactly() {
    let doc = vectors();
    let geoms = geometry_table(&doc);
    let cases = doc["capture_to_client"].as_array().expect("capture_to_client");
    assert!(cases.len() >= 100, "capture_to_client 用例过少");
    for case in cases {
        let hwnd = case["hwnd"].as_i64().unwrap() as isize;
        let geom = geoms.get(&hwnd).expect("缺少几何定义");
        let cap_w = i32_at(case, "cap_w");
        let cap_h = i32_at(case, "cap_h");
        let p = geom.to_client(f64_at(case, "cap_x"), f64_at(case, "cap_y"), cap_w, cap_h);
        assert_eq!(p.x, i32_at(case, "x"), "capture_to_client x @{hwnd}");
        assert_eq!(p.y, i32_at(case, "y"), "capture_to_client y @{hwnd}");
    }
}

#[test]
fn capture_to_screen_matches_python_exactly() {
    let doc = vectors();
    let geoms = geometry_table(&doc);
    let cases = doc["capture_to_screen"].as_array().expect("capture_to_screen");
    for case in cases {
        let hwnd = case["hwnd"].as_i64().unwrap() as isize;
        let geom = geoms.get(&hwnd).expect("缺少几何定义");
        let cap_w = i32_at(case, "cap_w");
        let cap_h = i32_at(case, "cap_h");
        let cap = if cap_w > 0 && cap_h > 0 {
            Some((cap_w, cap_h))
        } else {
            None
        };
        let p = geom.to_screen(f64_at(case, "cap_x"), f64_at(case, "cap_y"), cap);
        assert_eq!(p.x, i32_at(case, "x"), "capture_to_screen x @{hwnd} cap={cap:?}");
        assert_eq!(p.y, i32_at(case, "y"), "capture_to_screen y @{hwnd} cap={cap:?}");
    }
}

#[test]
fn box_iou_matches_python_exactly() {
    let doc = vectors();
    for case in doc["box_iou"].as_array().expect("box_iou") {
        let a = rect_from_array(&case["a"]);
        let b = rect_from_array(&case["b"]);
        let expected = case["iou"].as_f64().unwrap();
        let actual = box_iou(a, b);
        assert!(
            (actual - expected).abs() < 1e-12,
            "iou({a:?},{b:?}) = {actual} != {expected}"
        );
    }
}

#[test]
fn box_center_and_round_helpers_match_python_exactly() {
    let doc = vectors();
    for case in doc["box_center"].as_array().expect("box_center") {
        let box_values = f64_array(&case["box"]);
        let rounded_box = round_box(&box_values);
        let expected_box = if case["rounded_box"].is_null() {
            None
        } else {
            let arr = case["rounded_box"].as_array().unwrap();
            Some([
                arr[0].as_i64().unwrap() as i32,
                arr[1].as_i64().unwrap() as i32,
                arr[2].as_i64().unwrap() as i32,
                arr[3].as_i64().unwrap() as i32,
            ])
        };
        assert_eq!(rounded_box, expected_box, "round_box({box_values:?})");

        let center_in: Option<[f64; 2]> = if case["center_in"].is_null() {
            None
        } else {
            let arr = f64_array(&case["center_in"]);
            Some([arr[0], arr[1]])
        };
        let expected_center = {
            let arr = case["center"].as_array().unwrap();
            [
                arr[0].as_i64().unwrap() as i32,
                arr[1].as_i64().unwrap() as i32,
            ]
        };
        assert_eq!(
            round_center(center_in, rounded_box),
            expected_center,
            "round_center({center_in:?})"
        );

        if let Some(rb) = rounded_box {
            let expected = {
                let arr = case["center"].as_array().unwrap();
                [
                    arr[0].as_i64().unwrap() as i32,
                    arr[1].as_i64().unwrap() as i32,
                ]
            };
            let actual = box_center(Rect::new(rb[0], rb[1], rb[2], rb[3]));
            // round_center 在 center_in 有效时优先取 center，此时只校验几何中心一致性
            if center_in.is_none() || expected == [0, 0] {
                assert_eq!([actual.x, actual.y], expected, "box_center({rb:?})");
            }
        }
    }
}

#[test]
fn vector_file_is_complete() {
    let doc = vectors();
    let meta = &doc["meta"];
    assert_eq!(meta["tolerance_px"].as_i64(), Some(0));
    let sources = meta["sources"].as_array().expect("sources");
    assert!(sources.len() >= 3);
    let total: usize = doc
        .as_object()
        .unwrap()
        .iter()
        .filter(|(k, _)| *k != "meta")
        .map(|(_, v)| v.as_array().map(|a| a.len()).unwrap_or(0))
        .sum();
    assert!(total >= 500, "金标准向量总数过少: {total}");
}
