//! Python <-> Rust geometry parity against golden vectors (tools/gen_geometry_vectors.py).
//! Tolerance is 0: a 1px drift would mis-click a board slot on 1080p.
use std::collections::HashMap;
use serde_json::Value;
use cw_core::geometry::{
    box_center, box_iou, compute_content_rect, get_anchor_pos, normalized_box_to_pixels, Point,
    Rect, WindowGeometry,
};
use cw_core::protocol::{round_box, round_center};
fn vectors() -> Value {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/geometry_vectors.json");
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
    let a = v.as_array().expect("矩形应为数组");
    let n = |i: usize| a[i].as_i64().expect("矩形分量应为整数") as i32;
    Rect::new(n(0), n(1), n(2), n(3))
}
fn f64_array(v: &Value) -> Vec<f64> {
    v.as_array()
        .expect("应为浮点数组")
        .iter()
        .map(|x| x.as_f64().expect("元素应为浮点"))
        .collect()
}
fn geometry_table(doc: &Value) -> HashMap<isize, WindowGeometry> {
    doc["geometries"]
        .as_array()
        .expect("geometries")
        .iter()
        .map(|g| {
            let hwnd = g["hwnd"].as_i64().unwrap() as isize;
            let origin = g["client_origin"].as_array().unwrap();
            let desktop = g["desktop"].as_array().unwrap();
            let geom = WindowGeometry::new(
                hwnd,
                rect_from_array(&g["win_rect"]),
                Rect::new(0, 0, i32_at(g, "cli_w"), i32_at(g, "cli_h")),
                Point::new(origin[0].as_i64().unwrap() as i32, origin[1].as_i64().unwrap() as i32),
                (desktop[0].as_i64().unwrap() as i32, desktop[1].as_i64().unwrap() as i32),
            );
            for (field, actual) in [
                ("border_left", geom.border_left),
                ("title_bar_height", geom.title_bar_height),
                ("border_right", geom.border_right),
                ("border_bottom", geom.border_bottom),
                ("win_w", geom.win_width),
                ("win_h", geom.win_height),
                ("cli_width", geom.cli_width),
                ("cli_height", geom.cli_height),
            ] {
                assert_eq!(actual, i32_at(g, field), "{field} @{hwnd}");
            }
            (hwnd, geom)
        })
        .collect()
}
#[test]
fn content_viewport_matches_python_exactly() {
    let doc = vectors();
    let cases = doc["viewports"].as_array().expect("viewports");
    assert!(cases.len() >= 15, "对拍用例过少: {}", cases.len());
    for case in cases {
        let (w, h) = (i32_at(case, "screen_w"), i32_at(case, "screen_h"));
        let vp = compute_content_rect(w, h);
        assert_eq!(vp.offset_x, i32_at(case, "offset_x"), "{w}x{h} offset_x");
        assert_eq!(vp.offset_y, i32_at(case, "offset_y"), "{w}x{h} offset_y");
        assert_eq!(vp.width, i32_at(case, "vp_w"), "{w}x{h} vp_w");
        assert_eq!(vp.height, i32_at(case, "vp_h"), "{w}x{h} vp_h");
    }
    let cases = doc["anchors"].as_array().expect("anchors");
    assert!(cases.len() >= 100, "锚点用例过少: {}", cases.len());
    for case in cases {
        let (w, h) = (i32_at(case, "screen_w"), i32_at(case, "screen_h"));
        let anchor = (f64_at(case, "ax"), f64_at(case, "ay"));
        let p = get_anchor_pos(anchor, w, h);
        assert_eq!(p.x, i32_at(case, "x"), "anchor {anchor:?} @{w}x{h} x");
        assert_eq!(p.y, i32_at(case, "y"), "anchor {anchor:?} @{w}x{h} y");
    }
    for case in doc["norm_boxes"].as_array().expect("norm_boxes") {
        let (w, h) = (i32_at(case, "screen_w"), i32_at(case, "screen_h"));
        let raw = f64_array(&case["norm"]);
        let norm = [raw[0], raw[1], raw[2], raw[3]];
        let expected: Vec<i32> = case["box"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap() as i32)
            .collect();
        assert_eq!(
            normalized_box_to_pixels(&norm, w, h).to_array().to_vec(),
            expected
        );
    }
}
#[test]
fn capture_to_client_and_screen_match_python_exactly() {
    let doc = vectors();
    let geoms = geometry_table(&doc);
    let client_cases = doc["capture_to_client"].as_array().expect("capture_to_client");
    assert!(client_cases.len() >= 100, "capture_to_client 用例过少");
    for case in client_cases {
        let hwnd = case["hwnd"].as_i64().unwrap() as isize;
        let geom = geoms.get(&hwnd).expect("缺少几何定义");
        let (cap_w, cap_h) = (i32_at(case, "cap_w"), i32_at(case, "cap_h"));
        let p = geom.to_client(f64_at(case, "cap_x"), f64_at(case, "cap_y"), cap_w, cap_h);
        assert_eq!(p.x, i32_at(case, "x"), "capture_to_client x @{hwnd}");
        assert_eq!(p.y, i32_at(case, "y"), "capture_to_client y @{hwnd}");
    }
    for case in doc["capture_to_screen"].as_array().expect("capture_to_screen") {
        let hwnd = case["hwnd"].as_i64().unwrap() as isize;
        let geom = geoms.get(&hwnd).expect("缺少几何定义");
        let (cap_w, cap_h) = (i32_at(case, "cap_w"), i32_at(case, "cap_h"));
        let cap = (cap_w > 0 && cap_h > 0).then_some((cap_w, cap_h));
        let p = geom.to_screen(f64_at(case, "cap_x"), f64_at(case, "cap_y"), cap);
        assert_eq!(p.x, i32_at(case, "x"), "capture_to_screen x @{hwnd} cap={cap:?}");
        assert_eq!(p.y, i32_at(case, "y"), "capture_to_screen y @{hwnd} cap={cap:?}");
    }
}
#[test]
fn box_iou_and_round_helpers_match_python_exactly() {
    let doc = vectors();
    for case in doc["box_iou"].as_array().expect("box_iou") {
        let (a, b) = (rect_from_array(&case["a"]), rect_from_array(&case["b"]));
        let expected = case["iou"].as_f64().unwrap();
        let actual = box_iou(a, b);
        assert!((actual - expected).abs() < 1e-12, "iou({a:?},{b:?}) = {actual} != {expected}");
    }
    for case in doc["box_center"].as_array().expect("box_center") {
        let box_values = f64_array(&case["box"]);
        let rounded = round_box(&box_values);
        let expected_box = case["rounded_box"].as_array().map(|a| {
            [a[0].as_i64().unwrap() as i32, a[1].as_i64().unwrap() as i32,
             a[2].as_i64().unwrap() as i32, a[3].as_i64().unwrap() as i32]
        });
        assert_eq!(rounded, expected_box, "round_box({box_values:?})");
        let center_in = case["center_in"].as_array().map(|a| {
            [a[0].as_f64().unwrap(), a[1].as_f64().unwrap()]
        });
        let arr = case["center"].as_array().unwrap();
        let expected = [arr[0].as_i64().unwrap() as i32, arr[1].as_i64().unwrap() as i32];
        assert_eq!(round_center(center_in, rounded), expected, "round_center({center_in:?})");
        if let Some(rb) = rounded {
            if center_in.is_none() {
                let c = box_center(Rect::new(rb[0], rb[1], rb[2], rb[3]));
                assert_eq!([c.x, c.y], expected, "box_center({rb:?})");
            }
        }
    }
}
#[test]
fn vector_file_is_complete() {
    let doc = vectors();
    assert_eq!(doc["meta"]["tolerance_px"].as_i64(), Some(0));
    assert!(doc["meta"]["sources"].as_array().expect("sources").len() >= 3);
    let total: usize = doc
        .as_object()
        .unwrap()
        .iter()
        .filter(|(k, _)| *k != "meta")
        .map(|(_, v)| v.as_array().map(|a| a.len()).unwrap_or(0))
        .sum();
    assert!(total >= 500, "金标准向量总数过少: {total}");
}
