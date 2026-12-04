//! v1 JSON bridge protocol: observation snapshot, action request/response, projections, vision trait.
use std::collections::BTreeMap;
use std::fmt;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use crate::capture::FrameBuffer;
use crate::geometry::{box_center, round_even, Point, Rect};
pub const BRIDGE_SCHEMA_VERSION: &str = "1.0.0";
pub const LITE_OBSERVE_FIELDS: [&str; 12] = ["state.id", "state.score", "hud.stage", "hud.gold",
    "hud.hp", "hud.current_pop", "hud.max_pop", "hud.in_action", "hud.is_modal", "hud.shop_open",
    "hud.modal_title", "hud.ocr"];
pub const PROJECT_META_KEYS: [&str; 3] = ["ok", "frame_id", "unchanged"];
/// Board slots split into front/back rows.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Board { pub front: Vec<Value>, pub back: Vec<Value> }
impl Board {
    pub fn len(&self) -> usize { self.front.len() + self.back.len() }
    pub fn is_empty(&self) -> bool { self.front.is_empty() && self.back.is_empty() }
}
/// Single-frame structured perception snapshot.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ObservationSnapshot {
    pub schema_version: String,
    pub frame_id: u64,
    pub timestamp: f64,
    pub source: String,
    pub resolution: [i32; 2],
    pub state: Map<String, Value>,
    pub hud: Map<String, Value>,
    pub board: Board,
    pub bench: Vec<Value>,
    pub shop: Vec<Value>,
    pub bag: Vec<Value>,
    pub minerals: Vec<Value>,
    pub buttons: Map<String, Value>,
    pub modal: Map<String, Value>,
    pub ocr_summary: String,
    pub latency_ms: BTreeMap<String, f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub annotated_image: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hints: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub diagnostics: Option<Value>,
}
impl Default for ObservationSnapshot {
    fn default() -> Self {
        Self {
            schema_version: BRIDGE_SCHEMA_VERSION.to_string(),
            frame_id: 0,
            timestamp: 0.0,
            source: "live".to_string(),
            resolution: [1920, 1080],
            state: Map::new(), hud: Map::new(), board: Board::default(),
            bench: Vec::new(), shop: Vec::new(), bag: Vec::new(), minerals: Vec::new(),
            buttons: Map::new(), modal: Map::new(),
            ocr_summary: String::new(), latency_ms: BTreeMap::new(),
            annotated_image: None, hints: None, diagnostics: None,
        }
    }
}
impl ObservationSnapshot {
    pub fn new() -> Self { Self::default() }
    pub fn with_state(mut self, key: &str, value: impl Into<Value>) -> Self {
        self.state.insert(key.to_string(), value.into());
        self
    }
    pub fn with_hud(mut self, key: &str, value: impl Into<Value>) -> Self {
        self.hud.insert(key.to_string(), value.into());
        self
    }
    pub fn with_button(mut self, key: &str, value: impl Into<Value>) -> Self {
        self.buttons.insert(key.to_string(), value.into());
        self
    }
    pub fn from_frame(frame: &FrameBuffer) -> Self {
        Self { frame_id: frame.frame_id, timestamp: frame.timestamp_ms / 1000.0,
               resolution: [frame.width as i32, frame.height as i32], ..Self::default() }
    }
    pub fn to_value(&self) -> Value { serde_json::to_value(self).unwrap_or(Value::Null) }
    pub fn from_value(value: &Value) -> Result<Self, serde_json::Error> { serde_json::from_value(value.clone()) }
    pub fn hud_i64(&self, key: &str) -> Option<i64> { self.hud.get(key).and_then(Value::as_i64) }
    pub fn hud_bool(&self, key: &str) -> Option<bool> { self.hud.get(key).and_then(Value::as_bool) }
    pub fn is_modal(&self) -> bool { self.hud_bool("is_modal").unwrap_or(false) }
    pub fn in_action(&self) -> bool { self.hud_bool("in_action").unwrap_or(false) }
    pub fn shop_open(&self) -> bool { self.hud_bool("shop_open").unwrap_or(false) }
    /// `lite=true` projection (whitelist + meta keys).
    pub fn lite(&self) -> Value { project_snapshot(&self.to_value(), &LITE_OBSERVE_FIELDS) }
}
/// Dot-path projection over a snapshot object (Python `project_snapshot_dict` parity).
pub fn project_snapshot(snapshot: &Value, fields: &[&str]) -> Value {
    let mut out = Map::new();
    let Some(root) = snapshot.as_object() else { return Value::Object(out) };
    for key in PROJECT_META_KEYS {
        if let Some(value) = root.get(key) { out.insert(key.to_string(), value.clone()); }
    }
    if let Some(diag) = root.get("diagnostics") {
        if !diag.is_null() { out.insert("diagnostics".to_string(), diag.clone()); }
    }
    for raw_path in fields {
        let parts: Vec<&str> = raw_path.trim().split('.').filter(|p| !p.is_empty()).collect();
        if parts.is_empty() { continue; }
        let mut cursor = root;
        let mut leaf: Option<Value> = None;
        for (idx, seg) in parts.iter().enumerate() {
            let Some(next) = cursor.get(*seg) else { break };
            if idx + 1 == parts.len() { leaf = Some(next.clone()); break; }
            match next.as_object() { Some(obj) => cursor = obj, None => break }
        }
        let Some(leaf_value) = leaf else { continue };
        let mut dst = &mut out;
        for seg in &parts[..parts.len() - 1] {
            let entry = dst.entry((*seg).to_string()).or_insert_with(|| Value::Object(Map::new()));
            if !entry.is_object() { *entry = Value::Object(Map::new()); }
            dst = entry.as_object_mut().expect("just ensured object");
        }
        dst.insert(parts[parts.len() - 1].to_string(), leaf_value);
    }
    Value::Object(out)
}
/// Semantic action request pushed by the agent side.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ActionRequest {
    pub action: String,
    pub params: Map<String, Value>,
    pub dry_run: Option<bool>,
}
impl ActionRequest {
    pub fn new(action: impl Into<String>) -> Self { Self { action: action.into(), params: Map::new(), dry_run: None } }
    pub fn with_param(mut self, key: &str, value: impl Into<Value>) -> Self {
        self.params.insert(key.to_string(), value.into());
        self
    }
    pub fn with_dry_run(mut self, dry_run: bool) -> Self { self.dry_run = Some(dry_run); self }
    /// Parses `action`/`action_type` + `params` with flat-key fallback.
    pub fn from_value(data: &Value) -> Self {
        let action = data.get("action").or_else(|| data.get("action_type")).and_then(Value::as_str)
            .unwrap_or("").trim().to_lowercase();
        let params = match data.get("params") {
            Some(Value::Object(map)) => map.clone(),
            _ => {
                let mut map = Map::new();
                if let Some(obj) = data.as_object() {
                    for (key, value) in obj {
                        if !matches!(key.as_str(), "action" | "action_type" | "dry_run") {
                            map.insert(key.clone(), value.clone());
                        }
                    }
                }
                map
            }
        };
        Self { action, params, dry_run: data.get("dry_run").map(py_truthy) }
    }
    pub fn to_value(&self) -> Value {
        let mut map = Map::new();
        map.insert("action".to_string(), Value::String(self.action.clone()));
        map.insert("params".to_string(), Value::Object(self.params.clone()));
        if let Some(dry_run) = self.dry_run { map.insert("dry_run".to_string(), Value::Bool(dry_run)); }
        Value::Object(map)
    }
    pub fn param(&self, key: &str) -> Option<&Value> { self.params.get(key) }
    pub fn param_i64(&self, key: &str) -> Option<i64> { self.params.get(key).and_then(Value::as_i64) }
    pub fn param_f64(&self, key: &str) -> Option<f64> { self.params.get(key).and_then(Value::as_f64) }
    pub fn param_str(&self, key: &str) -> Option<&str> { self.params.get(key).and_then(Value::as_str) }
    pub fn param_bool(&self, key: &str) -> Option<bool> { self.params.get(key).and_then(Value::as_bool) }
}
/// Action receipt returned to the agent side.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ActionResponse {
    pub ok: bool,
    pub action: String,
    pub message: String,
    pub dry_run: bool,
    pub skipped: bool,
    pub reason: String,
    pub detail: Map<String, Value>,
    pub observation: Option<Value>,
    pub results: Option<Vec<Value>>,
    pub completed: Option<i64>,
    pub total: Option<i64>,
}
impl ActionResponse {
    pub fn success(action: impl Into<String>, message: impl Into<String>) -> Self {
        Self { ok: true, action: action.into(), message: message.into(), ..Self::default() }
    }
    pub fn failure(action: impl Into<String>, message: impl Into<String>, reason: impl Into<String>) -> Self {
        Self { ok: false, action: action.into(), message: message.into(), reason: reason.into(),
               ..Self::default() }
    }
    pub fn skipped(action: impl Into<String>, message: impl Into<String>, reason: impl Into<String>) -> Self {
        Self { ok: false, skipped: true, action: action.into(), message: message.into(),
               reason: reason.into(), ..Self::default() }
    }
    /// Serializes with empty `reason`/`detail` and absent optionals omitted.
    pub fn to_value(&self) -> Value {
        let mut map = Map::new();
        map.insert("ok".to_string(), Value::Bool(self.ok));
        map.insert("action".to_string(), Value::String(self.action.clone()));
        map.insert("message".to_string(), Value::String(self.message.clone()));
        map.insert("dry_run".to_string(), Value::Bool(self.dry_run));
        map.insert("skipped".to_string(), Value::Bool(self.skipped));
        if !self.reason.is_empty() { map.insert("reason".to_string(), Value::String(self.reason.clone())); }
        if !self.detail.is_empty() { map.insert("detail".to_string(), Value::Object(self.detail.clone())); }
        if let Some(observation) = &self.observation {
            map.insert("observation".to_string(), observation.clone());
        }
        if let Some(results) = &self.results { map.insert("results".to_string(), Value::Array(results.clone())); }
        if let Some(completed) = self.completed { map.insert("completed".to_string(), Value::from(completed)); }
        if let Some(total) = self.total { map.insert("total".to_string(), Value::from(total)); }
        Value::Object(map)
    }
    pub fn with_detail(mut self, key: &str, value: impl Into<Value>) -> Self {
        self.detail.insert(key.to_string(), value.into());
        self
    }
    pub fn with_observation(mut self, observation: Value) -> Self { self.observation = Some(observation); self }
}
impl fmt::Display for ActionResponse {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}[{}] {} ({})", if self.ok { "ok" } else { "fail" }, self.action, self.message,
               if self.reason.is_empty() { "-" } else { self.reason.as_str() })
    }
}
/// Python truthiness (`None`/`False`/`0`/`""`/`[]`/`{}` are falsy).
pub fn py_truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().map(|v| v != 0.0).unwrap_or(true),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}
/// Python `round_box` parity: rounded box or `None` for degenerate input.
pub fn round_box(values: &[f64]) -> Option<[i32; 4]> {
    if values.len() < 4 { return None; }
    let [x1, y1, x2, y2] = [round_even(values[0]), round_even(values[1]),
                            round_even(values[2]), round_even(values[3])];
    if x2 <= x1 || y2 <= y1 { return None; }
    Some([x1, y1, x2, y2])
}
/// [`round_box`] over a JSON array.
pub fn round_box_value(value: &Value) -> Option<[i32; 4]> {
    let array = value.as_array()?;
    if array.len() < 4 { return None; }
    let nums = [array[0].as_f64()?, array[1].as_f64()?, array[2].as_f64()?, array[3].as_f64()?];
    round_box(&nums)
}
/// Python `round_center` parity: prefer a positive explicit center, else box center.
pub fn round_center(center: Option<[f64; 2]>, box_rect: Option<[i32; 4]>) -> [i32; 2] {
    if let Some([cx, cy]) = center {
        let (rx, ry) = (round_even(cx), round_even(cy));
        if rx > 0 || ry > 0 { return [rx, ry]; }
    }
    if let Some([x1, y1, x2, y2]) = box_rect {
        let c = box_center(Rect::new(x1, y1, x2, y2));
        return [c.x, c.y];
    }
    [0, 0]
}
/// Extracts the normalized `(box, center)` pair from a detection object.
pub fn normalize_box_center(det: &Value) -> (Option<[i32; 4]>, [i32; 2]) {
    let bbox = det.get("box").and_then(round_box_value);
    let center = det.get("center").and_then(|c| {
        let array = c.as_array()?;
        if array.len() < 2 { return None; }
        Some([array[0].as_f64()?, array[1].as_f64()?])
    });
    (bbox, round_center(center, bbox))
}
/// ONNX execution provider.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionProvider { #[default] Cpu, Cuda, DirectMl, TensorRt }
impl ExecutionProvider {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Cuda => "cuda",
            Self::DirectMl => "directml",
            Self::TensorRt => "tensorrt",
        }
    }
}
/// Model file + preprocessing/postprocessing parameters.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelSpec {
    pub path: String,
    pub provider: ExecutionProvider,
    pub input_width: u32,
    pub input_height: u32,
    pub conf_threshold: f32,
    pub iou_threshold: f32,
    pub class_names: Vec<String>,
}
impl Default for ModelSpec {
    fn default() -> Self {
        Self { path: String::new(), provider: ExecutionProvider::Cpu, input_width: 640,
               input_height: 640, conf_threshold: 0.35, iou_threshold: 0.45, class_names: Vec::new() }
    }
}
/// Per-call inference overrides.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct InferRequest {
    pub conf_threshold: Option<f32>,
    pub iou_threshold: Option<f32>,
    pub classes: Vec<String>,
    pub max_detections: Option<usize>,
}
/// Single detection (frame-space box).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Detection { pub class_id: u32, pub label: String, pub confidence: f32, pub bbox: Rect }
impl Detection {
    pub fn center(&self) -> Point { box_center(self.bbox) }
    pub fn to_value(&self) -> Value {
        let center = self.center();
        let mut map = Map::new();
        map.insert("label".to_string(), Value::String(self.label.clone()));
        map.insert("class_id".to_string(), Value::from(self.class_id));
        map.insert("confidence".to_string(), Value::from(f64::from(self.confidence)));
        map.insert("box".to_string(), Value::Array(
            [self.bbox.left, self.bbox.top, self.bbox.right, self.bbox.bottom].into_iter()
                .map(Value::from).collect()));
        map.insert("center".to_string(), Value::Array(vec![Value::from(center.x), Value::from(center.y)]));
        Value::Object(map)
    }
}
/// Inference failure.
#[derive(Debug, thiserror::Error)]
pub enum VisionError {
    #[error("推理后端尚未加载模型")]
    NotLoaded,
    #[error("模型文件不存在: {0}")]
    ModelNotFound(String),
    #[error("输入帧非法: {0}x{1}")]
    InvalidFrame(u32, u32),
    #[error("推理后端初始化失败: {0}")]
    Backend(String),
    #[error("推理执行失败: {0}")]
    Inference(String),
    #[error("未启用能力: {0}")]
    Unsupported(&'static str),
}
/// Inference backend contract (implemented by [`crate::vision::OrtVisionBackend`]).
pub trait VisionBackend: Send + Sync {
    fn name(&self) -> &str;
    fn load(&mut self, spec: &ModelSpec) -> Result<(), VisionError>;
    fn infer(&self, frame: &FrameBuffer, request: &InferRequest) -> Result<Vec<Detection>, VisionError>;
    fn warmup(&mut self, frame: &FrameBuffer) -> Result<(), VisionError> { let _ = frame; Ok(()) }
    fn class_names(&self) -> &[String] { &[] }
    fn is_ready(&self) -> bool { true }
}
/// Test-only backend that always returns empty detections.
#[cfg(test)]
#[derive(Debug, Default)]
pub struct NullVisionBackend;
#[cfg(test)]
impl VisionBackend for NullVisionBackend {
    fn name(&self) -> &str { "null" }
    fn load(&mut self, _spec: &ModelSpec) -> Result<(), VisionError> { Ok(()) }
    fn infer(&self, frame: &FrameBuffer, _request: &InferRequest) -> Result<Vec<Detection>, VisionError> {
        if frame.is_empty() { return Err(VisionError::InvalidFrame(frame.width, frame.height)); }
        Ok(Vec::new())
    }
    fn is_ready(&self) -> bool { false }
}
/// Semantic alias of [`InferRequest`].
pub type VisionRequest = InferRequest;
/// Semantic alias of the detection vector.
pub type VisionOutput = Vec<Detection>;
#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn snapshot_defaults_and_roundtrip() {
        let value = ObservationSnapshot::default().to_value();
        assert_eq!(value["schema_version"], json!("1.0.0"));
        assert_eq!(value["source"], json!("live"));
        assert_eq!(value["resolution"], json!([1920, 1080]));
        assert!(value.get("annotated_image").is_none() && value.get("hints").is_none());
        assert_eq!(value["board"], json!({"front": [], "back": []}));
        let raw = json!({"frame_id": 42, "resolution": [2560, 1440],
            "state": {"id": "prep", "score": 3}, "hud": {"gold": 12, "in_action": false, "is_modal": true},
            "board": {"front": [{"handle": "front:0"}], "back": []}, "latency_ms": {"ocr": 11.0},
            "annotated_image": "temp.png"});
        let snap = ObservationSnapshot::from_value(&raw).expect("parse");
        assert_eq!(snap.frame_id, 42);
        assert!(snap.is_modal() && !snap.in_action() && !snap.shop_open());
        assert_eq!(snap.hud_i64("gold"), Some(12));
        assert_eq!(snap.board.len(), 1);
        let back = snap.to_value();
        assert_eq!(back["latency_ms"]["ocr"], json!(11.0));
    }
    #[test]
    fn projection_and_lite_whitelist() {
        let snap = json!({"ok": true, "frame_id": 7, "unchanged": false,
            "diagnostics": {"brightness": 12.5}, "state": {"id": "combat", "score": 0},
            "hud": {"gold": 5, "hp": 100}, "extra": {"nested": {"deep": 1}}});
        let out = project_snapshot(&snap,
            &["state.id", "hud.gold", "hud.not_exists", "state", "extra.nested.deep", "", ".."]);
        assert_eq!(out["ok"], json!(true));
        assert_eq!(out["diagnostics"]["brightness"], json!(12.5));
        assert_eq!(out["state"]["score"], json!(0));
        assert_eq!(out["hud"]["gold"], json!(5));
        assert!(!out["hud"].as_object().unwrap().contains_key("hp"));
        assert_eq!(out["extra"]["nested"]["deep"], json!(1));
        assert_eq!(project_snapshot(&json!(null), &["a"]), json!({}));
        let mut snap = ObservationSnapshot::default();
        snap.frame_id = 3;
        snap.state.insert("id".into(), json!("shop_decision"));
        snap.state.insert("ignored".into(), json!(true));
        snap.hud.insert("gold".into(), json!(30));
        let lite = snap.lite();
        assert_eq!(lite["frame_id"], json!(3));
        assert_eq!(lite["state"]["id"], json!("shop_decision"));
        assert!(lite["state"].get("ignored").is_none());
    }
    #[test]
    fn action_request_and_response_contract() {
        let req = ActionRequest::from_value(&json!({"action": " Click ", "params": {"x": 1}, "dry_run": true}));
        assert_eq!((req.action.as_str(), req.dry_run), ("click", Some(true)));
        assert_eq!(req.param_i64("x"), Some(1));
        let flat = ActionRequest::from_value(&json!({"action_type": "BUY", "index": 0, "dry_run": false}));
        assert_eq!((flat.action.as_str(), flat.param_i64("index")), ("buy", Some(0)));
        assert!(flat.param("action_type").is_none());
        assert_eq!(ActionRequest::from_value(&json!({})).action, "");
        let round = ActionRequest::new("click").with_param("x", 1).with_dry_run(false);
        assert_eq!(ActionRequest::from_value(&round.to_value()), round);
        let value = ActionResponse::success("click", "ok").to_value();
        assert_eq!(value["ok"], json!(true));
        assert!(value.get("reason").is_none() && value.get("detail").is_none());
        let resp = ActionResponse::failure("buy", "空", "slot_empty")
            .with_detail("handle", "shop:3").with_observation(json!({"frame_id": 9}));
        let value = resp.to_value();
        assert_eq!((value["reason"].clone(), value["detail"]["handle"].clone()),
                   (json!("slot_empty"), json!("shop:3")));
        assert_eq!(value["observation"]["frame_id"], json!(9));
        assert!(ActionResponse::skipped("batch", "部分失败", "partial").to_value()["skipped"] == json!(true));
    }
    #[test]
    fn rounding_detection_and_backend() {
        assert_eq!(round_box(&[0.0, 0.0, 100.0, 50.0]), Some([0, 0, 100, 50]));
        assert_eq!(round_box(&[10.4, 20.6, 30.5, 40.5]), Some([10, 21, 30, 40]));
        assert_eq!(round_box(&[100.0, 100.0, 0.0, 0.0]), None);
        assert_eq!(round_box(&[0.0, 0.0, 10.0]), None);
        assert_eq!(round_box_value(&json!([1, 2, "x", 4])), None);
        assert_eq!(round_center(Some([100.2, 200.6]), Some([0, 0, 10, 10])), [100, 201]);
        assert_eq!(round_center(Some([0.0, 0.0]), Some([0, 0, 100, 50])), [50, 25]);
        assert_eq!(round_center(None, None), [0, 0]);
        assert_eq!(normalize_box_center(&json!({"box": [10, 20, 30, 40]})), (Some([10, 20, 30, 40]), [20, 30]));
        assert_eq!(normalize_box_center(&json!({})), (None, [0, 0]));
        let det = Detection { class_id: 3, label: "role_card".into(), confidence: 0.875,
                             bbox: Rect::new(10, 20, 110, 120) };
        assert_eq!(det.center(), Point::new(60, 70));
        assert_eq!(det.to_value()["box"], json!([10, 20, 110, 120]));
        let mut backend = NullVisionBackend;
        backend.load(&ModelSpec::default()).unwrap();
        assert!(!backend.is_ready());
        assert!(backend.infer(&FrameBuffer::new(4, 4), &InferRequest::default()).unwrap().is_empty());
        assert!(matches!(backend.infer(&FrameBuffer::new(0, 0), &InferRequest::default()),
                          Err(VisionError::InvalidFrame(0, 0))));
        for falsy in [json!(null), json!(false), json!(0), json!(""), json!([]), json!({})] {
            assert!(!py_truthy(&falsy));
        }
        for truthy in [json!(1), json!("x"), json!([0])] { assert!(py_truthy(&truthy)); }
    }
}
