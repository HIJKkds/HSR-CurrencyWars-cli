//! `protocol` — Agent Bridge **v1 JSON 协议**结构体与 Phase 2/3 接口骨架
//!
//! 与 `autochess/core/agent_bridge/protocol.py` 严格对齐（字段名、缺省值、
//! 可选字段的省略语义、`round_box`/`round_center` 的取整规则）：
//!
//! * [`ObservationSnapshot`]：单帧结构化感知快照（`to_dict` 语义 = 省略 `Option::None`）；
//! * [`ActionRequest`]：外部 Agent 下发的语义化动作指令（支持 `action`/`action_type`
//!   双写法与 `params` 扁平化回退）；
//! * [`ActionResponse`]：操控层回执（`reason`/`detail` 为空时省略，`completed`/`total` 可选）；
//! * [`project_snapshot`]：按 `state.id`、`hud.gold` 等点路径做投影裁剪（保留
//!   `ok`/`frame_id`/`unchanged` 元控制键与 `diagnostics`）；
//! * [`VisionBackend`]：Phase 3（`ort` ONNX）推理后端 trait 骨架；
//! * [`DaemonEndpoint`]：Phase 2（`axum` HTTP 18766）端点常量与 URL 拼装。
//!
//! 设计取向：**冻结**（frozen）—— 结构体字段只增不改，未知字段通过
//! `#[serde(default)]` 与 `serde_json::Value` 透传，避免破坏既有 Python 客户端。

use std::collections::BTreeMap;
use std::fmt;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::capture::FrameBuffer;
use crate::geometry::{box_center, round_even, Point, Rect};

/// 协议版本（对应 `BRIDGE_SCHEMA_VERSION`）。
pub const BRIDGE_SCHEMA_VERSION: &str = "1.0.0";
/// 默认绑定地址。
pub const DEFAULT_DAEMON_HOST: &str = "127.0.0.1";
/// 默认端口（`cw_*` 原生工具与 `cw.cmd` 共用）。
pub const DEFAULT_DAEMON_PORT: u16 = 18766;

/// `lite=true` 观测返回的字段投影白名单（对应 `LITE_OBSERVE_FIELDS`）。
pub const LITE_OBSERVE_FIELDS: [&str; 12] = [
    "state.id",
    "state.score",
    "hud.stage",
    "hud.gold",
    "hud.hp",
    "hud.current_pop",
    "hud.max_pop",
    "hud.in_action",
    "hud.is_modal",
    "hud.shop_open",
    "hud.modal_title",
    "hud.ocr",
];

/// 投影时始终保留的元控制键。
pub const PROJECT_META_KEYS: [&str; 3] = ["ok", "frame_id", "unchanged"];

/// Phase 2 daemon 路由常量（供 `axum` Router 直接引用）。
pub mod routes {
    /// `GET  /health` 存活探测
    pub const HEALTH: &str = "/health";
    /// `GET  /status` 窗口/守护进程状态
    pub const STATUS: &str = "/status";
    /// `POST /observe` 单帧观测
    pub const OBSERVE: &str = "/observe";
    /// `POST /act` 语义化动作
    pub const ACT: &str = "/act";
    /// `POST /query` Season 2 SSOT 查询
    pub const QUERY: &str = "/query";
    /// `POST /reset` 重置对局/缓存
    pub const RESET: &str = "/reset";
}

/// Phase 2 daemon 端点（host/port + URL 拼装）。
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DaemonEndpoint {
    /// 绑定地址
    pub host: String,
    /// 监听端口
    pub port: u16,
}

impl Default for DaemonEndpoint {
    fn default() -> Self {
        Self {
            host: DEFAULT_DAEMON_HOST.to_string(),
            port: DEFAULT_DAEMON_PORT,
        }
    }
}

impl DaemonEndpoint {
    /// 显式构造。
    pub fn new(host: impl Into<String>, port: u16) -> Self {
        Self {
            host: host.into(),
            port,
        }
    }

    /// 从环境变量 `CW_DAEMON_HOST` / `CW_DAEMON_PORT` 读取，缺省回落默认值。
    pub fn from_env() -> Self {
        let host = std::env::var("CW_DAEMON_HOST")
            .ok()
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| DEFAULT_DAEMON_HOST.to_string());
        let port = std::env::var("CW_DAEMON_PORT")
            .ok()
            .and_then(|v| v.trim().parse::<u16>().ok())
            .unwrap_or(DEFAULT_DAEMON_PORT);
        Self { host, port }
    }

    /// 基址，如 `http://127.0.0.1:18766`。
    pub fn base_url(&self) -> String {
        format!("http://{}:{}", self.host, self.port)
    }

    /// 拼接路由 URL。
    pub fn url(&self, route: &str) -> String {
        format!("{}{}", self.base_url(), route)
    }
}

// ---------------------------------------------------------------------------
// 观测快照
// ---------------------------------------------------------------------------

/// 棋盘分区（`front` 前排 / `back` 后排）。
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Board {
    /// 前排槽位
    pub front: Vec<Value>,
    /// 后排槽位
    pub back: Vec<Value>,
}

impl Board {
    /// 槽位总数。
    pub fn len(&self) -> usize {
        self.front.len() + self.back.len()
    }

    /// 是否为空盘。
    pub fn is_empty(&self) -> bool {
        self.front.is_empty() && self.back.is_empty()
    }
}

/// 单帧结构化游戏感知快照（对齐 Python `ObservationSnapshot`）。
///
/// 序列化时 `annotated_image` / `hints` / `diagnostics` 为 `None` 则不输出，
/// 与 Python `to_dict()` 主动 `pop` 的行为等价。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ObservationSnapshot {
    /// 协议版本
    pub schema_version: String,
    /// 采集帧号
    pub frame_id: u64,
    /// 采集时间（Unix 秒，`f64` 与 Python 一致）
    pub timestamp: f64,
    /// 帧来源（`live` / `file` / `mock`）
    pub source: String,
    /// 分辨率 `[w, h]`
    pub resolution: [i32; 2],
    /// 全局状态（`id` / `score` / …）
    pub state: Map<String, Value>,
    /// HUD 数值（`gold` / `hp` / `in_action` / `is_modal` …）
    pub hud: Map<String, Value>,
    /// 棋盘槽位
    pub board: Board,
    /// 备战席
    pub bench: Vec<Value>,
    /// 商店
    pub shop: Vec<Value>,
    /// 背包
    pub bag: Vec<Value>,
    /// 掉落晶矿
    pub minerals: Vec<Value>,
    /// 可点击按钮/句柄表
    pub buttons: Map<String, Value>,
    /// 当前弹窗
    pub modal: Map<String, Value>,
    /// OCR 摘要
    pub ocr_summary: String,
    /// 各阶段耗时（ms）
    pub latency_ms: BTreeMap<String, f64>,
    /// 标注图路径（可选）
    #[serde(skip_serializing_if = "Option::is_none")]
    pub annotated_image: Option<String>,
    /// 只读提示（可选）
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hints: Option<Value>,
    /// 像素诊断（可选）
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
            state: Map::new(),
            hud: Map::new(),
            board: Board::default(),
            bench: Vec::new(),
            shop: Vec::new(),
            bag: Vec::new(),
            minerals: Vec::new(),
            buttons: Map::new(),
            modal: Map::new(),
            ocr_summary: String::new(),
            latency_ms: BTreeMap::new(),
            annotated_image: None,
            hints: None,
            diagnostics: None,
        }
    }
}

impl ObservationSnapshot {
    /// 空快照（全部字段取协议缺省值）。
    pub fn new() -> Self {
        Self::default()
    }

    /// 链式写入 `state[key]`。
    pub fn with_state(mut self, key: &str, value: impl Into<Value>) -> Self {
        self.state.insert(key.to_string(), value.into());
        self
    }

    /// 链式写入 `hud[key]`。
    pub fn with_hud(mut self, key: &str, value: impl Into<Value>) -> Self {
        self.hud.insert(key.to_string(), value.into());
        self
    }

    /// 链式写入 `buttons[key]`（句柄表）。
    pub fn with_button(mut self, key: &str, value: impl Into<Value>) -> Self {
        self.buttons.insert(key.to_string(), value.into());
        self
    }

    /// 以帧元信息构造空快照。
    pub fn from_frame(frame: &FrameBuffer) -> Self {
        Self {
            frame_id: frame.frame_id,
            timestamp: frame.timestamp_ms / 1000.0,
            resolution: [frame.width as i32, frame.height as i32],
            ..Self::default()
        }
    }

    /// 序列化为 JSON 对象（等价 Python `to_dict()`）。
    pub fn to_value(&self) -> Value {
        serde_json::to_value(self).unwrap_or(Value::Null)
    }

    /// 从 JSON 对象解析（缺省字段走 [`Default`]）。
    pub fn from_value(value: &Value) -> Result<Self, serde_json::Error> {
        serde_json::from_value(value.clone())
    }

    /// 只读取 `hud.gold` 一类的快捷路径访问。
    pub fn hud_i64(&self, key: &str) -> Option<i64> {
        self.hud.get(key).and_then(Value::as_i64)
    }

    /// 读取 HUD 布尔量。
    pub fn hud_bool(&self, key: &str) -> Option<bool> {
        self.hud.get(key).and_then(Value::as_bool)
    }

    /// 当前是否处于弹窗界面（`hud.is_modal`）。
    pub fn is_modal(&self) -> bool {
        self.hud_bool("is_modal").unwrap_or(false)
    }

    /// 当前是否处于战斗中（`hud.in_action`）。
    pub fn in_action(&self) -> bool {
        self.hud_bool("in_action").unwrap_or(false)
    }

    /// 当前商店是否展开（`hud.shop_open`）。
    pub fn shop_open(&self) -> bool {
        self.hud_bool("shop_open").unwrap_or(false)
    }

    /// 投影为 `lite=true` 观测（仅 [`LITE_OBSERVE_FIELDS`] + 元控制键）。
    pub fn lite(&self) -> Value {
        project_snapshot(&self.to_value(), &LITE_OBSERVE_FIELDS)
    }
}

// ---------------------------------------------------------------------------
// 点路径投影
// ---------------------------------------------------------------------------

/// 按点路径列表对观测快照做投影裁剪。
///
/// 逐行对齐 Python `project_snapshot_dict`：
/// 1. 先复制 `ok` / `frame_id` / `unchanged` 元控制键（存在才复制）；
/// 2. `diagnostics` 存在且非 `null` 时一并保留；
/// 3. 逐条点路径在**原始快照**中查找，命中才写入结果，未命中静默跳过；
/// 4. 嵌套路径按需创建中间对象，叶子覆盖写入。
pub fn project_snapshot(snapshot: &Value, fields: &[&str]) -> Value {
    let mut out = Map::new();
    let Some(root) = snapshot.as_object() else {
        return Value::Object(out);
    };

    for key in PROJECT_META_KEYS {
        if let Some(value) = root.get(key) {
            out.insert(key.to_string(), value.clone());
        }
    }
    if let Some(diag) = root.get("diagnostics") {
        if !diag.is_null() {
            out.insert("diagnostics".to_string(), diag.clone());
        }
    }

    for raw_path in fields {
        let path = raw_path.trim();
        if path.is_empty() {
            continue;
        }
        let parts: Vec<&str> = path.split('.').filter(|p| !p.is_empty()).collect();
        if parts.is_empty() {
            continue;
        }

        // 在原始快照中查值：末段直接取该节点（对象/标量/数组均命中），中间段必须是对象
        let mut cursor = root;
        let mut found = true;
        let mut leaf: Option<Value> = None;
        for (idx, seg) in parts.iter().enumerate() {
            match cursor.get(*seg) {
                Some(next) => {
                    if idx + 1 == parts.len() {
                        leaf = Some(next.clone());
                        break;
                    }
                    match next.as_object() {
                        Some(obj) => cursor = obj,
                        None => {
                            found = false;
                            break;
                        }
                    }
                }
                None => {
                    found = false;
                    break;
                }
            }
        }
        if !found {
            continue;
        }
        let Some(leaf_value) = leaf else {
            continue;
        };

        // 写入结果（按需建中间对象）
        let mut dst = &mut out;
        for seg in &parts[..parts.len() - 1] {
            let entry = dst
                .entry((*seg).to_string())
                .or_insert_with(|| Value::Object(Map::new()));
            if !entry.is_object() {
                *entry = Value::Object(Map::new());
            }
            dst = entry.as_object_mut().expect("just ensured object");
        }
        dst.insert(parts[parts.len() - 1].to_string(), leaf_value);
    }

    Value::Object(out)
}

// ---------------------------------------------------------------------------
// 动作请求 / 回执
// ---------------------------------------------------------------------------

/// 外部 Agent 下发的语义化动作指令（对齐 Python `ActionRequest`）。
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ActionRequest {
    /// 动作名（小写，如 `click` / `buy` / `pick_card`）
    pub action: String,
    /// 动作参数
    pub params: Map<String, Value>,
    /// 单次调用级演练覆盖
    pub dry_run: Option<bool>,
}

impl ActionRequest {
    /// 构造。
    pub fn new(action: impl Into<String>) -> Self {
        Self {
            action: action.into(),
            params: Map::new(),
            dry_run: None,
        }
    }

    /// 链式附加参数。
    pub fn with_param(mut self, key: &str, value: impl Into<Value>) -> Self {
        self.params.insert(key.to_string(), value.into());
        self
    }

    /// 链式设置演练覆盖。
    pub fn with_dry_run(mut self, dry_run: bool) -> Self {
        self.dry_run = Some(dry_run);
        self
    }

    /// 对齐 Python `ActionRequest.from_dict`：
    ///
    /// * `action` 缺省时回退 `action_type`，统一 `trim().to_lowercase()`；
    /// * `params` 非对象时，把除 `action`/`action_type`/`dry_run` 外的顶层键扁平化为参数。
    pub fn from_value(data: &Value) -> Self {
        let action = data
            .get("action")
            .or_else(|| data.get("action_type"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_lowercase();

        let params = match data.get("params") {
            Some(Value::Object(map)) => map.clone(),
            _ => {
                let mut map = Map::new();
                if let Some(obj) = data.as_object() {
                    for (key, value) in obj {
                        if matches!(key.as_str(), "action" | "action_type" | "dry_run") {
                            continue;
                        }
                        map.insert(key.clone(), value.clone());
                    }
                }
                map
            }
        };

        let dry_run = data.get("dry_run").map(py_truthy);

        Self {
            action,
            params,
            dry_run,
        }
    }

    /// 序列化为 JSON 对象。
    pub fn to_value(&self) -> Value {
        let mut map = Map::new();
        map.insert("action".to_string(), Value::String(self.action.clone()));
        map.insert("params".to_string(), Value::Object(self.params.clone()));
        if let Some(dry_run) = self.dry_run {
            map.insert("dry_run".to_string(), Value::Bool(dry_run));
        }
        Value::Object(map)
    }

    /// 读取 `params[key]`。
    pub fn param(&self, key: &str) -> Option<&Value> {
        self.params.get(key)
    }

    /// 读取整型参数。
    pub fn param_i64(&self, key: &str) -> Option<i64> {
        self.params.get(key).and_then(Value::as_i64)
    }

    /// 读取浮点参数（整型自动提升）。
    pub fn param_f64(&self, key: &str) -> Option<f64> {
        self.params.get(key).and_then(Value::as_f64)
    }

    /// 读取字符串参数。
    pub fn param_str(&self, key: &str) -> Option<&str> {
        self.params.get(key).and_then(Value::as_str)
    }

    /// 读取布尔参数。
    pub fn param_bool(&self, key: &str) -> Option<bool> {
        self.params.get(key).and_then(Value::as_bool)
    }
}

/// 插件操控层执行动作后的结构化回执（对齐 Python `ActionResponse`）。
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ActionResponse {
    /// 是否成功
    pub ok: bool,
    /// 动作名
    pub action: String,
    /// 人类可读信息
    pub message: String,
    /// 是否为演练
    pub dry_run: bool,
    /// 是否被安全跳过
    pub skipped: bool,
    /// 跳过/失败原因（空串省略）
    pub reason: String,
    /// 附加细节（空对象省略）
    pub detail: Map<String, Value>,
    /// 附带观测快照（`observe_after`）
    pub observation: Option<Value>,
    /// 批量动作逐项结果
    pub results: Option<Vec<Value>>,
    /// 批量进度
    pub completed: Option<i64>,
    /// 批量总量
    pub total: Option<i64>,
}

impl ActionResponse {
    /// 成功回执。
    pub fn success(action: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            ok: true,
            action: action.into(),
            message: message.into(),
            ..Self::default()
        }
    }

    /// 失败回执。
    pub fn failure(
        action: impl Into<String>,
        message: impl Into<String>,
        reason: impl Into<String>,
    ) -> Self {
        Self {
            ok: false,
            action: action.into(),
            message: message.into(),
            reason: reason.into(),
            ..Self::default()
        }
    }

    /// 被安全跳过（`skipped = true`）。
    pub fn skipped(
        action: impl Into<String>,
        message: impl Into<String>,
        reason: impl Into<String>,
    ) -> Self {
        Self {
            ok: false,
            skipped: true,
            action: action.into(),
            message: message.into(),
            reason: reason.into(),
            ..Self::default()
        }
    }

    /// 序列化为 JSON 对象（逐行对齐 Python `to_dict()` 的省略规则）。
    pub fn to_value(&self) -> Value {
        let mut map = Map::new();
        map.insert("ok".to_string(), Value::Bool(self.ok));
        map.insert("action".to_string(), Value::String(self.action.clone()));
        map.insert("message".to_string(), Value::String(self.message.clone()));
        map.insert("dry_run".to_string(), Value::Bool(self.dry_run));
        map.insert("skipped".to_string(), Value::Bool(self.skipped));
        if !self.reason.is_empty() {
            map.insert("reason".to_string(), Value::String(self.reason.clone()));
        }
        if !self.detail.is_empty() {
            map.insert("detail".to_string(), Value::Object(self.detail.clone()));
        }
        if let Some(observation) = &self.observation {
            map.insert("observation".to_string(), observation.clone());
        }
        if let Some(results) = &self.results {
            map.insert("results".to_string(), Value::Array(results.clone()));
        }
        if let Some(completed) = self.completed {
            map.insert("completed".to_string(), Value::from(completed));
        }
        if let Some(total) = self.total {
            map.insert("total".to_string(), Value::from(total));
        }
        Value::Object(map)
    }

    /// 链式附加 `detail`。
    pub fn with_detail(mut self, key: &str, value: impl Into<Value>) -> Self {
        self.detail.insert(key.to_string(), value.into());
        self
    }

    /// 链式附加观测。
    pub fn with_observation(mut self, observation: Value) -> Self {
        self.observation = Some(observation);
        self
    }
}

impl fmt::Display for ActionResponse {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}[{}] {} ({})",
            if self.ok { "ok" } else { "fail" },
            self.action,
            self.message,
            if self.reason.is_empty() {
                "-"
            } else {
                self.reason.as_str()
            }
        )
    }
}

/// Python 真值语义（`None`/`False`/`0`/`""`/`[]`/`{}` 为假）。
fn py_truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().map(|v| v != 0.0).unwrap_or(true),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

// ---------------------------------------------------------------------------
// 取整工具（框/中心）
// ---------------------------------------------------------------------------

/// 对齐 Python `round_box`：四舍五入到整数框，非法（退化）框返回 `None`。
pub fn round_box(values: &[f64]) -> Option<[i32; 4]> {
    if values.len() < 4 {
        return None;
    }
    let x1 = round_even(values[0]);
    let y1 = round_even(values[1]);
    let x2 = round_even(values[2]);
    let y2 = round_even(values[3]);
    if x2 <= x1 || y2 <= y1 {
        return None;
    }
    Some([x1, y1, x2, y2])
}

/// 对齐 Python `round_box` 的 JSON 友好版本（接受任意 `Value`）。
pub fn round_box_value(value: &Value) -> Option<[i32; 4]> {
    let array = value.as_array()?;
    if array.len() < 4 {
        return None;
    }
    let mut nums = [0f64; 4];
    for (i, slot) in nums.iter_mut().enumerate() {
        *slot = array[i].as_f64()?;
    }
    round_box(&nums)
}

/// 对齐 Python `round_center`：优先采用给定中心（需 `cx > 0 || cy > 0`），否则退回框中心。
pub fn round_center(center: Option<[f64; 2]>, box_rect: Option<[i32; 4]>) -> [i32; 2] {
    if let Some([cx, cy]) = center {
        let (rx, ry) = (round_even(cx), round_even(cy));
        if rx > 0 || ry > 0 {
            return [rx, ry];
        }
    }
    if let Some([x1, y1, x2, y2]) = box_rect {
        let rect = Rect::new(x1, y1, x2, y2);
        let c = box_center(rect);
        return [c.x, c.y];
    }
    [0, 0]
}

/// 对齐 Python `normalize_box_center`：从检测字典提取规范化的 `(box, center)`。
pub fn normalize_box_center(det: &Value) -> (Option<[i32; 4]>, [i32; 2]) {
    let bbox = det.get("box").and_then(round_box_value);
    let center = det.get("center").and_then(|c| {
        let array = c.as_array()?;
        if array.len() < 2 {
            return None;
        }
        Some([array[0].as_f64()?, array[1].as_f64()?])
    });
    let center = round_center(center, bbox);
    (bbox, center)
}

// ---------------------------------------------------------------------------
// Phase 3：ONNX 推理骨架
// ---------------------------------------------------------------------------

/// 推理执行提供者（对齐 `core/infra/ort_providers.py` 的可选后端）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionProvider {
    /// CPU（默认，最稳）
    #[default]
    Cpu,
    /// CUDA
    Cuda,
    /// DirectML
    DirectMl,
    /// TensorRT
    TensorRt,
}

impl ExecutionProvider {
    /// provider 名称。
    pub fn as_str(self) -> &'static str {
        match self {
            ExecutionProvider::Cpu => "cpu",
            ExecutionProvider::Cuda => "cuda",
            ExecutionProvider::DirectMl => "directml",
            ExecutionProvider::TensorRt => "tensorrt",
        }
    }
}

/// 模型规格（Phase 3 由 `cw-core` 加载 `ort` 会话时使用）。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelSpec {
    /// 模型文件路径
    pub path: String,
    /// 执行提供者
    pub provider: ExecutionProvider,
    /// 输入宽
    pub input_width: u32,
    /// 输入高
    pub input_height: u32,
    /// 置信度阈值
    pub conf_threshold: f32,
    /// NMS IoU 阈值
    pub iou_threshold: f32,
    /// 类别名表
    pub class_names: Vec<String>,
}

impl Default for ModelSpec {
    fn default() -> Self {
        Self {
            path: String::new(),
            provider: ExecutionProvider::Cpu,
            input_width: 640,
            input_height: 640,
            conf_threshold: 0.35,
            iou_threshold: 0.45,
            class_names: Vec::new(),
        }
    }
}

/// 单次推理请求。
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct InferRequest {
    /// 置信度阈值覆盖
    pub conf_threshold: Option<f32>,
    /// NMS IoU 阈值覆盖
    pub iou_threshold: Option<f32>,
    /// 仅保留这些类别（空 = 全部）
    pub classes: Vec<String>,
    /// 最大检测数
    pub max_detections: Option<usize>,
}

/// 单个检测结果。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Detection {
    /// 类别下标
    pub class_id: u32,
    /// 类别名
    pub label: String,
    /// 置信度
    pub confidence: f32,
    /// 像素框（帧坐标系）
    pub bbox: Rect,
}

impl Detection {
    /// 框中心。
    pub fn center(&self) -> Point {
        box_center(self.bbox)
    }

    /// 转为协议 JSON（`label` / `class_id` / `confidence` / `box` / `center`）。
    pub fn to_value(&self) -> Value {
        let center = self.center();
        let mut map = Map::new();
        map.insert("label".to_string(), Value::String(self.label.clone()));
        map.insert("class_id".to_string(), Value::from(self.class_id));
        map.insert(
            "confidence".to_string(),
            Value::from(f64::from(self.confidence)),
        );
        map.insert(
            "box".to_string(),
            Value::Array(
                [self.bbox.left, self.bbox.top, self.bbox.right, self.bbox.bottom]
                    .into_iter()
                    .map(Value::from)
                    .collect(),
            ),
        );
        map.insert(
            "center".to_string(),
            Value::Array(vec![Value::from(center.x), Value::from(center.y)]),
        );
        Value::Object(map)
    }
}

/// 推理错误。
#[derive(Debug, thiserror::Error)]
pub enum VisionError {
    /// 模型未加载
    #[error("推理后端尚未加载模型")]
    NotLoaded,
    /// 模型文件缺失
    #[error("模型文件不存在: {0}")]
    ModelNotFound(String),
    /// 帧非法
    #[error("输入帧非法: {0}x{1}")]
    InvalidFrame(u32, u32),
    /// 后端初始化失败
    #[error("推理后端初始化失败: {0}")]
    Backend(String),
    /// 推理执行失败
    #[error("推理执行失败: {0}")]
    Inference(String),
    /// 当前构建未启用该能力
    #[error("未启用能力: {0}")]
    Unsupported(&'static str),
}

/// Phase 3 推理后端 trait 骨架（`ort` ONNX / ONNX Runtime / 远程推理通用）。
///
/// 实现方需保证 `infer` 可被多线程并发调用（如内部持有 `Session` 池）。
pub trait VisionBackend: Send + Sync {
    /// 后端名称（用于日志与 `/status`）。
    fn name(&self) -> &str;

    /// 加载模型。
    fn load(&mut self, spec: &ModelSpec) -> Result<(), VisionError>;

    /// 对单帧执行推理。
    fn infer(
        &self,
        frame: &FrameBuffer,
        request: &InferRequest,
    ) -> Result<Vec<Detection>, VisionError>;

    /// 预热（首次推理前的 JIT/显存准备），默认空实现。
    fn warmup(&mut self, frame: &FrameBuffer) -> Result<(), VisionError> {
        let _ = frame;
        Ok(())
    }

    /// 类别表（未加载时为空）。
    fn class_names(&self) -> &[String] {
        &[]
    }

    /// 是否已就绪。
    fn is_ready(&self) -> bool {
        true
    }
}

/// 空推理后端：Phase 1/2 在未接入 `ort` 时占位，`infer` 恒返回空检测。
#[derive(Debug, Default)]
pub struct NullVisionBackend;

impl VisionBackend for NullVisionBackend {
    fn name(&self) -> &str {
        "null"
    }

    fn load(&mut self, _spec: &ModelSpec) -> Result<(), VisionError> {
        Ok(())
    }

    fn infer(
        &self,
        frame: &FrameBuffer,
        _request: &InferRequest,
    ) -> Result<Vec<Detection>, VisionError> {
        if frame.is_empty() {
            return Err(VisionError::InvalidFrame(frame.width, frame.height));
        }
        Ok(Vec::new())
    }

    fn is_ready(&self) -> bool {
        false
    }
}

// ---------------------------------------------------------------------------
// 测试
// ---------------------------------------------------------------------------

/// Phase 3 推理请求别名（`InferRequest` 的语义化名称）。
pub type VisionRequest = InferRequest;
/// Phase 3 推理输出别名（检测结果数组）。
pub type VisionOutput = Vec<Detection>;

// ---------------------------------------------------------------------------
// Phase 2：axum daemon 服务骨架
// ---------------------------------------------------------------------------

/// 观测提供者：Phase 2 daemon 的 `POST /observe` 实现方（自定义错误类型）。
pub trait ObservationProvider: Send + Sync {
    /// 提供者错误（用于 HTTP 500 映射）。
    type Error: std::error::Error + Send + Sync + 'static;

    /// 采集并序列化一帧观测（`lite=true` 时实现方应走 [`ObservationSnapshot::lite`]）。
    fn observe(&self, lite: bool) -> Result<Value, Self::Error>;
}

/// 动作分发器：Phase 2 daemon 的 `POST /act` 实现方。
pub trait ActionDispatcher: Send + Sync {
    /// 分发一条语义化动作，返回标准化回执。
    fn dispatch(&mut self, request: &ActionRequest) -> ActionResponse;
}

/// Phase 2 daemon 的服务聚合器：把观测提供者与动作分发器组合成 HTTP 可直接落地的单元。
///
/// ```rust
/// use cw_core::protocol::*;
/// use serde_json::json;
///
/// struct StaticObservation;
/// impl ObservationProvider for StaticObservation {
///     type Error = std::io::Error;
///     fn observe(&self, lite: bool) -> Result<serde_json::Value, Self::Error> {
///         let snap = ObservationSnapshot::new().with_state("id", json!("prep"));
///         Ok(if lite { snap.lite() } else { snap.to_value() })
///     }
/// }
///
/// struct NoopDispatcher;
/// impl ActionDispatcher for NoopDispatcher {
///     fn dispatch(&mut self, request: &ActionRequest) -> ActionResponse {
///         ActionResponse::success(request.action.clone(), "ok")
///     }
/// }
///
/// let mut service = BridgeService::new(StaticObservation, NoopDispatcher);
/// let response = service.act(&ActionRequest::new("click"));
/// assert!(response.ok);
/// ```
#[derive(Debug)]
pub struct BridgeService<P, D> {
    /// 观测提供者
    pub provider: P,
    /// 动作分发器
    pub dispatcher: D,
}

impl<P, D> BridgeService<P, D>
where
    P: ObservationProvider,
    D: ActionDispatcher,
{
    /// 组装服务。
    pub fn new(provider: P, dispatcher: D) -> Self {
        Self {
            provider,
            dispatcher,
        }
    }

    /// 处理一次 `/observe` 请求。
    pub fn observe(&self, lite: bool) -> Result<Value, P::Error> {
        self.provider.observe(lite)
    }

    /// 处理一次 `/act` 请求。
    pub fn act(&mut self, request: &ActionRequest) -> ActionResponse {
        self.dispatcher.dispatch(request)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn snapshot_defaults_match_python() {
        let snap = ObservationSnapshot::default();
        assert_eq!(snap.schema_version, BRIDGE_SCHEMA_VERSION);
        assert_eq!(snap.source, "live");
        assert_eq!(snap.resolution, [1920, 1080]);
        let value = snap.to_value();
        assert_eq!(value["schema_version"], json!("1.0.0"));
        // 可选字段 None 时不应出现
        assert!(value.get("annotated_image").is_none());
        assert!(value.get("hints").is_none());
        assert!(value.get("diagnostics").is_none());
        assert_eq!(value["board"], json!({"front": [], "back": []}));
        assert_eq!(value["ocr_summary"], json!(""));
    }

    #[test]
    fn snapshot_roundtrip_preserves_payload() {
        let raw = json!({
            "schema_version": "1.0.0",
            "frame_id": 42,
            "timestamp": 1700000000.5,
            "source": "file",
            "resolution": [2560, 1440],
            "state": {"id": "prep", "score": 3},
            "hud": {"gold": 12, "in_action": false, "is_modal": true},
            "board": {"front": [{"handle": "front:0"}], "back": []},
            "bench": [{"handle": "bench:0"}],
            "shop": [],
            "bag": [],
            "minerals": [],
            "buttons": {"btn:battle": {"center": [960, 540]}},
            "modal": {"kind": "env"},
            "ocr_summary": "第三阶段",
            "latency_ms": {"capture": 4.5, "ocr": 11.0},
            "hints": {"bond": "记忆"},
            "annotated_image": "temp.png"
        });
        let snap = ObservationSnapshot::from_value(&raw).expect("parse");
        assert_eq!(snap.frame_id, 42);
        assert!(snap.is_modal());
        assert!(!snap.in_action());
        assert_eq!(snap.hud_i64("gold"), Some(12));
        assert_eq!(snap.board.len(), 1);
        let back = snap.to_value();
        assert_eq!(back["hud"]["gold"], json!(12));
        assert_eq!(back["latency_ms"]["ocr"], json!(11.0));
        assert_eq!(back["annotated_image"], json!("temp.png"));
    }

    #[test]
    fn projection_keeps_meta_and_skips_missing() {
        let snap = json!({
            "ok": true,
            "frame_id": 7,
            "unchanged": false,
            "diagnostics": {"brightness": 12.5},
            "state": {"id": "combat", "score": 0},
            "hud": {"gold": 5, "hp": 100, "in_action": true, "is_modal": false, "ocr": true},
            "extra": {"nested": {"deep": 1}}
        });
        let out = project_snapshot(
            &snap,
            &[
                "state.id",
                "hud.gold",
                "hud.not_exists",
                "state",
                "extra.nested.deep",
                "",
                "..",
            ],
        );
        assert_eq!(out["ok"], json!(true));
        assert_eq!(out["frame_id"], json!(7));
        assert_eq!(out["unchanged"], json!(false));
        assert_eq!(out["diagnostics"]["brightness"], json!(12.5));
        assert_eq!(out["state"]["id"], json!("combat"));
        assert_eq!(out["state"]["score"], json!(0)); // "state" 整棵子树
        assert_eq!(out["hud"]["gold"], json!(5));
        assert!(out["hud"].get("not_exists").is_none());
        assert!(!out["hud"].as_object().unwrap().contains_key("hp"));
        assert_eq!(out["extra"]["nested"]["deep"], json!(1));
    }

    #[test]
    fn projection_ignores_non_object_root() {
        assert_eq!(project_snapshot(&json!(null), &["a"]), json!({}));
        assert_eq!(project_snapshot(&json!([1, 2]), &["a"]), json!({}));
    }

    #[test]
    fn lite_projection_uses_whitelist() {
        let mut snap = ObservationSnapshot::default();
        snap.frame_id = 3;
        snap.state.insert("id".into(), json!("shop_decision"));
        snap.state.insert("score".into(), json!(9));
        snap.state.insert("ignored".into(), json!(true));
        snap.hud.insert("gold".into(), json!(30));
        snap.hud.insert("hp".into(), json!(85));
        snap.hud.insert("in_action".into(), json!(false));
        snap.hud.insert("is_modal".into(), json!(false));
        snap.hud.insert("shop_open".into(), json!(true));
        snap.hud.insert("stage".into(), json!(2));
        snap.hud.insert("current_pop".into(), json!(4));
        snap.hud.insert("max_pop".into(), json!(6));
        snap.hud.insert("modal_title".into(), json!(""));
        snap.hud.insert("ocr".into(), json!(true));
        snap.hud.insert("ignored_hud".into(), json!(1));
        let lite = snap.lite();
        assert_eq!(lite["frame_id"], json!(3));
        assert_eq!(lite["state"]["id"], json!("shop_decision"));
        assert_eq!(lite["hud"]["gold"], json!(30));
        assert!(lite["state"].get("ignored").is_none());
        assert!(lite["hud"].get("ignored_hud").is_none());
    }

    #[test]
    fn action_request_from_value_supports_flattening() {
        // 1) 标准写法
        let req = ActionRequest::from_value(&json!({
            "action": " Click ",
            "params": {"x": 1, "y": 2},
            "dry_run": true
        }));
        assert_eq!(req.action, "click");
        assert_eq!(req.param_i64("x"), Some(1));
        assert_eq!(req.dry_run, Some(true));

        // 2) action_type + 扁平参数
        let req = ActionRequest::from_value(&json!({
            "action_type": "BUY",
            "index": 0,
            "handle": "shop:1",
            "dry_run": false
        }));
        assert_eq!(req.action, "buy");
        assert_eq!(req.param_i64("index"), Some(0));
        assert_eq!(req.param_str("handle"), Some("shop:1"));
        assert_eq!(req.dry_run, Some(false));
        assert!(req.param("action_type").is_none());

        // 3) 缺省
        let req = ActionRequest::from_value(&json!({}));
        assert_eq!(req.action, "");
        assert!(req.params.is_empty());
        assert_eq!(req.dry_run, None);
    }

    #[test]
    fn action_request_roundtrip() {
        let req = ActionRequest::new("click")
            .with_param("x", 960)
            .with_param("y", 540)
            .with_dry_run(false);
        let value = req.to_value();
        assert_eq!(value["action"], json!("click"));
        let back = ActionRequest::from_value(&value);
        assert_eq!(back, req);
    }

    #[test]
    fn action_response_omits_empty_fields() {
        let resp = ActionResponse::success("click", "点击 (960, 540)");
        let value = resp.to_value();
        assert_eq!(value["ok"], json!(true));
        assert_eq!(value["dry_run"], json!(false));
        assert_eq!(value["skipped"], json!(false));
        assert!(value.get("reason").is_none());
        assert!(value.get("detail").is_none());
        assert!(value.get("observation").is_none());
        assert!(value.get("results").is_none());
        assert!(value.get("completed").is_none());
        assert!(value.get("total").is_none());
    }

    #[test]
    fn action_response_includes_optional_fields_when_present() {
        let resp = ActionResponse::failure("buy", "商店槽位为空", "slot_empty")
            .with_detail("handle", "shop:3")
            .with_observation(json!({"frame_id": 9}));
        let value = resp.to_value();
        assert_eq!(value["reason"], json!("slot_empty"));
        assert_eq!(value["detail"]["handle"], json!("shop:3"));
        assert_eq!(value["observation"]["frame_id"], json!(9));

        let mut resp = ActionResponse::skipped("batch", "部分失败", "partial");
        resp.completed = Some(2);
        resp.total = Some(5);
        resp.results = Some(vec![json!({"ok": true})]);
        let value = resp.to_value();
        assert_eq!(value["completed"], json!(2));
        assert_eq!(value["total"], json!(5));
        assert_eq!(value["results"].as_array().unwrap().len(), 1);
        assert!(value["skipped"].as_bool().unwrap());
    }

    #[test]
    fn round_box_matches_python_semantics() {
        assert_eq!(round_box(&[0.0, 0.0, 100.0, 50.0]), Some([0, 0, 100, 50]));
        assert_eq!(round_box(&[10.4, 20.6, 30.5, 40.5]), Some([10, 21, 30, 40]));
        assert_eq!(round_box(&[100.0, 100.0, 0.0, 0.0]), None);
        assert_eq!(round_box(&[0.0, 0.0, 0.0, 10.0]), None);
        assert_eq!(round_box(&[0.0, 0.0, 10.0]), None);
        assert_eq!(round_box_value(&json!([1, 2, 3, 4])), Some([1, 2, 3, 4]));
        assert_eq!(round_box_value(&json!([1, 2, "x", 4])), None);
        assert_eq!(round_box_value(&json!(null)), None);
    }

    #[test]
    fn round_center_prefers_positive_center() {
        assert_eq!(
            round_center(Some([100.2, 200.6]), Some([0, 0, 10, 10])),
            [100, 201]
        );
        // (0, 0) 视为无效中心 -> 退回框中心
        assert_eq!(round_center(Some([0.0, 0.0]), Some([0, 0, 100, 50])), [50, 25]);
        assert_eq!(round_center(None, Some([0, 0, 3, 3])), [2, 2]);
        assert_eq!(round_center(None, None), [0, 0]);
    }

    #[test]
    fn normalize_box_center_handles_missing_fields() {
        let (bbox, center) = normalize_box_center(&json!({"box": [10, 20, 30, 40]}));
        assert_eq!(bbox, Some([10, 20, 30, 40]));
        assert_eq!(center, [20, 30]);

        let (bbox, center) = normalize_box_center(&json!({"center": [5, 6]}));
        assert_eq!(bbox, None);
        assert_eq!(center, [5, 6]);

        let (bbox, center) = normalize_box_center(&json!({}));
        assert_eq!(bbox, None);
        assert_eq!(center, [0, 0]);
    }

    #[test]
    fn daemon_endpoint_urls() {
        let endpoint = DaemonEndpoint::default();
        assert_eq!(endpoint.base_url(), "http://127.0.0.1:18766");
        assert_eq!(
            endpoint.url(routes::OBSERVE),
            "http://127.0.0.1:18766/observe"
        );
        assert_eq!(DEFAULT_DAEMON_PORT, 18766);
    }

    #[test]
    fn detection_to_value_matches_protocol_shape() {
        let det = Detection {
            class_id: 3,
            label: "role_card".into(),
            confidence: 0.875,
            bbox: Rect::new(10, 20, 110, 120),
        };
        let value = det.to_value();
        assert_eq!(value["label"], json!("role_card"));
        assert_eq!(value["box"], json!([10, 20, 110, 120]));
        assert_eq!(value["center"], json!([60, 70]));
        assert_eq!(det.center(), Point::new(60, 70));
    }

    #[test]
    fn null_vision_backend_is_safe() {
        let mut backend = NullVisionBackend;
        backend.load(&ModelSpec::default()).unwrap();
        assert_eq!(backend.name(), "null");
        let frame = FrameBuffer::new(4, 4);
        assert!(backend.infer(&frame, &InferRequest::default()).unwrap().is_empty());
        let empty = FrameBuffer::new(0, 0);
        assert!(matches!(
            backend.infer(&empty, &InferRequest::default()),
            Err(VisionError::InvalidFrame(0, 0))
        ));
    }

    #[test]
    fn py_truthy_semantics() {
        assert!(!py_truthy(&json!(null)));
        assert!(!py_truthy(&json!(false)));
        assert!(!py_truthy(&json!(0)));
        assert!(!py_truthy(&json!("")));
        assert!(!py_truthy(&json!([])));
        assert!(!py_truthy(&json!({})));
        assert!(py_truthy(&json!(1)));
        assert!(py_truthy(&json!("x")));
        assert!(py_truthy(&json!([0])));
    }
}