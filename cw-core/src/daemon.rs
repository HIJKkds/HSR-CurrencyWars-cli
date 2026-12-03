//! `daemon` — Phase 2 常驻守护进程：冻结 v1 HTTP 契约 + `TripleBuffer` 采集管线
//!
//! 对齐 `autochess/core/agent_bridge/daemon.py` 的路由与响应结构，用 `axum` + `tokio`
//! 重写为单进程常驻服务（默认监听 `127.0.0.1:18766`）：
//!
//! | 路由 | 方法 | 语义 |
//! |------|------|------|
//! | `/health` | GET | 存活探测（版本、pid、uptime、dry_run） |
//! | `/status` | GET | 窗口/采集/推理后端/演练统计（支持 `?lite=1`） |
//! | `/observe` | POST | 单帧观测（`lite`/`fields` 投影、`frame_id` 增量 `unchanged`、`image_path` 离线） |
//! | `/act` | POST | 语义化动作（`focus`/`move_to`/`click`/`click_rect`/`drag`/`press_key`/`scroll`/`wait_until`） |
//! | `/query` | POST | Season 2 SSOT 只读查询（可插拔 [`QueryProvider`]） |
//! | `/reset` | POST | 清空观测缓存 / 演练记录 / 采集计数 |
//!
//! ## 结构
//!
//! FrameSource -> 采集线程（TripleBuffer<FrameBuffer>）-> FrameStore（Arc<Mutex<..>>）
//!   -> BridgeEngine（SnapshotBuilder + InputDriver + QueryProvider）<- axum handler
//!
//! * 采集线程独占 [`TripleBuffer`] 的生产者/消费者两端：生产者写 back 槽后 `publish`，
//!   消费者 `try_acquire` front 槽取最新帧，帧通路不进入互斥锁；线程再把「最新帧 + 帧差」
//!   发布到 [`FrameStore`]，供 HTTP 侧读取（帧克隆一次，避免跨线程借用）；
//! * [`SnapshotBuilder`] 可插拔：默认 [`HudSnapshotBuilder`] 只做像素级 HUD；接入 Phase 3 的
//!   [`VisionSnapshotBuilder`] 后由 ONNX 检测结果填充 board/bench/shop/bag/minerals/buttons；
//! * `wait_until` 在进程内消费 [`FrameDelta::unchanged`] 轮询，无需外部反复 `POST /observe`；
//! * `dry_run` 下所有输入走 [`crate::action::DryRunInputDriver`]，动作只记录不注入；
//! * 无窗口/无帧时 `/observe` 返回 `ok=false`（HTTP 200，与 Python 一致），不 panic、不 500。

use std::collections::{BTreeMap, HashMap};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::extract::rejection::JsonRejection;
use axum::extract::{Query, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{json, Map, Value};
use tokio::sync::Mutex as AsyncMutex;

use crate::action::{ActionConfig, InputDriver};
use crate::capture::{
    CaptureBackend, FrameBuffer, FrameDelta, FrameInfo, FrameSource, TripleBuffer,
};
use crate::game_window::{self, MatchConfig};
use crate::geometry::{Point, Rect};
use crate::protocol::{
    project_snapshot, ActionRequest, ActionResponse, DaemonEndpoint, Detection, InferRequest,
    ObservationSnapshot, VisionBackend, BRIDGE_SCHEMA_VERSION, LITE_OBSERVE_FIELDS,
};

/// 采集线程默认轮询间隔（毫秒）。
pub const DEFAULT_CAPTURE_INTERVAL_MS: u64 = 35;
/// 判定「画面未变化」的默认行均值阈值。
pub const DEFAULT_UNCHANGED_THRESHOLD: f32 = 1.0;
/// `wait_until` 缺省超时（秒）。
pub const DEFAULT_WAIT_UNTIL_TIMEOUT_S: f64 = 45.0;
/// `wait_until` 缺省轮询间隔（秒）。
pub const DEFAULT_WAIT_UNTIL_POLL_S: f64 = 0.08;
/// 采集错误文本最大保留长度。
const MAX_ERROR_TEXT: usize = 240;

// ---------------------------------------------------------------------------
// 帧存储（采集线程 -> HTTP 线程的交接点）
// ---------------------------------------------------------------------------

/// 采集线程发布的最近一帧与帧差。
#[derive(Debug, Default)]
struct FrameState {
    latest: Option<FrameBuffer>,
    delta: Option<FrameDelta>,
    info: Option<FrameInfo>,
    published: u64,
    errors: u64,
    last_error: Option<String>,
}

/// 采集管线共享状态（`Arc` 克隆廉价，内部单锁只保护「最近帧」这一小段临界区）。
#[derive(Clone, Debug, Default)]
pub struct FrameStore {
    inner: Arc<Mutex<FrameState>>,
}

impl FrameStore {
    /// 空存储。
    pub fn new() -> Self {
        Self::default()
    }

    /// 已发布帧数（单调递增，用作 `wait_until` 的起始基线）。
    pub fn published(&self) -> u64 {
        self.inner.lock().map(|s| s.published).unwrap_or(0)
    }

    /// 采集失败次数。
    pub fn errors(&self) -> u64 {
        self.inner.lock().map(|s| s.errors).unwrap_or(0)
    }

    /// 最近一次采集错误文本。
    pub fn last_error(&self) -> Option<String> {
        self.inner.lock().ok().and_then(|s| s.last_error.clone())
    }

    /// 最近一帧（帧数据 + 帧差 + 元信息）。
    pub fn latest(&self) -> Option<(FrameBuffer, Option<FrameDelta>, Option<FrameInfo>)> {
        let guard = self.inner.lock().ok()?;
        let frame = guard.latest.clone()?;
        Some((frame, guard.delta, guard.info))
    }

    /// 仅取帧号与帧差（`wait_until` 轮询的最轻量读取）。
    pub fn latest_meta(&self) -> Option<(u64, Option<FrameDelta>)> {
        let guard = self.inner.lock().ok()?;
        let frame = guard.latest.as_ref()?;
        Some((frame.frame_id, guard.delta))
    }

    /// 清空（`/reset`）。
    pub fn clear(&self) {
        if let Ok(mut guard) = self.inner.lock() {
            guard.latest = None;
            guard.delta = None;
            guard.info = None;
            guard.published = 0;
        }
    }

    fn publish(&self, frame: FrameBuffer, delta: Option<FrameDelta>, info: FrameInfo) {
        if let Ok(mut guard) = self.inner.lock() {
            guard.latest = Some(frame);
            guard.delta = delta;
            guard.info = Some(info);
            guard.published = guard.published.saturating_add(1);
            guard.last_error = None;
        }
    }

    fn record_error(&self, error: &str) {
        if let Ok(mut guard) = self.inner.lock() {
            guard.errors = guard.errors.saturating_add(1);
            let mut text = error.to_string();
            text.truncate(MAX_ERROR_TEXT);
            guard.last_error = Some(text);
        }
    }
}

// ---------------------------------------------------------------------------
// 后台采集任务
// ---------------------------------------------------------------------------

/// 后台采集线程句柄（`Drop` 时自动停止并 join）。
#[derive(Debug)]
pub struct CapturePipeline {
    stop: Arc<AtomicBool>,
    store: FrameStore,
    interval: Duration,
    backend: CaptureBackend,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl CapturePipeline {
    /// 启动采集线程：线程内部独占 [`TripleBuffer`] 的生产/消费两端。
    pub fn spawn(
        mut source: Box<dyn FrameSource>,
        store: FrameStore,
        interval: Duration,
        unchanged_threshold: f32,
        stop: Arc<AtomicBool>,
    ) -> Self {
        let backend = source.backend();
        let thread_store = store.clone();
        let thread_stop = Arc::clone(&stop);
        let handle = std::thread::Builder::new()
            .name("cw-capture".to_string())
            .spawn(move || {
                let mut buffer = TripleBuffer::<FrameBuffer>::new_with(|_| FrameBuffer::new(0, 0));
                let (mut producer, mut consumer) = buffer.split();
                let mut previous: Option<FrameBuffer> = None;
                while !thread_stop.load(Ordering::Relaxed) {
                    let tick = Instant::now();
                    match source.capture_into(producer.slot()) {
                        Ok(info) => {
                            producer.publish_filled();
                            if let Some(guard) = consumer.try_acquire() {
                                let frame = guard.clone();
                                drop(guard);
                                let delta = previous
                                    .as_ref()
                                    .map(|prev| frame.delta(prev, unchanged_threshold));
                                previous = Some(frame.clone());
                                thread_store.publish(frame, delta, info);
                            }
                        }
                        Err(err) => thread_store.record_error(&err.to_string()),
                    }
                    let elapsed = tick.elapsed();
                    if elapsed < interval {
                        std::thread::sleep(interval - elapsed);
                    }
                }
            })
            .ok();
        Self {
            stop,
            store,
            interval,
            backend,
            handle,
        }
    }

    /// 是否运行中。
    pub fn is_running(&self) -> bool {
        !self.stop.load(Ordering::Relaxed) && self.handle.is_some()
    }

    /// 实际生效的采集后端。
    pub fn backend(&self) -> CaptureBackend {
        self.backend
    }

    /// 采集间隔。
    pub fn interval(&self) -> Duration {
        self.interval
    }

    /// 关联的帧存储。
    pub fn store(&self) -> &FrameStore {
        &self.store
    }

    /// 停止采集并等待线程退出。
    pub fn stop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for CapturePipeline {
    fn drop(&mut self) {
        self.stop();
    }
}

// ---------------------------------------------------------------------------
// 快照构建器
// ---------------------------------------------------------------------------

/// 观测快照构建器：把一帧像素 + 帧差转换成协议 [`ObservationSnapshot`]。
///
/// 默认实现 [`HudSnapshotBuilder`] 只产生像素级 HUD（`hud.ocr=false`）；生产环境可挂接
/// Phase 3 的 [`VisionSnapshotBuilder`]，或用 mock 实现快速单测 HTTP 层。
pub trait SnapshotBuilder: Send + Sync {
    /// 构建快照。
    fn build(&self, frame: &FrameBuffer, delta: Option<&FrameDelta>) -> ObservationSnapshot;
}

/// 默认快照：无 OCR / 无推理时的安全兜底（`state.id="unknown"`、`hud.ocr=false`）。
#[derive(Clone, Copy, Debug, Default)]
pub struct HudSnapshotBuilder;

impl SnapshotBuilder for HudSnapshotBuilder {
    fn build(&self, frame: &FrameBuffer, delta: Option<&FrameDelta>) -> ObservationSnapshot {
        let mut snapshot = ObservationSnapshot::from_frame(frame);
        snapshot.source = "live".to_string();
        snapshot.state.insert("id".to_string(), json!("unknown"));
        snapshot.hud.insert("ocr".to_string(), json!(false));
        snapshot.hud.insert("vision".to_string(), json!(false));
        snapshot.hud.insert("in_action".to_string(), json!(false));
        snapshot.hud.insert("is_modal".to_string(), json!(false));
        snapshot.hud.insert("shop_open".to_string(), json!(false));
        snapshot
            .hud
            .insert("blank".to_string(), json!(frame.is_blank(2.0)));
        snapshot.diagnostics = Some(hud_diagnostics(frame, delta));
        snapshot
    }
}

/// 像素级诊断（与 `cw_observe(diagnostics)` 同形）。
pub fn hud_diagnostics(frame: &FrameBuffer, delta: Option<&FrameDelta>) -> Value {
    let (diff_mean, dhash_distance, unchanged) = match delta {
        Some(delta) => (delta.diff_mean, delta.dhash_distance, delta.unchanged),
        None => (0.0, 0, false),
    };
    json!({
        "frame_changed": !unchanged,
        "diff_mean": f64::from(diff_mean),
        "brightness": f64::from(frame.mean_brightness()),
        "dhash": format!("{:016x}", frame.dhash()),
        "dhash_distance": dhash_distance,
    })
}

/// 把 [`Detection`] 列表映射成语义句柄表（`front:i` / `bench:i` / `shop:i` / `bag:i` / `mineral:i` / `btn:*`）。
///
/// 同类检测按 `(top, left)` 阅读顺序排序后编号，与 Python 侧语义句柄编号规则一致。
pub fn apply_detections(snapshot: &mut ObservationSnapshot, detections: &[Detection]) {
    fn sorted(mut items: Vec<&Detection>) -> Vec<&Detection> {
        items.sort_by(|a, b| {
            (a.bbox.top, a.bbox.left)
                .cmp(&(b.bbox.top, b.bbox.left))
                .then_with(|| b.confidence.total_cmp(&a.confidence))
        });
        items
    }
    let by_label = |label: &str| -> Vec<&Detection> {
        sorted(
            detections
                .iter()
                .filter(|d| d.label == label)
                .collect::<Vec<_>>(),
        )
    };
    let mut counts: BTreeMap<String, i64> = BTreeMap::new();
    let mut fill = |bucket: &mut Vec<Value>, prefix: &str, items: Vec<&Detection>| {
        for det in items {
            let index = bucket.len();
            let mut value = det.to_value();
            if let Some(map) = value.as_object_mut() {
                map.insert("handle".to_string(), json!(format!("{prefix}:{index}")));
            }
            bucket.push(value);
        }
        if !bucket.is_empty() {
            counts.insert(prefix.to_string(), bucket.len() as i64);
        }
    };

    let mut front = Vec::new();
    fill(&mut front, "front", by_label("slot_front"));
    snapshot.board.front = front;

    let mut bench = Vec::new();
    fill(&mut bench, "bench", by_label("slot_bench"));
    snapshot.bench = bench;

    let mut shop = Vec::new();
    fill(&mut shop, "shop", by_label("slot_shop"));
    fill(&mut shop, "shop", by_label("slot_special_shop"));
    snapshot.shop = shop;

    let mut bag = Vec::new();
    fill(&mut bag, "bag", by_label("slot_item"));
    snapshot.bag = bag;

    let mut minerals = Vec::new();
    fill(&mut minerals, "mineral", by_label("drop_mineral"));
    snapshot.minerals = minerals;

    for det in detections {
        let label = det.label.as_str();
        if label.starts_with("btn_") || label.starts_with("num_") || label == "slot_partner" {
            snapshot
                .buttons
                .insert(format!("btn:{label}"), det.to_value());
            *counts.entry("buttons".to_string()).or_insert(0) += 1;
        }
    }

    let best = |label: &str| -> Option<f64> {
        detections
            .iter()
            .filter(|d| d.label == label)
            .map(|d| f64::from(d.confidence))
            .fold(None, |acc, v| Some(acc.map_or(v, |m: f64| m.max(v))))
    };

    snapshot.hud.insert("vision".to_string(), json!(true));
    snapshot.hud.insert("ocr".to_string(), json!(false));
    snapshot
        .hud
        .insert("detections".to_string(), json!(detections.len() as i64));
    snapshot.hud.insert(
        "board_units".to_string(),
        json!((snapshot.board.front.len() + snapshot.bench.len()) as i64),
    );
    snapshot.hud.insert(
        "battle_visible".to_string(),
        json!(best("btn_battle").is_some()),
    );
    snapshot.hud.insert(
        "battle_conf".to_string(),
        json!(best("btn_battle").unwrap_or(0.0)),
    );
    snapshot
        .hud
        .insert("shop_open".to_string(), json!(!snapshot.shop.is_empty()));
    snapshot.hud.insert(
        "in_action".to_string(),
        json!(!snapshot.shop.is_empty() && snapshot.board.front.is_empty()),
    );
    snapshot
        .hud
        .insert("is_modal".to_string(), json!(!snapshot.modal.is_empty()));
    snapshot.hud.insert(
        "class_counts".to_string(),
        Value::Object(
            counts
                .iter()
                .map(|(k, v)| (k.clone(), json!(v)))
                .collect::<Map<String, Value>>(),
        ),
    );
    snapshot.state.insert("id".to_string(), json!("vision"));
}

/// Phase 3 快照构建器：把 [`VisionBackend`] 的检测结果写进协议快照。
pub struct VisionSnapshotBuilder<B: VisionBackend> {
    backend: Arc<B>,
    request: InferRequest,
}

impl<B: VisionBackend> std::fmt::Debug for VisionSnapshotBuilder<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VisionSnapshotBuilder")
            .field("backend", &self.backend.name())
            .field("request", &self.request)
            .finish()
    }
}

impl<B: VisionBackend> VisionSnapshotBuilder<B> {
    /// 以推理后端构造。
    pub fn new(backend: Arc<B>) -> Self {
        Self {
            backend,
            request: InferRequest::default(),
        }
    }

    /// 覆盖推理请求（阈值 / 类别过滤 / 最大检测数）。
    pub fn with_request(mut self, request: InferRequest) -> Self {
        self.request = request;
        self
    }

    /// 后端名称。
    pub fn backend_name(&self) -> &str {
        self.backend.name()
    }
}

impl<B: VisionBackend> SnapshotBuilder for VisionSnapshotBuilder<B> {
    fn build(&self, frame: &FrameBuffer, delta: Option<&FrameDelta>) -> ObservationSnapshot {
        let mut snapshot = HudSnapshotBuilder.build(frame, delta);
        match self.backend.infer(frame, &self.request) {
            Ok(detections) => apply_detections(&mut snapshot, &detections),
            Err(err) => {
                snapshot
                    .hud
                    .insert("vision_error".to_string(), json!(err.to_string()));
            }
        }
        snapshot
    }
}

// ---------------------------------------------------------------------------
// SSOT 查询
// ---------------------------------------------------------------------------

/// 只读 SSOT 查询请求。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct QueryRequest {
    /// 查询类型：`summary` / `role` / `bond` / `item`
    pub kind: String,
    /// 角色 / 羁绊 / 装备名
    pub name: String,
    /// 羁绊过滤（`role` 列表）
    pub bond: String,
    /// 最大返回条数
    pub limit: usize,
}

impl QueryRequest {
    /// 从 `/query` 请求体解析（缺省 `kind="summary"`、`limit=10`）。
    pub fn from_value(body: &Value) -> Self {
        let text = |key: &str| {
            body.get(key)
                .and_then(Value::as_str)
                .unwrap_or_default()
                .trim()
                .to_string()
        };
        let limit = body
            .get("limit")
            .and_then(Value::as_i64)
            .filter(|v| *v > 0)
            .unwrap_or(10) as usize;
        Self {
            kind: text("kind").to_lowercase(),
            name: text("name"),
            bond: text("bond"),
            limit,
        }
    }

    /// 归一化后的查询类型。
    pub fn normalized_kind(&self) -> &str {
        if self.kind.is_empty() {
            "summary"
        } else {
            self.kind.as_str()
        }
    }
}

/// `/query` 实现方（默认 [`EmptyQueryProvider`]，生产用 [`SsotQueryProvider`]）。
pub trait QueryProvider: Send + Sync {
    /// 执行只读查询，返回协议 JSON。
    fn query(&self, request: &QueryRequest) -> Value;
}

/// 未挂载 SSOT 时的安全兜底：返回 `ok=false` 而非报错。
#[derive(Clone, Copy, Debug, Default)]
pub struct EmptyQueryProvider;

impl QueryProvider for EmptyQueryProvider {
    fn query(&self, request: &QueryRequest) -> Value {
        json!({
            "ok": false,
            "kind": request.normalized_kind(),
            "error": "SSOT 数据未加载（daemon 未指定 --data-dir）",
        })
    }
}

/// 基于 `autochess/data/*.json` 的只读 Season 2 SSOT 查询实现。
#[derive(Clone, Debug, Default)]
pub struct SsotQueryProvider {
    characters: Vec<Value>,
    bonds: Vec<Value>,
    equipment: Vec<Value>,
    data_dir: String,
}

impl SsotQueryProvider {
    /// 从数据目录加载（缺失文件按空表处理，不影响其余查询）。
    pub fn load(dir: impl AsRef<std::path::Path>) -> Self {
        let dir = dir.as_ref();
        Self {
            characters: load_json_array(&dir.join("characters.json")),
            bonds: load_json_array(&dir.join("bonds.json")),
            equipment: load_json_array(&dir.join("equipment.json")),
            data_dir: dir.to_string_lossy().into_owned(),
        }
    }

    /// 角色数量。
    pub fn character_count(&self) -> usize {
        self.characters.len()
    }

    /// 羁绊数量。
    pub fn bond_count(&self) -> usize {
        self.bonds.len()
    }

    /// 装备数量。
    pub fn equipment_count(&self) -> usize {
        self.equipment.len()
    }

    /// 数据目录。
    pub fn data_dir(&self) -> &str {
        &self.data_dir
    }

    fn role_entry(character: &Value) -> Value {
        let name = character.get("name").and_then(Value::as_str).unwrap_or("");
        let cost = character.get("cost").and_then(Value::as_i64).unwrap_or(0);
        let mut bonds: Vec<String> = Vec::new();
        if let Some(items) = character.get("multi_bonds").and_then(Value::as_array) {
            for item in items {
                if let Some(bond) = item.get("name").and_then(Value::as_str) {
                    bonds.push(bond.to_string());
                }
            }
        }
        if let Some(bond) = character
            .get("single_bond")
            .and_then(|v| v.get("name"))
            .and_then(Value::as_str)
        {
            if !bonds.iter().any(|b| b == bond) {
                bonds.push(bond.to_string());
            }
        }
        json!({
            "name": name,
            "cost": cost,
            "bonds": bonds,
            "position": character.get("position").cloned().unwrap_or(json!("")),
            "tags": character.get("tags").cloned().unwrap_or(json!([])),
            "recommended_items": character.get("recommended_items").cloned().unwrap_or(json!([])),
            "base_score": character.get("base_score").cloned().unwrap_or(json!(0)),
        })
    }

    fn find_character(&self, query: &str) -> Option<&Value> {
        let query = query.trim().to_lowercase();
        if query.is_empty() {
            return None;
        }
        let direct = self.characters.iter().find(|c| {
            c.get("name")
                .and_then(Value::as_str)
                .map(|n| n.to_lowercase() == query)
                .unwrap_or(false)
        });
        if direct.is_some() {
            return direct;
        }
        self.characters.iter().find(|c| {
            let name_hit = c
                .get("name")
                .and_then(Value::as_str)
                .map(|n| n.to_lowercase().contains(&query))
                .unwrap_or(false);
            let alias_hit = c
                .get("aliases")
                .and_then(Value::as_array)
                .map(|aliases| {
                    aliases.iter().any(|a| {
                        a.as_str()
                            .map(|a| a.to_lowercase() == query)
                            .unwrap_or(false)
                    })
                })
                .unwrap_or(false);
            name_hit || alias_hit
        })
    }
}

impl QueryProvider for SsotQueryProvider {
    fn query(&self, request: &QueryRequest) -> Value {
        match request.normalized_kind() {
            "summary" => json!({
                "ok": true,
                "season": "season_2",
                "characters_count": self.characters.len(),
                "bonds_count": self.bonds.len(),
                "equipment_count": self.equipment.len(),
                "data_dir": self.data_dir,
            }),
            "role" => {
                if request.name.is_empty() {
                    let mut roles: Vec<Value> = self
                        .characters
                        .iter()
                        .filter(|c| {
                            request.bond.is_empty()
                                || c.get("multi_bonds")
                                    .and_then(Value::as_array)
                                    .map(|items| {
                                        items.iter().any(|item| {
                                            item.get("name").and_then(Value::as_str)
                                                == Some(request.bond.as_str())
                                        })
                                    })
                                    .unwrap_or(false)
                        })
                        .map(Self::role_entry)
                        .collect();
                    roles.sort_by(|a, b| {
                        let ka = (
                            a.get("cost").and_then(Value::as_i64).unwrap_or(0),
                            a.get("name").and_then(Value::as_str).unwrap_or("").to_string(),
                        );
                        let kb = (
                            b.get("cost").and_then(Value::as_i64).unwrap_or(0),
                            b.get("name").and_then(Value::as_str).unwrap_or("").to_string(),
                        );
                        ka.cmp(&kb)
                    });
                    let total = roles.len();
                    roles.truncate(request.limit.max(1));
                    json!({ "ok": true, "count": total, "roles": roles })
                } else {
                    match self.find_character(&request.name) {
                        Some(character) => json!({ "ok": true, "role": Self::role_entry(character) }),
                        None => json!({
                            "ok": false,
                            "error": format!("未找到角色: {}", request.name),
                            "suggestions": self
                                .characters
                                .iter()
                                .filter_map(|c| c.get("name").and_then(Value::as_str))
                                .filter(|n| n.contains(request.name.as_str()))
                                .take(5)
                                .collect::<Vec<_>>(),
                        }),
                    }
                }
            }
            "bond" => {
                let target = if request.name.is_empty() {
                    request.bond.clone()
                } else {
                    request.name.clone()
                };
                if target.is_empty() {
                    let mut listed: Vec<Value> = self
                        .bonds
                        .iter()
                        .map(|b| {
                            json!({
                                "name": b.get("name").cloned().unwrap_or(json!("")),
                                "breakpoints": b.get("breakpoints").cloned().unwrap_or(json!([])),
                                "type": b.get("type").cloned().unwrap_or(json!("")),
                                "character_count": b.get("character_count").cloned().unwrap_or(json!(0)),
                            })
                        })
                        .collect();
                    listed.truncate(request.limit.max(1));
                    return json!({ "ok": true, "count": self.bonds.len(), "bonds": listed });
                }
                match self.bonds.iter().find(|b| {
                    b.get("name")
                        .and_then(Value::as_str)
                        .map(|n| n == target)
                        .unwrap_or(false)
                }) {
                    Some(bond) => json!({
                        "ok": true,
                        "bond": {
                            "name": bond.get("name").cloned().unwrap_or(json!("")),
                            "breakpoints": bond.get("breakpoints").cloned().unwrap_or(json!([])),
                            "tier_effects": bond.get("tier_effects").cloned().unwrap_or(json!([])),
                            "characters": bond.get("characters").cloned().unwrap_or(json!([])),
                            "type": bond.get("type").cloned().unwrap_or(json!("")),
                            "description": bond.get("description").cloned().unwrap_or(json!("")),
                        },
                    }),
                    None => json!({ "ok": false, "error": format!("未找到羁绊: {target}") }),
                }
            }
            "item" => match self.equipment.iter().find(|item| {
                item.get("name")
                    .and_then(Value::as_str)
                    .map(|n| n == request.name)
                    .unwrap_or(false)
            }) {
                Some(item) => json!({ "ok": true, "item": item }),
                None => json!({ "ok": false, "error": format!("未找到装备: {}", request.name) }),
            },
            other => json!({
                "ok": false,
                "error": format!("不支持的查询类型: {other}"),
                "supported": ["summary", "role", "bond", "item"],
            }),
        }
    }
}

fn load_json_array(path: &std::path::Path) -> Vec<Value> {
    let Ok(text) = std::fs::read_to_string(path) else {
        return Vec::new();
    };
    match serde_json::from_str::<Value>(&text) {
        Ok(Value::Array(items)) => items,
        _ => Vec::new(),
    }
}

// ---------------------------------------------------------------------------
// 守护进程配置
// ---------------------------------------------------------------------------

/// 守护进程配置（CLI / 测试注入）。
#[derive(Clone, Debug)]
pub struct DaemonConfig {
    /// 监听端点
    pub endpoint: DaemonEndpoint,
    /// 演练模式（只记录不注入）
    pub dry_run: bool,
    /// 是否强制游戏窗口前台
    pub require_foreground: bool,
    /// 采集后端选择
    pub capture_backend: CaptureBackend,
    /// 采集轮询间隔
    pub capture_interval: Duration,
    /// `unchanged` 判定阈值
    pub unchanged_threshold: f32,
    /// 窗口匹配配置
    pub match_config: MatchConfig,
    /// 离线 SSOT 数据目录（`--data-dir`）
    pub data_dir: Option<PathBuf>,
    /// ONNX YOLO 模型路径（`--yolo-model`）
    pub yolo_model: Option<PathBuf>,
    /// ONNX Runtime 动态库路径（`--ort-dylib`）
    pub ort_dylib: Option<PathBuf>,
}

impl Default for DaemonConfig {
    fn default() -> Self {
        Self {
            endpoint: DaemonEndpoint::default(),
            dry_run: false,
            require_foreground: true,
            capture_backend: CaptureBackend::Auto,
            capture_interval: Duration::from_millis(DEFAULT_CAPTURE_INTERVAL_MS),
            unchanged_threshold: DEFAULT_UNCHANGED_THRESHOLD,
            match_config: MatchConfig::default(),
            data_dir: None,
            yolo_model: None,
            ort_dylib: None,
        }
    }
}

impl DaemonConfig {
    /// 演练模式配置（无窗口也可启动）。
    pub fn dry_run() -> Self {
        Self {
            dry_run: true,
            require_foreground: false,
            ..Self::default()
        }
    }

    /// 监听地址字符串。
    pub fn listen_addr(&self) -> String {
        format!("{}:{}", self.endpoint.host, self.endpoint.port)
    }

    /// 构造输入驱动配置。
    pub fn action_config(&self) -> ActionConfig {
        let mut cfg = if self.dry_run {
            ActionConfig::dry_run()
        } else {
            ActionConfig::default()
        };
        cfg.require_foreground = self.require_foreground;
        cfg
    }
}

// ---------------------------------------------------------------------------
// 观测请求
// ---------------------------------------------------------------------------

/// `/observe` 请求（对齐 Python `bridge.observe` 关键字参数）。
#[derive(Clone, Debug, Default)]
pub struct ObserveRequest {
    /// 是否走 `LITE_OBSERVE_FIELDS` 投影
    pub lite: bool,
    /// 点路径投影白名单（`lite` 优先）
    pub fields: Vec<String>,
    /// 客户端已持有的帧号（相同则直接 `unchanged=true`）
    pub frame_id: Option<u64>,
    /// 离线图像路径（存在则跳过实时采集）
    pub image_path: Option<String>,
    /// 附带像素诊断
    pub diagnostics: bool,
    /// 是否运行 OCR（Rust 侧未接 PaddleOCR，恒为 false）
    pub run_ocr: bool,
    /// 是否附带只读提示（预留）
    pub with_hints: bool,
    /// 紧凑模式（预留）
    pub compact: bool,
    /// 保存标注图路径（预留）
    pub save_annotated: Option<String>,
}

impl ObserveRequest {
    /// 从 `/observe` 请求体解析。
    pub fn from_value(body: &Value) -> Self {
        let bool_of = |key: &str, default: bool| -> bool {
            body.get(key).and_then(Value::as_bool).unwrap_or(default)
        };
        let string_of = |key: &str| -> Option<String> {
            body.get(key)
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|v| !v.is_empty())
                .map(str::to_string)
        };
        let fields = body
            .get("fields")
            .and_then(Value::as_array)
            .map(|items| {
                items
                    .iter()
                    .filter_map(Value::as_str)
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default();
        Self {
            lite: bool_of("lite", false),
            fields,
            frame_id: body.get("frame_id").and_then(Value::as_u64),
            image_path: string_of("image_path").or_else(|| string_of("image")),
            diagnostics: bool_of("diagnostics", false),
            run_ocr: bool_of("run_ocr", true),
            with_hints: bool_of("with_hints", false),
            compact: bool_of("compact", true),
            save_annotated: string_of("save_annotated"),
        }
    }

    /// 是否请求字段投影。
    pub fn wants_projection(&self) -> bool {
        self.lite || !self.fields.is_empty()
    }
}

fn project_value(value: &Value, request: &ObserveRequest) -> Value {
    if request.lite {
        return project_snapshot(value, &LITE_OBSERVE_FIELDS);
    }
    if request.fields.is_empty() {
        return value.clone();
    }
    let paths: Vec<&str> = request.fields.iter().map(String::as_str).collect();
    project_snapshot(value, &paths)
}

// ---------------------------------------------------------------------------
// 动作参数解析
// ---------------------------------------------------------------------------

fn param_point(request: &ActionRequest, x_key: &str, y_key: &str) -> Result<Point, String> {
    let x = request
        .param_f64(x_key)
        .ok_or_else(|| format!("缺少参数 {x_key}"))?;
    let y = request
        .param_f64(y_key)
        .ok_or_else(|| format!("缺少参数 {y_key}"))?;
    Ok(Point::new(x.round() as i32, y.round() as i32))
}

fn param_rect(request: &ActionRequest, key: &str) -> Result<Rect, String> {
    let value = match request.param(key).cloned() {
        Some(value) => value,
        None => {
            if request.param("x1").is_none() {
                return Err(format!("缺少参数 {key}"));
            }
            json!([
                request.param_f64("x1").unwrap_or(0.0),
                request.param_f64("y1").unwrap_or(0.0),
                request.param_f64("x2").unwrap_or(0.0),
                request.param_f64("y2").unwrap_or(0.0),
            ])
        }
    };
    let values: Vec<f64> = match &value {
        Value::Array(items) => items.iter().filter_map(Value::as_f64).collect(),
        Value::Object(map) => ["x1", "y1", "x2", "y2"]
            .iter()
            .filter_map(|k| map.get(*k).and_then(Value::as_f64))
            .collect(),
        _ => Vec::new(),
    };
    if values.len() < 4 {
        return Err(format!("参数 {key} 需要 4 个数值"));
    }
    let rect = Rect::new(
        values[0].round() as i32,
        values[1].round() as i32,
        values[2].round() as i32,
        values[3].round() as i32,
    );
    if rect.right <= rect.left || rect.bottom <= rect.top {
        return Err(format!("参数 {key} 是退化矩形"));
    }
    Ok(rect)
}

/// 键名 -> 虚拟键码（大小写不敏感，支持 `v`/`esc`/`space`/`enter`/`tab`/`f1`/`0-9`/数字键码）。
pub fn virtual_key_code(raw: &str) -> Option<u16> {
    let key = raw.trim().to_ascii_lowercase();
    if key.is_empty() {
        return None;
    }
    let named: Option<u16> = match key.as_str() {
        "v" | "key_v" => Some(crate::action::VK_V),
        "esc" | "escape" => Some(crate::action::VK_ESCAPE),
        "space" => Some(crate::action::VK_SPACE),
        "enter" | "return" => Some(crate::action::VK_RETURN),
        "shift" => Some(crate::action::VK_SHIFT),
        "tab" => Some(0x09),
        "pause" => Some(crate::action::VK_PAUSE),
        "backspace" => Some(0x08),
        _ => None,
    };
    if named.is_some() {
        return named;
    }
    if key.len() == 1 {
        let ch = key.chars().next()?;
        if ch.is_ascii_alphabetic() {
            return Some(ch.to_ascii_uppercase() as u16);
        }
        if ch.is_ascii_digit() {
            return Some(ch as u16);
        }
    }
    if let Some(rest) = key.strip_prefix('f') {
        if let Ok(index) = rest.parse::<u16>() {
            if (1..=24).contains(&index) {
                return Some(0x70 + index - 1);
            }
        }
    }
    key.parse::<u16>().ok()
}

// ---------------------------------------------------------------------------
// 动作 + 观测聚合引擎
// ---------------------------------------------------------------------------

/// 动作 + 观测聚合引擎（进程内唯一可变状态，HTTP 层以异步互斥锁串行化）。
pub struct BridgeEngine {
    store: FrameStore,
    input: Box<dyn InputDriver>,
    builder: Arc<dyn SnapshotBuilder>,
    query: Arc<dyn QueryProvider>,
    dry_run: bool,
    cache: Option<CachedObservation>,
    actions: u64,
    observations: u64,
    unchanged_hits: u64,
}

#[derive(Clone, Debug)]
struct CachedObservation {
    dhash: u64,
    base: Value,
}

impl std::fmt::Debug for BridgeEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BridgeEngine")
            .field("dry_run", &self.dry_run)
            .field("actions", &self.actions)
            .field("observations", &self.observations)
            .field("unchanged_hits", &self.unchanged_hits)
            .finish()
    }
}

impl BridgeEngine {
    /// 组装引擎。
    pub fn new(
        store: FrameStore,
        input: Box<dyn InputDriver>,
        builder: Arc<dyn SnapshotBuilder>,
        query: Arc<dyn QueryProvider>,
        dry_run: bool,
    ) -> Self {
        Self {
            store,
            input,
            builder,
            query,
            dry_run,
            cache: None,
            actions: 0,
            observations: 0,
            unchanged_hits: 0,
        }
    }

    /// 动作计数。
    pub fn action_count(&self) -> u64 {
        self.actions
    }

    /// 观测计数。
    pub fn observation_count(&self) -> u64 {
        self.observations
    }

    /// `unchanged` 命中次数。
    pub fn unchanged_hits(&self) -> u64 {
        self.unchanged_hits
    }

    /// 演练记录条数（真实驱动恒为 0）。
    pub fn dry_run_records(&self) -> usize {
        self.input.records().len()
    }

    /// 演练记录 JSON。
    pub fn dry_run_records_json(&self) -> Value {
        Value::Array(
            self.input
                .records()
                .iter()
                .map(|record| serde_json::to_value(record).unwrap_or(Value::Null))
                .collect(),
        )
    }

    /// 清空缓存与计数（`/reset`）。
    pub fn reset(&mut self) {
        self.cache = None;
        self.actions = 0;
        self.observations = 0;
        self.unchanged_hits = 0;
    }

    /// 快照构建器引用（`wait_until` 复用同一份实现）。
    pub fn builder(&self) -> Arc<dyn SnapshotBuilder> {
        Arc::clone(&self.builder)
    }

    /// 执行一次观测。
    pub fn observe(&mut self, request: &ObserveRequest) -> Value {
        self.observations = self.observations.saturating_add(1);

        let (frame, delta) = match request.image_path.as_deref() {
            Some(path) => match crate::capture::frame_from_image_file(path) {
                Ok(frame) => (frame, None),
                Err(err) => {
                    return json!({
                        "ok": false,
                        "error": err.to_string(),
                        "image_path": path,
                    })
                }
            },
            None => match self.store.latest() {
                Some((frame, delta, _)) => (frame, delta),
                None => {
                    return json!({
                        "ok": false,
                        "error": "尚未采集到任何帧（窗口未找到或采集后端未就绪）",
                        "frame_id": 0,
                    })
                }
            },
        };

        let dhash = frame.dhash();
        let mut unchanged = false;
        let mut base = match &self.cache {
            Some(cache) if cache.dhash == dhash && request.image_path.is_none() => {
                unchanged = true;
                self.unchanged_hits = self.unchanged_hits.saturating_add(1);
                cache.base.clone()
            }
            _ => self.builder.build(&frame, delta.as_ref()).to_value(),
        };

        // 客户端显式给出的 frame_id 与当前帧一致时同样视为「未变化」
        if request.frame_id == Some(frame.frame_id) {
            unchanged = true;
        }

        if let Some(map) = base.as_object_mut() {
            map.insert("ok".to_string(), json!(true));
            map.insert("frame_id".to_string(), json!(frame.frame_id));
            map.insert("timestamp".to_string(), json!(frame.timestamp_ms / 1000.0));
            map.insert("unchanged".to_string(), json!(unchanged));
            if request.diagnostics {
                map.insert(
                    "diagnostics".to_string(),
                    hud_diagnostics(&frame, delta.as_ref()),
                );
            }
        }

        self.cache = Some(CachedObservation {
            dhash,
            base: base.clone(),
        });

        project_value(&base, request)
    }

    /// 执行一次 `/query`。
    pub fn query(&self, request: &QueryRequest) -> Value {
        self.query.query(request)
    }
}

impl BridgeEngine {
    /// 语义化动作分派（`InputDriver` 注入 + 参数校验 + 标准化回执）。
    pub fn dispatch(&mut self, request: &ActionRequest) -> ActionResponse {
        self.actions = self.actions.saturating_add(1);
        let action = request.action.clone();
        match action.as_str() {
            "focus" => match self.input.focus() {
                Ok(()) => self.ok(&action, "已请求游戏窗口置前"),
                Err(err) => self.fail(&action, err.to_string(), "focus_failed"),
            },
            "move_to" => match param_point(request, "x", "y") {
                Ok(point) => match self.input.move_to(point) {
                    Ok(()) => self.ok(&action, format!("移动到 ({}, {})", point.x, point.y)),
                    Err(err) => self.fail(&action, err.to_string(), "move_failed"),
                },
                Err(err) => self.fail(&action, err, "invalid_params"),
            },
            "click" => match param_point(request, "x", "y") {
                Ok(point) => self.click_point(&action, point),
                Err(err) => self.fail(&action, err, "invalid_params"),
            },
            "click_rect" => match param_rect(request, "rect") {
                Ok(rect) => match self
                    .input
                    .click_rect(rect, crate::action::ClickButton::Left)
                {
                    Ok(()) => {
                        let center = rect.center();
                        self.ok(
                            &action,
                            format!(
                                "矩形点击 {}x{} -> ({}, {})",
                                rect.width(),
                                rect.height(),
                                center.x,
                                center.y
                            ),
                        )
                    }
                    Err(err) => self.fail(&action, err.to_string(), "click_failed"),
                },
                Err(err) => self.fail(&action, err, "invalid_params"),
            },
            "drag" => match (param_point(request, "x1", "y1"), param_point(request, "x2", "y2")) {
                (Ok(from), Ok(to)) => match self.input.drag(from, to) {
                    Ok(()) => self.ok(
                        &action,
                        format!("拖拽 ({}, {}) -> ({}, {})", from.x, from.y, to.x, to.y),
                    ),
                    Err(err) => self.fail(&action, err.to_string(), "drag_failed"),
                },
                (Err(err), _) | (_, Err(err)) => self.fail(&action, err, "invalid_params"),
            },
            "press_key" => {
                let raw = request
                    .param_str("key")
                    .or_else(|| request.param_str("vk"))
                    .unwrap_or("")
                    .to_string();
                match virtual_key_code(&raw) {
                    Some(vk) => match self.input.press_key(vk) {
                        Ok(()) => self.ok(&action, format!("按键 {raw} (vk=0x{vk:02X})")),
                        Err(err) => self.fail(&action, err.to_string(), "key_failed"),
                    },
                    None => self.fail(&action, format!("无法识别的按键: {raw}"), "invalid_params"),
                }
            }
            "scroll" => {
                let delta = request
                    .param_i64("delta")
                    .or_else(|| request.param_i64("clicks"))
                    .unwrap_or(0) as i32;
                match self.input.scroll(delta) {
                    Ok(()) => self.ok(&action, format!("滚轮 {delta}")),
                    Err(err) => self.fail(&action, err.to_string(), "scroll_failed"),
                }
            }
            "wait_until" => self.fail(
                &action,
                "wait_until 需经守护进程异步分派执行",
                "unsupported_sync",
            ),
            "" => self.fail(&action, "缺少 action 字段", "missing_action"),
            other => self.fail(other, format!("未知动作: {other}"), "unknown_action"),
        }
    }
}

impl BridgeEngine {
    fn click_point(&mut self, action: &str, point: Point) -> ActionResponse {
        match self.input.click(point, crate::action::ClickButton::Left) {
            Ok(()) => self.ok(action, format!("点击 ({}, {})", point.x, point.y)),
            Err(err) => self.fail(action, err.to_string(), "click_failed"),
        }
    }

    fn ok(&self, action: &str, message: impl Into<String>) -> ActionResponse {
        let mut response = ActionResponse::success(action, message);
        response.dry_run = self.dry_run;
        response
            .detail
            .insert("records".to_string(), json!(self.input.records().len()));
        response
    }

    fn fail(
        &self,
        action: &str,
        message: impl Into<String>,
        reason: impl Into<String>,
    ) -> ActionResponse {
        let mut response = ActionResponse::failure(action, message, reason);
        response.dry_run = self.dry_run;
        response
            .detail
            .insert("records".to_string(), json!(self.input.records().len()));
        response
    }
}

// ---------------------------------------------------------------------------
// 守护进程状态
// ---------------------------------------------------------------------------

/// 进程是否以管理员权限运行。
#[cfg(windows)]
pub fn is_process_elevated() -> bool {
    use windows::Win32::Foundation::CloseHandle;
    use windows::Win32::Security::{
        GetTokenInformation, TokenElevation, TOKEN_ELEVATION, TOKEN_QUERY,
    };
    use windows::Win32::System::Threading::{GetCurrentProcess, OpenProcessToken};

    // SAFETY: 句柄来自 OpenProcessToken 并在此处显式关闭；输出缓冲区大小由类型给定。
    unsafe {
        let mut token = windows::Win32::Foundation::HANDLE::default();
        if OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut token).is_err() {
            return false;
        }
        let mut elevation = TOKEN_ELEVATION::default();
        let mut returned = 0u32;
        let query = GetTokenInformation(
            token,
            TokenElevation,
            Some(&mut elevation as *mut _ as *mut _),
            std::mem::size_of::<TOKEN_ELEVATION>() as u32,
            &mut returned,
        );
        let _ = CloseHandle(token);
        query.is_ok() && elevation.TokenIsElevated != 0
    }
}

/// 进程是否以管理员权限运行（非 Windows 恒为 false）。
#[cfg(not(windows))]
pub fn is_process_elevated() -> bool {
    false
}

struct DaemonInner {
    config: DaemonConfig,
    store: FrameStore,
    engine: AsyncMutex<BridgeEngine>,
    builder: Arc<dyn SnapshotBuilder>,
    pipeline: Mutex<Option<CapturePipeline>>,
    stop: Arc<AtomicBool>,
    started: Instant,
    started_unix: f64,
    shutdown: Arc<AtomicBool>,
}

/// 守护进程共享状态（`Clone` 廉价，可直接作为 axum `State`）。
#[derive(Clone)]
pub struct DaemonState {
    inner: Arc<DaemonInner>,
}

impl std::fmt::Debug for DaemonState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DaemonState")
            .field("endpoint", &self.inner.config.endpoint)
            .field("dry_run", &self.inner.config.dry_run)
            .finish()
    }
}

impl DaemonState {
    /// 以配置构造（不启动采集线程，需调用 [`DaemonState::start_capture`]）。
    pub fn new(config: DaemonConfig) -> Self {
        Self::builder(config).build()
    }

    /// 以配置 + 演练 mock 帧源构造（单测/离线演示）。
    pub fn with_mock(config: DaemonConfig, width: u32, height: u32) -> Self {
        let state = Self::builder(config).build();
        state.start_capture(Box::new(crate::capture::MockFrameSource::new(width, height)));
        state
    }

    /// 构造器。
    pub fn builder(config: DaemonConfig) -> DaemonBuilder {
        DaemonBuilder::new(config)
    }

    /// 当前配置。
    pub fn config(&self) -> &DaemonConfig {
        &self.inner.config
    }

    /// 帧存储句柄。
    pub fn store(&self) -> FrameStore {
        self.inner.store.clone()
    }

    /// 启动后台采集线程（重复调用会先停止旧线程）。
    pub fn start_capture(&self, source: Box<dyn FrameSource>) {
        self.stop_capture();
        let pipeline = CapturePipeline::spawn(
            source,
            self.inner.store.clone(),
            self.inner.config.capture_interval,
            self.inner.config.unchanged_threshold,
            Arc::clone(&self.inner.stop),
        );
        if let Ok(mut guard) = self.inner.pipeline.lock() {
            *guard = Some(pipeline);
        }
    }

    /// 停止后台采集线程。
    pub fn stop_capture(&self) {
        if let Ok(mut guard) = self.inner.pipeline.lock() {
            if let Some(mut pipeline) = guard.take() {
                pipeline.stop();
            }
        }
    }

    /// 采集是否运行中。
    pub fn is_capturing(&self) -> bool {
        self.inner
            .pipeline
            .lock()
            .map(|guard| guard.as_ref().map(CapturePipeline::is_running).unwrap_or(false))
            .unwrap_or(false)
    }

    /// 实际生效的采集后端。
    pub fn capture_backend(&self) -> CaptureBackend {
        self.inner
            .pipeline
            .lock()
            .ok()
            .and_then(|guard| guard.as_ref().map(CapturePipeline::backend))
            .unwrap_or(CaptureBackend::Mock)
    }

    /// 进程运行时长（秒）。
    pub fn uptime_s(&self) -> f64 {
        self.inner.started.elapsed().as_secs_f64()
    }

    /// `/health` 响应体。
    pub fn health(&self) -> Value {
        json!({
            "ok": true,
            "status": "ok",
            "schema_version": BRIDGE_SCHEMA_VERSION,
            "version": crate::VERSION,
            "pid": std::process::id(),
            "uptime_s": self.uptime_s(),
            "dry_run": self.inner.config.dry_run,
            "daemon": {"running": true},
        })
    }

    /// `/status` 响应体。
    pub async fn status(&self, lite: bool) -> Value {
        let probe = game_window::probe_game_window(&self.inner.config.match_config);
        let window = json!({
            "found": probe.found(),
            "foreground": probe.is_foreground,
            "hwnd": probe.hwnd,
            "title": probe.title,
            "pid": probe.pid,
            "minimized": probe.minimized,
            "size": [probe.w, probe.h],
            "dpi": probe.dpi,
        });
        let engine = self.inner.engine.lock().await;
        let endpoint = &self.inner.config.endpoint;
        if lite {
            return json!({
                "ok": true,
                "schema_version": BRIDGE_SCHEMA_VERSION,
                "window": {"found": probe.found(), "foreground": probe.is_foreground},
                "admin": is_process_elevated(),
                "dry_run": self.inner.config.dry_run,
                "daemon": {"running": true},
                "capture": {
                    "running": self.is_capturing(),
                    "backend": self.capture_backend().as_str(),
                    "frames": self.inner.store.published(),
                },
            });
        }
        let capture_info = self
            .inner
            .store
            .latest()
            .and_then(|(_, delta, info)| {
                info.map(|info| {
                    json!({
                        "backend": info.backend.as_str(),
                        "width": info.width,
                        "height": info.height,
                        "frame_id": info.frame_id,
                        "unchanged": delta.map(|d| d.unchanged).unwrap_or(false),
                        "diff_mean": delta.map(|d| f64::from(d.diff_mean)).unwrap_or(0.0),
                    })
                })
            })
            .unwrap_or(Value::Null);
        json!({
            "ok": true,
            "schema_version": BRIDGE_SCHEMA_VERSION,
            "version": crate::VERSION,
            "pid": std::process::id(),
            "uptime_s": self.uptime_s(),
            "window": window,
            "admin": is_process_elevated(),
            "dry_run": self.inner.config.dry_run,
            "daemon": {
                "running": true,
                "host": endpoint.host,
                "port": endpoint.port,
                "started_unix": self.inner.started_unix,
            },
            "capture": {
                "running": self.is_capturing(),
                "backend": self.capture_backend().as_str(),
                "interval_ms": self.inner.config.capture_interval.as_millis() as u64,
                "frames": self.inner.store.published(),
                "errors": self.inner.store.errors(),
                "last_error": self.inner.store.last_error(),
                "latest": capture_info,
            },
            "engine": {
                "actions": engine.action_count(),
                "observations": engine.observation_count(),
                "unchanged_hits": engine.unchanged_hits(),
                "dry_run_records": engine.dry_run_records(),
            },
        })
    }

    /// `/observe`。
    pub async fn observe(&self, request: ObserveRequest) -> Value {
        let mut engine = self.inner.engine.lock().await;
        engine.observe(&request)
    }

    /// `/query`。
    pub async fn query(&self, request: QueryRequest) -> Value {
        let engine = self.inner.engine.lock().await;
        engine.query(&request)
    }

    /// `/reset`。
    pub async fn reset(&self, clear_frames: bool) -> Value {
        let mut engine = self.inner.engine.lock().await;
        engine.reset();
        drop(engine);
        if clear_frames {
            self.inner.store.clear();
        }
        json!({
            "ok": true,
            "message": "已重置观测缓存与计数",
            "cleared_frames": clear_frames,
            "frame_id": self.inner.store.latest_meta().map(|(id, _)| id).unwrap_or(0),
        })
    }

    /// `/act`：`wait_until` 在此走异步轮询，其余动作串行分派给 [`BridgeEngine`]。
    pub async fn act(&self, request: ActionRequest) -> ActionResponse {
        if request.action.eq_ignore_ascii_case("wait_until") {
            return self.wait_until(&request).await;
        }
        let mut engine = self.inner.engine.lock().await;
        engine.dispatch(&request)
    }

    async fn wait_until(&self, request: &ActionRequest) -> ActionResponse {
        let until = request
            .param_str("until")
            .unwrap_or("ready")
            .trim()
            .to_ascii_lowercase();
        let timeout_s = request
            .param_f64("timeout_s")
            .unwrap_or(DEFAULT_WAIT_UNTIL_TIMEOUT_S)
            .clamp(0.05, 600.0);
        let poll_s = request
            .param_f64("poll_interval_s")
            .unwrap_or(DEFAULT_WAIT_UNTIL_POLL_S)
            .clamp(0.01, 5.0);
        let stable_frames = request.param_i64("stable_frames").unwrap_or(2).max(1) as u32;
        let started = Instant::now();
        let deadline = started + Duration::from_secs_f64(timeout_s);
        let baseline = self.inner.store.latest_meta().map(|(id, _)| id).unwrap_or(0);
        let initial_state = self.current_state_id();
        let builder = Arc::clone(&self.inner.builder);
        let mut stable_hits = 0u32;
        let mut polls = 0u64;
        let mut last_frame_id = baseline;
        let mut last_unchanged = false;

        loop {
            polls = polls.saturating_add(1);
            let mut satisfied = false;
            if let Some((frame, delta, _)) = self.inner.store.latest() {
                last_frame_id = frame.frame_id;
                last_unchanged = delta.map(|d| d.unchanged).unwrap_or(false);
                let fresh = frame.frame_id > baseline;
                satisfied = match until.as_str() {
                    "frame_change" | "state_change" => {
                        if !fresh {
                            false
                        } else if until == "state_change" {
                            let snapshot = builder.build(&frame, delta.as_ref());
                            let state = snapshot
                                .state
                                .get("id")
                                .and_then(Value::as_str)
                                .unwrap_or("")
                                .to_string();
                            initial_state.as_deref() != Some(state.as_str())
                        } else {
                            true
                        }
                    }
                    "ready" => fresh && !frame.is_blank(2.0),
                    "in_action_false" => {
                        let snapshot = builder.build(&frame, delta.as_ref());
                        !snapshot.in_action()
                    }
                    "in_action_true" => {
                        let snapshot = builder.build(&frame, delta.as_ref());
                        snapshot.in_action()
                    }
                    "modal" => {
                        let snapshot = builder.build(&frame, delta.as_ref());
                        snapshot.is_modal()
                    }
                    "shop_open" => {
                        let snapshot = builder.build(&frame, delta.as_ref());
                        snapshot.shop_open()
                    }
                    "unchanged" | "stable" => {
                        if last_unchanged {
                            stable_hits = stable_hits.saturating_add(1);
                        } else {
                            stable_hits = 0;
                        }
                        stable_hits >= stable_frames
                    }
                    _ => {
                        return ActionResponse::failure(
                            "wait_until",
                            format!("不支持的 until 条件: {until}"),
                            "unknown_until",
                        )
                        .tap_dry_run(self.inner.config.dry_run)
                    }
                };
            }
            if satisfied {
                let mut response = ActionResponse::success(
                    "wait_until",
                    format!("条件 {until} 已满足（轮询 {polls} 次）"),
                );
                response.dry_run = self.inner.config.dry_run;
                response.detail.insert("until".to_string(), json!(until));
                response.detail.insert("polls".to_string(), json!(polls));
                response
                    .detail
                    .insert("frame_id".to_string(), json!(last_frame_id));
                response.detail.insert(
                    "waited_ms".to_string(),
                    json!(started.elapsed().as_secs_f64() * 1000.0),
                );
                response
                    .detail
                    .insert("unchanged".to_string(), json!(last_unchanged));
                return response;
            }
            if Instant::now() >= deadline {
                let mut response = ActionResponse::failure(
                    "wait_until",
                    format!("等待 {until} 超时（{timeout_s}s / {polls} 次轮询）"),
                    "timeout",
                );
                response.dry_run = self.inner.config.dry_run;
                response.detail.insert("until".to_string(), json!(until));
                response.detail.insert("polls".to_string(), json!(polls));
                response
                    .detail
                    .insert("frame_id".to_string(), json!(last_frame_id));
                return response;
            }
            tokio::time::sleep(Duration::from_secs_f64(poll_s)).await;
        }
    }

    fn current_state_id(&self) -> Option<String> {
        let (frame, delta, _) = self.inner.store.latest()?;
        let snapshot = self.inner.builder.build(&frame, delta.as_ref());
        snapshot
            .state
            .get("id")
            .and_then(Value::as_str)
            .map(str::to_string)
    }

    /// 绑定临时端口（单测用），返回监听器与真实端口。
    pub async fn bind_ephemeral(&self) -> std::io::Result<(tokio::net::TcpListener, u16)> {
        let listener = tokio::net::TcpListener::bind((self.inner.config.endpoint.host.as_str(), 0u16)).await?;
        let port = listener.local_addr()?.port();
        Ok((listener, port))
    }

    /// 在给定监听器上提供服务（含优雅退出）。
    pub async fn serve_listener(
        self,
        listener: tokio::net::TcpListener,
    ) -> std::io::Result<()> {
        let state = self.clone();
        let shutdown_state = Arc::clone(&self.inner.shutdown);
        axum::serve(listener, router(self))
            .with_graceful_shutdown(async move {
                wait_for_shutdown(shutdown_state).await;
                let _ = state;
            })
            .await
    }

    /// 按配置绑定端口并提供服务。
    pub async fn serve(self) -> std::io::Result<()> {
        let addr: SocketAddr = self
            .inner
            .config
            .listen_addr()
            .parse()
            .map_err(|err| std::io::Error::new(std::io::ErrorKind::InvalidInput, format!("{err}")))?;
        let listener = tokio::net::TcpListener::bind(addr).await?;
        self.serve_listener(listener).await
    }

    /// 触发优雅退出。
    pub fn request_shutdown(&self) {
        self.inner.shutdown.store(true, Ordering::SeqCst);
    }
}

trait TapDryRun {
    fn tap_dry_run(self, dry_run: bool) -> Self;
}

impl TapDryRun for ActionResponse {
    fn tap_dry_run(mut self, dry_run: bool) -> Self {
        self.dry_run = dry_run;
        self
    }
}

async fn wait_for_shutdown(flag: Arc<AtomicBool>) {
    while !flag.load(Ordering::SeqCst) {
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
}

// ---------------------------------------------------------------------------
// 构造器
// ---------------------------------------------------------------------------

/// 守护进程构造器（可注入帧源 / 输入驱动 / 快照构建器 / 查询后端）。
pub struct DaemonBuilder {
    config: DaemonConfig,
    source: Option<Box<dyn FrameSource>>,
    input: Option<Box<dyn InputDriver>>,
    builder: Option<Arc<dyn SnapshotBuilder>>,
    query: Option<Arc<dyn QueryProvider>>,
    autostart: bool,
}

impl std::fmt::Debug for DaemonBuilder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DaemonBuilder")
            .field("config", &self.config)
            .field("autostart", &self.autostart)
            .finish()
    }
}

impl DaemonBuilder {
    /// 新建构造器（默认自动启动采集线程）。
    pub fn new(config: DaemonConfig) -> Self {
        Self {
            config,
            source: None,
            input: None,
            builder: None,
            query: None,
            autostart: true,
        }
    }

    /// 注入帧源（缺省按窗口自动创建 Win32 采集）。
    pub fn with_source(mut self, source: Box<dyn FrameSource>) -> Self {
        self.source = Some(source);
        self
    }

    /// 注入输入驱动（缺省 [`crate::action::build_executor`]）。
    pub fn with_input(mut self, input: Box<dyn InputDriver>) -> Self {
        self.input = Some(input);
        self
    }

    /// 注入快照构建器（缺省 [`HudSnapshotBuilder`]）。
    pub fn with_snapshot_builder(mut self, builder: Arc<dyn SnapshotBuilder>) -> Self {
        self.builder = Some(builder);
        self
    }

    /// 注入查询后端（缺省按 `data_dir` 选 [`SsotQueryProvider`] 或 [`EmptyQueryProvider`]）。
    pub fn with_query_provider(mut self, query: Arc<dyn QueryProvider>) -> Self {
        self.query = Some(query);
        self
    }

    /// 关闭自动启动采集（由调用方显式 [`DaemonState::start_capture`]）。
    pub fn without_autostart(mut self) -> Self {
        self.autostart = false;
        self
    }

    /// 组装状态。
    pub fn build(self) -> DaemonState {
        let config = self.config;
        let store = FrameStore::new();
        let input = self
            .input
            .unwrap_or_else(|| crate::action::build_executor(&config.action_config()));
        let builder = self
            .builder
            .unwrap_or_else(|| Arc::new(HudSnapshotBuilder) as Arc<dyn SnapshotBuilder>);
        let query = self.query.unwrap_or_else(|| {
            match config.data_dir.as_deref() {
                Some(dir) if dir.is_dir() => {
                    Arc::new(SsotQueryProvider::load(dir)) as Arc<dyn QueryProvider>
                }
                _ => Arc::new(EmptyQueryProvider) as Arc<dyn QueryProvider>,
            }
        });
        let engine = BridgeEngine::new(
            store.clone(),
            input,
            Arc::clone(&builder),
            Arc::clone(&query),
            config.dry_run,
        );
        let inner = Arc::new(DaemonInner {
            config,
            store,
            engine: AsyncMutex::new(engine),
            builder,
            pipeline: Mutex::new(None),
            stop: Arc::new(AtomicBool::new(false)),
            started: Instant::now(),
            started_unix: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_secs_f64())
                .unwrap_or(0.0),
            shutdown: Arc::new(AtomicBool::new(false)),
        });
        let state = DaemonState { inner };

        if self.autostart {
            if let Some(source) = self.source {
                state.start_capture(source);
            } else if let Some(source) = default_frame_source(&state.inner.config) {
                state.start_capture(source);
            }
        } else if let Some(source) = self.source {
            state.start_capture(source);
        }
        state
    }
}

fn default_frame_source(config: &DaemonConfig) -> Option<Box<dyn FrameSource>> {
    #[cfg(windows)]
    {
        match crate::capture::capture_for_game_window(&config.match_config, config.capture_backend) {
            Ok(capture) => return Some(Box::new(capture)),
            Err(err) => {
                tracing::warn!("自动采集后端不可用: {err}");
            }
        }
        None
    }
    #[cfg(not(windows))]
    {
        let _ = config;
        None
    }
}

// ---------------------------------------------------------------------------
// HTTP 层
// ---------------------------------------------------------------------------

/// 构建 axum 路由（可直接用 `tower::ServiceExt::oneshot` 测试）。
pub fn router(state: DaemonState) -> Router {
    Router::new()
        .route(crate::protocol::routes::HEALTH, get(handle_health))
        .route(crate::protocol::routes::STATUS, get(handle_status))
        .route(crate::protocol::routes::OBSERVE, post(handle_observe))
        .route(crate::protocol::routes::ACT, post(handle_act))
        .route(crate::protocol::routes::QUERY, post(handle_query))
        .route(crate::protocol::routes::RESET, post(handle_reset))
        .with_state(state)
}

fn json_response(value: Value) -> Response {
    Json(value).into_response()
}

fn bad_request(message: impl Into<String>) -> Response {
    (
        StatusCode::BAD_REQUEST,
        Json(json!({"ok": false, "error": message.into()})),
    )
        .into_response()
}

fn parse_body(body: Result<Json<Value>, JsonRejection>) -> Result<Value, Response> {
    match body {
        Ok(Json(value)) => {
            if value.is_null() {
                Ok(Value::Object(Map::new()))
            } else if value.is_object() {
                Ok(value)
            } else {
                Err(bad_request("请求体必须是 JSON 对象"))
            }
        }
        Err(rejection) => Err(bad_request(rejection.body_text())),
    }
}

fn is_truthy_flag(map: &HashMap<String, String>, key: &str) -> bool {
    map.get(key)
        .map(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

async fn handle_health(State(state): State<DaemonState>) -> Response {
    json_response(state.health())
}

async fn handle_status(
    State(state): State<DaemonState>,
    Query(query): Query<HashMap<String, String>>,
) -> Response {
    let lite = is_truthy_flag(&query, "lite");
    json_response(state.status(lite).await)
}

async fn handle_observe(
    State(state): State<DaemonState>,
    body: Result<Json<Value>, JsonRejection>,
) -> Response {
    let body = match parse_body(body) {
        Ok(body) => body,
        Err(response) => return response,
    };
    let request = ObserveRequest::from_value(&body);
    json_response(state.observe(request).await)
}

async fn handle_act(
    State(state): State<DaemonState>,
    body: Result<Json<Value>, JsonRejection>,
) -> Response {
    let body = match parse_body(body) {
        Ok(body) => body,
        Err(response) => return response,
    };
    let request = ActionRequest::from_value(&body);
    let mut response = state.act(request).await;

    if body
        .get("observe_after")
        .and_then(Value::as_bool)
        .unwrap_or(false)
    {
        let delay_s = body
            .get("observe_delay_s")
            .and_then(Value::as_f64)
            .unwrap_or(0.25)
            .clamp(0.0, 5.0);
        if delay_s > 0.0 {
            tokio::time::sleep(Duration::from_secs_f64(delay_s)).await;
        }
        let mut observe_request = ObserveRequest::from_value(&body);
        observe_request.lite = body
            .get("observe_lite")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        if let Some(fields) = body.get("observe_fields").and_then(Value::as_array) {
            observe_request.fields = fields
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect();
            observe_request.lite = false;
        }
        observe_request.frame_id = None;
        observe_request.image_path = None;
        response.observation = Some(state.observe(observe_request).await);
    }

    json_response(response.to_value())
}

async fn handle_query(
    State(state): State<DaemonState>,
    body: Result<Json<Value>, JsonRejection>,
) -> Response {
    let body = match parse_body(body) {
        Ok(body) => body,
        Err(response) => return response,
    };
    json_response(state.query(QueryRequest::from_value(&body)).await)
}

async fn handle_reset(
    State(state): State<DaemonState>,
    body: Result<Json<Value>, JsonRejection>,
) -> Response {
    let body = match parse_body(body) {
        Ok(body) => body,
        Err(response) => return response,
    };
    let clear_frames = body
        .get("clear_frames")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    json_response(state.reset(clear_frames).await)
}

/// 便捷入口：在 `127.0.0.1:<port>` 上以演练模式启动守护进程（阻塞到 Ctrl+C）。
pub async fn run(config: DaemonConfig) -> std::io::Result<()> {
    DaemonState::new(config).serve().await
}
