"""api/schemas.py - 桌面端与后端共享的强类型接口契约 (Pydantic v2)"""
from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


class GameProcessStatus(BaseModel):  # 游戏进程与窗口检测状态
    detected: bool = False; process_running: bool = False; window_found: bool = False; window_minimized: bool = False
    is_foreground: bool = False; is_admin: bool = False
    pid: Optional[int] = None; hwnd: Optional[int] = None; window_title: Optional[str] = None
    width: int = 0; height: int = 0; client_x: int = 0; client_y: int = 0
    win_x: int = 0; win_y: int = 0; win_width: int = 0; win_height: int = 0
    message: str = "未检测到《崩坏：星穹铁道》"; checked_at: float = 0.0


class EngineStatus(BaseModel):  # 对局自动化引擎运行态
    state: Literal["idle", "starting", "running", "stopping", "paused", "aborted", "error"] = "idle"
    text: str = "待机"; dry_run: bool = False; can_start: bool = False; block_reason: Optional[str] = None
    target_matches: int = 0; matches_started: int = 0; quota_reached: bool = False


class RosterUnit(BaseModel):  # 场上或备战席角色
    id: str = ""; name: str; cost: int = 1; costs: List[int] = Field(default_factory=list)
    star: int = 1; star_label: str = "★"; zone: Literal["board", "bench"] = "board"; position: str = ""
    items: List[str] = Field(default_factory=list)


class ActiveBondItem(BaseModel):  # 当前生效羁绊
    id: str = ""; name: str; count: int = 0; active_tier: int = 0; next_tier: int = 0
    thresholds: List[int] = Field(default_factory=list); is_single: bool = False


class MatchState(BaseModel):  # 前端展示的对局状态快照
    stage: str = ""; phase: str = ""; round: int = 0; gold: int = 0; interest: int = 0; hp: int = 100
    streak: int = 0; level: int = 0; board_count: int = 0; board_cap: int = 0; bench_count: int = 0; bench_cap: int = 9
    partner: str = ""; partner_name: str = ""
    match_bosses: List[Optional[str]] = Field(default_factory=lambda: [None, None, None])
    current_boss: str = ""; enemy_affixes: List[str] = Field(default_factory=list); action_hint: str = ""
    field_units: List[RosterUnit] = Field(default_factory=list)
    bench_units: List[RosterUnit] = Field(default_factory=list)
    active_bonds: List[ActiveBondItem] = Field(default_factory=list)
    shop_slots: List[str] = Field(default_factory=list); shop_highlights: Dict[str, str] = Field(default_factory=dict)
    gold_history: List[Dict[str, Any]] = Field(default_factory=list); updated_at: float = 0.0


class LogEntry(BaseModel):  # 运行日志条目
    id: int; timestamp: str; level: Literal["info", "success", "warning", "error"] = "info"; message: str


class SeasonCharacter(BaseModel):  # 赛季角色元数据
    id: str; name: str; cost: int; costs: List[int] = Field(default_factory=list); position: str = ""
    multi_bonds: List[str] = Field(default_factory=list); single_bond: Optional[str] = None
    recommended_items: List[str] = Field(default_factory=list); tags: List[str] = Field(default_factory=list)


class SeasonBond(BaseModel):  # 赛季羁绊定义与档位阈值
    id: str; name: str; thresholds: List[int] = Field(default_factory=list); is_single: bool = False


class WeightItem(BaseModel):  # 投资环境或投资策略权重项
    title: str; tier: str = "T2"; weight: float = 50.0; rarity: str = ""; category: str = ""; description: str = ""


class SeasonCatalog(BaseModel):  # 当前激活赛季完整数据目录
    season_id: str; season_name: str; version: str = ""
    characters: List[SeasonCharacter] = Field(default_factory=list); bonds: List[SeasonBond] = Field(default_factory=list)
    high_cost_characters: List[SeasonCharacter] = Field(default_factory=list)
    wishlist: List[str] = Field(default_factory=list)
    environments: List[WeightItem] = Field(default_factory=list); strategies: List[WeightItem] = Field(default_factory=list)


class WishlistUpdateRequest(BaseModel):  # 高费留牌名单更新
    heroes: List[str]


class WeightUpdateRequest(BaseModel):  # 单项或批量权重更新
    kind: Literal["environment", "strategy"]; updates: Dict[str, float]


class AliasUpsertRequest(BaseModel):
    """角色/装备简称映射写入（PUT /api/v1/season/aliases）。

    别名与目标名称均为必填非空字符串（首尾空白自动裁剪），长度上限与 OCR 变体长度匹配；
    非法请求体由 FastAPI 统一返回 422，不再落到 500/裸 400。
    """

    alias: str = Field(min_length=1, max_length=128)
    target: str = Field(min_length=1, max_length=128)

    @field_validator("alias", "target")
    @classmethod
    def _strip_and_reject_blank(cls, value: str) -> str:
        text = str(value or "").strip()
        if not text:
            raise ValueError("简称和目标名称均不能为空")
        return text


class UserConfigImportRequest(BaseModel):
    """导入前台用户配置的信封结构（POST /api/v1/preferences/import）。

    只强校验信封：preferences / tools 的字段级合法性仍由 PreferencesService 负责并映射 422；
    未知顶层字段忽略（向前兼容导出文件里的新增字段）。
    """

    model_config = ConfigDict(extra="ignore")

    schema_version: Optional[str] = None
    preferences: Optional[Dict[str, Any]] = None
    tools: Optional[Dict[str, Any]] = None
    wishlist: Optional[List[Any]] = None


class ToolSwitches(BaseModel):  # 对局辅助道具开关
    enable_wrench_guard: bool = True; enable_furnace_reforge: bool = True


class LineupCodeRequest(BaseModel):
    code: Optional[str] = None; heroes: Optional[List[str]] = None


class UserPreferences(BaseModel):  # 前台用户偏好（严禁混入后端底层引擎参数）
    theme: Literal["dark", "light"] = "dark"; auto_show_hud: bool = True; hud_shop_highlight: bool = True
    exit_with_game: bool = False
    hotkeys: Dict[str, str] = Field(default_factory=lambda: {
        "toggle_run": "F7", "capture": "F8", "toggle_hud": "F9", "emergency_abort": "Shift+Escape",
    })


class UserPreferencesPatch(BaseModel):  # 偏好增量更新补丁（全部字段可选）
    theme: Optional[Literal["dark", "light"]] = None; auto_show_hud: Optional[bool] = None
    hud_shop_highlight: Optional[bool] = None; exit_with_game: Optional[bool] = None
    hotkeys: Optional[Dict[str, str]] = None


class EngineStartRequest(BaseModel):
    dry_run: bool = False
    target_matches: int = Field(default=0, ge=0, le=999)
    resume_session: bool = False


class SavedSessionUnit(BaseModel):
    role_name: str = ""
    star: int = 1
    items: List[str] = Field(default_factory=list)


class SavedMatchSession(BaseModel):
    """最近 1 局持久化对局进度摘要（用于首页展示「继续上次对局」与「手动删除存档」）。"""
    exists: bool = False
    match_id: str = ""
    status: str = ""
    stage: str = ""
    round_num: int = 1
    hp: Optional[int] = None
    gold: Optional[int] = None
    current_pop: Optional[int] = None
    max_pop: Optional[int] = None
    main_bond: str = ""
    secondary_bonds: List[str] = Field(default_factory=list)
    locked_primary_carry: str = ""
    field_roles: List[SavedSessionUnit] = Field(default_factory=list)
    environments: List[str] = Field(default_factory=list)
    strategies: List[str] = Field(default_factory=list)
    updated_at: float = 0.0


class LocalImageTestRequest(BaseModel):
    image_path: str


class ExtensionModuleInfo(BaseModel):  # 已挂载的扩展模块元数据
    id: str; name: str; prefix: str; version: str = "1.0.0"; description: str = ""