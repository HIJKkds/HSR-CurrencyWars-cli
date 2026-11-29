# -*- coding: utf-8 -*-
"""
api/schemas.py - 桌面端与后端共享的强类型接口契约 (Pydantic v2)
"""
from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class GameProcessStatus(BaseModel):
    """《崩坏：星穹铁道》启动与窗口检测状态"""

    detected: bool = False
    process_running: bool = False
    window_found: bool = False
    window_minimized: bool = False
    is_foreground: bool = False
    is_admin: bool = False
    pid: Optional[int] = None
    hwnd: Optional[int] = None
    window_title: Optional[str] = None
    width: int = 0
    height: int = 0
    client_x: int = 0
    client_y: int = 0
    win_x: int = 0
    win_y: int = 0
    win_width: int = 0
    win_height: int = 0
    message: str = "未检测到《崩坏：星穹铁道》"
    checked_at: float = 0.0


class EngineStatus(BaseModel):
    """对局自动化引擎运行态"""

    state: Literal["idle", "running", "paused", "aborted", "error"] = "idle"
    text: str = "待机"
    dry_run: bool = False
    can_start: bool = False
    block_reason: Optional[str] = None


class RosterUnit(BaseModel):
    """场上或备战席角色"""

    id: str = ""
    name: str
    cost: int = 1
    costs: List[int] = Field(default_factory=list)
    star: int = 1
    star_label: str = "★"
    zone: Literal["board", "bench"] = "board"
    position: str = ""
    items: List[str] = Field(default_factory=list)


class ActiveBondItem(BaseModel):
    """当前生效羁绊"""

    id: str = ""
    name: str
    count: int = 0
    active_tier: int = 0
    next_tier: int = 0
    thresholds: List[int] = Field(default_factory=list)
    is_single: bool = False


class MatchState(BaseModel):
    """面向前端展示的对局状态快照（只保留玩家关心的数据）"""

    stage: str = ""
    phase: str = ""
    round: int = 0
    gold: int = 0
    interest: int = 0
    hp: int = 100
    streak: int = 0
    level: int = 0
    board_count: int = 0
    board_cap: int = 0
    bench_count: int = 0
    bench_cap: int = 9
    partner: str = ""
    partner_name: str = ""
    match_bosses: List[Optional[str]] = Field(default_factory=lambda: [None, None, None])
    current_boss: str = ""
    action_hint: str = ""
    field_units: List[RosterUnit] = Field(default_factory=list)
    bench_units: List[RosterUnit] = Field(default_factory=list)
    active_bonds: List[ActiveBondItem] = Field(default_factory=list)
    shop_slots: List[str] = Field(default_factory=list)
    shop_highlights: Dict[str, str] = Field(default_factory=dict)
    gold_history: List[Dict[str, Any]] = Field(default_factory=list)
    updated_at: float = 0.0


class LogEntry(BaseModel):
    """运行日志条目"""

    id: int
    timestamp: str
    level: Literal["info", "success", "warning", "error"] = "info"
    message: str


class SeasonCharacter(BaseModel):
    """赛季角色元数据（直接来源于 data/characters.json）"""

    id: str
    name: str
    cost: int
    costs: List[int] = Field(default_factory=list)
    position: str = ""
    multi_bonds: List[str] = Field(default_factory=list)
    single_bond: Optional[str] = None
    recommended_items: List[str] = Field(default_factory=list)
    tags: List[str] = Field(default_factory=list)


class SeasonBond(BaseModel):
    """赛季羁绊定义与档位阈值"""

    id: str
    name: str
    thresholds: List[int] = Field(default_factory=list)
    is_single: bool = False


class WeightItem(BaseModel):
    """投资环境或投资策略权重项"""

    title: str
    tier: str = "T2"
    weight: float = 50.0
    rarity: str = ""
    category: str = ""
    description: str = ""


class SeasonCatalog(BaseModel):
    """当前激活赛季完整数据目录"""

    season_id: str
    season_name: str
    version: str = ""
    characters: List[SeasonCharacter] = Field(default_factory=list)
    bonds: List[SeasonBond] = Field(default_factory=list)
    high_cost_characters: List[SeasonCharacter] = Field(default_factory=list)
    wishlist: List[str] = Field(default_factory=list)
    environments: List[WeightItem] = Field(default_factory=list)
    strategies: List[WeightItem] = Field(default_factory=list)


class WishlistUpdateRequest(BaseModel):
    """高费留牌名单更新"""

    heroes: List[str]


class WeightUpdateRequest(BaseModel):
    """单项或批量权重更新"""

    kind: Literal["environment", "strategy"]
    updates: Dict[str, float]


class ToolSwitches(BaseModel):
    """对局辅助道具开关"""

    enable_wrench_guard: bool = True
    enable_furnace_reforge: bool = True


class LineupCodeRequest(BaseModel):
    code: Optional[str] = None
    heroes: Optional[List[str]] = None


class UserPreferences(BaseModel):
    """前台用户偏好（严禁混入后端底层引擎参数）"""

    theme: Literal["dark", "light"] = "dark"
    auto_show_hud: bool = True
    hud_shop_highlight: bool = True
    minimize_to_tray: bool = False
    # 注：运行时全局热键已由 Tauri (desktop/src-tauri/src/lib.rs) 与 action.py 轮询熔断接管；
    # 因前端 TS (desktop/src/pages/SettingsPage.tsx 等) 仍读取展示此字段，保留以维持前后端契约兼容。
    hotkeys: Dict[str, str] = Field(
        default_factory=lambda: {
            "toggle_run": "F7",
            "capture": "F8",
            "toggle_hud": "F9",
            "emergency_abort": "Shift+Escape",
        }
    )


class EngineStartRequest(BaseModel):
    dry_run: bool = False


class LocalImageTestRequest(BaseModel):
    image_path: str


class ExtensionModuleInfo(BaseModel):
    """已挂载的扩展模块元数据，供前端动态发现"""

    id: str
    name: str
    prefix: str
    version: str = "1.0.0"
    description: str = ""
