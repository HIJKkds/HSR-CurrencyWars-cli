# -*- coding: utf-8 -*-
"""
core/settings.py - 货币战争全局策略参数、阈值与业务配置中心

包含 9 大领域参数分组及业务通用槽位解析器：
- EconomySettings: 经济与金币花销意向
- ShopSettings: 商店展开判定与卡牌去重
- BenchSettings: 备战席容量、淘汰评分与主副羁绊权重
- EquipmentSettings: 装备栏划分、穿戴上限与特殊物品集合
- PlacementSettings: 战场槽位聚类与前后排几何切分
- OCRSettings: 关键词表、确认按钮判定与战斗门禁
- UISettings: 视口比例、UI 相对锚点与安全停靠点
- TimingSettings: 拟人执行延时、动画等待与主循环节奏
- StrategySettings: 投资策略与环境三选一协同评分加权
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

import yaml

_FALLBACK_CANDIDATE_MAIN_BONDS: Tuple[str, ...] = (
    "开拓银轨", "幻月游戏", "仙舟舰队", "千星商会",
    "梦境交织", "黄金大饭店", "云上五骁", "小小巨人", "少女乐队",
    "星核猎手", "星间旅人", "追击", "连击", "召唤", "反击",
    "群攻", "能量", "击破", "持续伤害", "欢愉", "守护", "治疗",
)


def _iter_season_rules_paths() -> List[Path]:
    """按优先级返回赛季外置规则配置文件路径列表：data/ 优先，active season 次之"""
    root_dir = Path(__file__).resolve().parent.parent
    candidates = [root_dir / "data" / "season_rules.yaml"]
    active_yaml = root_dir / "assets" / "seasons" / "active_season.yaml"
    if active_yaml.exists():
        try:
            active_cfg = yaml.safe_load(active_yaml.read_text(encoding="utf-8"))
            if isinstance(active_cfg, dict) and active_cfg.get("active_season"):
                season_name = str(active_cfg["active_season"]).strip()
                if season_name:
                    candidates.append(root_dir / "assets" / "seasons" / season_name / "data" / "season_rules.yaml")
        except Exception:
            pass
    return candidates


def _load_candidate_main_bonds() -> Tuple[str, ...]:
    """优先从 data/season_rules.yaml 加载候选主羁绊池，缺失或异常时回退默认元组"""
    for rules_path in _iter_season_rules_paths():
        if not rules_path.exists():
            continue
        try:
            payload = yaml.safe_load(rules_path.read_text(encoding="utf-8"))
            if isinstance(payload, dict):
                raw_bonds = payload.get("candidate_main_bonds")
                if isinstance(raw_bonds, list):
                    cleaned = tuple(str(b).strip() for b in raw_bonds if str(b).strip())
                    if cleaned:
                        return cleaned
        except Exception:
            pass
    return _FALLBACK_CANDIDATE_MAIN_BONDS


def _load_high_cost_support_roles() -> Tuple[str, ...]:
    """从 data/season_rules.yaml（与 active season）加载用户显式指定的高费辅助角色名单"""
    for rules_path in _iter_season_rules_paths():
        if not rules_path.exists():
            continue
        try:
            payload = yaml.safe_load(rules_path.read_text(encoding="utf-8"))
            if isinstance(payload, dict) and "high_cost_support_roles" in payload:
                raw_roles = payload.get("high_cost_support_roles")
                if isinstance(raw_roles, list):
                    return tuple(dict.fromkeys(str(r).strip() for r in raw_roles if str(r).strip()))
                if raw_roles is None:
                    return ()
        except Exception:
            pass
    return ()


def _load_bond_main_carries() -> Dict[str, Tuple[str, ...]]:
    """从 data/season_rules.yaml（与 active season）加载各主羁绊对应的主 C 名单"""
    for rules_path in _iter_season_rules_paths():
        if not rules_path.exists():
            continue
        try:
            payload = yaml.safe_load(rules_path.read_text(encoding="utf-8"))
            if isinstance(payload, dict) and isinstance(payload.get("bond_main_carries"), dict):
                out: Dict[str, Tuple[str, ...]] = {}
                for b_name, roles in payload["bond_main_carries"].items():
                    bk = str(b_name or "").strip()
                    if not bk or not isinstance(roles, list):
                        continue
                    cleaned = tuple(dict.fromkeys(str(r).strip() for r in roles if str(r).strip()))
                    if cleaned:
                        out[bk] = cleaned
                if out:
                    return out
        except Exception:
            pass
    return {}


def _default_economy_policy() -> Dict[str, Any]:
    """默认金币消费 × HP × 节点数双通道随机意愿经济参数（与 data/season_rules.yaml 同步）。"""
    return {
        "default_min_spend_gold": 10,
        "main_bond_urgency_bonus": 0.0,
        "final_stage_code": "3-7",
        "exp_interest_buffer": 4,
        "hp_tiers": {
            "healthy_min": 50,
            "warning_min": 30,
            "danger_min": 16,
            "critical_max": 15,
            "roll_mult": {"healthy": 1.00, "warning": 1.15, "danger": 1.35, "critical": 1.50},
            "roll_add": {"healthy": 0.00, "warning": 0.18, "danger": 0.42, "critical": 1.00},
            "exp_mult": {"healthy": 1.00, "warning": 0.90, "danger": 0.70, "critical": 0.00},
        },
        "plane_multipliers": {
            "1": {"roll": 0.70, "exp": 0.95},
            "2": {"roll": 1.00, "exp": 1.15},
            "3": {"roll": 1.20, "exp": 1.00},
        },
        "pop_multipliers": {
            "low_max_pop": 7,
            "roll": {"low": 0.45, "lv8": 0.90, "lv9": 1.20, "lv10": 1.30},
            "exp": {"low": 1.55, "lv8": 1.30, "lv9": 0.65, "lv10": 0.00},
        },
        "stage_node_bonuses": {
            "encounter_roll_add": 0.10,
            "boss_roll_add": 0.18,
            "boss_low_hp_roll_add": 0.25,
            "final_stage_roll_add": 1.20,
        },
    }


def _load_economy_policy() -> Dict[str, Any]:
    """从 data/season_rules.yaml 读取 economy_policy，缺失字段自动用默认值补全。"""
    base = _default_economy_policy()
    for rules_path in _iter_season_rules_paths():
        if not rules_path.exists():
            continue
        try:
            payload = yaml.safe_load(rules_path.read_text(encoding="utf-8"))
            if isinstance(payload, dict) and isinstance(payload.get("economy_policy"), dict):
                raw = payload["economy_policy"]
                for k, v in raw.items():
                    if isinstance(v, dict) and isinstance(base.get(k), dict):
                        merged = dict(base[k])
                        for sk, sv in v.items():
                            if isinstance(sv, dict) and isinstance(merged.get(sk), dict):
                                merged[sk] = {**merged[sk], **sv}
                            else:
                                merged[sk] = sv
                        base[k] = merged
                    else:
                        base[k] = v
                return base
        except Exception:
            pass
    return base


_DEFAULT_CANDIDATE_MAIN_BONDS: Tuple[str, ...] = _load_candidate_main_bonds()
_DEFAULT_ECONOMY_POLICY: Dict[str, Any] = _load_economy_policy()


@dataclass(frozen=True)
class EconomySettings:
    """经济与金币花销意向参数"""
    spend_willingness_tiers: Tuple[Tuple[int, float], ...] = (
        (30, 0.20),
        (50, 0.52),
        (70, 0.85),
    )
    spend_willingness_default: float = 1.0
    main_bond_urgency_count: int = 3
    main_bond_urgency_bonus: float = 0.0
    gold_intention_random_range: Tuple[float, float] = (1.0, 2.0)
    gold_intention_threshold: float = 1.0
    min_gold_to_sell_field: int = 2
    shop_sell_refund: int = 1
    economy_policy: Dict[str, Any] = field(default_factory=lambda: dict(_DEFAULT_ECONOMY_POLICY))


@dataclass(frozen=True)
class ShopSettings:
    """商店展开判定、卡牌去重与多选参数"""
    max_pop_buy_exp_limit: int = 10
    shop_open_min_cards: int = 2
    card_dedup_iou_x: float = 0.50
    card_dedup_iou_y: float = 0.40
    low_similarity_threshold: float = 85.0
    buy_score_threshold: float = 120.0  # 角色购买评分门槛：score 大于该值即可购买


@dataclass(frozen=True)
class BenchSettings:
    """备战席容量、淘汰评分与羁绊权重参数"""
    capacity_limit: int = 9
    default_capacity: int = 8
    max_capacity: int = 9
    eviction_unknown_role_score: float = 10.0
    low_score_sell_threshold: float = 0.0
    auto_clean_unrelated_bench: bool = True  # 每回合整备阶段主动清理备战席无关角色（无需等到满席或凑整十利息）
    max_support_units: int = 2
    support_score_threshold: float = 100.0
    support_secondary_score_threshold: float = 100.0
    default_base_score: float = 100.0
    field_bond_weight: float = 1.0
    bench_bond_weight: float = 0.5
    main_bond_multiplier: float = 1.0
    secondary_bond_multiplier: float = 1.0
    main_bond_role_bonus: float = 35.0
    support_bond_role_bonus: float = 25.0
    main_bond_carry_bonus: float = 65.0
    missing_role_type_bonus: float = 25.0
    required_lineup_role_types: Tuple[str, ...] = ("主c", "辅助", "生存")
    use_lineup_model: bool = True
    lineup_model_max_bonus: float = 35.0
    lineup_model_max_penalty: float = 20.0
    client_override_bond_weight: float = 50.0
    client_override_char_bonus: float = 1000.0
    candidate_main_bonds: Tuple[str, ...] = _DEFAULT_CANDIDATE_MAIN_BONDS
    high_cost_support_roles: Tuple[str, ...] = _load_high_cost_support_roles()
    bond_main_carries: Dict[str, Tuple[str, ...]] = field(default_factory=_load_bond_main_carries)
    # 费用 -> 基础分梯度（未自定义分数时默认统一为 100.0）
    cost_to_base_score: Dict[int, float] = field(
        default_factory=lambda: {1: 100.0, 2: 100.0, 3: 100.0, 4: 100.0, 5: 100.0}
    )


@dataclass(frozen=True)
class EquipmentSettings:
    """装备栏划分、穿戴上限与特殊物品分类集合"""
    max_non_basic_per_hero: int = 3
    right_zone_x_ratio: float = 0.75
    cell_grouping_divisor: int = 40
    click_box_half_size: int = 15
    click_cooldown_s: float = 1.0
    whitelist_max_clicks: int = 10
    unknown_item_max_clicks: int = 1
    synthesis_bonus_score: float = 1.0
    default_fallback_score: float = 60.0
    default_item_score: float = 1.0
    ignored_tool_items: FrozenSet[str] = frozenset({
        # 工具/功能类（严禁当装备拖拽）
        "yjl", "czbs", "jmczbs", "tqfyk", "qxtqk",
        "冶金炉", "拆装扳手", "精密拆装扳手", "特权赋予卡", "千星特权卡",
        "阿哈·拆装扳手", "阿哈·冶金炉", "阿哈·特权赋予卡",
        "重铸器", "重组器",
        # 其他非装备杂项
        "ljd", "jljd", "hjljd", "cf",
        "垃圾袋", "金垃圾袋", "黄金垃圾袋",
        "专家邀请函", "财富",
    })
    consumable_items: FrozenSet[str] = frozenset({
        # 消耗品（与穿戴装备严格区分；部分消耗品有费用/羁绊目标约束）
        "sxstyy", "ygtyy", "wmtyy", "hylp", "zjgh", "qmltyy", "qqls",
        "实习生投影仪", "员工投影仪", "完美投影仪",
        "开拓·实习生投影仪", "开拓·员工投影仪", "开拓·完美投影仪",
        "好运令牌", "幻月·主角光环",
        "奇美拉投影仪", "奇巧零食",
    })
    clickable_special_items: FrozenSet[str] = frozenset({
        "jywzx", "jjwzx", "jrwzx", "gjwzx", "tqwzx", "ahajywzx", "wzx", "xhmd", "yqmh", "jywqx",
        "1fpys", "2fpys", "3fpys", "4fpys", "5fpys",
        "简易武装箱", "精锐武装箱", "高级武装箱", "进阶武装箱", "特权武装箱",
        "武装箱", "简易武器箱", "阿哈·简易武装箱",
        "星辉漫道", "星徽盲袋", "星徽特典", "星徽秘典", "盲袋", "盲盒", "特典",
        "1费聘用书", "2费聘用书", "3费聘用书", "4费聘用书", "5费聘用书",
    })
    basic_equipment_names: FrozenSet[str] = frozenset({
        "以太钻头", "光能电池", "和平手枪", "幸运星", "折叠小刀",
        "生命之花", "轮滑鞋", "量产型装甲", "红钻", "蓝钻",
        "ytzt", "gndc", "hpsq", "xyx", "zdxd", "smzh", "lhx", "lcxzj", "hz", "lz",
    })


@dataclass(frozen=True)
class PlacementSettings:
    """战场槽位聚类与前后排几何切分参数"""
    cluster_tolerance: float = 60.0
    bench_top_y_ratio: float = 0.85
    equip_association_y_min: float = -20.0
    equip_association_y_max: float = 130.0
    equip_half_width_min: float = 50.0
    equip_half_width_margin: float = 20.0
    row_separation_min_span_px: float = 85.0
    row_separation_min_span_ratio: float = 0.09
    row_threshold_y_fallback: float = 0.52


@dataclass(frozen=True)
class OCRSettings:
    """OCR 识别关键词表与门禁参数"""
    confirm_class_names: Tuple[str, ...] = ("btn_battle", "btn_confirm")
    action_in_progress_keywords: Tuple[str, ...] = ("敌方行动中", "我方行动中", "行动中")
    # 确认按钮必含词：只保留“确认/选择”语义，严禁并入翻页/离开等结算推进词
    confirm_required_keywords: Tuple[str, ...] = (
        "确认选择", "确认", "确定", "认选择",
    )
    confirm_forbidden_keywords: Tuple[str, ...] = (
        "出战", "战斗", "主角选择", "选择主角", "敌方行动中", "我方行动中", "行动中",
    )
    # 结算页推进词：下一页/下页/继续/离开 只允许出现在这里
    settlement_keywords: Tuple[str, ...] = (
        "空白处", "胜利", "战败", "结算", "下一页", "下页", "继续", "离开",
    )
    confirm_general_keywords: Tuple[str, ...] = (
        "确认", "确定", "选择", "战斗", "下一页", "下页",
    )
    encounter_high_risk_keywords: Tuple[str, ...] = ("极难", "强敌", "死斗", "精英")
    encounter_low_risk_keywords: Tuple[str, ...] = ("普通", "巡逻", "巡查", "轻松")
    det_skip: bool = True
    clean_confusions: bool = True


@dataclass(frozen=True)
class UISettings:
    """UI 相对比例锚点与微扰控制"""
    bench_zone_sell_left: Tuple[float, float] = (0.0475, 0.85)
    bench_zone_sell_right: Tuple[float, float] = (0.9525, 0.85)
    # 出售区兜底锚点：get_anchor_pos 异常返回 (0,0) 时使用
    sell_zone_fallback_x_ratio: float = 0.0475
    sell_zone_fallback_y_ratio: float = 0.85
    target_aspect_ratio: float = 16.0 / 9.0
    park_cursor_safe_pos: Tuple[float, float] = (0.02, 0.50)


@dataclass(frozen=True)
class TimingSettings:
    """输入动作时序、过渡等待与执行节奏"""
    modal_card_to_confirm_delay_s: float = 0.12
    click_min_delay_ms: int = 55
    click_max_delay_ms: int = 95
    click_delay_sigma: float = 10.0
    fast_restore_delay_s: float = 0.012
    drag_duration_s: float = 0.22
    drag_steps: int = 12
    drag_clip_margin: int = 40
    key_press_hold_s: float = 0.04
    visual_transition_timeout_s: float = 0.26
    visual_transition_poll_interval_s: float = 0.04
    runner_loop_tick_target_s: float = 0.18


@dataclass(frozen=True)
class StrategySettings:
    """投资策略与投资环境协同加权评分参数"""
    role_synergy_score: float = 25.0
    main_bond_synergy_score: float = 30.0
    sec_bond_synergy_score: float = 15.0
    target_strategy_bonus: float = 200.0
    env_t0_bonus: float = 50.0
    max_env_refreshes: int = 1
    max_strategy_refreshes: int = 3
    env_high_tier_score: float = 95.0
    strat_high_tier_score: float = 85.0
    dual_pool_min_conf: float = 0.70
    # 策略/环境确认点击后的状态退出冷却（秒）：防止弹窗淡出动画帧误点免费刷新
    confirm_cooldown_s: float = 2.0
    env_default_base_score_reroll: float = 60.0
    env_default_base_score_node: float = 50.0
    strat_default_base_score: float = 50.0


@dataclass(frozen=True)
class CaptureSettings:
    """微秒级屏幕捕获与三缓冲管道参数"""
    triple_buffer_enabled: bool = True
    pin_consumer: bool = True
    max_fps: int = 60
    geometry_cache_ttl_s: float = 0.15
    target_width: int = 1920
    target_height: int = 1080
    aspect_ratio: float = 16.0 / 9.0
    use_win32_printwindow: bool = True
    capture_backend: str = "wgc"  # "wgc" (Windows Graphics Capture) | "bitblt" (Win32 GDI BitBlt)


@dataclass(frozen=True)
class MouseSettings:
    """拟人鼠标轨迹与高精度定时器开关参数"""
    wind_mouse_enabled: bool = True
    winmm_hybrid_timer: bool = True


@dataclass(frozen=True)
class DetectionLossSettings:
    """YOLO 目标检测运行时置信度参数"""
    btn_battle_conf: float = 0.25


@dataclass(frozen=True)
class VisionSettings:
    """YOLO 视觉推理与运行时设备参数"""
    yolo_imgsz: int = 1280
    device: str = "auto"
    cpu_threads: int = 4
    prefer_onnx: bool = True


@dataclass(frozen=True)
class DeepMetricSettings:
    """深度度量检索与增量聚类冷启动参数（默认后端与 LiveGameRecognizer 对齐）"""
    backbone: str = "dinov2"
    embedding_dim: int = 384
    hnsw_m: int = 32
    hnsw_ef_search: int = 64
    hnsw_ef_construction: int = 64
    cluster_sim_threshold: float = 0.80
    min_cluster_samples: int = 3
    fuse_color_score: bool = True
    color_score_weight: float = 0.25
    gemm_accel: bool = True
    device: str = "auto"
    cpu_threads: int = 4
    prefer_onnx: bool = True
    prune_inactive_gallery: bool = True
    multiscale_ambiguous_only: bool = True


@dataclass(frozen=True)
class SeasonSettings:
    """赛季工具禁用参数"""
    czbs: bool = True
    yjl: bool = True


@dataclass(frozen=True)
class HotkeySettings:
    """全局系统热键绑定与前台安全校验参数"""
    pause_key: str = "F8"
    snapshot_key: str = "F9"
    emergency_abort_key: str = "Shift+Esc"
    require_foreground_for_keys: bool = True


@dataclass
class GameSettings:
    """货币战争全局参数聚合托管类"""
    economy: EconomySettings = field(default_factory=EconomySettings)
    shop: ShopSettings = field(default_factory=ShopSettings)
    bench: BenchSettings = field(default_factory=BenchSettings)
    equipment: EquipmentSettings = field(default_factory=EquipmentSettings)
    placement: PlacementSettings = field(default_factory=PlacementSettings)
    ocr: OCRSettings = field(default_factory=OCRSettings)
    ui: UISettings = field(default_factory=UISettings)
    timing: TimingSettings = field(default_factory=TimingSettings)
    strategy: StrategySettings = field(default_factory=StrategySettings)
    capture: CaptureSettings = field(default_factory=CaptureSettings)
    mouse: MouseSettings = field(default_factory=MouseSettings)
    detection_loss: DetectionLossSettings = field(default_factory=DetectionLossSettings)
    vision: VisionSettings = field(default_factory=VisionSettings)
    deep_metric: DeepMetricSettings = field(default_factory=DeepMetricSettings)
    season: SeasonSettings = field(default_factory=SeasonSettings)
    hotkey: HotkeySettings = field(default_factory=HotkeySettings)


# 全局默认单例
GLOBAL_SETTINGS = GameSettings()


# =========================================================================
# 通用槽位/检测目标数据解析辅助函数 (消除多处重复手写)
# =========================================================================

def _safe_box_center(box: Any) -> Tuple[int, int]:
    """由包围盒计算中心点；非法/退化盒返回 (0,0)"""
    try:
        if box and len(box) >= 4:
            x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
            if x2 > x1 and y2 > y1:
                return (int(round((x1 + x2) / 2.0)), int(round((y1 + y2) / 2.0)))
    except (TypeError, ValueError):
        pass
    return (0, 0)


def extract_slot_role_name(unit: Any) -> str:
    """统一从槽位对象、检测字典或字符串中提取角色标识/名称

    安全约束：绝不允许返回对象 repr（如 "BenchSlotState(...)"）或 "empty"；
    取不到名字时统一返回空串，交由上层按“空槽/占位符”处理。
    """
    if unit is None:
        return ""
    if isinstance(unit, str):
        clean = unit.strip()
        return "" if not clean or clean == "empty" else clean
    if isinstance(unit, dict):
        if unit.get("is_empty", False):
            return ""
        m = unit.get("match")
        if isinstance(m, dict):
            for key in ("canonical_name", "friendly_name", "name"):
                cn = m.get(key)
                if cn and str(cn).strip() and str(cn).strip() != "empty":
                    return str(cn).strip()
        raw = unit.get("role_name")
        if not raw:
            raw = unit.get("name", "")
        raw = "" if raw is None else str(raw).strip()
        return "" if raw == "empty" else raw
    if hasattr(unit, "is_occupied") and not getattr(unit, "is_occupied", True):
        return ""
    raw = getattr(unit, "role_name", "")
    if not isinstance(raw, str):
        return ""
    raw = raw.strip()
    return "" if raw == "empty" else raw


def extract_slot_center(unit: Any, box: Optional[Sequence[int]] = None) -> Tuple[int, int]:
    """统一提取槽位/检测目标的几何中心点 (优先使用 center，缺省通过 box 计算)"""
    if unit is None or isinstance(unit, (str, bytes)):
        return _safe_box_center(box)
    if isinstance(unit, dict):
        c = unit.get("center", (0, 0))
        if isinstance(c, (tuple, list)) and len(c) >= 2 and (c[0] != 0 or c[1] != 0):
            return (int(round(c[0])), int(round(c[1])))
        return _safe_box_center(unit.get("box", box))
    c = getattr(unit, "center", (0, 0))
    if isinstance(c, (tuple, list)) and len(c) >= 2 and (c[0] != 0 or c[1] != 0):
        return (int(round(c[0])), int(round(c[1])))
    return _safe_box_center(getattr(unit, "box", box))


def extract_slot_id(unit: Any) -> int:
    """统一提取槽位序号索引"""
    def _to_int(v: Any) -> int:
        try:
            return 0 if v is None else int(v)
        except (TypeError, ValueError):
            return 0

    if isinstance(unit, dict):
        return _to_int(unit.get("slot_id"))
    if unit is None or isinstance(unit, (str, bytes)):
        return 0
    return _to_int(getattr(unit, "slot_id", 0))


__all__ = [
    "EconomySettings",
    "ShopSettings",
    "BenchSettings",
    "EquipmentSettings",
    "PlacementSettings",
    "OCRSettings",
    "UISettings",
    "TimingSettings",
    "StrategySettings",
    "CaptureSettings",
    "MouseSettings",
    "DetectionLossSettings",
    "VisionSettings",
    "DeepMetricSettings",
    "SeasonSettings",
    "HotkeySettings",
    "GameSettings",
    "GLOBAL_SETTINGS",
    "extract_slot_role_name",
    "_safe_box_center",
    "extract_slot_center",
    "extract_slot_id",
]
