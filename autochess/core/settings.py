# -*- coding: utf-8 -*-
"""core/settings.py - 货币战争全局策略参数、阈值与业务配置中心（不可变数据类 + GLOBAL_SETTINGS 单例）。

16 个分组皆为 dataclass(frozen=True)，由 _SPECS 声明式表格构建（字段顺序/默认值/YAML 覆盖规则保持不变）。
"""
from __future__ import annotations

import copy
import logging
from dataclasses import dataclass, field, make_dataclass
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Tuple

import yaml

logger = logging.getLogger("Settings")

# 兜底候选主羁绊池：仅在 data/season_rules.yaml 缺失/损坏时生效（禁止与 YAML 双源漂移）。
_FALLBACK_CANDIDATE_MAIN_BONDS: Tuple[str, ...] = (
    "开拓银轨", "幻月游戏", "仙舟舰队", "千星商会", "梦境交织", "黄金大饭店", "云上五骁", "小小巨人", "少女乐队",
    "星核猎手", "星间旅人", "追击", "连击", "召唤", "反击", "群攻", "能量", "击破", "持续伤害", "欢愉", "守护", "治疗",
)


def _iter_season_rules_paths() -> List[Path]:
    """按优先级返回赛季外置规则配置路径：data/ 优先，active season 次之。"""
    root_dir = Path(__file__).resolve().parent.parent
    candidates = [root_dir / "data" / "season_rules.yaml"]
    active_yaml = root_dir / "assets" / "seasons" / "active_season.yaml"
    try:
        active_cfg = yaml.safe_load(active_yaml.read_text(encoding="utf-8")) if active_yaml.exists() else None
        season_name = str(active_cfg.get("active_season") or "").strip() if isinstance(active_cfg, dict) else ""
    except Exception as exc:
        logger.warning("解析 active_season.yaml 失败，回退默认赛季规则路径 (%s): %s", active_yaml, exc)
        season_name = ""
    if season_name:
        candidates.append(root_dir / "assets" / "seasons" / season_name / "data" / "season_rules.yaml")
    return candidates


def _iter_rule_payloads():
    """逐个产出可解析的 season_rules.yaml 字典（缺失的候选跳过，损坏的候选记 warning 后跳过）。"""
    for rules_path in _iter_season_rules_paths():
        if not rules_path.exists():
            continue
        try:
            payload = yaml.safe_load(rules_path.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError, UnicodeDecodeError) as exc:
            logger.warning("解析赛季规则 YAML 失败，已跳过候选 (%s): %s", rules_path, exc)
            continue
        except Exception as exc:
            logger.warning("读取赛季规则 YAML 发生非预期异常，已跳过候选 (%s): %s", rules_path, exc)
            continue
        if isinstance(payload, dict):
            yield payload


def _load_candidate_main_bonds() -> Tuple[str, ...]:
    for payload in _iter_rule_payloads():
        raw = payload.get("candidate_main_bonds")
        if isinstance(raw, list):
            cleaned = tuple(str(b).strip() for b in raw if str(b).strip())
            if cleaned:
                return cleaned
    return _FALLBACK_CANDIDATE_MAIN_BONDS


def _load_high_cost_support_roles() -> Tuple[str, ...]:
    for payload in _iter_rule_payloads():
        if "high_cost_support_roles" not in payload:
            continue
        raw = payload.get("high_cost_support_roles")
        if isinstance(raw, list):
            return tuple(dict.fromkeys(str(r).strip() for r in raw if str(r).strip()))
        if raw is None:
            return ()
    return ()


def _load_bond_main_carries() -> Dict[str, Tuple[str, ...]]:
    for payload in _iter_rule_payloads():
        raw_map = payload.get("bond_main_carries")
        if not isinstance(raw_map, dict):
            continue
        out = {str(k or "").strip(): tuple(dict.fromkeys(str(r).strip() for r in v if str(r).strip()))
               for k, v in raw_map.items() if str(k or "").strip() and isinstance(v, list)}
        out = {k: v for k, v in out.items() if v}
        if out:
            return out
    return {}


def _default_economy_policy() -> Dict[str, Any]:
    """默认金币消费 × HP × 节点数双通道随机意愿经济参数（与 data/season_rules.yaml 同步）。"""
    return {
        "default_min_spend_gold": 10, "main_bond_urgency_bonus": 0.0, "final_stage_code": "3-7", "exp_interest_buffer": 4,
        "hp_tiers": {
            "healthy_min": 50, "warning_min": 30, "danger_min": 16, "critical_max": 15,
            "roll_mult": {"healthy": 1.00, "warning": 1.25, "danger": 1.50, "critical": 1.75},
            "roll_add": {"healthy": 0.00, "warning": 0.30, "danger": 0.70, "critical": 1.25},
            "exp_mult": {"healthy": 1.00, "warning": 1.05, "danger": 0.80, "critical": 0.55},
            "exp_add": {"healthy": 0.00, "warning": 0.05, "danger": 0.00, "critical": 0.00},
        },
        "plane_multipliers": {"1": {"roll": 0.70, "exp": 0.95}, "2": {"roll": 1.00, "exp": 1.15},
                              "3": {"roll": 1.20, "exp": 1.00}},
        "pop_multipliers": {"low_max_pop": 7, "roll": {"low": 0.45, "lv8": 0.90, "lv9": 1.20, "lv10": 1.30},
                            "exp": {"low": 1.55, "lv8": 1.30, "lv9": 0.65, "lv10": 0.00}},
        "stage_node_bonuses": {
            "encounter_roll_add": 0.16, "boss_roll_add": 0.24, "boss_low_hp_roll_add": 0.32,
            "final_stage_roll_add": 1.35, "encounter_exp_add": 0.08, "boss_exp_add": 0.12,
            "stage_roll_add": {"1-7": 0.02, "2-5": 0.04, "2-7": 0.05, "3-5": 0.06, "3-7": 0.10},
            "stage_exp_add": {"1-7": 0.02, "2-5": 0.04, "2-7": 0.05, "3-5": 0.06},
        },
    }


def _load_economy_policy() -> Dict[str, Any]:
    """读取 economy_policy，缺失字段用默认值补全（两级字典递归合并，YAML 值优先）。"""
    base = _default_economy_policy()
    for payload in _iter_rule_payloads():
        raw = payload.get("economy_policy")
        if not isinstance(raw, dict):
            continue
        for key, value in raw.items():
            if isinstance(value, dict) and isinstance(base.get(key), dict):
                merged = dict(base[key])
                for sub_key, sub_val in value.items():
                    merged[sub_key] = ({**merged[sub_key], **sub_val} if isinstance(sub_val, dict)
                                       and isinstance(merged.get(sub_key), dict) else sub_val)
                base[key] = merged
            else:
                base[key] = value
        return base
    return base


_DEFAULT_CANDIDATE_MAIN_BONDS: Tuple[str, ...] = _load_candidate_main_bonds()
_DEFAULT_ECONOMY_POLICY: Dict[str, Any] = _load_economy_policy()


class _F:
    """默认值工厂标记：可变默认值（dict/set/子配置类）必须走 default_factory。"""
    __slots__ = ("make",)

    def __init__(self, make):
        self.make = make


_K = dict
_D = Dict[str, Any]
_T = Tuple[str, ...]
_TF = Tuple[float, float]
_TI = Tuple[Tuple[int, float], ...]
_FS = FrozenSet[str]
_DK = Dict[str, Tuple[str, ...]]
_DI = Dict[int, float]
CZBS_TOOL_TOKENS: _FS = frozenset({"czbs", "jmczbs", "拆装扳手", "精密拆装扳手", "阿哈·拆装扳手"})
YJL_TOOL_TOKENS: _FS = frozenset({"yjl", "冶金炉", "重铸器", "重组器", "阿哈·冶金炉"})
_TOOL, _CONSUM, _SPECIAL, _BASIC = (
    frozenset({"tqfyk", "qxtqk", "特权赋予卡", "千星特权卡",
               "阿哈·特权赋予卡", "ljd", "jljd", "hjljd", "cf",
               "垃圾袋", "金垃圾袋", "黄金垃圾袋", "专家邀请函", "财富"}),
    frozenset({"sxstyy", "ygtyy", "wmtyy", "hylp", "zjgh", "qmltyy", "qqls", "实习生投影仪", "员工投影仪", "完美投影仪",
               "开拓·实习生投影仪", "开拓·员工投影仪", "开拓·完美投影仪", "好运令牌", "幻月·主角光环", "奇美拉投影仪", "奇巧零食"}),
    frozenset({"jywzx", "jjwzx", "jrwzx", "gjwzx", "tqwzx", "ahajywzx", "wzx", "xhmd", "yqmh", "jywqx",
               "1fpys", "2fpys", "3fpys", "4fpys", "5fpys", "简易武装箱", "精锐武装箱", "高级武装箱", "进阶武装箱",
               "特权武装箱", "武装箱", "简易武器箱", "阿哈·简易武装箱", "星辉漫道", "星徽盲袋", "星徽特典", "星徽秘典",
               "盲袋", "盲盒", "特典", "1费聘用书", "2费聘用书", "3费聘用书", "4费聘用书", "5费聘用书"}),
    frozenset({"以太钻头", "光能电池", "和平手枪", "幸运星", "折叠小刀", "生命之花", "轮滑鞋", "量产型装甲", "红钻", "蓝钻",
               "ytzt", "gndc", "hpsq", "xyx", "zdxd", "smzh", "lhx", "lcxzj", "hz", "lz"}),
)

#: 分组名 -> ((字段名, 默认值) | (字段名, 类型, 默认值|_F(工厂)), ...)；顺序即 dataclass 字段顺序。
_SPECS: Dict[str, tuple] = {
    "EconomySettings": (
        ("spend_willingness_tiers", _TI, ((30, 0.20), (50, 0.52), (70, 0.85))), ("spend_willingness_default", 1.0),
        ("main_bond_urgency_count", 3), ("main_bond_urgency_bonus", 0.0),
        ("gold_intention_random_range", _TF, (1.0, 2.0)), ("gold_intention_threshold", 1.0),
        ("min_gold_to_sell_field", 2), ("shop_sell_refund", 1),
        ("economy_policy", _D, _F(lambda: copy.deepcopy(_DEFAULT_ECONOMY_POLICY))),
    ),
    "ShopSettings": (
        ("max_pop_buy_exp_limit", 10), ("shop_open_min_cards", 2), ("card_dedup_iou_x", 0.50),
        ("card_dedup_iou_y", 0.40), ("low_similarity_threshold", 85.0), ("buy_score_threshold", 120.0),
    ),
    "BenchSettings": (
        ("capacity_limit", 9), ("default_capacity", 8), ("max_capacity", 9),
        ("eviction_unknown_role_score", 10.0), ("low_score_sell_threshold", 0.0), ("auto_clean_unrelated_bench", True),
        ("max_support_units", 2), ("support_score_threshold", 100.0), ("support_secondary_score_threshold", 100.0),
        ("default_base_score", 100.0), ("field_bond_weight", 1.0), ("bench_bond_weight", 0.5),
        ("main_bond_multiplier", 1.0), ("secondary_bond_multiplier", 1.0), ("main_bond_role_bonus", 35.0),
        ("support_bond_role_bonus", 25.0), ("main_bond_carry_bonus", 65.0), ("missing_role_type_bonus", 25.0),
        ("required_lineup_role_types", _T, ("主c", "辅助", "生存")), ("use_lineup_model", True),
        ("lineup_model_max_bonus", 65.0), ("lineup_model_max_penalty", 45.0),
        ("client_override_bond_weight", 50.0), ("client_override_char_bonus", 1000.0),
        ("enable_main_bond_lock", False),
        ("candidate_main_bonds", _T, _DEFAULT_CANDIDATE_MAIN_BONDS),
        ("high_cost_support_roles", _T, _load_high_cost_support_roles()),
        ("bond_main_carries", _DK, _F(_load_bond_main_carries)),
        ("cost_to_base_score", _DI,
         _F(lambda: {1: 100.0, 2: 100.0, 3: 100.0, 4: 100.0, 5: 100.0, 6: 100.0, 7: 100.0})),
    ),
    "EquipmentSettings": (
        ("max_non_basic_per_hero", 3), ("right_zone_x_ratio", 0.75), ("cell_grouping_divisor", 40),
        ("click_box_half_size", 15), ("click_cooldown_s", 1.0), ("whitelist_max_clicks", 10),
        ("unknown_item_max_clicks", 1), ("synthesis_bonus_score", 1.0),
        ("default_fallback_score", 60.0), ("default_item_score", 1.0),
        ("ignored_tool_items", _FS, _TOOL), ("consumable_items", _FS, _CONSUM),
        ("clickable_special_items", _FS, _SPECIAL), ("basic_equipment_names", _FS, _BASIC),
    ),
    "PlacementSettings": (
        ("cluster_tolerance", 60.0), ("bench_top_y_ratio", 0.85), ("equip_association_y_min", -20.0),
        ("equip_association_y_max", 130.0), ("equip_half_width_min", 50.0), ("equip_half_width_margin", 20.0),
        ("row_separation_min_span_px", 85.0), ("row_separation_min_span_ratio", 0.09), ("row_threshold_y_fallback", 0.52),
    ),
    "OCRSettings": (
        ("confirm_class_names", _T, ("btn_battle", "btn_confirm")),
        ("action_in_progress_keywords", _T, ("敌方行动中", "我方行动中", "行动中")),
        ("confirm_required_keywords", _T, ("确认选择", "确认", "确定", "认选择")),
        ("confirm_forbidden_keywords", _T, ("出战", "战斗", "主角选择", "选择主角", "敌方行动中", "我方行动中", "行动中")),
        ("settlement_keywords", _T, ("空白处", "胜利", "战败", "结算", "下一页", "下页", "继续", "离开")),
        ("confirm_general_keywords", _T, ("确认", "确定", "选择", "战斗", "下一页", "下页")),
        ("encounter_high_risk_keywords", _T, ("极难", "强敌", "死斗", "精英")),
        ("encounter_low_risk_keywords", _T, ("普通", "巡逻", "巡查", "轻松")),
        ("det_skip", True), ("clean_confusions", True),
    ),
    "UISettings": (
        ("bench_zone_sell_left", _TF, (0.0475, 0.85)), ("bench_zone_sell_right", _TF, (0.9525, 0.85)),
        ("sell_zone_fallback_x_ratio", 0.0475), ("sell_zone_fallback_y_ratio", 0.85),
        ("target_aspect_ratio", 16.0 / 9.0), ("park_cursor_safe_pos", _TF, (0.02, 0.50)),
    ),
    "TimingSettings": (
        ("modal_card_to_confirm_delay_s", 0.22), ("click_min_delay_ms", 55), ("click_max_delay_ms", 95),
        ("click_delay_sigma", 10.0), ("fast_restore_delay_s", 0.012), ("drag_duration_s", 0.22),
        ("drag_steps", 12), ("drag_clip_margin", 40), ("key_press_hold_s", 0.04),
        ("visual_transition_timeout_s", 0.85), ("visual_transition_poll_interval_s", 0.06), ("runner_loop_tick_target_s", 0.35), ("combat_poll_sleep_s", 0.30),
    ),
    "StrategySettings": (
        ("role_synergy_score", 25.0), ("main_bond_synergy_score", 30.0), ("sec_bond_synergy_score", 15.0),
        ("target_strategy_bonus", 200.0), ("env_t0_bonus", 50.0), ("max_env_refreshes", 1),
        ("max_strategy_refreshes", 3), ("env_high_tier_score", 95.0), ("strat_high_tier_score", 85.0),
        ("dual_pool_min_conf", 0.70), ("confirm_cooldown_s", 2.0),
        ("env_default_base_score_reroll", 60.0), ("env_default_base_score_node", 50.0), ("strat_default_base_score", 50.0),
    ),
    "CaptureSettings": (
        ("triple_buffer_enabled", True), ("pin_consumer", True), ("max_fps", 60),
        ("geometry_cache_ttl_s", 0.15), ("target_width", 1920), ("target_height", 1080),
        ("aspect_ratio", 16.0 / 9.0), ("use_win32_printwindow", True), ("capture_backend", "wgc"),
    ),
    "MouseSettings": (("wind_mouse_enabled", True), ("winmm_hybrid_timer", True)),
    "DetectionLossSettings": (("btn_battle_conf", 0.25),),
    "VisionSettings": (("yolo_imgsz", 1280), ("device", "auto"), ("cpu_threads", 4), ("prefer_onnx", True)),
    "DeepMetricSettings": (
        ("backbone", "dinov2"), ("embedding_dim", 384), ("hnsw_m", 32), ("hnsw_ef_search", 64),
        ("hnsw_ef_construction", 64), ("cluster_sim_threshold", 0.80), ("min_cluster_samples", 3),
        ("fuse_color_score", True), ("color_score_weight", 0.25), ("gemm_accel", True), ("device", "auto"),
        ("cpu_threads", 4), ("prefer_onnx", True), ("prune_inactive_gallery", True), ("multiscale_ambiguous_only", True),
    ),
    "SeasonSettings": (("czbs", True), ("yjl", True)),
    "HotkeySettings": (
        ("pause_key", "F8"), ("snapshot_key", "F9"), ("emergency_abort_key", "Shift+Esc"),
        ("require_foreground_for_keys", True),
    ),
    "UnifiedPolicySettings": (
        ("enabled", True),
        ("shadow_mode", False),
        ("disable_subjective_overrides", True),
        ("enforce_hard_guardrails", True),
        ("min_confidence", 0.15),
        ("model_onnx_path", "data/ml/unified_policy_v3.onnx"),
        ("history_window", 12),
    ),
}


def _build_settings_class(name: str, spec: tuple):
    """按表格构建 frozen dataclass；缺省类型由默认值推导，可变默认值经 _F 转 default_factory。"""
    entries = []
    for entry in spec:
        if len(entry) == 2:
            entries.append((entry[0], type(entry[1]), entry[1]))
        else:
            field_name, field_type, default = entry
            entries.append((field_name, field_type,
                            field(default_factory=default.make) if isinstance(default, _F) else default))
    return make_dataclass(name, entries, frozen=True)


for _group_name, _group_spec in _SPECS.items():
    globals()[_group_name] = _build_settings_class(_group_name, _group_spec)
del _group_name, _group_spec


@dataclass
class GameSettings:
    """货币战争全局参数聚合托管类。"""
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
    unified_policy: UnifiedPolicySettings = field(default_factory=UnifiedPolicySettings)


# 全局默认单例
GLOBAL_SETTINGS = GameSettings()


# ---------------------------------------------------------------------------
# 通用槽位/检测目标数据解析辅助函数 (消除多处重复手写)
# ---------------------------------------------------------------------------
def _safe_box_center(box: Any) -> Tuple[int, int]:
    """由包围盒计算中心点；非法/退化盒返回 (0,0)。"""
    try:
        if box and len(box) >= 4:
            x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
            if x2 > x1 and y2 > y1:
                return (int(round((x1 + x2) / 2.0)), int(round((y1 + y2) / 2.0)))
    except (TypeError, ValueError):
        pass
    return (0, 0)


def extract_slot_role_name(unit: Any) -> str:
    """统一提取角色标识/名称；取不到时返回空串（绝不返回对象 repr 或 "empty"）。"""
    if unit is None:
        return ""
    if isinstance(unit, str):
        clean = unit.strip()
        return "" if not clean or clean == "empty" else clean
    if isinstance(unit, dict):
        if unit.get("is_empty", False):
            return ""
        match = unit.get("match")
        if isinstance(match, dict):
            for key in ("canonical_name", "friendly_name", "name"):
                value = match.get(key)
                if value and str(value).strip() != "empty":
                    return str(value).strip()
        raw = unit.get("role_name") or unit.get("name", "")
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
    """统一提取槽位/检测目标的几何中心点 (优先 center，缺省通过 box 计算)。"""
    if unit is None or isinstance(unit, (str, bytes)):
        return _safe_box_center(box)
    center = unit.get("center", (0, 0)) if isinstance(unit, dict) else getattr(unit, "center", (0, 0))
    if isinstance(center, (tuple, list)) and len(center) >= 2 and (center[0] != 0 or center[1] != 0):
        return (int(round(center[0])), int(round(center[1])))
    return _safe_box_center(unit.get("box", box) if isinstance(unit, dict) else getattr(unit, "box", box))


def extract_slot_id(unit: Any) -> int:
    """统一提取槽位序号索引。"""
    if isinstance(unit, dict):
        raw = unit.get("slot_id")
    elif unit is None or isinstance(unit, (str, bytes)):
        raw = 0
    else:
        raw = getattr(unit, "slot_id", 0)
    try:
        return 0 if raw is None else int(raw)
    except (TypeError, ValueError):
        return 0


__all__ = [
    "EconomySettings", "ShopSettings", "BenchSettings", "EquipmentSettings", "PlacementSettings", "OCRSettings",
    "UISettings", "TimingSettings", "StrategySettings", "CaptureSettings", "MouseSettings", "DetectionLossSettings",
    "VisionSettings", "DeepMetricSettings", "SeasonSettings", "HotkeySettings", "UnifiedPolicySettings", "GameSettings", "GLOBAL_SETTINGS",
    "extract_slot_role_name", "_safe_box_center", "extract_slot_center", "extract_slot_id",
]