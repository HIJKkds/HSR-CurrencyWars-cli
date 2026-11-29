# -*- coding: utf-8 -*-
"""
core/season/lineup_codec.py - 阵容方案码与战术策略码 Base64 紧凑编解码中枢

支持格式规范：
1. 包含赛季版本 (如 4.7.0)、阵容代号、主 C 角色、核心羁绊、优先神装、奇遇推荐与站位编队；
2. 内部集成 CRC32 二进制校验和防篡改校验；
3. URL 安全 Base64 编码 (urlsafe_b64encode)，便于玩家社区分享与跨设备导入导出。
"""
from __future__ import annotations

import base64
import json
import logging
import re
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
from pydantic import BaseModel, Field

logger = logging.getLogger("LineupCodec")

_NORM_CHAR_RE = re.compile(r"[\s·•・&＆\-_]+")


def _get_season_manager_safe() -> Any:
    """尝试获取全局 SeasonAssetManager；若环境未就绪则安全降级返回 None。"""
    try:
        from core.season.manager import get_season_manager

        return get_season_manager()
    except Exception:
        return None


def _resolve_character_alias(raw_name: str, season_mgr: Any) -> str:
    clean = str(raw_name or "").strip()
    if not clean:
        return ""
    if season_mgr is not None:
        try:
            from core.season.manager import resolve_alias

            resolved = resolve_alias(clean, kind="character", season_mgr=season_mgr)
            if resolved:
                return str(resolved).strip()
        except Exception:
            pass
    return clean


def _resolve_equipment_alias(raw_name: str, season_mgr: Any) -> str:
    clean = str(raw_name or "").strip()
    if not clean:
        return ""
    if season_mgr is not None:
        try:
            from core.season.manager import resolve_alias

            resolved = resolve_alias(clean, kind="equipment", season_mgr=season_mgr)
            if resolved:
                return str(resolved).strip()
        except Exception:
            pass
    return clean


def _default_profile_path() -> Path:
    try:
        from core.infra.config import get_data_dir

        return Path(get_data_dir()) / "user_account_profile.json"
    except Exception:
        return Path(__file__).resolve().parents[2] / "data" / "user_account_profile.json"


class FormationLayout(BaseModel):
    front: List[str] = Field(default_factory=list, description="前排推荐站位角色列表")
    back: List[str] = Field(default_factory=list, description="后排推荐站位角色列表")


class LineupScheme(BaseModel):
    """阵容策略完整模型"""
    version: str = Field(default="4.7.0", description="适配游戏与赛季版本号")
    name: str = Field(..., description="阵容方案中文名称")
    carry: str = Field(..., description="核心主 C 英雄名称")
    core_bonds: List[str] = Field(default_factory=list, description="核心大羁绊列表")
    priority_items: List[str] = Field(default_factory=list, description="核心主 C 优先神装列表")
    early_encounter: List[str] = Field(default_factory=list, description="开局推荐奇遇伙伴名称")
    formation: FormationLayout = Field(default_factory=FormationLayout, description="站位阵型布局")
    author: Optional[str] = Field(default="Hydrogen", description="方案作者")


class LineupCodec:
    """
    阵容码 Base64 编解码引擎
    """
    HEADER_PREFIX = "HSR47:"

    @classmethod
    def encode(cls, scheme: LineupScheme) -> str:
        """将阵容方案序列化、加校验和并转为 Base64 阵容码"""
        data_dict = scheme.model_dump()
        raw_json = json.dumps(data_dict, ensure_ascii=False, separators=(',', ':')).encode("utf-8")
        # 计算 4 字节 CRC32 校验和
        checksum = zlib.crc32(raw_json) & 0xFFFFFFFF
        checksum_bytes = checksum.to_bytes(4, byteorder="big")

        payload = checksum_bytes + raw_json
        b64_str = base64.urlsafe_b64encode(payload).decode("ascii").rstrip("=")
        return f"{cls.HEADER_PREFIX}{b64_str}"

    @classmethod
    def decode(cls, code_str: str) -> LineupScheme:
        """从 Base64 阵容码解析、校验完整性并反序列化为 LineupScheme 模型"""
        clean_code = str(code_str or "").strip()
        if clean_code.startswith(cls.HEADER_PREFIX):
            clean_code = clean_code[len(cls.HEADER_PREFIX):]

        # 补齐 Base64 padding
        pad_len = (4 - (len(clean_code) % 4)) % 4
        padded = clean_code + ("=" * pad_len)

        try:
            payload = base64.urlsafe_b64decode(padded)
        except Exception as e:
            raise ValueError(f"阵容码 Base64 解码失败: {e}")

        if len(payload) < 5:
            raise ValueError("阵容码数据长度不足，无法解析校验和")

        checksum_expected = int.from_bytes(payload[:4], byteorder="big")
        raw_json_bytes = payload[4:]
        checksum_actual = zlib.crc32(raw_json_bytes) & 0xFFFFFFFF

        if checksum_expected != checksum_actual:
            raise ValueError(f"阵容码 CRC32 校验和不匹配 (预期 {checksum_expected:#x}, 实际 {checksum_actual:#x})，数据已损坏或遭篡改")

        try:
            raw_dict = json.loads(raw_json_bytes.decode("utf-8"))
        except Exception as e:
            raise ValueError(f"阵容码 JSON 结构解析失败: {e}")

        # 强化校验：确保解压反序列化后的根节点为 JSON 对象 (dict)，防范非对象 JSON 注入攻击
        if not isinstance(raw_dict, dict):
            raise ValueError(f"Lineup payload must be a JSON object, got {type(raw_dict).__name__}")

        try:
            return LineupScheme(**raw_dict)
        except Exception as e:
            raise ValueError(f"阵容码模型反序列化失败: {e}")


class BlueprintUnitSpec(BaseModel):
    """战术蓝图单位规格定义"""

    role_id: str = Field(..., description="标准化角色 ID 或中文名称")
    is_core_carry: bool = Field(default=False, description="是否为核心主 C")
    target_star: int = Field(default=2, ge=1, le=3, description="目标追星等级 (1-3)")
    recommended_items: List[str] = Field(default_factory=list, description="推荐核心装备列表 (0-3 件)")
    is_transition_unit: bool = Field(default=False, description="是否为过渡打工棋子")
    is_high_cost_support: bool = Field(default=False, description="是否为用户显式指定的高费辅助")
    cost: Optional[int] = Field(default=None, description="角色费用")


class TacticalBlueprint(LineupScheme):
    """扩展战术蓝图模型：兼容 LineupScheme 并承载外部攻略与米游社卡片信息"""

    name: str = Field(default="未命名攻略", description="阵容方案中文名称")
    carry: str = Field(default="", description="核心主 C 英雄名称")
    tempo_tag: str = Field(
        default="auto",
        description="可选节奏标签（默认 auto）",
    )
    units: List[BlueprintUnitSpec] = Field(default_factory=list, description="蓝图棋子列表及追星/出装规格")
    target_bond_counts: Dict[str, int] = Field(default_factory=dict, description="目标羁绊及激活人数")
    source_share_code: Optional[str] = Field(default=None, description="原始分享码或外部攻略来源码")


class RoleAccountStatus(BaseModel):
    """单个角色的玩家账号练度状态"""

    owned: bool = Field(default=True, description="是否拥有该角色")
    eidolon: int = Field(default=0, description="星魂等级 (0-6)")
    signature_lightcone: bool = Field(default=False, description="是否拥有专属光锥")
    investment_score: float = Field(default=1.0, description="练度/遗器投入评分 (0.5-2.0)")


class UserAccountProfile(BaseModel):
    """玩家账号角色池练度档案，用于修正过渡主 C 与高费卡评估乘区"""

    default_unowned_transition_multiplier: float = Field(default=0.35, description="未拥有过渡角色默认乘区")
    default_owned_multiplier: float = Field(default=1.0, description="已拥有角色默认乘区")
    characters: Dict[str, RoleAccountStatus] = Field(default_factory=dict, description="角色名 -> 练度档案映射")

    @classmethod
    def load(cls, path: Optional[Union[str, Path]] = None) -> "UserAccountProfile":
        """从指定路径或 data/user_account_profile.json 加载账号档案，缺失或空文件时安全回退默认配置"""
        target = Path(path) if path is not None else _default_profile_path()
        if not target.exists() or not target.is_file():
            return cls()
        try:
            from core.season.repository import get_data_repository

            data = get_data_repository(target.parent).get_json(target.name, default=None)
            if data is None:
                return cls()
        except Exception as e:
            logger.warning("读取账号档案 %s 失败，使用默认配置: %s", target, e)
            return cls()

        if not isinstance(data, dict):
            return cls()

        cleaned = dict(data)
        raw_chars = cleaned.get("characters")
        if isinstance(raw_chars, dict):
            cleaned["characters"] = {
                str(k): v
                for k, v in raw_chars.items()
                if not str(k).startswith("_") and isinstance(v, (dict, RoleAccountStatus))
            }
        else:
            cleaned["characters"] = {}

        try:
            return cls(**cleaned)
        except Exception as e:
            logger.warning("解析账号档案模型失败，使用默认配置: %s", e)
            return cls()

    def compute_account_multiplier(
        self,
        role_name: str,
        is_transition_carry: bool = False,
        is_high_cost_support: bool = False,
    ) -> float:
        """根据账号角色练度计算选牌/过渡评估乘区"""
        if role_name in self.characters:
            st = self.characters[role_name]
            if not st.owned:
                return 0.90 if is_high_cost_support else float(self.default_unowned_transition_multiplier)
            base = max(0.5, float(st.investment_score))
            if st.eidolon >= 2:
                base += 0.15
            if st.signature_lightcone:
                base += 0.10
            return round(min(2.0, base), 4)
        return 1.0


class StrategyImportHub:
    """外部攻略与阵容码导入标准化及决策注入中枢"""

    @staticmethod
    def normalize_tempo_tag(raw_tag: str) -> str:
        """保留用户显式填写的节奏标签；未指定时回退 auto（不再强制映射非官方节奏预设）"""
        text = str(raw_tag or "").strip()
        if not text:
            return "auto"
        return text.lower() if text.isascii() else text

    @classmethod
    def _extract_tempo_tag(cls, card_data: Dict[str, Any], raw_title: str) -> str:
        raw_tempo = str(card_data.get("tempo_tag") or card_data.get("strategy_tag") or "").strip()
        if raw_tempo:
            normalized = cls.normalize_tempo_tag(raw_tempo)
            if normalized != "auto":
                return normalized
        if "|" in raw_title:
            for part in raw_title.split("|"):
                normalized = cls.normalize_tempo_tag(part)
                if normalized != "auto":
                    return normalized
        return cls.normalize_tempo_tag(raw_title)

    @classmethod
    def _parse_units(cls, raw_units: Any, season_mgr: Any) -> List[BlueprintUnitSpec]:
        if not isinstance(raw_units, list):
            return []
        parsed: List[BlueprintUnitSpec] = []
        for item in raw_units:
            if isinstance(item, BlueprintUnitSpec):
                resolved_role = _resolve_character_alias(item.role_id, season_mgr)
                resolved_items = [
                    x for x in (_resolve_equipment_alias(eq, season_mgr) for eq in item.recommended_items) if x
                ]
                parsed.append(
                    item.model_copy(
                        update={
                            "role_id": resolved_role,
                            "recommended_items": resolved_items,
                        }
                    )
                )
            elif isinstance(item, dict):
                raw_role = (
                    item.get("role_id")
                    or item.get("name")
                    or item.get("role_name")
                    or item.get("character")
                    or item.get("id")
                    or ""
                )
                role_id = _resolve_character_alias(str(raw_role), season_mgr)
                if not role_id:
                    continue
                is_core_carry = bool(item.get("is_core_carry", item.get("is_carry", False)))
                raw_star = item.get("target_star", item.get("star", 2))
                try:
                    target_star = max(1, min(3, int(raw_star)))
                except (TypeError, ValueError):
                    target_star = 2
                raw_items = item.get("recommended_items")
                if raw_items is None:
                    raw_items = item.get("items") if item.get("items") is not None else item.get("equipments", [])
                rec_items: List[str] = []
                if isinstance(raw_items, list):
                    for eq in raw_items:
                        resolved_eq = _resolve_equipment_alias(str(eq), season_mgr)
                        if resolved_eq and resolved_eq not in rec_items:
                            rec_items.append(resolved_eq)
                is_transition = bool(item.get("is_transition_unit", item.get("is_transition", False)))
                is_high_cost_support = bool(item.get("is_high_cost_support", False))
                raw_cost = item.get("cost")
                cost: Optional[int] = None
                if raw_cost is not None:
                    try:
                        cost = int(raw_cost)
                    except (TypeError, ValueError):
                        cost = None
                parsed.append(
                    BlueprintUnitSpec(
                        role_id=role_id,
                        is_core_carry=is_core_carry,
                        target_star=target_star,
                        recommended_items=rec_items,
                        is_transition_unit=is_transition,
                        is_high_cost_support=is_high_cost_support,
                        cost=cost,
                    )
                )
            elif isinstance(item, str):
                role_id = _resolve_character_alias(item, season_mgr)
                if role_id:
                    parsed.append(BlueprintUnitSpec(role_id=role_id))
        return parsed

    @staticmethod
    def _parse_bonds(card_data: Dict[str, Any]) -> tuple[Dict[str, int], List[str]]:
        raw_bonds = card_data.get("target_bond_counts")
        if raw_bonds is None:
            raw_bonds = card_data.get("bonds")

        bond_counts: Dict[str, int] = {}
        derived_core: List[str] = []

        if isinstance(raw_bonds, dict):
            for k, v in raw_bonds.items():
                b_name = str(k).strip()
                if not b_name:
                    continue
                try:
                    bond_counts[b_name] = int(v)
                except (TypeError, ValueError):
                    bond_counts[b_name] = 1
        elif isinstance(raw_bonds, list):
            for entry in raw_bonds:
                if isinstance(entry, dict):
                    b_name = str(entry.get("name") or entry.get("bond") or "").strip()
                    if not b_name:
                        continue
                    try:
                        cnt = int(entry.get("count", entry.get("num", 1)))
                    except (TypeError, ValueError):
                        cnt = 1
                    bond_counts[b_name] = cnt
                elif isinstance(entry, str):
                    b_name = entry.strip()
                    if b_name:
                        bond_counts[b_name] = bond_counts.get(b_name, 0) or 1
                        if b_name not in derived_core:
                            derived_core.append(b_name)

        raw_core_bonds = card_data.get("core_bonds")
        if isinstance(raw_core_bonds, list) and raw_core_bonds:
            core_bonds = [str(b).strip() for b in raw_core_bonds if str(b).strip()]
        elif derived_core:
            core_bonds = derived_core
        elif bond_counts:
            core_bonds = [k for k, _ in sorted(bond_counts.items(), key=lambda kv: kv[1], reverse=True)]
        else:
            core_bonds = []

        return bond_counts, core_bonds

    @classmethod
    def from_miyoushe_card(cls, card_data: Dict[str, Any]) -> TacticalBlueprint:
        """将米游社/游戏内攻略卡片字典标准化为 TacticalBlueprint"""
        if not isinstance(card_data, dict):
            raise ValueError(f"攻略卡片数据必须为 dict，实际为 {type(card_data).__name__}")

        season_mgr = _get_season_manager_safe()
        raw_title = str(card_data.get("title") or card_data.get("name") or "").strip()
        name = str(card_data.get("name") or raw_title or "未命名攻略").strip() or "未命名攻略"
        tempo_tag = cls._extract_tempo_tag(card_data, raw_title or name)

        raw_units = card_data.get("units")
        if raw_units is None:
            raw_units = card_data.get("characters", [])
        units = cls._parse_units(raw_units, season_mgr)

        target_bond_counts, core_bonds = cls._parse_bonds(card_data)

        carry = _resolve_character_alias(str(card_data.get("carry") or ""), season_mgr)
        if not carry:
            for unit in units:
                if unit.is_core_carry and unit.role_id:
                    carry = unit.role_id
                    break

        priority_items: List[str] = []
        raw_prio = card_data.get("priority_items")
        if isinstance(raw_prio, list):
            for eq in raw_prio:
                resolved_eq = _resolve_equipment_alias(str(eq), season_mgr)
                if resolved_eq and resolved_eq not in priority_items:
                    priority_items.append(resolved_eq)
        if not priority_items:
            for unit in units:
                if (unit.is_core_carry or (carry and unit.role_id == carry)) and unit.recommended_items:
                    priority_items = list(unit.recommended_items)
                    break

        raw_formation = card_data.get("formation")
        if isinstance(raw_formation, FormationLayout):
            formation = FormationLayout(
                front=[_resolve_character_alias(x, season_mgr) for x in raw_formation.front if x],
                back=[_resolve_character_alias(x, season_mgr) for x in raw_formation.back if x],
            )
        elif isinstance(raw_formation, dict):
            formation = FormationLayout(
                front=[
                    x
                    for x in (_resolve_character_alias(str(r), season_mgr) for r in raw_formation.get("front", []))
                    if x
                ],
                back=[
                    x
                    for x in (_resolve_character_alias(str(r), season_mgr) for r in raw_formation.get("back", []))
                    if x
                ],
            )
        else:
            formation = FormationLayout()

        early_encounter = [
            str(x).strip()
            for x in (card_data.get("early_encounter") or [])
            if str(x).strip()
        ]
        source_share_code = card_data.get("source_share_code")
        if source_share_code is None:
            source_share_code = card_data.get("share_code")
        if source_share_code is not None:
            source_share_code = str(source_share_code).strip() or None

        return TacticalBlueprint(
            version=str(card_data.get("version") or "4.7.0"),
            name=name,
            carry=carry,
            core_bonds=core_bonds,
            priority_items=priority_items,
            early_encounter=early_encounter,
            formation=formation,
            author=card_data.get("author", "Hydrogen"),
            tempo_tag=tempo_tag,
            units=units,
            target_bond_counts=target_bond_counts,
            source_share_code=source_share_code,
        )

    @classmethod
    def from_share_code_or_dict(cls, payload: Union[str, Dict[str, Any]]) -> TacticalBlueprint:
        """统一入口：支持 HSR47: 分享码、JSON 字符串或攻略卡片字典"""
        if isinstance(payload, TacticalBlueprint):
            return payload
        if isinstance(payload, LineupScheme):
            units = (
                [
                    BlueprintUnitSpec(
                        role_id=payload.carry,
                        is_core_carry=True,
                        recommended_items=list(payload.priority_items),
                    )
                ]
                if payload.carry
                else []
            )
            return TacticalBlueprint(**payload.model_dump(), units=units)
        if isinstance(payload, dict):
            return cls.from_miyoushe_card(payload)
        if isinstance(payload, str):
            text = payload.strip()
            if not text:
                raise ValueError("导入攻略载荷为空字符串")
            if text.startswith(LineupCodec.HEADER_PREFIX):
                scheme = LineupCodec.decode(text)
                units = (
                    [
                        BlueprintUnitSpec(
                            role_id=scheme.carry,
                            is_core_carry=True,
                            recommended_items=list(scheme.priority_items),
                        )
                    ]
                    if scheme.carry
                    else []
                )
                return TacticalBlueprint(
                    **scheme.model_dump(),
                    units=units,
                    source_share_code=text,
                )
            try:
                parsed = json.loads(text)
            except Exception as e:
                raise ValueError(f"无法识别的攻略字符串载荷 (既非 {LineupCodec.HEADER_PREFIX} 码亦非合法 JSON): {e}")
            if not isinstance(parsed, dict):
                raise ValueError(f"攻略 JSON 根节点必须为对象 (dict)，实际为 {type(parsed).__name__}")
            return cls.from_miyoushe_card(parsed)
        raise TypeError(f"不支持的攻略载荷类型: {type(payload).__name__}")

    @classmethod
    def apply_blueprint(
        cls,
        blueprint: TacticalBlueprint,
        policy_engine: Any = None,
        equipment_mgr: Any = None,
        account_profile: Optional[UserAccountProfile] = None,
    ) -> Dict[str, Any]:
        """将标准化 TacticalBlueprint 注入策略引擎与装备管理器，返回应用摘要"""
        bonds = list(blueprint.core_bonds)
        if not bonds and blueprint.target_bond_counts:
            bonds = [
                k for k, _ in sorted(blueprint.target_bond_counts.items(), key=lambda kv: kv[1], reverse=True)
            ]

        main_bond = bonds[0] if bonds else ""
        secondary_bonds = list(bonds[1:]) if len(bonds) > 1 else []

        override_chars: List[str] = []
        for candidate in (
            [blueprint.carry]
            + [u.role_id for u in blueprint.units]
            + list(blueprint.formation.front)
            + list(blueprint.formation.back)
        ):
            clean = str(candidate or "").strip()
            if clean and clean not in override_chars:
                override_chars.append(clean)

        explicit_support_roles: List[str] = [
            str(u.role_id).strip()
            for u in blueprint.units
            if u.role_id and bool(u.is_high_cost_support)
        ]
        if policy_engine is not None and explicit_support_roles:
            existing_roles = set(getattr(policy_engine, "high_cost_support_roles", set()) or set())
            existing_roles.update(explicit_support_roles)
            setter = getattr(policy_engine, "set_high_cost_support_roles", None)
            if callable(setter):
                setter(existing_roles)
            else:
                policy_engine.high_cost_support_roles = existing_roles

        account_multipliers: Dict[str, float] = {}
        if account_profile is not None:
            designated_fn = getattr(policy_engine, "is_designated_high_cost_support", None)
            for unit in blueprint.units:
                if not unit.role_id:
                    continue
                is_trans_carry = bool(unit.is_transition_unit or (unit.is_core_carry and unit.is_transition_unit))
                is_hi_support = bool(unit.is_high_cost_support) or (
                    callable(designated_fn) and bool(designated_fn(unit.role_id))
                )
                account_multipliers[unit.role_id] = account_profile.compute_account_multiplier(
                    unit.role_id,
                    is_transition_carry=is_trans_carry,
                    is_high_cost_support=is_hi_support,
                )
            if blueprint.carry and blueprint.carry not in account_multipliers:
                is_carry_hi_support = callable(designated_fn) and bool(designated_fn(blueprint.carry))
                account_multipliers[blueprint.carry] = account_profile.compute_account_multiplier(
                    blueprint.carry,
                    is_transition_carry=False,
                    is_high_cost_support=is_carry_hi_support,
                )

        if policy_engine is not None:
            if main_bond:
                policy_engine.main_bond = main_bond
            policy_engine.secondary_bonds = secondary_bonds
            policy_engine.client_override_characters = set(override_chars)
            policy_engine.tempo_tag = blueprint.tempo_tag
            if account_profile is not None:
                policy_engine.account_profile = account_profile

        role_to_items: Dict[str, List[str]] = {}
        for unit in blueprint.units:
            if unit.role_id and unit.recommended_items:
                deduped = list(dict.fromkeys(str(x).strip() for x in unit.recommended_items if str(x).strip()))
                if deduped:
                    role_to_items[unit.role_id] = deduped
        if blueprint.carry and blueprint.priority_items:
            prio_deduped = list(dict.fromkeys(str(x).strip() for x in blueprint.priority_items if str(x).strip()))
            if prio_deduped:
                existing = role_to_items.get(blueprint.carry, [])
                merged = list(dict.fromkeys(prio_deduped + existing))
                role_to_items[blueprint.carry] = merged

        if equipment_mgr is not None and role_to_items:
            override_fn = getattr(equipment_mgr, "apply_character_equipment_overrides", None)
            if callable(override_fn):
                override_fn(role_to_items)
            else:
                prefs = getattr(equipment_mgr, "_character_preferences", None)
                if isinstance(prefs, dict):
                    prefs.update(role_to_items)
                norm_prefs = getattr(equipment_mgr, "_norm_char_preferences", None)
                if isinstance(norm_prefs, dict):
                    for role_name, items in role_to_items.items():
                        norm_key = _NORM_CHAR_RE.sub("", str(role_name)).strip().lower()
                        if norm_key:
                            norm_prefs[norm_key] = list(items)
                sorted_names = getattr(equipment_mgr, "_sorted_char_names", None)
                if isinstance(sorted_names, list) and isinstance(prefs, dict):
                    equipment_mgr._sorted_char_names = sorted(
                        [c for c in prefs.keys() if len(c) >= 2],
                        key=len,
                        reverse=True,
                    )

        return {
            "blueprint_name": blueprint.name,
            "tempo_tag": blueprint.tempo_tag,
            "main_bond": main_bond,
            "secondary_bonds": secondary_bonds,
            "override_characters": override_chars,
            "role_equipment_overrides": role_to_items,
            "account_multipliers": account_multipliers,
            "policy_applied": policy_engine is not None,
            "equipment_applied": equipment_mgr is not None and bool(role_to_items),
        }


__all__ = [
    "FormationLayout",
    "LineupScheme",
    "LineupCodec",
    "BlueprintUnitSpec",
    "TacticalBlueprint",
    "RoleAccountStatus",
    "UserAccountProfile",
    "StrategyImportHub",
]
