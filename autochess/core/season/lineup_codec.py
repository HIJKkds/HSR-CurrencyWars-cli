"""core/season/lineup_codec.py - 阵容方案码与战术策略码 Base64 紧凑编解码中枢（CRC32 校验 + URL 安全 Base64）"""
from __future__ import annotations
import base64, json, logging, re, zlib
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
    except Exception: return None
def _resolve_alias(raw_name: str, season_mgr: Any, kind: str) -> str:
    clean = str(raw_name or "").strip()
    if not clean: return ""
    if season_mgr is not None:
        try:
            from core.season.manager import resolve_alias
            resolved = resolve_alias(clean, kind=kind, season_mgr=season_mgr)
            if resolved: return str(resolved).strip()
        except Exception: pass
    return clean
def _resolve_character_alias(raw_name: str, season_mgr: Any) -> str: return _resolve_alias(raw_name, season_mgr, "character")
def _resolve_equipment_alias(raw_name: str, season_mgr: Any) -> str: return _resolve_alias(raw_name, season_mgr, "equipment")
def _default_profile_path() -> Path:
    try:
        from core.infra.config import get_data_dir
        return Path(get_data_dir()) / "user_account_profile.json"
    except Exception: return Path(__file__).resolve().parents[2] / "data" / "user_account_profile.json"
class FormationLayout(BaseModel):
    front: List[str] = Field(default_factory=list); back: List[str] = Field(default_factory=list)
class LineupScheme(BaseModel):
    """阵容策略完整模型"""
    version: str = "4.7.0"; name: str; carry: str; core_bonds: List[str] = Field(default_factory=list); priority_items: List[str] = Field(default_factory=list); early_encounter: List[str] = Field(default_factory=list); formation: FormationLayout = Field(default_factory=FormationLayout); author: Optional[str] = "Hydrogen"
class LineupCodec:
    """阵容码 Base64 编解码引擎"""
    HEADER_PREFIX = "HSR47:"
    @classmethod
    def encode(cls, scheme: LineupScheme) -> str:
        """将阵容方案序列化、加 CRC32 校验和并转为 Base64 阵容码"""
        raw_json = json.dumps(scheme.model_dump(), ensure_ascii=False, separators=(",", ":")).encode("utf-8"); payload = (zlib.crc32(raw_json) & 0xFFFFFFFF).to_bytes(4, byteorder="big") + raw_json; return cls.HEADER_PREFIX + base64.urlsafe_b64encode(payload).decode("ascii").rstrip("=")
    @classmethod
    def decode(cls, code_str: str) -> LineupScheme:
        """从 Base64 阵容码解析、校验完整性并反序列化为 LineupScheme 模型"""
        clean_code = str(code_str or "").strip()
        if clean_code.startswith(cls.HEADER_PREFIX): clean_code = clean_code[len(cls.HEADER_PREFIX):]
        padded = clean_code + ("=" * ((4 - (len(clean_code) % 4)) % 4))
        try: payload = base64.urlsafe_b64decode(padded)
        except Exception as e: raise ValueError(f"阵容码 Base64 解码失败: {e}")
        if len(payload) < 5: raise ValueError("阵容码数据长度不足，无法解析校验和")
        checksum_expected = int.from_bytes(payload[:4], byteorder="big"); raw_json_bytes = payload[4:]; checksum_actual = zlib.crc32(raw_json_bytes) & 0xFFFFFFFF
        if checksum_expected != checksum_actual:
            raise ValueError(f"阵容码 CRC32 校验和不匹配 (预期 {checksum_expected:#x}, 实际 {checksum_actual:#x})，数据已损坏或遭篡改")
        try: raw_dict = json.loads(raw_json_bytes.decode("utf-8"))
        except Exception as e: raise ValueError(f"阵容码 JSON 结构解析失败: {e}")
        if not isinstance(raw_dict, dict): raise ValueError(f"Lineup payload must be a JSON object, got {type(raw_dict).__name__}")
        try: return LineupScheme(**raw_dict)
        except Exception as e: raise ValueError(f"阵容码模型反序列化失败: {e}")
class BlueprintUnitSpec(BaseModel):
    """战术蓝图单位规格定义"""
    role_id: str; is_core_carry: bool = False; target_star: int = Field(default=2, ge=1, le=3); recommended_items: List[str] = Field(default_factory=list); is_transition_unit: bool = False; is_high_cost_support: bool = False; cost: Optional[int] = None
class TacticalBlueprint(LineupScheme):
    """扩展战术蓝图模型：兼容 LineupScheme 并承载外部攻略与米游社卡片信息"""
    name: str = "未命名攻略"; carry: str = ""; tempo_tag: str = "auto"; units: List[BlueprintUnitSpec] = Field(default_factory=list); target_bond_counts: Dict[str, int] = Field(default_factory=dict); source_share_code: Optional[str] = None
class RoleAccountStatus(BaseModel):
    """单个角色的玩家账号练度与星魂状态（v2.2 支持奇缘星魂）"""
    owned: bool = True
    eidolon: int = 0
    qiyuan_eidolon: bool = False
    signature_lightcone: bool = False
    investment_score: float = 1.0

# S2 重点质变角色配置元数据（供模型推理、策略引擎、Agent 提示词与前端工作台共用）
def _load_account_power_spike_bundle() -> Dict[str, Any]:
    path = Path(__file__).resolve().parents[2] / "data" / "ml" / "priors" / "account_power_spikes.json"
    if not path.exists():
        return {"labels": {}, "specs": {}}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {"labels": {}, "specs": {}}
    except Exception:
        return {"labels": {}, "specs": {}}

_ACCOUNT_SPIKE_BUNDLE: Dict[str, Any] = _load_account_power_spike_bundle()
_ACCOUNT_LABELS: Dict[str, str] = dict(_ACCOUNT_SPIKE_BUNDLE.get("labels") or {})
ACCOUNT_POWER_SPIKE_SPECS: Dict[str, Dict[str, Any]] = dict(_ACCOUNT_SPIKE_BUNDLE.get("specs") or {})

class UserAccountProfile(BaseModel):
    """玩家账号角色池练度与星魂档案（v2.2，同时作用于模型推理与 Agent 模式）"""
    schema_version: str = "2.0"
    enabled: bool = True
    high_eidolon_threshold: int = 2
    default_unowned_transition_multiplier: float = 0.35
    default_owned_multiplier: float = 1.0
    characters: Dict[str, RoleAccountStatus] = Field(default_factory=dict)

    def has_active_overrides(self) -> bool:
        return bool(self.enabled and self.characters)

    def _get_status(self, role_name: str) -> Optional[RoleAccountStatus]:
        key = str(role_name or "").replace("•", "·").strip()
        if not key:
            return None
        if key in self.characters:
            return self.characters[key]
        norm_key = _NORM_CHAR_RE.sub("", key).lower()
        for k, v in self.characters.items():
            if _NORM_CHAR_RE.sub("", str(k or "")).lower() == norm_key:
                return v
        return None

    @classmethod
    def load(cls, path: Optional[Union[str, Path]] = None) -> "UserAccountProfile":
        """从指定路径或 data/user_account_profile.json 加载账号档案，缺失或空文件时安全回退默认配置"""
        target = Path(path) if path is not None else _default_profile_path()
        if not target.exists() or not target.is_file(): return cls()
        try:
            from core.season.repository import get_data_repository
            data = get_data_repository(target.parent).get_json(target.name, default=None)
            if data is None: return cls()
        except Exception as e: logger.warning("读取账号档案 %s 失败，使用默认配置: %s", target, e); return cls()
        if not isinstance(data, dict): return cls()
        cleaned = dict(data); raw_chars = cleaned.get("characters")
        cleaned["characters"] = ({str(k).replace("•", "·").strip(): v for k, v in raw_chars.items() if not str(k).startswith("_") and isinstance(v, (dict, RoleAccountStatus))} if isinstance(raw_chars, dict) else {})
        try: return cls(**cleaned)
        except Exception as e: logger.warning("解析账号档案模型失败，使用默认配置: %s", e); return cls()

    def is_bond_unlocked_by_account(self, bond_name: str) -> bool:
        """检查某高门槛羁绊（如击破）是否已因用户账号高星魂配置解封。"""
        if not self.enabled:
            return False
        b = str(bond_name or "").strip()
        thr = max(1, int(self.high_eidolon_threshold or 2))
        for rname, spec in ACCOUNT_POWER_SPIKE_SPECS.items():
            if spec.get("unlocks_bond") != b:
                continue
            st = self._get_status(rname)
            if st is not None and st.owned and int(st.eidolon) >= thr:
                return True
        return False

    def allows_frontrow_carry(self, role_name: str) -> bool:
        """检查该角色是否因高星魂解锁前排主C定位（如高星魂千冶·刃）。"""
        if not self.enabled:
            return False
        key = str(role_name or "").replace("•", "·").strip()
        spec = ACCOUNT_POWER_SPIKE_SPECS.get(key) or {}
        if not spec.get("unlock_frontrow_carry_on_high_eidolon"):
            return False
        st = self._get_status(key)
        thr = max(1, int(self.high_eidolon_threshold or 2))
        return bool(st is not None and st.owned and int(st.eidolon) >= thr)

    def compute_model_account_signal(self, role_name: str, *, is_primary_carry: bool = False) -> float:
        """输出归一化到 [-0.5, 1.0] 的账号练度增益信号，供 ML 模型特征与打分器实时使用。"""
        if not self.enabled:
            return 0.0
        mult = self.compute_account_multiplier(role_name, is_primary_carry=is_primary_carry)
        return round(max(-0.5, min(1.0, (mult - 1.0) / 1.0)), 4)

    def compute_account_multiplier(self, role_name: str, is_transition_carry: bool = False, is_high_cost_support: bool = False, is_primary_carry: bool = False) -> float:
        """根据账号角色练度、高星魂与奇缘星魂计算选牌/过渡/模型评估乘区"""
        if not self.enabled:
            return 1.0
        key = str(role_name or "").replace("•", "·").strip()
        st = self._get_status(key)
        if st is None:
            return 1.0
        if not st.owned:
            return 0.90 if is_high_cost_support else float(self.default_unowned_transition_multiplier)
        spec = ACCOUNT_POWER_SPIKE_SPECS.get(key) or {}
        if spec.get("only_as_primary_carry") and not is_primary_carry:
            return 1.0
        thr = max(1, int(self.high_eidolon_threshold or 2))
        base = max(0.5, float(st.investment_score))
        if spec.get("owned_boost") and float(st.investment_score) >= 0.95:
            base += float(spec["owned_boost"])
        if st.qiyuan_eidolon:
            base += float(spec.get("qiyuan_boost", 0.25))
        if int(st.eidolon) >= thr:
            base += float(spec.get("high_eidolon_boost", 0.15))
        if st.signature_lightcone:
            base += 0.10
        return round(min(2.2, base), 4)

    def build_agent_prompt_summary(self) -> str:
        """生成面向 Agent 模式的账号星魂/奇缘星魂中文决策摘要。"""
        L = _ACCOUNT_LABELS
        if not self.has_active_overrides():
            return L.get("default_empty", "Default all-trial account profile.")
        thr = max(1, int(self.high_eidolon_threshold or 2))
        lines = []
        for rname, st in sorted(self.characters.items()):
            if not st.owned:
                continue
            tags = [f"{int(st.eidolon)}{L.get('eidolon_suffix', 'E')}"]
            if st.qiyuan_eidolon:
                tags.append(L.get("qiyuan_tag", "Qiyuan"))
            if st.signature_lightcone:
                tags.append(L.get("sig_lc_tag", "SigLC"))
            spec = ACCOUNT_POWER_SPIKE_SPECS.get(rname) or {}
            extra = []
            if spec.get("unlocks_bond") and int(st.eidolon) >= thr:
                extra.append(L.get("unlock_bond_fmt", "unlock[{bond}]").format(bond=spec["unlocks_bond"]))
            if spec.get("unlock_frontrow_carry_on_high_eidolon") and int(st.eidolon) >= thr:
                extra.append(L.get("frontrow_carry", "frontrow_carry"))
            if spec.get("unlock_long_carry_on_qiyuan") and st.qiyuan_eidolon:
                extra.append(L.get("qiyuan_long_carry", "qiyuan_long_carry"))
            if spec.get("unlock_long_carry_on_owned"):
                extra.append(L.get("owned_long_carry", "owned_long_carry"))
            if spec.get("only_as_primary_carry"):
                extra.append(L.get("primary_carry_only", "primary_carry_only"))
            suffix = f" ({'; '.join(extra)})" if extra else ""
            lines.append(f"- {rname}: {'+'.join(tags)}{suffix}")
        if not lines:
            return L.get("default_all_unowned", "Default all-trial account profile.")
        return L.get("header", "Custom account profile:") + "\n" + "\n".join(lines)

class StrategyImportHub:
    """外部攻略与阵容码导入标准化及决策注入中枢"""
    @staticmethod
    def normalize_tempo_tag(raw_tag: str) -> str:
        """保留用户显式填写的节奏标签；未指定时回退 auto。"""
        text = str(raw_tag or "").strip()
        if not text: return "auto"
        return text.lower() if text.isascii() else text
    @classmethod
    def _extract_tempo_tag(cls, card_data: Dict[str, Any], raw_title: str) -> str:
        raw_tempo = str(card_data.get("tempo_tag") or card_data.get("strategy_tag") or "").strip()
        if raw_tempo:
            normalized = cls.normalize_tempo_tag(raw_tempo)
            if normalized != "auto": return normalized
        if "|" in raw_title:
            for part in raw_title.split("|"):
                normalized = cls.normalize_tempo_tag(part)
                if normalized != "auto": return normalized
        return cls.normalize_tempo_tag(raw_title)
    @classmethod
    def _parse_units(cls, raw_units: Any, season_mgr: Any) -> List[BlueprintUnitSpec]:
        if not isinstance(raw_units, list): return []
        parsed: List[BlueprintUnitSpec] = []
        for item in raw_units:
            if isinstance(item, BlueprintUnitSpec):
                parsed.append(item.model_copy(update={"role_id": _resolve_character_alias(item.role_id, season_mgr), "recommended_items": [x for x in (_resolve_equipment_alias(eq, season_mgr) for eq in item.recommended_items) if x]}))
            elif isinstance(item, dict):
                raw_role = item.get("role_id") or item.get("name") or item.get("role_name") or item.get("character") or item.get("id") or ""; role_id = _resolve_character_alias(str(raw_role), season_mgr)
                if not role_id: continue
                try: target_star = max(1, min(3, int(item.get("target_star", item.get("star", 2)))))
                except (TypeError, ValueError): target_star = 2
                raw_items = item.get("recommended_items")
                if raw_items is None: raw_items = item.get("items") if item.get("items") is not None else item.get("equipments", [])
                rec_items: List[str] = []
                if isinstance(raw_items, list):
                    for eq in raw_items:
                        resolved_eq = _resolve_equipment_alias(str(eq), season_mgr)
                        if resolved_eq and resolved_eq not in rec_items: rec_items.append(resolved_eq)
                cost: Optional[int] = None
                if item.get("cost") is not None:
                    try: cost = int(item.get("cost"))
                    except (TypeError, ValueError): cost = None
                parsed.append(BlueprintUnitSpec(role_id=role_id,
                    is_core_carry=bool(item.get("is_core_carry", item.get("is_carry", False))), target_star=target_star,
                    recommended_items=rec_items,
                    is_transition_unit=bool(item.get("is_transition_unit", item.get("is_transition", False))),
                    is_high_cost_support=bool(item.get("is_high_cost_support", False)), cost=cost))
            elif isinstance(item, str):
                role_id = _resolve_character_alias(item, season_mgr)
                if role_id: parsed.append(BlueprintUnitSpec(role_id=role_id))
        return parsed
    @staticmethod
    def _parse_bonds(card_data: Dict[str, Any]) -> tuple[Dict[str, int], List[str]]:
        raw_bonds = card_data.get("target_bond_counts")
        if raw_bonds is None: raw_bonds = card_data.get("bonds")
        bond_counts: Dict[str, int] = {}; derived_core: List[str] = []
        if isinstance(raw_bonds, dict):
            for k, v in raw_bonds.items():
                b_name = str(k).strip()
                if not b_name: continue
                try: bond_counts[b_name] = int(v)
                except (TypeError, ValueError): bond_counts[b_name] = 1
        elif isinstance(raw_bonds, list):
            for entry in raw_bonds:
                if isinstance(entry, dict):
                    b_name = str(entry.get("name") or entry.get("bond") or "").strip()
                    if not b_name: continue
                    try: cnt = int(entry.get("count", entry.get("num", 1)))
                    except (TypeError, ValueError): cnt = 1
                    bond_counts[b_name] = cnt
                elif isinstance(entry, str):
                    b_name = entry.strip()
                    if b_name:
                        bond_counts[b_name] = bond_counts.get(b_name, 0) or 1
                        if b_name not in derived_core: derived_core.append(b_name)
        raw_core_bonds = card_data.get("core_bonds")
        if isinstance(raw_core_bonds, list) and raw_core_bonds: core_bonds = [str(b).strip() for b in raw_core_bonds if str(b).strip()]
        elif derived_core: core_bonds = derived_core
        elif bond_counts: core_bonds = [k for k, _ in sorted(bond_counts.items(), key=lambda kv: kv[1], reverse=True)]
        else: core_bonds = []
        return bond_counts, core_bonds
    @classmethod
    def from_miyoushe_card(cls, card_data: Dict[str, Any]) -> TacticalBlueprint:
        """将米游社/游戏内攻略卡片字典标准化为 TacticalBlueprint"""
        if not isinstance(card_data, dict): raise ValueError(f"攻略卡片数据必须为 dict，实际为 {type(card_data).__name__}")
        season_mgr = _get_season_manager_safe(); raw_title = str(card_data.get("title") or card_data.get("name") or "").strip(); name = str(card_data.get("name") or raw_title or "未命名攻略").strip() or "未命名攻略"; tempo_tag = cls._extract_tempo_tag(card_data, raw_title or name); raw_units = card_data.get("units")
        if raw_units is None: raw_units = card_data.get("characters", [])
        units = cls._parse_units(raw_units, season_mgr); target_bond_counts, core_bonds = cls._parse_bonds(card_data); carry = _resolve_character_alias(str(card_data.get("carry") or ""), season_mgr)
        if not carry:
            for unit in units:
                if unit.is_core_carry and unit.role_id: carry = unit.role_id; break
        priority_items: List[str] = []; raw_prio = card_data.get("priority_items")
        if isinstance(raw_prio, list):
            for eq in raw_prio:
                resolved_eq = _resolve_equipment_alias(str(eq), season_mgr)
                if resolved_eq and resolved_eq not in priority_items: priority_items.append(resolved_eq)
        if not priority_items:
            for unit in units:
                if (unit.is_core_carry or (carry and unit.role_id == carry)) and unit.recommended_items: priority_items = list(unit.recommended_items); break
        raw_formation = card_data.get("formation")
        if isinstance(raw_formation, FormationLayout):
            formation = FormationLayout(front=[_resolve_character_alias(x, season_mgr) for x in raw_formation.front if x], back=[_resolve_character_alias(x, season_mgr) for x in raw_formation.back if x])
        elif isinstance(raw_formation, dict):
            formation = FormationLayout(
                front=[x for x in (_resolve_character_alias(str(r), season_mgr) for r in raw_formation.get("front", [])) if x],
                back=[x for x in (_resolve_character_alias(str(r), season_mgr) for r in raw_formation.get("back", [])) if x])
        else: formation = FormationLayout()
        early_encounter = [str(x).strip() for x in (card_data.get("early_encounter") or []) if str(x).strip()]; source_share_code = card_data.get("source_share_code")
        if source_share_code is None: source_share_code = card_data.get("share_code")
        if source_share_code is not None: source_share_code = str(source_share_code).strip() or None
        return TacticalBlueprint(version=str(card_data.get("version") or "4.7.0"), name=name, carry=carry,
            core_bonds=core_bonds, priority_items=priority_items, early_encounter=early_encounter, formation=formation,
            author=card_data.get("author", "Hydrogen"), tempo_tag=tempo_tag, units=units,
            target_bond_counts=target_bond_counts, source_share_code=source_share_code)
    @classmethod
    def from_share_code_or_dict(cls, payload: Union[str, Dict[str, Any]]) -> TacticalBlueprint:
        """统一入口：支持 HSR47: 分享码、JSON 字符串或攻略卡片字典"""
        if isinstance(payload, TacticalBlueprint): return payload
        if isinstance(payload, LineupScheme):
            units = ([BlueprintUnitSpec(role_id=payload.carry, is_core_carry=True, recommended_items=list(payload.priority_items))] if payload.carry else [])
            return TacticalBlueprint(**payload.model_dump(), units=units)
        if isinstance(payload, dict): return cls.from_miyoushe_card(payload)
        if isinstance(payload, str):
            text = payload.strip()
            if not text: raise ValueError("导入攻略载荷为空字符串")
            if text.startswith(LineupCodec.HEADER_PREFIX):
                scheme = LineupCodec.decode(text)
                units = ([BlueprintUnitSpec(role_id=scheme.carry, is_core_carry=True, recommended_items=list(scheme.priority_items))] if scheme.carry else [])
                return TacticalBlueprint(**scheme.model_dump(), units=units, source_share_code=text)
            try: parsed = json.loads(text)
            except Exception as e: raise ValueError(f"无法识别的攻略字符串载荷 (既非 {LineupCodec.HEADER_PREFIX} 码亦非合法 JSON): {e}")
            if not isinstance(parsed, dict): raise ValueError(f"攻略 JSON 根节点必须为对象 (dict)，实际为 {type(parsed).__name__}")
            return cls.from_miyoushe_card(parsed)
        raise TypeError(f"不支持的攻略载荷类型: {type(payload).__name__}")
    @classmethod
    def apply_blueprint(cls, blueprint: TacticalBlueprint, policy_engine: Any = None, equipment_mgr: Any = None, account_profile: Optional[UserAccountProfile] = None) -> Dict[str, Any]:
        """将标准化 TacticalBlueprint 注入策略引擎与装备管理器，返回应用摘要"""
        bonds = list(blueprint.core_bonds)
        if not bonds and blueprint.target_bond_counts: bonds = [k for k, _ in sorted(blueprint.target_bond_counts.items(), key=lambda kv: kv[1], reverse=True)]
        main_bond = bonds[0] if bonds else ""; secondary_bonds = list(bonds[1:]) if len(bonds) > 1 else []; override_chars: List[str] = []
        for candidate in ([blueprint.carry] + [u.role_id for u in blueprint.units] + list(blueprint.formation.front) + list(blueprint.formation.back)):
            clean = str(candidate or "").strip()
            if clean and clean not in override_chars: override_chars.append(clean)
        explicit_support_roles = [str(u.role_id).strip() for u in blueprint.units if u.role_id and bool(u.is_high_cost_support)]
        if policy_engine is not None and explicit_support_roles:
            existing_roles = set(getattr(policy_engine, "high_cost_support_roles", set()) or set()); existing_roles.update(explicit_support_roles); setter = getattr(policy_engine, "set_high_cost_support_roles", None)
            if callable(setter): setter(existing_roles)
            else: policy_engine.high_cost_support_roles = existing_roles
        account_multipliers: Dict[str, float] = {}
        if account_profile is not None:
            designated_fn = getattr(policy_engine, "is_designated_high_cost_support", None)
            for unit in blueprint.units:
                if not unit.role_id: continue
                is_hi_support = bool(unit.is_high_cost_support) or (callable(designated_fn) and bool(designated_fn(unit.role_id)))
                account_multipliers[unit.role_id] = account_profile.compute_account_multiplier( unit.role_id, is_transition_carry=bool(unit.is_transition_unit), is_high_cost_support=is_hi_support)
            if blueprint.carry and blueprint.carry not in account_multipliers:
                account_multipliers[blueprint.carry] = account_profile.compute_account_multiplier( blueprint.carry, is_transition_carry=False, is_high_cost_support=callable(designated_fn) and bool(designated_fn(blueprint.carry)))
        if policy_engine is not None:
            if main_bond: policy_engine.main_bond = main_bond
            policy_engine.secondary_bonds = secondary_bonds; policy_engine.client_override_characters = set(override_chars); policy_engine.tempo_tag = blueprint.tempo_tag
            if account_profile is not None: policy_engine.account_profile = account_profile
        role_to_items: Dict[str, List[str]] = {}
        for unit in blueprint.units:
            if unit.role_id and unit.recommended_items:
                deduped = list(dict.fromkeys(str(x).strip() for x in unit.recommended_items if str(x).strip()))
                if deduped: role_to_items[unit.role_id] = deduped
        if blueprint.carry and blueprint.priority_items:
            prio_deduped = list(dict.fromkeys(str(x).strip() for x in blueprint.priority_items if str(x).strip()))
            if prio_deduped: role_to_items[blueprint.carry] = list(dict.fromkeys(prio_deduped + role_to_items.get(blueprint.carry, [])))
        if equipment_mgr is not None and role_to_items:
            override_fn = getattr(equipment_mgr, "apply_character_equipment_overrides", None)
            if callable(override_fn): override_fn(role_to_items)
            else:
                prefs = getattr(equipment_mgr, "_character_preferences", None)
                if isinstance(prefs, dict): prefs.update(role_to_items)
                norm_prefs = getattr(equipment_mgr, "_norm_char_preferences", None)
                if isinstance(norm_prefs, dict):
                    for role_name, items in role_to_items.items():
                        norm_key = _NORM_CHAR_RE.sub("", str(role_name)).strip().lower()
                        if norm_key: norm_prefs[norm_key] = list(items)
                if isinstance(getattr(equipment_mgr, "_sorted_char_names", None), list) and isinstance(prefs, dict): equipment_mgr._sorted_char_names = sorted([c for c in prefs.keys() if len(c) >= 2], key=len, reverse=True)
        return {"blueprint_name": blueprint.name, "tempo_tag": blueprint.tempo_tag, "main_bond": main_bond,
                "secondary_bonds": secondary_bonds, "override_characters": override_chars,
                "role_equipment_overrides": role_to_items, "account_multipliers": account_multipliers,
                "policy_applied": policy_engine is not None,
                "equipment_applied": equipment_mgr is not None and bool(role_to_items)}
__all__ = ["FormationLayout", "LineupScheme", "LineupCodec", "BlueprintUnitSpec", "TacticalBlueprint", "RoleAccountStatus", "UserAccountProfile", "StrategyImportHub"]
