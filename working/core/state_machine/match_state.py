# -*- coding: utf-8 -*-
"""
core/state_machine/match_state.py - v2 单局全局可更新参数与双轨内存临时表 (GLOBAL_MATCH_STATE)

设计原则：
1. 轻量双轨存储 (Copy-on-Write 不可变快照 + 紧凑整数 Bitmask 位图索引)：
   - 全部记录与快照采用 __slots__ + @dataclass(slots=True, frozen=True)，读路径 snapshot() 零深拷贝；
   - 基于 DataRepository 为角色、羁绊、星徽、投资策略建立紧凑整数位映射，维护
     _strategy_bitmask / _synergy_bitmask / _emblem_bitmask / _field_role_bitmask，
     提供 O(1) 位运算查询接口（has_strategy / has_synergy / has_emblem / intersect_synergy_mask 等），
     同时保留完整可读字符串元组/字典视图；
   - 帧级更新先执行值等价脏检测，未变更时零拷贝、零版本自增。
2. 严禁记录或臆测角色星级：
   - UnitSlotRecord 不含 star 字段，模型不以数量反推星级。
3. 严格单局生命周期控制：
   - 正常结束：stage == "3-7" 且点击完出战 btn_battle -> mark_match_ended("stage_3_7_final_battle")；
   - 失败结束：hp <= 0 阵亡或结算失败 -> mark_match_ended("defeated_hp_zero")；
   - 清表重置：仅在检测到「货币战争开始游戏界面」或显式开新局时调用 reset_for_new_match()，
     绝不在 1-1 或 ENV_SELECT 误清（因为伙伴与投资环境在 1-1 之前即已写入）。
"""
from __future__ import annotations

import difflib
import logging
import re
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

from core.infra.config import get_data_dir
from core.season.fuzzy_matcher import extract_stage_code
from core.season.repository import get_data_repository
from core.state_machine.subtasks import extract_detection_ocr_text

logger = logging.getLogger("StateMachine.MatchState")

_RE_INT = re.compile(r"-?\d+")
_EMPTY_EQUIPMENTS: Tuple[Optional[str], Optional[str], Optional[str]] = (None, None, None)
_EMPTY_BOSSES: Tuple[Optional[str], Optional[str], Optional[str]] = (None, None, None)
_EMPTY_PROXY: Mapping[str, Any] = MappingProxyType({})
_FALLBACK_EMPTY_PLACEHOLDERS: FrozenSet[str] = frozenset({"empty", "空", "unknown"})


@dataclass(slots=True, frozen=True)
class PartnerRecord:
    """本局奇遇伙伴记录（区分同一伙伴的不同变体类型，如绯绯狐1号/2号）"""

    name: str
    variant_id: str
    display_label: str

    def to_dict(self) -> Dict[str, str]:
        return {
            "name": self.name,
            "variant_id": self.variant_id,
            "display_label": self.display_label,
        }


@dataclass(slots=True, frozen=True)
class FieldCharacterRecord:
    """向后兼容的场上角色记录（固定 3 槽装备元组 + 主角光环编号元组）"""

    equipments: Tuple[Optional[str], Optional[str], Optional[str]] = _EMPTY_EQUIPMENTS
    protagonist_halos: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "equipments": list(self.equipments),
            "protagonist_halos": list(self.protagonist_halos),
        }


@dataclass(slots=True, frozen=True)
class UnitSlotRecord:
    """v2 盘面/备战席单位槽位不可变记录（严禁包含或臆测 star 星级字段）"""

    slot_id: int
    role_name: str
    row: str = ""
    equipments: Tuple[Optional[str], Optional[str], Optional[str]] = _EMPTY_EQUIPMENTS
    emblems: Tuple[str, ...] = ()
    protagonist_halos: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "slot_id": int(self.slot_id),
            "role_name": self.role_name,
            "row": self.row,
            "equipments": list(self.equipments),
            "emblems": list(self.emblems),
            "protagonist_halos": list(self.protagonist_halos),
        }


def _normalize_3_equipments(items: Optional[Sequence[Any]]) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    clean: List[Optional[str]] = []
    for it in items or ():
        s = str(it).strip() if it is not None else ""
        if s and s.lower() not in ("empty", "none", "null", "空"):
            clean.append(s)
        if len(clean) >= 3:
            break
    while len(clean) < 3:
        clean.append(None)
    return (clean[0], clean[1], clean[2])


def _normalize_bosses(bosses: Optional[Sequence[Optional[str]]]) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    out: List[Optional[str]] = []
    for b in bosses or ():
        s = str(b).strip() if b is not None else ""
        out.append(s if s else None)
        if len(out) >= 3:
            break
    while len(out) < 3:
        out.append(None)
    return (out[0], out[1], out[2])


def _dedup_clean_tuple(items: Optional[Iterable[Any]]) -> Tuple[str, ...]:
    out: List[str] = []
    seen: Set[str] = set()
    for it in items or ():
        s = str(it).strip() if it is not None else ""
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return tuple(out)


class _AssetBitIndex:
    """基于 DataRepository 的紧凑整数位映射表（按类别维护 O(1) Bitmask 索引）。"""

    __slots__ = (
        "_lock",
        "_loaded",
        "_maps",
        "_next_bits",
        "_known_emblems",
        "_empty_placeholders",
    )

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._loaded = False
        self._maps: Dict[str, Dict[str, int]] = {
            "role": {},
            "synergy": {},
            "emblem": {},
            "strategy": {},
        }
        self._next_bits: Dict[str, int] = {
            "role": 0,
            "synergy": 0,
            "emblem": 0,
            "strategy": 0,
        }
        self._known_emblems: FrozenSet[str] = frozenset()
        self._empty_placeholders: FrozenSet[str] = _FALLBACK_EMPTY_PLACEHOLDERS

    def _alloc_locked(self, kind: str, keys: Iterable[str]) -> int:
        mp = self._maps[kind]
        existing_bit = 0
        cleaned: List[str] = []
        for k in keys:
            ks = str(k or "").strip()
            if not ks:
                continue
            cleaned.append(ks)
            if ks in mp and existing_bit == 0:
                existing_bit = mp[ks]
        if not cleaned:
            return 0
        if existing_bit == 0:
            bit_idx = self._next_bits[kind]
            self._next_bits[kind] = bit_idx + 1
            existing_bit = 1 << bit_idx
        for ks in cleaned:
            mp.setdefault(ks, existing_bit)
        return existing_bit

    def _ensure_loaded_locked(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        try:
            repo = get_data_repository()
        except Exception:
            return

        # 1. 角色位图 (characters.json + character_alias.json)
        try:
            chars = repo.get_json("characters.json", default=[])
            if isinstance(chars, list):
                for entry in chars:
                    if isinstance(entry, dict):
                        cname = str(entry.get("name") or "").strip()
                        cid = str(entry.get("id") or "").strip()
                        if cname:
                            self._alloc_locked("role", (cname, cid) if cid else (cname,))
            elif isinstance(chars, dict):
                for cname in chars.keys():
                    self._alloc_locked("role", (str(cname).strip(),))
            aliases = repo.get_json("character_alias.json", default={})
            if isinstance(aliases, dict):
                for alias, canon in aliases.items():
                    c_str = str(canon or "").strip()
                    a_str = str(alias or "").strip()
                    if c_str and a_str:
                        self._alloc_locked("role", (c_str, a_str))
        except Exception:
            pass

        # 2. 羁绊位图 (bonds.json + season_rules.yaml)
        try:
            bonds = repo.get_json("bonds.json", default=[])
            if isinstance(bonds, list):
                for entry in bonds:
                    if isinstance(entry, dict):
                        bname = str(entry.get("name") or "").strip()
                        if bname:
                            self._alloc_locked("synergy", (bname,))
            rules = repo.get_season_rules()
            if isinstance(rules, dict):
                for bname in rules.get("candidate_main_bonds") or ():
                    bs = str(bname or "").strip()
                    if bs:
                        self._alloc_locked("synergy", (bs,))
        except Exception:
            pass

        # 3. 星徽位图 (equipment_synthesis_tree.json["emblems"] + equipment.json)
        emblem_names: Set[str] = set()
        try:
            tree = repo.get_json("equipment_synthesis_tree.json", default={})
            if isinstance(tree, dict):
                emb_dict = tree.get("emblems")
                if isinstance(emb_dict, dict):
                    for ename in emb_dict.keys():
                        es = str(ename or "").strip()
                        if es:
                            emblem_names.add(es)
                            self._alloc_locked("emblem", (es,))
            eqs = repo.get_json("equipment.json", default=[])
            if isinstance(eqs, list):
                for entry in eqs:
                    if not isinstance(entry, dict):
                        continue
                    ename = str(entry.get("name") or "").strip()
                    ecat = str(entry.get("category") or "").strip()
                    if ename and (ename.endswith("星徽") or "星徽" in ecat) and ename != "星徽秘典":
                        emblem_names.add(ename)
                        self._alloc_locked("emblem", (ename,))
        except Exception:
            pass
        self._known_emblems = frozenset(emblem_names)

        # 4. 投资策略位图 (investment_strategy_weights.json + sr_wiki_investment_strategies.json)
        try:
            for fname in ("investment_strategy_weights.json", "sr_wiki_investment_strategies.json"):
                raw = repo.get_json(fname, default=None)
                if isinstance(raw, dict) and isinstance(raw.get("by_title"), dict):
                    for title, meta in raw["by_title"].items():
                        t = str(title or "").strip()
                        cid = ""
                        if isinstance(meta, dict) and meta.get("content_id") is not None:
                            cid = str(meta.get("content_id")).strip()
                        if t:
                            self._alloc_locked("strategy", (t, cid) if cid else (t,))
                elif isinstance(raw, list):
                    for entry in raw:
                        if not isinstance(entry, dict):
                            continue
                        t = str(entry.get("title") or entry.get("name") or "").strip()
                        cid = str(entry.get("content_id") or "").strip()
                        if t:
                            self._alloc_locked("strategy", (t, cid) if cid else (t,))
        except Exception:
            pass

        # 5. 空占位符列表
        try:
            kw = repo.get_ui_keywords("protagonist")
            vals = kw.get("empty_placeholders") if isinstance(kw, dict) else None
            if isinstance(vals, (list, tuple)) and vals:
                cleaned = frozenset(str(v).strip().lower() for v in vals if str(v).strip())
                if cleaned:
                    self._empty_placeholders = cleaned
        except Exception:
            pass

    def bit_of(self, kind: str, key: Any, *, create: bool = True) -> int:
        ks = str(key).strip() if key is not None else ""
        if not ks:
            return 0
        with self._lock:
            self._ensure_loaded_locked()
            mp = self._maps[kind]
            bit = mp.get(ks, 0)
            if bit or not create:
                return bit
            return self._alloc_locked(kind, (ks,))

    def mask_of(self, kind: str, keys: Iterable[Any], *, create: bool = True) -> int:
        with self._lock:
            self._ensure_loaded_locked()
            mp = self._maps[kind]
            mask = 0
            for key in keys:
                ks = str(key).strip() if key is not None else ""
                if not ks:
                    continue
                bit = mp.get(ks, 0)
                if not bit and create:
                    bit = self._alloc_locked(kind, (ks,))
                mask |= bit
            return mask

    def is_emblem_name(self, item_name: Any) -> bool:
        s = str(item_name or "").strip()
        if not s:
            return False
        with self._lock:
            self._ensure_loaded_locked()
            return s in self._known_emblems or s.endswith("星徽")

    def empty_placeholders(self) -> FrozenSet[str]:
        with self._lock:
            self._ensure_loaded_locked()
            return self._empty_placeholders


_GLOBAL_BIT_INDEX = _AssetBitIndex()


@dataclass(slots=True, frozen=True)
class MatchStateSnapshot:
    """v2 不可变对局状态快照 (Copy-on-Write，供外部零深拷贝线程安全只读)"""

    match_id: str
    version: int
    updated_at: float
    is_match_ended: bool
    end_reason: str
    hp: Optional[int]
    gold: Optional[int]
    current_pop: Optional[int]
    max_pop: Optional[int]
    trailblaze_power: Optional[int]
    stage: str
    partner: Optional[PartnerRecord]
    investment_environments: Tuple[str, ...]
    investment_strategies: Tuple[str, ...]
    main_bond: str
    secondary_bonds: Tuple[str, ...]
    temporary_role_bonds: Mapping[str, Tuple[str, ...]]
    active_synergies: Mapping[str, int]
    match_bosses: Tuple[Optional[str], Optional[str], Optional[str]]
    explicit_current_boss: Optional[str]
    enemy_affixes: Tuple[str, ...]
    selected_chimeras: Tuple[str, ...]
    field_units: Tuple[UnitSlotRecord, ...]
    bench_units: Tuple[UnitSlotRecord, ...]
    bag_items: Tuple[str, ...]
    bag_emblems: Tuple[str, ...]
    equipped_emblems: Mapping[str, Tuple[str, ...]]
    strategy_bitmask: int
    synergy_bitmask: int
    emblem_bitmask: int
    equipped_emblem_bitmask: int
    bag_emblem_bitmask: int
    field_role_bitmask: int
    halo_id_set: FrozenSet[str]

    @property
    def investment_environment(self) -> Optional[str]:
        return self.investment_environments[-1] if self.investment_environments else None

    @property
    def current_boss(self) -> Optional[str]:
        st = self.stage or ""
        if st.startswith("1-") and self.match_bosses[0] is not None:
            return self.match_bosses[0]
        if st.startswith("2-") and self.match_bosses[1] is not None:
            return self.match_bosses[1]
        if st.startswith("3-") and self.match_bosses[2] is not None:
            return self.match_bosses[2]
        return self.explicit_current_boss

    def has_strategy(self, strategy_id: Union[str, int]) -> bool:
        bit = _GLOBAL_BIT_INDEX.bit_of("strategy", strategy_id, create=False)
        return (self.strategy_bitmask & bit) != 0 if bit else False

    def has_synergy(self, bond_name: str) -> bool:
        bit = _GLOBAL_BIT_INDEX.bit_of("synergy", bond_name, create=False)
        return (self.synergy_bitmask & bit) != 0 if bit else False

    def has_emblem(self, emblem_name: str, *, equipped_only: bool = False) -> bool:
        bit = _GLOBAL_BIT_INDEX.bit_of("emblem", emblem_name, create=False)
        if not bit:
            return False
        mask = self.equipped_emblem_bitmask if equipped_only else self.emblem_bitmask
        return (mask & bit) != 0

    def has_field_role(self, role_name: str) -> bool:
        bit = _GLOBAL_BIT_INDEX.bit_of("role", role_name, create=False)
        return (self.field_role_bitmask & bit) != 0 if bit else False

    def has_protagonist_halo(self, halo_id: Union[str, int]) -> bool:
        return str(halo_id or "").strip() in self.halo_id_set

    def intersect_synergy_mask(self, bonds_or_mask: Union[int, Iterable[str]]) -> int:
        if isinstance(bonds_or_mask, int):
            return self.synergy_bitmask & bonds_or_mask
        target_mask = _GLOBAL_BIT_INDEX.mask_of("synergy", bonds_or_mask, create=False)
        return self.synergy_bitmask & target_mask

    def to_dict(self) -> Dict[str, Any]:
        return {
            "match_id": self.match_id,
            "version": self.version,
            "updated_at": self.updated_at,
            "is_match_ended": self.is_match_ended,
            "end_reason": self.end_reason,
            "hp": self.hp,
            "gold": self.gold,
            "current_pop": self.current_pop,
            "max_pop": self.max_pop,
            "trailblaze_power": self.trailblaze_power,
            "stage": self.stage,
            "partner": self.partner.to_dict() if self.partner is not None else None,
            "investment_environment": self.investment_environment,
            "investment_environments": list(self.investment_environments),
            "investment_strategies": list(self.investment_strategies),
            "main_bond": self.main_bond,
            "secondary_bonds": list(self.secondary_bonds),
            "temporary_role_bonds": {k: list(v) for k, v in self.temporary_role_bonds.items()},
            "active_synergies": dict(self.active_synergies),
            "match_bosses": list(self.match_bosses),
            "current_boss": self.current_boss,
            "enemy_affixes": list(self.enemy_affixes),
            "selected_chimeras": list(self.selected_chimeras),
            "field_units": [u.to_dict() for u in self.field_units],
            "bench_units": [u.to_dict() for u in self.bench_units],
            "bag_items": list(self.bag_items),
            "bag_emblems": list(self.bag_emblems),
            "equipped_emblems": {k: list(v) for k, v in self.equipped_emblems.items()},
        }


class MatchRuntimeState:
    """v2 单局全局运行时参数与双轨内存临时表（线程安全、CoW 读零拷贝、O(1) 位图索引）"""

    __slots__ = (
        "_lock",
        "_asset_index",
        "_snapshot",
        "_match_id",
        "_version",
        "_updated_at",
        "_is_match_ended",
        "_end_reason",
        "_hp",
        "_pending_hp",
        "_pending_hp_hits",
        "_gold",
        "_current_pop",
        "_max_pop",
        "_trailblaze_power",
        "_stage",
        "_partner",
        "_investment_environments",
        "_env_id_set",
        "_investment_strategies",
        "_strategy_id_set",
        "_strategy_bitmask_val",
        "_main_bond",
        "_secondary_bonds",
        "_temporary_role_bonds",
        "_active_synergies",
        "_active_synergy_names",
        "_synergy_bitmask_val",
        "_match_bosses",
        "_explicit_current_boss",
        # 预留字段：当前视觉模型暂无法识别敌方词缀（待后续接入局内词缀图标/OCR识别）
        "_enemy_affixes",
        # 奇美拉花园已选奇美拉记录（由 modals/chimera_garden.py 完成回调写入）
        "_selected_chimeras",
        "_field_units",
        "_bench_units",
        "_field_characters_cache",
        "_halo_id_set",
        "_role_halos_memory",
        "_bag_items",
        "_bag_emblems",
        "_equipped_emblems",
        "_emblem_bitmask_val",
        "_equipped_emblem_bitmask_val",
        "_bag_emblem_bitmask_val",
        "_field_role_bitmask_val",
        "_partner_db_path",
        "_partner_db_mtime",
        "_partner_db_cache",
    )

    def __init__(self, partner_db_path: Optional[Union[str, Path]] = None) -> None:
        self._lock = threading.RLock()
        self._asset_index = _GLOBAL_BIT_INDEX
        self._partner_db_path: Path = (
            Path(partner_db_path) if partner_db_path is not None else (get_data_dir() / "partner_variants.json")
        )
        self._partner_db_mtime: float = -1.0
        self._partner_db_cache: Dict[str, Dict[str, Any]] = {}
        self._init_fresh_locked()

    def _init_fresh_locked(self) -> None:
        self._match_id: str = f"match_{uuid.uuid4().hex[:12]}"
        self._version: int = 0
        self._updated_at: float = time.time()
        self._is_match_ended: bool = False
        self._end_reason: str = ""

        # 资源与进度
        self._hp: Optional[int] = None
        self._pending_hp: Optional[int] = None
        self._pending_hp_hits: int = 0
        self._gold: Optional[int] = None
        self._current_pop: Optional[int] = None
        self._max_pop: Optional[int] = None
        self._trailblaze_power: Optional[int] = None
        self._stage: str = ""

        # 构筑与羁绊
        self._partner: Optional[PartnerRecord] = None
        self._investment_environments: Tuple[str, ...] = ()
        self._env_id_set: FrozenSet[str] = frozenset()
        self._investment_strategies: Tuple[str, ...] = ()
        self._strategy_id_set: FrozenSet[str] = frozenset()
        self._strategy_bitmask_val: int = 0
        self._main_bond: str = ""
        self._secondary_bonds: Tuple[str, ...] = ()
        self._temporary_role_bonds: Dict[str, Tuple[str, ...]] = {}
        self._active_synergies: Dict[str, int] = {}
        self._active_synergy_names: FrozenSet[str] = frozenset()
        self._synergy_bitmask_val: int = 0

        # 位面首领、词缀(预留)、奇美拉
        self._match_bosses: Tuple[Optional[str], Optional[str], Optional[str]] = _EMPTY_BOSSES
        self._explicit_current_boss: Optional[str] = None
        self._enemy_affixes: Tuple[str, ...] = ()
        self._selected_chimeras: Tuple[str, ...] = ()

        # 盘面角色、背包与星徽动态视图
        self._field_units: Tuple[UnitSlotRecord, ...] = ()
        self._bench_units: Tuple[UnitSlotRecord, ...] = ()
        self._field_characters_cache: Dict[str, FieldCharacterRecord] = {}
        self._halo_id_set: FrozenSet[str] = frozenset()
        self._role_halos_memory: Dict[str, Tuple[str, ...]] = {}
        self._bag_items: Tuple[str, ...] = ()
        self._bag_emblems: Tuple[str, ...] = ()
        self._equipped_emblems: Dict[str, Tuple[str, ...]] = {}
        self._emblem_bitmask_val: int = 0
        self._equipped_emblem_bitmask_val: int = 0
        self._bag_emblem_bitmask_val: int = 0
        self._field_role_bitmask_val: int = 0

        self._publish_snapshot_locked()

    def _publish_snapshot_locked(self) -> None:
        self._snapshot = MatchStateSnapshot(
            match_id=self._match_id,
            version=self._version,
            updated_at=self._updated_at,
            is_match_ended=self._is_match_ended,
            end_reason=self._end_reason,
            hp=self._hp,
            gold=self._gold,
            current_pop=self._current_pop,
            max_pop=self._max_pop,
            trailblaze_power=self._trailblaze_power,
            stage=self._stage,
            partner=self._partner,
            investment_environments=self._investment_environments,
            investment_strategies=self._investment_strategies,
            main_bond=self._main_bond,
            secondary_bonds=self._secondary_bonds,
            temporary_role_bonds=MappingProxyType(dict(self._temporary_role_bonds)),
            active_synergies=MappingProxyType(dict(self._active_synergies)),
            match_bosses=self._match_bosses,
            explicit_current_boss=self._explicit_current_boss,
            enemy_affixes=self._enemy_affixes,
            selected_chimeras=self._selected_chimeras,
            field_units=self._field_units,
            bench_units=self._bench_units,
            bag_items=self._bag_items,
            bag_emblems=self._bag_emblems,
            equipped_emblems=MappingProxyType(dict(self._equipped_emblems)),
            strategy_bitmask=self._strategy_bitmask_val,
            synergy_bitmask=self._synergy_bitmask_val,
            emblem_bitmask=self._emblem_bitmask_val,
            equipped_emblem_bitmask=self._equipped_emblem_bitmask_val,
            bag_emblem_bitmask=self._bag_emblem_bitmask_val,
            field_role_bitmask=self._field_role_bitmask_val,
            halo_id_set=self._halo_id_set,
        )

    def _commit_locked(self) -> None:
        self._version += 1
        self._updated_at = time.time()
        self._publish_snapshot_locked()

    # ------------------------------------------------------------------
    # Copy-on-Write 快照读取 & 只读兼容属性
    # ------------------------------------------------------------------
    def snapshot(self) -> MatchStateSnapshot:
        """O(1) 零深拷贝获取当前对局不可变快照。"""
        return self._snapshot

    def get_snapshot(self) -> MatchStateSnapshot:
        """snapshot() 兼容别名。"""
        return self._snapshot

    @property
    def match_id(self) -> str:
        return self._snapshot.match_id

    @property
    def version(self) -> int:
        return self._snapshot.version

    @property
    def updated_at(self) -> float:
        return self._snapshot.updated_at

    @property
    def is_match_ended(self) -> bool:
        return self._snapshot.is_match_ended

    @property
    def end_reason(self) -> str:
        return self._snapshot.end_reason

    @property
    def hp(self) -> Optional[int]:
        return self._snapshot.hp

    @hp.setter
    def hp(self, value: Optional[int]) -> None:
        with self._lock:
            if value is None:
                if self._hp is None:
                    return
                self._hp = None
                self._commit_locked()
                return
            self.update_hp(value)

    @property
    def gold(self) -> Optional[int]:
        return self._snapshot.gold

    @gold.setter
    def gold(self, value: Optional[int]) -> None:
        with self._lock:
            if value is None:
                if self._gold is None:
                    return
                self._gold = None
                self._commit_locked()
                return
            self.update_gold(value)

    @property
    def current_pop(self) -> Optional[int]:
        return self._snapshot.current_pop

    @property
    def max_pop(self) -> Optional[int]:
        return self._snapshot.max_pop

    @property
    def trailblaze_power(self) -> Optional[int]:
        return self._snapshot.trailblaze_power

    @property
    def stage(self) -> str:
        return self._snapshot.stage

    @stage.setter
    def stage(self, value: Optional[str]) -> None:
        with self._lock:
            raw = str(value or "").strip()
            if not raw:
                if self._stage == "":
                    return
                self._stage = ""
                self._commit_locked()
                return
            self.update_stage(raw)

    @property
    def partner(self) -> Optional[PartnerRecord]:
        return self._snapshot.partner

    @property
    def investment_environments(self) -> Tuple[str, ...]:
        return self._snapshot.investment_environments

    @property
    def investment_environment(self) -> Optional[str]:
        return self._snapshot.investment_environment

    @property
    def investment_strategies(self) -> List[str]:
        return list(self._snapshot.investment_strategies)

    @property
    def main_bond(self) -> str:
        return self._snapshot.main_bond

    @property
    def secondary_bonds(self) -> Tuple[str, ...]:
        return self._snapshot.secondary_bonds

    @property
    def temporary_role_bonds(self) -> Dict[str, Tuple[str, ...]]:
        return dict(self._snapshot.temporary_role_bonds)

    @property
    def active_synergies(self) -> Dict[str, int]:
        return dict(self._snapshot.active_synergies)

    @property
    def active_synergy_names(self) -> FrozenSet[str]:
        return self._active_synergy_names

    @property
    def match_bosses(self) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        return self._snapshot.match_bosses

    @property
    def current_boss(self) -> Optional[str]:
        return self._snapshot.current_boss

    @property
    def enemy_affixes(self) -> Tuple[str, ...]:
        return self._snapshot.enemy_affixes

    @property
    def selected_chimeras(self) -> Tuple[str, ...]:
        return self._snapshot.selected_chimeras

    @property
    def field_units(self) -> Tuple[UnitSlotRecord, ...]:
        return self._snapshot.field_units

    @property
    def bench_units(self) -> Tuple[UnitSlotRecord, ...]:
        return self._snapshot.bench_units

    @property
    def field_characters(self) -> Dict[str, FieldCharacterRecord]:
        """向后兼容属性：返回 {role_name: FieldCharacterRecord}"""
        with self._lock:
            return dict(self._field_characters_cache)

    @property
    def bag_items(self) -> Tuple[str, ...]:
        return self._snapshot.bag_items

    @property
    def bag_emblems(self) -> Tuple[str, ...]:
        return self._snapshot.bag_emblems

    @property
    def equipped_emblems(self) -> Dict[str, Tuple[str, ...]]:
        return dict(self._snapshot.equipped_emblems)

    @property
    def _strategy_bitmask(self) -> int:
        return self._snapshot.strategy_bitmask

    @property
    def _synergy_bitmask(self) -> int:
        return self._snapshot.synergy_bitmask

    @property
    def _emblem_bitmask(self) -> int:
        return self._snapshot.emblem_bitmask

    @property
    def _field_role_bitmask(self) -> int:
        return self._snapshot.field_role_bitmask

    # ------------------------------------------------------------------
    # 单局生命周期控制（严格仅在 3-7 终局/失败/开始游戏界面重置）
    # ------------------------------------------------------------------
    def mark_match_ended(self, reason: str = "stage_3_7_final_battle") -> bool:
        """标记当前对局已结束（如 3-7 点击完 btn_battle 或 hp <= 0 失败）"""
        with self._lock:
            clean_reason = str(reason or "ended")
            if self._is_match_ended and self._end_reason == clean_reason:
                return False
            self._is_match_ended = True
            self._end_reason = clean_reason
            self._commit_locked()
            logger.info(
                "【单局状态】标记对局结束: match_id=%s, reason=%s, stage=%s, hp=%s",
                self._match_id,
                self._end_reason,
                self._stage,
                self._hp,
            )
            return True

    def reset_for_new_match(self, reason: str = "start_screen") -> str:
        """清空上一局全部全局参数与临时表，开启新单局（仅在货币战争开始游戏界面或显式新开局调用）"""
        with self._lock:
            old_id = self._match_id
            self._init_fresh_locked()
            logger.info("【单局状态】已清表开启新对局: %s -> %s (reason=%s)", old_id, self._match_id, reason)
            return self._match_id

    # ------------------------------------------------------------------
    # 全局资源与进度更新：hp / gold / pop / trailblaze_power / stage / partner
    # ------------------------------------------------------------------
    def update_hp(self, hp_val: Optional[int], *, strict_filter: bool = False) -> bool:
        if hp_val is None:
            return False
        try:
            v = int(hp_val)
        except (TypeError, ValueError):
            return False
        if v < 0 or v > 999:
            return False
        with self._lock:
            if self._hp == v:
                self._pending_hp = None
                self._pending_hp_hits = 0
                return False
            if strict_filter and self._hp is not None:
                prev = self._hp
                # 识别高频 OCR 毛刺：
                # 1) 两位血量丢十位截断（如 84->4、86->6、61->6、82->2、10->1）；
                # 2) 前缀多字飙升（如 34->134）；
                # 3) 血量仍 >= 30 时单帧骤降 > 40 或单帧跳 0（不可能一帧清零）。
                is_digit_trunc = (
                    prev >= 10
                    and v < 10
                    and str(v) in str(prev)
                    and (prev - v) >= 9
                )
                is_prefix_spike = v > 100 and str(prev) in str(v) and (v - prev) >= 50
                is_implausible_drop = (prev - v) > 45 or (v == 0 and prev >= 50)
                if is_digit_trunc or is_prefix_spike or is_implausible_drop:
                    if self._pending_hp == v:
                        self._pending_hp_hits += 1
                    else:
                        self._pending_hp = v
                        self._pending_hp_hits = 1
                    if self._pending_hp_hits < 3:
                        return False
            self._pending_hp = None
            self._pending_hp_hits = 0
            self._hp = v
            if v <= 0 and not self._is_match_ended:
                self._is_match_ended = True
                self._end_reason = "defeated_hp_zero"
            self._commit_locked()
            return True

    def update_gold(self, gold_val: Optional[int]) -> bool:
        if gold_val is None:
            return False
        try:
            v = int(gold_val)
        except (TypeError, ValueError):
            return False
        if v < 0:
            v = 0
        with self._lock:
            if self._gold == v:
                return False
            self._gold = v
            self._commit_locked()
            return True

    def update_population(
        self,
        current_pop: Optional[int] = None,
        max_pop: Optional[int] = None,
    ) -> bool:
        cur_v: Optional[int] = None
        max_v: Optional[int] = None
        if current_pop is not None:
            try:
                cur_v = max(0, int(current_pop))
            except (TypeError, ValueError):
                cur_v = None
        if max_pop is not None:
            try:
                max_v = max(0, int(max_pop))
            except (TypeError, ValueError):
                max_v = None
        if cur_v is None and max_v is None:
            return False
        with self._lock:
            changed = False
            if cur_v is not None and self._current_pop != cur_v:
                self._current_pop = cur_v
                changed = True
            if max_v is not None and self._max_pop != max_v:
                self._max_pop = max_v
                changed = True
            if changed:
                self._commit_locked()
            return changed

    def update_trailblaze_power(self, power_val: Optional[int]) -> bool:
        if power_val is None:
            return False
        try:
            v = int(power_val)
        except (TypeError, ValueError):
            return False
        if v < 0 or v > 9999:
            return False
        with self._lock:
            if self._trailblaze_power == v:
                return False
            self._trailblaze_power = v
            self._commit_locked()
            return True

    def update_stage(self, raw_stage: str) -> bool:
        if not raw_stage:
            return False
        code = extract_stage_code(raw_stage) or str(raw_stage).strip()
        if not code:
            return False
        with self._lock:
            if self._stage == code:
                return False
            self._stage = code
            self._commit_locked()
            return True

    def set_partner(
        self,
        name: str,
        variant_id: Optional[str] = None,
        display_label: Optional[str] = None,
    ) -> bool:
        clean_name = str(name or "").strip()
        if not clean_name:
            return False
        vid = str(variant_id or clean_name).strip()
        label = str(display_label or vid or clean_name).strip()
        rec = PartnerRecord(name=clean_name, variant_id=vid, display_label=label)
        with self._lock:
            if self._partner == rec:
                return False
            self._partner = rec
            self._commit_locked()
            return True

    def _load_partner_variants_locked(self) -> Dict[str, Dict[str, Any]]:
        p = self._partner_db_path
        if not p.exists():
            return {}
        try:
            mtime = p.stat().st_mtime
            if self._partner_db_mtime == mtime:
                return self._partner_db_cache
            raw = get_data_repository(p.parent).get_json(p.name, default={})
            by_vid = raw.get("by_variant_id") if isinstance(raw, dict) else {}
            self._partner_db_cache = by_vid if isinstance(by_vid, dict) else {}
            self._partner_db_mtime = mtime
            return self._partner_db_cache
        except Exception as exc:
            logger.debug("加载奇遇伙伴变体表失败 (%s): %s", p, exc)
            return {}

    def resolve_and_set_partner_from_text(self, raw_text: str) -> Optional[PartnerRecord]:
        """根据开局 1-1 前伙伴展示界面的 OCR 文本查 data/partner_variants.json，识别并写入具体伙伴变体"""
        clean = "".join(str(raw_text or "").split())
        if not clean:
            return None
        with self._lock:
            variants = self._load_partner_variants_locked()
            best_score = 0
            best_rec: Optional[PartnerRecord] = None
            for vid, meta in variants.items():
                if not isinstance(meta, dict):
                    continue
                pname = str(meta.get("partner_name") or "").strip()
                label = str(meta.get("display_label") or vid).strip()
                kws = [str(k).strip() for k in (meta.get("effect_keywords") or []) if str(k).strip()]
                if pname and pname not in clean and label not in clean:
                    continue
                hit_kw = sum(1 for kw in kws if kw in clean)
                score = (10 if (pname and pname in clean) else 0) + (15 if (label and label in clean) else 0) + hit_kw * 5
                if score > best_score and (not kws or hit_kw > 0 or (label and label in clean)):
                    best_score = score
                    best_rec = PartnerRecord(
                        name=pname or label,
                        variant_id=str(vid).strip(),
                        display_label=label,
                    )
            if best_rec is None:
                # 兜底 1：文本包含已知伙伴名但未带齐效果关键词时，仍记录该伙伴名称
                for vid, meta in variants.items():
                    if not isinstance(meta, dict):
                        continue
                    pname = str(meta.get("partner_name") or "").strip()
                    if pname and pname in clean:
                        best_rec = PartnerRecord(name=pname, variant_id=pname, display_label=pname)
                        break
            if best_rec is None:
                # 兜底 2：OCR 单字误识模糊匹配伙伴名 (如「三目兔」->「三月兔」)
                best_ratio = 0.0
                seen_pnames: Set[str] = set()
                for meta in variants.values():
                    if not isinstance(meta, dict):
                        continue
                    pname = str(meta.get("partner_name") or "").strip()
                    if len(pname) < 2 or pname in seen_pnames:
                        continue
                    seen_pnames.add(pname)
                    plen = len(pname)
                    if len(clean) <= plen + 3:
                        ratio = difflib.SequenceMatcher(None, pname, clean).ratio()
                    else:
                        ratio = max(
                            (difflib.SequenceMatcher(None, pname, clean[i : i + plen]).ratio() for i in range(len(clean) - plen + 1)),
                            default=0.0,
                        )
                    if ratio >= 0.72 and ratio > best_ratio:
                        best_ratio = ratio
                        best_rec = PartnerRecord(name=pname, variant_id=pname, display_label=pname)
            if best_rec is not None:
                if self._partner != best_rec:
                    self._partner = best_rec
                    self._commit_locked()
                return best_rec
            return None

    def update_from_perception(self, ctx: Any) -> bool:
        """帧级超轻量增量提取：刷新 hp / stage / partner / gold / pop / trailblaze_power"""
        if ctx is None:
            return False
        changed = False
        extra = getattr(ctx, "extra_info", None)
        dets = getattr(ctx, "detections", None) or ()

        if isinstance(extra, dict) and extra.get("is_match_start_screen"):
            self.reset_for_new_match(reason="start_screen")
            changed = True

        has_partner_signal = any(d.get("class_name") == "slot_partner" for d in dets) or (
            isinstance(extra, dict) and bool(extra.get("partner_text"))
        )
        if has_partner_signal and self._is_match_ended:
            self.reset_for_new_match(reason="new_match_partner_detected")
            changed = True

        if self._is_match_ended:
            incoming_stage = ""
            incoming_hp: Optional[int] = None
            for d in dets:
                cn = d.get("class_name")
                if cn == "num_stage" and not incoming_stage:
                    txt = extract_detection_ocr_text(d, ctx)
                    incoming_stage = extract_stage_code(txt) or ""
                elif cn == "num_hp" and incoming_hp is None:
                    txt = extract_detection_ocr_text(d, ctx)
                    m = _RE_INT.search(str(txt or ""))
                    if m:
                        try:
                            incoming_hp = int(m.group(0))
                        except (TypeError, ValueError):
                            pass
            if isinstance(extra, dict):
                if not incoming_stage and extra.get("stage_code"):
                    incoming_stage = extract_stage_code(str(extra["stage_code"])) or str(extra["stage_code"]).strip()
                if incoming_hp is None and extra.get("hp") is not None:
                    try:
                        incoming_hp = int(extra["hp"])
                    except (TypeError, ValueError):
                        pass

            is_new_stage_1_1 = incoming_stage == "1-1" and self._stage != "1-1"
            is_new_hp_revived = (
                incoming_hp is not None
                and incoming_hp >= 80
                and self._hp is not None
                and self._hp <= 0
            )
            if is_new_stage_1_1 or is_new_hp_revived:
                self.reset_for_new_match(
                    reason="new_match_stage_1_1_detected" if is_new_stage_1_1 else "new_match_hp_restored"
                )
                changed = True

        for d in dets:
            cn = d.get("class_name")
            if cn == "num_hp":
                txt = extract_detection_ocr_text(d, ctx)
                m = _RE_INT.search(str(txt or ""))
                if m:
                    if self.update_hp(int(m.group(0)), strict_filter=True):
                        changed = True
            elif cn == "num_stage":
                txt = extract_detection_ocr_text(d, ctx)
                code = extract_stage_code(txt)
                if code and self.update_stage(code):
                    changed = True
            elif cn == "slot_partner":
                txt = extract_detection_ocr_text(d, ctx)
                if txt:
                    prev_partner = self._partner
                    rec = self.resolve_and_set_partner_from_text(txt)
                    if rec is not None and self._partner != prev_partner:
                        changed = True
            elif cn == "slot_special_shop":
                power_val = d.get("extracted_value")
                if power_val is None:
                    power_val = d.get("value") if "value" in d else d.get("currency")
                if power_val is None:
                    txt = extract_detection_ocr_text(d, ctx)
                    m = _RE_INT.search(str(txt or ""))
                    if m:
                        try:
                            power_val = int(m.group(0))
                        except (TypeError, ValueError):
                            power_val = None
                if power_val is not None and self.update_trailblaze_power(power_val):
                    changed = True

        ctx_gold = getattr(ctx, "gold", None)
        if ctx_gold is not None and self.update_gold(ctx_gold):
            changed = True

        ctx_cur_pop = getattr(ctx, "current_pop", None)
        ctx_max_pop = getattr(ctx, "max_pop", None)
        if (ctx_cur_pop is not None or ctx_max_pop is not None) and self.update_population(ctx_cur_pop, ctx_max_pop):
            changed = True

        # 若当前帧出现位面首领预览卡，实时查表解析并写入三位面首领（保留已识别槽位防部分遮挡清零）
        try:
            from core.state_machine.nodes.boss_preview_node import extract_match_bosses_from_ctx

            detected_bosses = extract_match_bosses_from_ctx(ctx)
            if detected_bosses and any(b for b in detected_bosses):
                merged = list(self._match_bosses)
                for i, bname in enumerate(detected_bosses[:3]):
                    if bname:
                        merged[i] = bname
                if self.set_match_bosses(merged):
                    changed = True
        except Exception:
            pass

        if isinstance(extra, dict):
            if extra.get("hp") is not None and self.update_hp(extra["hp"], strict_filter=True):
                changed = True
            if extra.get("gold") is not None and self.update_gold(extra["gold"]):
                changed = True
            if (extra.get("current_pop") is not None or extra.get("max_pop") is not None) and self.update_population(
                extra.get("current_pop"), extra.get("max_pop")
            ):
                changed = True
            if extra.get("trailblaze_power") is not None and self.update_trailblaze_power(extra["trailblaze_power"]):
                changed = True
            if extra.get("stage_code") and self.update_stage(str(extra["stage_code"])):
                changed = True
            if extra.get("partner_text"):
                prev_partner = self._partner
                rec = self.resolve_and_set_partner_from_text(str(extra["partner_text"]))
                if rec is not None and self._partner != prev_partner:
                    changed = True
            raw_ap = extra.get("assigned_partner")
            if raw_ap and self._partner is None:
                if isinstance(raw_ap, PartnerRecord):
                    if self.set_partner(
                        raw_ap.name,
                        variant_id=raw_ap.variant_id,
                        display_label=raw_ap.display_label,
                    ):
                        changed = True
                elif isinstance(raw_ap, dict):
                    p_name = str(
                        raw_ap.get("name")
                        or raw_ap.get("partner_name")
                        or raw_ap.get("display_label")
                        or raw_ap.get("variant_id")
                        or ""
                    ).strip()
                    p_vid = str(raw_ap.get("variant_id") or p_name or "").strip() or None
                    p_label = str(raw_ap.get("display_label") or p_vid or p_name or "").strip() or None
                    if p_name and self.set_partner(p_name, variant_id=p_vid, display_label=p_label):
                        changed = True
                elif hasattr(raw_ap, "name") or hasattr(raw_ap, "display_label") or hasattr(raw_ap, "variant_id"):
                    p_name = str(
                        getattr(raw_ap, "name", "")
                        or getattr(raw_ap, "display_label", "")
                        or getattr(raw_ap, "variant_id", "")
                        or ""
                    ).strip()
                    p_vid = str(getattr(raw_ap, "variant_id", "") or p_name or "").strip() or None
                    p_label = str(getattr(raw_ap, "display_label", "") or p_vid or p_name or "").strip() or None
                    if p_name and self.set_partner(p_name, variant_id=p_vid, display_label=p_label):
                        changed = True
                else:
                    if self.set_partner(str(raw_ap)):
                        changed = True
            if extra.get("is_match_failed"):
                if self.mark_match_ended(reason="defeated_screen"):
                    changed = True
        return changed

    # ------------------------------------------------------------------
    # 构筑、羁绊、首领、词缀(预留)、奇美拉更新
    # ------------------------------------------------------------------
    def add_investment_environment(self, env_id: Union[str, int]) -> bool:
        val = str(env_id or "").strip()
        if not val:
            return False
        with self._lock:
            if val in self._env_id_set:
                return False
            self._investment_environments = self._investment_environments + (val,)
            self._env_id_set = frozenset(self._investment_environments)
            self._commit_locked()
            return True

    def set_investment_environment(self, env_id: Union[str, int]) -> bool:
        """向后兼容别名：追加写入投资环境（investment_environment 属性返回最新项）。"""
        return self.add_investment_environment(env_id)

    def add_investment_strategy(self, strategy_id: Union[str, int]) -> bool:
        val = str(strategy_id or "").strip()
        if not val:
            return False
        with self._lock:
            if val in self._strategy_id_set:
                return False
            self._investment_strategies = self._investment_strategies + (val,)
            self._strategy_id_set = frozenset(self._investment_strategies)
            self._strategy_bitmask_val |= self._asset_index.bit_of("strategy", val, create=True)
            self._commit_locked()
            return True

    def set_main_bond(self, bond_name: str) -> bool:
        val = str(bond_name or "").strip()
        with self._lock:
            if self._main_bond == val:
                return False
            self._main_bond = val
            self._commit_locked()
            return True

    def set_secondary_bonds(self, bonds: Sequence[str]) -> bool:
        cleaned = _dedup_clean_tuple(bonds)
        with self._lock:
            if self._secondary_bonds == cleaned:
                return False
            self._secondary_bonds = cleaned
            self._commit_locked()
            return True

    def record_temporary_role_bond(self, role_name: str, bond_name: str) -> bool:
        r = str(role_name or "").strip()
        b = str(bond_name or "").strip()
        if not r or not b:
            return False
        with self._lock:
            cur = self._temporary_role_bonds.get(r, ())
            if b in cur:
                return False
            self._temporary_role_bonds[r] = cur + (b,)
            self._commit_locked()
            return True

    def sync_temporary_role_bonds(
        self,
        empowered_synergy_roles: Optional[Mapping[str, Iterable[str]]],
    ) -> bool:
        """从 BoardLedger.empowered_synergy_roles ({bond: roles}) 同步至 temporary_role_bonds ({role: (bonds...)})"""
        role_map: Dict[str, Set[str]] = {}
        if isinstance(empowered_synergy_roles, Mapping):
            for bond, roles in empowered_synergy_roles.items():
                b = str(bond or "").strip()
                if not b or not roles:
                    continue
                for role in roles:
                    r = str(role or "").strip()
                    if r:
                        role_map.setdefault(r, set()).add(b)
        normalized = {r: tuple(sorted(bs)) for r, bs in sorted(role_map.items()) if bs}
        with self._lock:
            if normalized == self._temporary_role_bonds:
                return False
            self._temporary_role_bonds = normalized
            self._commit_locked()
            return True

    def set_temporary_role_bonds(
        self,
        role_to_bonds: Optional[Mapping[str, Iterable[str]]],
    ) -> bool:
        normalized: Dict[str, Tuple[str, ...]] = {}
        if isinstance(role_to_bonds, Mapping):
            for role, bonds in role_to_bonds.items():
                r = str(role or "").strip()
                if not r or not bonds:
                    continue
                bs = _dedup_clean_tuple(bonds)
                if bs:
                    normalized[r] = bs
        with self._lock:
            if normalized == self._temporary_role_bonds:
                return False
            self._temporary_role_bonds = normalized
            self._commit_locked()
            return True

    def set_match_bosses(self, bosses: Sequence[Optional[str]]) -> bool:
        """设置本局三位面首领 (位面1/位面2/位面3)，current_boss 将按 stage 前缀自动映射"""
        norm = _normalize_bosses(bosses)
        with self._lock:
            if self._match_bosses == norm:
                return False
            self._match_bosses = norm
            self._commit_locked()
            return True

    def set_current_boss(self, boss_name: Optional[str]) -> bool:
        """显式设置当前首领兜底值（当对应位面 match_bosses 为空或 stage 未知时返回）"""
        clean = str(boss_name).strip() if boss_name is not None else ""
        val = clean if clean else None
        with self._lock:
            if self._explicit_current_boss == val:
                return False
            self._explicit_current_boss = val
            self._commit_locked()
            return True

    def set_enemy_affixes(self, affixes: Sequence[str]) -> bool:
        """预留字段：当前视觉模型暂无法识别敌方词缀，供后续接入后写入敌方词缀列表。"""
        cleaned = _dedup_clean_tuple(affixes)
        with self._lock:
            if self._enemy_affixes == cleaned:
                return False
            self._enemy_affixes = cleaned
            self._commit_locked()
            return True

    def add_enemy_affix(self, affix: str) -> bool:
        """预留字段：当前视觉模型暂无法识别敌方词缀，供后续追加单条敌方词缀。"""
        val = str(affix or "").strip()
        if not val:
            return False
        with self._lock:
            if val in self._enemy_affixes:
                return False
            self._enemy_affixes = self._enemy_affixes + (val,)
            self._commit_locked()
            return True

    def add_selected_chimera(self, name: str) -> bool:
        """记录奇美拉花园中本局选定的奇美拉名称（预留供奇美拉协同策略与对局汇总查询）。"""
        val = str(name or "").strip()
        if not val:
            return False
        with self._lock:
            if val in self._selected_chimeras:
                return False
            self._selected_chimeras = self._selected_chimeras + (val,)
            self._commit_locked()
            return True

    # ------------------------------------------------------------------
    # 盘面角色、备战席、背包、星徽与动态羁绊同步
    # ------------------------------------------------------------------
    def _rebuild_emblem_and_halo_indices_locked(self) -> None:
        all_h: List[str] = []
        for rec in self._field_characters_cache.values():
            all_h.extend(rec.protagonist_halos)
        for u in self._bench_units:
            all_h.extend(u.protagonist_halos)
        self._halo_id_set = frozenset(all_h)

        eq_emb_map: Dict[str, List[str]] = {}
        for u in self._field_units:
            for emb in u.emblems:
                eq_emb_map.setdefault(emb, []).append(u.role_name)
        for u in self._bench_units:
            for emb in u.emblems:
                eq_emb_map.setdefault(emb, []).append(u.role_name)
        self._equipped_emblems = {k: tuple(v) for k, v in eq_emb_map.items()}

        self._equipped_emblem_bitmask_val = self._asset_index.mask_of(
            "emblem", self._equipped_emblems.keys(), create=True
        )
        self._bag_emblem_bitmask_val = self._asset_index.mask_of(
            "emblem", self._bag_emblems, create=True
        )
        self._emblem_bitmask_val = self._equipped_emblem_bitmask_val | self._bag_emblem_bitmask_val
        self._field_role_bitmask_val = self._asset_index.mask_of(
            "role", (u.role_name for u in self._field_units), create=True
        )

    def _build_unit_records_locked(
        self,
        slots: Sequence[Any],
        *,
        default_row: str = "",
        equipment_mgr: Optional[Any] = None,
    ) -> Tuple[UnitSlotRecord, ...]:
        placeholders = self._asset_index.empty_placeholders()
        records: List[UnitSlotRecord] = []
        for idx, slot in enumerate(slots or ()):
            if isinstance(slot, dict):
                is_occ = bool(slot.get("is_occupied", False))
                is_ph = bool(slot.get("is_placeholder", False))
                rn = str(slot.get("role_name") or "").strip()
                sid = int(slot.get("slot_id", idx) or 0)
                row_s = str(slot.get("row") or default_row).strip()
                raw_items = list(slot.get("equipped_items") or [])
                is_vis_synced = bool(slot.get("visual_items_synced", False))
            else:
                is_occ = bool(getattr(slot, "is_occupied", False))
                is_ph = bool(getattr(slot, "is_placeholder", False))
                rn = str(getattr(slot, "role_name", "") or "").strip()
                sid = int(getattr(slot, "slot_id", idx) or 0)
                row_s = str(getattr(slot, "row", "") or default_row).strip()
                raw_items = list(getattr(slot, "equipped_items", []) or [])
                is_vis_synced = bool(getattr(slot, "visual_items_synced", False))

            if not is_occ or is_ph or not rn or rn.lower() in placeholders:
                continue

            if not raw_items and not is_vis_synced and equipment_mgr is not None and hasattr(equipment_mgr, "get_hero_equipped_items"):
                try:
                    raw_items = list(equipment_mgr.get_hero_equipped_items(slot) or [])
                except Exception:
                    raw_items = []

            equips = _normalize_3_equipments(raw_items)
            emblems = tuple(
                eq for eq in equips if eq is not None and self._asset_index.is_emblem_name(eq)
            )
            halos = self._role_halos_memory.get(rn, ())
            records.append(
                UnitSlotRecord(
                    slot_id=sid,
                    role_name=rn,
                    row=row_s,
                    equipments=equips,
                    emblems=emblems,
                    protagonist_halos=halos,
                )
            )
        return tuple(records)

    def _rebuild_field_characters_cache_locked(self) -> Dict[str, FieldCharacterRecord]:
        new_fc: Dict[str, FieldCharacterRecord] = {}
        for u in self._field_units:
            new_fc[u.role_name] = FieldCharacterRecord(
                equipments=u.equipments,
                protagonist_halos=u.protagonist_halos,
            )
        return new_fc

    def get_roles_with_protagonist_halo(self) -> Set[str]:
        """返回本局已持有任意主角光环的全部角色名集合（主角光环互斥防覆盖查询接口）"""
        with self._lock:
            roles: Set[str] = {r for r, hs in self._role_halos_memory.items() if r and hs}
            for r, rec in self._field_characters_cache.items():
                if r and rec.protagonist_halos:
                    roles.add(r)
            for u in self._field_units:
                if u.role_name and u.protagonist_halos:
                    roles.add(u.role_name)
            for u in self._bench_units:
                if u.role_name and u.protagonist_halos:
                    roles.add(u.role_name)
            return roles

    def assign_protagonist_halo(
        self,
        role_name: str,
        halo_id: Union[str, int],
        *,
        overwrite: bool = True,
    ) -> bool:
        """为指定角色登记已获得的主角光环索引 ID（默认按游戏实机规则覆盖该角色原有光环）"""
        r = str(role_name or "").strip()
        h = str(halo_id or "").strip()
        if not r or not h:
            return False
        with self._lock:
            cur_halos = self._role_halos_memory.get(r, ())
            if overwrite:
                if cur_halos == (h,):
                    return False
                new_halos = (h,)
            else:
                if h in cur_halos:
                    return False
                new_halos = cur_halos + (h,)
            self._role_halos_memory[r] = new_halos
            existing = self._field_characters_cache.get(r)
            equips = existing.equipments if existing is not None else _EMPTY_EQUIPMENTS
            self._field_characters_cache[r] = FieldCharacterRecord(equipments=equips, protagonist_halos=new_halos)
            self._field_units = tuple(
                UnitSlotRecord(
                    slot_id=u.slot_id,
                    role_name=u.role_name,
                    row=u.row,
                    equipments=u.equipments,
                    emblems=u.emblems,
                    protagonist_halos=new_halos if u.role_name == r else u.protagonist_halos,
                )
                for u in self._field_units
            )
            self._bench_units = tuple(
                UnitSlotRecord(
                    slot_id=u.slot_id,
                    role_name=u.role_name,
                    row=u.row,
                    equipments=u.equipments,
                    emblems=u.emblems,
                    protagonist_halos=new_halos if u.role_name == r else u.protagonist_halos,
                )
                for u in self._bench_units
            )
            self._rebuild_emblem_and_halo_indices_locked()
            self._commit_locked()
            return True

    def sync_field_characters(
        self,
        field_slots: Sequence[Any],
        equipment_mgr: Optional[Any] = None,
    ) -> bool:
        """根据 BoardLedger.field_slots（与可选 EquipmentManager）增量同步场上角色及其 3 槽装备、星徽与主角光环"""
        with self._lock:
            new_units = self._build_unit_records_locked(
                field_slots, default_row="前排", equipment_mgr=equipment_mgr
            )
            new_fc: Dict[str, FieldCharacterRecord] = {}
            for u in new_units:
                new_fc[u.role_name] = FieldCharacterRecord(
                    equipments=u.equipments,
                    protagonist_halos=u.protagonist_halos,
                )
            if new_units == self._field_units and new_fc == self._field_characters_cache:
                return False
            self._field_units = new_units
            self._field_characters_cache = new_fc
            self._rebuild_emblem_and_halo_indices_locked()
            self._commit_locked()
            return True

    def sync_bench_units(
        self,
        bench_slots: Sequence[Any],
        equipment_mgr: Optional[Any] = None,
    ) -> bool:
        """同步备战席单位及其 3 槽装备与星徽"""
        with self._lock:
            new_bench = self._build_unit_records_locked(
                bench_slots, default_row="备战席", equipment_mgr=equipment_mgr
            )
            if new_bench == self._bench_units:
                return False
            self._bench_units = new_bench
            self._rebuild_emblem_and_halo_indices_locked()
            self._commit_locked()
            return True

    def sync_bag_items(self, unassigned_items: Sequence[Any]) -> bool:
        """同步右侧背包装备与背包星徽动态视图"""
        items: List[str] = []
        emblems: List[str] = []
        for it in unassigned_items or ():
            if isinstance(it, str):
                name = it.strip()
            elif isinstance(it, dict):
                name = str(it.get("item_name") or "").strip()
            else:
                name = str(getattr(it, "item_name", "") or "").strip()
            if not name or name.lower() in ("empty", "none", "null", "空"):
                continue
            items.append(name)
            if self._asset_index.is_emblem_name(name):
                emblems.append(name)
        new_items = tuple(items)
        new_emblems = tuple(emblems)
        with self._lock:
            if new_items == self._bag_items and new_emblems == self._bag_emblems:
                return False
            self._bag_items = new_items
            self._bag_emblems = new_emblems
            self._rebuild_emblem_and_halo_indices_locked()
            self._commit_locked()
            return True

    def sync_active_synergies(self, active_synergies: Union[Dict[str, Any], Iterable[str]]) -> bool:
        """同步已触发羁绊（仅收录达到最低激活断点 active_tier_level >= 1 的羁绊 -> 有效人数）"""
        new_syn: Dict[str, int] = {}
        if isinstance(active_synergies, dict):
            for b_name, st in active_synergies.items():
                name = str(b_name or "").strip()
                if not name:
                    continue
                if isinstance(st, (int, float)):
                    if int(st) > 0:
                        new_syn[name] = int(st)
                else:
                    tier = int(getattr(st, "active_tier_level", 0) or 0)
                    tot = int(getattr(st, "total_effective_count", 0) or 0)
                    if tier >= 1 and tot > 0:
                        new_syn[name] = tot
        else:
            for b_name in active_synergies or ():
                name = str(b_name or "").strip()
                if name:
                    new_syn[name] = 1

        with self._lock:
            if new_syn == self._active_synergies:
                return False
            self._active_synergies = new_syn
            self._active_synergy_names = frozenset(new_syn.keys())
            self._synergy_bitmask_val = self._asset_index.mask_of(
                "synergy", self._active_synergy_names, create=True
            )
            self._commit_locked()
            return True

    def sync_from_ledger(
        self,
        ledger: Any,
        equipment_mgr: Optional[Any] = None,
    ) -> bool:
        """
        从 BoardLedger 一次性汇总同步金币、人口、场上/备战席单位、背包道具/星徽与临时赋能羁绊。
        先在锁外提取 BoardLedger 字段，避免与 MatchRuntimeState._lock 发生锁顺序反转。
        """
        if ledger is None:
            return False

        def _extract_ledger_fields() -> Tuple[
            Optional[int],
            Optional[int],
            Optional[int],
            List[Any],
            List[Any],
            List[Any],
            Dict[str, Tuple[str, ...]],
        ]:
            gold_v = getattr(ledger, "current_gold", None)
            cur_pop_v = getattr(ledger, "current_pop", None)
            max_pop_v = getattr(ledger, "max_capacity", None)
            f_slots = list(getattr(ledger, "field_slots", ()) or ())
            b_slots = list(getattr(ledger, "bench_slots", ()) or ())
            u_items = list(getattr(ledger, "unassigned_items", ()) or ())
            raw_emp = getattr(ledger, "empowered_synergy_roles", None) or {}
            emp_copy: Dict[str, Tuple[str, ...]] = {}
            if isinstance(raw_emp, Mapping):
                for b_name, roles in raw_emp.items():
                    bn = str(b_name or "").strip()
                    if bn and roles:
                        emp_copy[bn] = tuple(str(r).strip() for r in roles if str(r).strip())
            return gold_v, cur_pop_v, max_pop_v, f_slots, b_slots, u_items, emp_copy

        ledger_lock = getattr(ledger, "_lock", None)
        if ledger_lock is not None:
            with ledger_lock:
                gold_v, cur_pop_v, max_pop_v, f_slots, b_slots, u_items, emp_copy = _extract_ledger_fields()
        else:
            gold_v, cur_pop_v, max_pop_v, f_slots, b_slots, u_items, emp_copy = _extract_ledger_fields()

        role_bond_sets: Dict[str, Set[str]] = {}
        for bond_n, roles in emp_copy.items():
            for rn in roles:
                role_bond_sets.setdefault(rn, set()).add(bond_n)
        new_temp_bonds = {rn: tuple(sorted(bs)) for rn, bs in sorted(role_bond_sets.items()) if bs}

        bag_items_list: List[str] = []
        bag_emblems_list: List[str] = []
        for it in u_items:
            if isinstance(it, str):
                iname = it.strip()
            elif isinstance(it, dict):
                iname = str(it.get("item_name") or "").strip()
            else:
                iname = str(getattr(it, "item_name", "") or "").strip()
            if not iname or iname.lower() in ("empty", "none", "null", "空"):
                continue
            bag_items_list.append(iname)
            if self._asset_index.is_emblem_name(iname):
                bag_emblems_list.append(iname)
        new_bag_items = tuple(bag_items_list)
        new_bag_emblems = tuple(bag_emblems_list)

        with self._lock:
            changed = False
            if gold_v is not None:
                try:
                    gv = max(0, int(gold_v))
                    if self._gold != gv:
                        self._gold = gv
                        changed = True
                except (TypeError, ValueError):
                    pass
            if cur_pop_v is not None:
                try:
                    cp = max(0, int(cur_pop_v))
                    if self._current_pop != cp:
                        self._current_pop = cp
                        changed = True
                except (TypeError, ValueError):
                    pass
            if max_pop_v is not None:
                try:
                    mp = max(0, int(max_pop_v))
                    if self._max_pop != mp:
                        self._max_pop = mp
                        changed = True
                except (TypeError, ValueError):
                    pass

            new_field = self._build_unit_records_locked(
                f_slots, default_row="前排", equipment_mgr=equipment_mgr
            )
            if new_field != self._field_units:
                self._field_units = new_field
                self._field_characters_cache = self._rebuild_field_characters_cache_locked()
                changed = True

            new_bench = self._build_unit_records_locked(
                b_slots, default_row="备战席", equipment_mgr=equipment_mgr
            )
            if new_bench != self._bench_units:
                self._bench_units = new_bench
                changed = True

            if new_bag_items != self._bag_items or new_bag_emblems != self._bag_emblems:
                self._bag_items = new_bag_items
                self._bag_emblems = new_bag_emblems
                changed = True

            if new_temp_bonds != self._temporary_role_bonds:
                self._temporary_role_bonds = new_temp_bonds
                changed = True

            if changed:
                self._rebuild_emblem_and_halo_indices_locked()
                self._commit_locked()
            return changed

    # ------------------------------------------------------------------
    # O(1) 高频热路径只读位图查询接口
    # ------------------------------------------------------------------
    def has_strategy(self, strategy_id: Union[str, int]) -> bool:
        bit = self._asset_index.bit_of("strategy", strategy_id, create=False)
        return (self._snapshot.strategy_bitmask & bit) != 0 if bit else False

    def has_protagonist_halo(self, halo_id: Union[str, int]) -> bool:
        return str(halo_id or "").strip() in self._snapshot.halo_id_set

    def has_synergy(self, bond_name: str) -> bool:
        bit = self._asset_index.bit_of("synergy", bond_name, create=False)
        return (self._snapshot.synergy_bitmask & bit) != 0 if bit else False

    def has_emblem(self, emblem_name: str, *, equipped_only: bool = False) -> bool:
        bit = self._asset_index.bit_of("emblem", emblem_name, create=False)
        if not bit:
            return False
        snap = self._snapshot
        mask = snap.equipped_emblem_bitmask if equipped_only else snap.emblem_bitmask
        return (mask & bit) != 0

    def has_field_role(self, role_name: str) -> bool:
        bit = self._asset_index.bit_of("role", role_name, create=False)
        return (self._snapshot.field_role_bitmask & bit) != 0 if bit else False

    def intersect_synergy_mask(self, bonds_or_mask: Union[int, Iterable[str]]) -> int:
        if isinstance(bonds_or_mask, int):
            return self._snapshot.synergy_bitmask & bonds_or_mask
        target_mask = self._asset_index.mask_of("synergy", bonds_or_mask, create=False)
        return self._snapshot.synergy_bitmask & target_mask

    def synergy_mask_for(self, bond_names: Iterable[str]) -> int:
        return self._asset_index.mask_of("synergy", bond_names, create=True)

    def strategy_mask_for(self, strategy_ids: Iterable[Union[str, int]]) -> int:
        return self._asset_index.mask_of("strategy", strategy_ids, create=True)

    def emblem_mask_for(self, emblem_names: Iterable[str]) -> int:
        return self._asset_index.mask_of("emblem", emblem_names, create=True)

    def role_mask_for(self, role_names: Iterable[str]) -> int:
        return self._asset_index.mask_of("role", role_names, create=True)

    def get_character_record(self, role_name: str) -> Optional[FieldCharacterRecord]:
        with self._lock:
            return self._field_characters_cache.get(str(role_name or "").strip())

    def restore_from_session_snapshot(self, data: Dict[str, Any]) -> bool:
        """从 MatchSessionStore 持久化快照安全回写恢复运行时内存状态 (SSOT 闭环)。"""
        if not isinstance(data, dict) or not data:
            return False

        rt_snap = data.get("match_runtime_state")
        rt = rt_snap if isinstance(rt_snap, dict) else {}

        with self._lock:
            self._init_fresh_locked()

            mid = str(data.get("match_id") or rt.get("match_id") or "").strip()
            if mid:
                self._match_id = mid

            status = str(data.get("status") or "").strip().lower()
            is_ended = bool(rt.get("is_match_ended", False)) or status in ("ended", "completed")
            self._is_match_ended = is_ended
            self._end_reason = str(data.get("end_reason") or rt.get("end_reason") or "")

            raw_hp = data.get("hp", rt.get("hp"))
            if raw_hp is not None:
                try:
                    hp_int = int(raw_hp)
                    if 0 <= hp_int <= 999:
                        self._hp = hp_int
                except (TypeError, ValueError):
                    pass

            for attr_name, src_key in (
                ("_gold", "gold"),
                ("_current_pop", "current_pop"),
                ("_max_pop", "max_pop"),
                ("_trailblaze_power", "trailblaze_power"),
            ):
                raw_v = data.get(src_key, rt.get(src_key))
                if raw_v is not None:
                    try:
                        setattr(self, attr_name, max(0, int(raw_v)))
                    except (TypeError, ValueError):
                        pass

            raw_stage = str(data.get("stage") or rt.get("stage") or "").strip()
            if raw_stage:
                self._stage = extract_stage_code(raw_stage) or raw_stage

            raw_p = data.get("partner") if data.get("partner") is not None else rt.get("partner")
            raw_ap = str(data.get("assigned_partner") or "").strip()
            if isinstance(raw_p, PartnerRecord):
                self._partner = raw_p
            elif isinstance(raw_p, dict):
                p_name = str(
                    raw_p.get("name")
                    or raw_p.get("partner_name")
                    or raw_p.get("display_label")
                    or raw_p.get("variant_id")
                    or ""
                ).strip()
                if p_name:
                    p_vid = str(raw_p.get("variant_id") or p_name).strip()
                    p_lbl = str(raw_p.get("display_label") or p_vid or p_name).strip()
                    self._partner = PartnerRecord(name=p_name, variant_id=p_vid, display_label=p_lbl)
            elif isinstance(raw_p, str) and raw_p.strip():
                lbl = raw_p.strip()
                self._partner = PartnerRecord(name=lbl, variant_id=lbl, display_label=lbl)
            elif raw_ap:
                self._partner = PartnerRecord(name=raw_ap, variant_id=raw_ap, display_label=raw_ap)

            envs_list: List[str] = []
            seen_e: Set[str] = set()
            for src_envs in (rt.get("investment_environments"), data.get("investment_environments")):
                if isinstance(src_envs, (list, tuple)):
                    for e in src_envs:
                        es = str(e or "").strip()
                        if es and es not in seen_e:
                            seen_e.add(es)
                            envs_list.append(es)
            legacy_env = str(rt.get("investment_environment") or "").strip()
            if legacy_env and legacy_env not in seen_e:
                envs_list.append(legacy_env)
            self._investment_environments = tuple(envs_list)
            self._env_id_set = frozenset(envs_list)

            raw_strats = data.get("investment_strategies")
            if not isinstance(raw_strats, (list, tuple)):
                raw_strats = rt.get("investment_strategies")
            strats = _dedup_clean_tuple(raw_strats)
            self._investment_strategies = strats
            self._strategy_id_set = frozenset(strats)
            self._strategy_bitmask_val = self._asset_index.mask_of("strategy", strats, create=True)

            self._main_bond = str(data.get("main_bond") or rt.get("main_bond") or "").strip()
            raw_sec = data.get("secondary_bonds")
            if not isinstance(raw_sec, (list, tuple)):
                raw_sec = rt.get("secondary_bonds")
            self._secondary_bonds = _dedup_clean_tuple(raw_sec)

            raw_trb = rt.get("temporary_role_bonds") if isinstance(rt.get("temporary_role_bonds"), dict) else data.get("temporary_role_bonds")
            if isinstance(raw_trb, dict):
                restored_trb: Dict[str, Tuple[str, ...]] = {}
                for role, bs in raw_trb.items():
                    rn = str(role or "").strip()
                    if rn and isinstance(bs, (list, tuple)):
                        cleaned_bs = _dedup_clean_tuple(bs)
                        if cleaned_bs:
                            restored_trb[rn] = cleaned_bs
                self._temporary_role_bonds = restored_trb

            raw_bosses = rt.get("match_bosses") if isinstance(rt.get("match_bosses"), (list, tuple)) else data.get("match_bosses")
            if isinstance(raw_bosses, (list, tuple)):
                self._match_bosses = _normalize_bosses(raw_bosses)
            raw_cb = rt.get("current_boss") if rt.get("current_boss") is not None else data.get("current_boss")
            if raw_cb is not None and str(raw_cb).strip():
                self._explicit_current_boss = str(raw_cb).strip()

            raw_aff = rt.get("enemy_affixes") if isinstance(rt.get("enemy_affixes"), (list, tuple)) else data.get("enemy_affixes")
            if isinstance(raw_aff, (list, tuple)):
                self._enemy_affixes = _dedup_clean_tuple(raw_aff)

            raw_chi = rt.get("selected_chimeras") if isinstance(rt.get("selected_chimeras"), (list, tuple)) else data.get("selected_chimeras")
            if isinstance(raw_chi, (list, tuple)):
                self._selected_chimeras = _dedup_clean_tuple(raw_chi)

            raw_fu = rt.get("field_units")
            if isinstance(raw_fu, (list, tuple)):
                restored_fu: List[UnitSlotRecord] = []
                for idx, u in enumerate(raw_fu):
                    if not isinstance(u, dict):
                        continue
                    rname = str(u.get("role_name") or "").strip()
                    if not rname:
                        continue
                    equips = _normalize_3_equipments(u.get("equipments"))
                    halos = _dedup_clean_tuple(u.get("protagonist_halos"))
                    if halos:
                        self._role_halos_memory[rname] = halos
                    emblems = _dedup_clean_tuple(u.get("emblems")) or tuple(
                        eq for eq in equips if eq is not None and self._asset_index.is_emblem_name(eq)
                    )
                    restored_fu.append(
                        UnitSlotRecord(
                            slot_id=int(u.get("slot_id", idx) or 0),
                            role_name=rname,
                            row=str(u.get("row") or ""),
                            equipments=equips,
                            emblems=emblems,
                            protagonist_halos=halos,
                        )
                    )
                self._field_units = tuple(restored_fu)
                self._field_characters_cache = self._rebuild_field_characters_cache_locked()
            else:
                raw_fc = rt.get("field_characters")
                if isinstance(raw_fc, dict):
                    restored_fc: Dict[str, FieldCharacterRecord] = {}
                    restored_fu2: List[UnitSlotRecord] = []
                    for idx, (role, rec) in enumerate(raw_fc.items()):
                        rname = str(role or "").strip()
                        if not rname or not isinstance(rec, dict):
                            continue
                        equips = _normalize_3_equipments(rec.get("equipments"))
                        halos = _dedup_clean_tuple(rec.get("protagonist_halos"))
                        if halos:
                            self._role_halos_memory[rname] = halos
                        emblems = tuple(
                            eq for eq in equips if eq is not None and self._asset_index.is_emblem_name(eq)
                        )
                        restored_fc[rname] = FieldCharacterRecord(equipments=equips, protagonist_halos=halos)
                        restored_fu2.append(
                            UnitSlotRecord(
                                slot_id=idx,
                                role_name=rname,
                                row="",
                                equipments=equips,
                                emblems=emblems,
                                protagonist_halos=halos,
                            )
                        )
                    self._field_characters_cache = restored_fc
                    self._field_units = tuple(restored_fu2)

            raw_bu = rt.get("bench_units")
            if isinstance(raw_bu, (list, tuple)):
                restored_bu: List[UnitSlotRecord] = []
                for idx, u in enumerate(raw_bu):
                    if not isinstance(u, dict):
                        continue
                    rname = str(u.get("role_name") or "").strip()
                    if not rname:
                        continue
                    equips = _normalize_3_equipments(u.get("equipments"))
                    halos = _dedup_clean_tuple(u.get("protagonist_halos"))
                    if halos:
                        self._role_halos_memory[rname] = halos
                    emblems = _dedup_clean_tuple(u.get("emblems")) or tuple(
                        eq for eq in equips if eq is not None and self._asset_index.is_emblem_name(eq)
                    )
                    restored_bu.append(
                        UnitSlotRecord(
                            slot_id=int(u.get("slot_id", idx + 1) or 0),
                            role_name=rname,
                            row=str(u.get("row") or "备战席"),
                            equipments=equips,
                            emblems=emblems,
                            protagonist_halos=halos,
                        )
                    )
                self._bench_units = tuple(restored_bu)

            raw_bag = rt.get("bag_items") if isinstance(rt.get("bag_items"), (list, tuple)) else data.get("bag_items")
            if isinstance(raw_bag, (list, tuple)):
                clean_bag = tuple(str(x).strip() for x in raw_bag if str(x or "").strip())
                self._bag_items = clean_bag
                self._bag_emblems = tuple(x for x in clean_bag if self._asset_index.is_emblem_name(x))

            raw_syn = rt.get("active_synergies")
            if not isinstance(raw_syn, dict):
                raw_syn = data.get("active_synergies")
            if isinstance(raw_syn, dict):
                restored_syn: Dict[str, int] = {}
                for b_name, st_val in raw_syn.items():
                    bn = str(b_name or "").strip()
                    if not bn:
                        continue
                    if isinstance(st_val, (int, float)):
                        if int(st_val) > 0:
                            restored_syn[bn] = int(st_val)
                    elif isinstance(st_val, dict):
                        tier = int(st_val.get("active_tier_level", 0) or 0)
                        tot = int(st_val.get("total_effective_count", 0) or 0)
                        if tier >= 1 and tot > 0:
                            restored_syn[bn] = tot
                self._active_synergies = restored_syn
                self._active_synergy_names = frozenset(restored_syn.keys())
                self._synergy_bitmask_val = self._asset_index.mask_of(
                    "synergy", self._active_synergy_names, create=True
                )

            self._rebuild_emblem_and_halo_indices_locked()
            self._commit_locked()
            logger.info(
                "【单局状态】已从会话快照恢复 GLOBAL_MATCH_STATE: match_id=%s, stage=%s, hp=%s",
                self._match_id,
                self._stage,
                self._hp,
            )
            return True

    def to_dict(self) -> Dict[str, Any]:
        """按需导出可读 JSON 快照（供持久化到 MatchSessionStore 或调试日志输出）"""
        snap = self._snapshot
        d = snap.to_dict()
        with self._lock:
            d["field_characters"] = {
                role: rec.to_dict() for role, rec in self._field_characters_cache.items()
            }
        return d


# 全局单局状态单例：跨状态节点、策略引擎、动态羁绊引擎直接零开销读写
GLOBAL_MATCH_STATE = MatchRuntimeState()


__all__ = [
    "PartnerRecord",
    "FieldCharacterRecord",
    "UnitSlotRecord",
    "MatchStateSnapshot",
    "MatchRuntimeState",
    "GLOBAL_MATCH_STATE",
]
