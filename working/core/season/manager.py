# -*- coding: utf-8 -*-
"""
core/season/manager.py - 赛季数据与图库资产统一加载门面 (基于 data/ SSOT 与 DataRepository)
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from core.infra.config import get_data_dir
from core.season._manager import (
    build_ocr_lexicon,
    build_static_synergy_dataset,
    cached_resolve,
    load_aliases,
    load_bonds,
    load_characters,
    load_equipment,
    load_strategies,
    normalize_equipment_variant_name,
    resolve_canonical_name,
)
from core.season.dynamic_schema import StaticChampionData, StaticSynergyDefinition
from core.season.repository import DataRepository, get_data_repository
from core.season.schema import (
    BondConfig,
    CharacterConfig,
    EquipmentCategory,
    EquipmentConfig,
    PolicyHyperParams,
    SeasonManifest,
    SeasonRulesConfig,
    StrategyCardConfig,
)

logger = logging.getLogger("SeasonAssetManager")

_GLOBAL_SEASON_MGR: Optional["SeasonAssetManager"] = None


class SeasonAssetManager:
    """全局单例/依赖注入的赛季资产中枢：以 data/ 为唯一真源 (SSOT)，通过 DataRepository 缓存加载。"""

    def __init__(
        self,
        season_dir: Optional[Path] = None,
        legacy_data_dir: Optional[Path] = None,
    ) -> None:
        self.workspace_root = Path(__file__).resolve().parent.parent.parent
        self.seasons_root = self.workspace_root / "assets" / "seasons"
        self.legacy_data_dir = Path(legacy_data_dir) if legacy_data_dir is not None else Path(get_data_dir())
        self._repo: DataRepository = get_data_repository(self.legacy_data_dir)
        self._explicit_season_dir = season_dir is not None
        self.season_dir = Path(season_dir) if season_dir is not None else self._detect_active_season_dir()

        self.manifest = SeasonManifest(season_id="season_2", season_name="S2_入画奇航")
        self._alias_to_char_name: Dict[str, str] = {}
        self._alias_to_equip_name: Dict[str, str] = {}
        self._recipe_lookup: Dict[Tuple[str, str], str] = {}
        self._ocr_lexicon: Dict[str, str] = {}
        self._env_matcher: Optional[Any] = None
        self._strat_matcher: Optional[Any] = None
        self._sorted_char_keys: List[str] = []
        self._sorted_equip_keys: List[str] = []

        self.load()

    @property
    def repository(self) -> DataRepository:
        return self._repo

    def _detect_active_season_dir(self) -> Optional[Path]:
        if self.seasons_root.exists():
            seasons_repo = get_data_repository(self.seasons_root)
            content = seasons_repo.get_yaml("active_season.yaml", default={})
            if isinstance(content, dict) and content.get("active_season"):
                season_folder = self.seasons_root / str(content["active_season"]).strip()
                if season_folder.exists():
                    return season_folder
            for cand in sorted(self.seasons_root.iterdir()):
                if cand.is_dir() and (cand / "manifest.json").exists():
                    return cand
        return None

    @property
    def equipment_aliases(self) -> Dict[str, str]:
        """公开装备别名映射只读视图"""
        return self._alias_to_equip_name

    def _resolve_data_file(self, filename: str) -> Path:
        if self._explicit_season_dir and self.season_dir:
            explicit_candidate = self.season_dir / "data" / filename
            if explicit_candidate.exists():
                return explicit_candidate
            return self.legacy_data_dir / filename
        primary = self.legacy_data_dir / filename
        if primary.exists():
            return primary
        if self.season_dir:
            fallback = self.season_dir / "data" / filename
            if fallback.exists():
                return fallback
        return primary

    def _read_json(self, path: Path, default: Any = None) -> Any:
        if not path.exists():
            return default
        return get_data_repository(path.parent).get_json(path.name, default=default)

    def _read_yaml(self, path: Path, default: Any = None) -> Any:
        if not path.exists():
            return default
        return get_data_repository(path.parent).get_yaml(path.name, default=default)

    def load(self) -> None:
        """加载赛季 JSON/YAML 数据并构建双向快速索引与多源合成配方表（原子加载）"""
        try:
            self._repo.invalidate()
            self._load_staged()
        except Exception as exc:
            logger.error(f"SeasonAssetManager 加载流程异常，已保留旧数据: {exc}", exc_info=True)
        self._clear_resolve_caches()

    def _load_staged(self) -> None:
        staging_manifest = SeasonManifest(
            season_id=self.manifest.season_id,
            season_name=self.manifest.season_name,
            version=self.manifest.version,
            data_ssot=self.manifest.data_ssot,
            base_resolution=self.manifest.base_resolution,
            hyperparams=self.manifest.hyperparams,
        )
        staging_characters: Dict[str, CharacterConfig] = {}
        staging_bonds: Dict[str, BondConfig] = {}
        staging_equipment: Dict[str, EquipmentConfig] = {}
        staging_strategy_cards: Dict[str, StrategyCardConfig] = {}
        staging_rules = SeasonRulesConfig()
        staging_recipe_lookup: Dict[Tuple[str, str], str] = {}
        staging_alias_char: Dict[str, str] = {}
        staging_alias_equip: Dict[str, str] = {}
        failed_segments: set[str] = set()

        manifest_ok = True
        manifest_file = (
            (self.season_dir / "manifest.json")
            if (self.season_dir and (self.season_dir / "manifest.json").exists())
            else (self.legacy_data_dir / "manifest.json")
        )
        raw_manifest = self._read_json(manifest_file)
        if isinstance(raw_manifest, dict):
            try:
                staging_manifest.season_id = raw_manifest.get("season_id", staging_manifest.season_id)
                staging_manifest.season_name = raw_manifest.get("season_name", staging_manifest.season_name)
                staging_manifest.version = raw_manifest.get("version", staging_manifest.version)
                if "data_ssot" in raw_manifest:
                    staging_manifest.data_ssot = raw_manifest.get("data_ssot")
                if "base_resolution" in raw_manifest:
                    staging_manifest.base_resolution = tuple(raw_manifest["base_resolution"])  # type: ignore
                if "hyperparams" in raw_manifest:
                    staging_manifest.hyperparams = PolicyHyperParams(**raw_manifest["hyperparams"])
            except Exception as exc:
                manifest_ok = False
                logger.error(f"解析 manifest.json 失败，保留旧元数据: {exc}")

        # 1) 别名表
        try:
            self._load_aliases(
                self._resolve_data_file("character_alias.json"),
                char_alias=staging_alias_char,
            )
        except Exception as exc:
            failed_segments.add("aliases")
            staging_alias_char.clear()
            logger.error(f"加载角色别名表失败，跳过该段并保留旧数据: {exc}")

        # 2) 角色
        char_alias_snapshot = dict(staging_alias_char)
        try:
            self._load_characters(
                self._resolve_data_file("characters.json"),
                characters=staging_characters,
                char_alias=staging_alias_char,
            )
        except Exception as exc:
            failed_segments.add("characters")
            staging_characters.clear()
            staging_alias_char.clear()
            staging_alias_char.update(char_alias_snapshot)
            logger.error(f"加载 characters.json 失败，跳过该段并保留旧数据: {exc}")

        # 3) 羁绊
        try:
            self._load_bonds(self._resolve_data_file("bonds.json"), bonds=staging_bonds)
        except Exception as exc:
            failed_segments.add("bonds")
            staging_bonds.clear()
            logger.error(f"加载 bonds.json 失败，跳过该段并保留旧数据: {exc}")

        # 4) 装备与合成配方
        equip_alias_snapshot = dict(staging_alias_equip)
        recipe_snapshot = dict(staging_recipe_lookup)
        try:
            self._load_equipment(
                self._resolve_data_file("equipment.json"),
                equipment=staging_equipment,
                equip_alias=staging_alias_equip,
                recipe_lookup=staging_recipe_lookup,
            )
            for al_k, al_v in staging_alias_char.items():
                if al_v in staging_equipment and al_v not in staging_characters:
                    staging_alias_equip.setdefault(al_k, al_v)
        except Exception as exc:
            failed_segments.add("equipment")
            staging_equipment.clear()
            staging_alias_equip.clear()
            staging_alias_equip.update(equip_alias_snapshot)
            staging_recipe_lookup.clear()
            staging_recipe_lookup.update(recipe_snapshot)
            logger.error(f"加载 equipment.json 失败，跳过该段并保留旧数据: {exc}")

        # 5) 策略卡 / 投资环境卡
        try:
            self._load_strategies(
                self._resolve_data_file("sr_wiki_investment_strategies.json"),
                self._resolve_data_file("investment_environment_weights.json"),
                strategy_cards=staging_strategy_cards,
            )
        except Exception as exc:
            failed_segments.add("strategies")
            staging_strategy_cards.clear()
            logger.error(f"加载策略/环境卡失败，跳过该段并保留旧数据: {exc}")

        # 5.5) 赛季外置规则 YAML (season_rules.yaml)
        try:
            rules_path = self._resolve_data_file("season_rules.yaml")
            if rules_path.exists():
                raw_rules = self._read_yaml(rules_path, default={})
                if isinstance(raw_rules, dict):
                    staging_rules = SeasonRulesConfig(**raw_rules)
        except Exception as exc:
            failed_segments.add("rules")
            logger.error(f"加载 season_rules.yaml 失败，跳过该段并保留旧规则: {exc}")

        # 6) OCR 词表（派生结构）
        lexicon_manifest = SeasonManifest(
            season_id=staging_manifest.season_id,
            season_name=staging_manifest.season_name,
        )
        lexicon_manifest.characters = (
            self.manifest.characters if "characters" in failed_segments else staging_characters
        )
        lexicon_manifest.bonds = self.manifest.bonds if "bonds" in failed_segments else staging_bonds
        lexicon_manifest.equipment = (
            self.manifest.equipment if "equipment" in failed_segments else staging_equipment
        )
        lexicon_manifest.strategy_cards = (
            self.manifest.strategy_cards if "strategies" in failed_segments else staging_strategy_cards
        )
        staging_ocr_lexicon: Dict[str, str] = {}
        try:
            self._build_ocr_lexicon(manifest=lexicon_manifest, lexicon=staging_ocr_lexicon)
        except Exception as exc:
            failed_segments.add("lexicon")
            staging_ocr_lexicon.clear()
            logger.error(f"构建 OCR 词表失败，跳过该段并保留旧词表: {exc}")

        # ---- 原子提交 ----
        if manifest_ok:
            self.manifest.season_id = staging_manifest.season_id
            self.manifest.season_name = staging_manifest.season_name
            self.manifest.version = staging_manifest.version
            self.manifest.data_ssot = staging_manifest.data_ssot
            self.manifest.base_resolution = staging_manifest.base_resolution
            self.manifest.hyperparams = staging_manifest.hyperparams

        if "characters" not in failed_segments:
            self.manifest.characters.clear()
            self.manifest.characters.update(staging_characters)
        if "bonds" not in failed_segments:
            self.manifest.bonds.clear()
            self.manifest.bonds.update(staging_bonds)
        if "equipment" not in failed_segments:
            self.manifest.equipment.clear()
            self.manifest.equipment.update(staging_equipment)
        if "strategies" not in failed_segments:
            self.manifest.strategy_cards.clear()
            self.manifest.strategy_cards.update(staging_strategy_cards)
        if "rules" not in failed_segments:
            self.manifest.rules = staging_rules

        if "aliases" not in failed_segments and "characters" not in failed_segments:
            self._alias_to_char_name.clear()
            self._alias_to_char_name.update(staging_alias_char)
        if "equipment" not in failed_segments:
            self._alias_to_equip_name.clear()
            self._alias_to_equip_name.update(staging_alias_equip)
            self._recipe_lookup.clear()
            self._recipe_lookup.update(staging_recipe_lookup)
        if "lexicon" not in failed_segments:
            self._ocr_lexicon.clear()
            self._ocr_lexicon.update(staging_ocr_lexicon)

        self._sorted_char_keys = sorted(
            [k for k in self.manifest.characters.keys() if len(k) >= 2],
            key=len,
            reverse=True,
        )
        self._sorted_equip_keys = sorted(
            [k for k in self.manifest.equipment.keys() if len(k) >= 2],
            key=len,
            reverse=True,
        )

        for matcher in (self._env_matcher, self._strat_matcher):
            if matcher is not None:
                try:
                    matcher.reload()
                except Exception as exc:
                    logger.error(f"重新加载共享匹配器失败: {exc}")

        logger.info(
            f"SeasonAssetManager 加载完成: 赛季={self.manifest.season_id}, "
            f"角色数={len(self.manifest.characters)}, "
            f"装备数={len(self.manifest.equipment)}, "
            f"合成配方数={len(self._recipe_lookup)}, "
            f"羁绊数={len(self.manifest.bonds)}"
        )

    def _load_aliases(
        self,
        alias_path: Path,
        *,
        char_alias: Optional[Dict[str, str]] = None,
    ) -> None:
        target_char = self._alias_to_char_name if char_alias is None else char_alias
        load_aliases(self._read_json(alias_path), char_alias=target_char)

    def _load_characters(
        self,
        char_path: Path,
        *,
        characters: Optional[Dict[str, CharacterConfig]] = None,
        char_alias: Optional[Dict[str, str]] = None,
    ) -> None:
        target_characters = self.manifest.characters if characters is None else characters
        target_alias = self._alias_to_char_name if char_alias is None else char_alias
        raw_data = self._read_json(char_path)
        char_eq_file = self._resolve_data_file("character_equipment.json")
        char_eq_data = self._read_json(char_eq_file, default={}) if char_eq_file.exists() else {}
        load_characters(
            raw_data,
            char_eq_data,
            characters=target_characters,
            char_alias=target_alias,
        )

    def _load_bonds(
        self,
        bond_path: Path,
        *,
        bonds: Optional[Dict[str, BondConfig]] = None,
    ) -> None:
        target_bonds = self.manifest.bonds if bonds is None else bonds
        raw_tiers = self._read_json(self._resolve_data_file("bond_tiers.json"), default={})
        raw_list = self._read_json(bond_path, default=[])
        load_bonds(raw_list, raw_tiers, bonds=target_bonds)

    def _load_equipment(
        self,
        eq_path: Path,
        *,
        equipment: Optional[Dict[str, EquipmentConfig]] = None,
        equip_alias: Optional[Dict[str, str]] = None,
        recipe_lookup: Optional[Dict[Tuple[str, str], str]] = None,
    ) -> None:
        target_equipment = self.manifest.equipment if equipment is None else equipment
        target_alias = self._alias_to_equip_name if equip_alias is None else equip_alias
        target_recipe = self._recipe_lookup if recipe_lookup is None else recipe_lookup
        raw_list = self._read_json(eq_path, default=[])
        load_equipment(
            raw_list,
            equipment=target_equipment,
            equip_alias=target_alias,
            recipe_lookup=target_recipe,
        )

    def _load_strategies(
        self,
        strat_path: Path,
        env_path: Path,
        *,
        strategy_cards: Optional[Dict[str, StrategyCardConfig]] = None,
    ) -> None:
        target_cards = self.manifest.strategy_cards if strategy_cards is None else strategy_cards
        raw_strat = self._read_json(strat_path, default=[])
        raw_env = self._read_json(env_path, default={})
        load_strategies(raw_strat, raw_env, strategy_cards=target_cards)

    def _build_ocr_lexicon(
        self,
        manifest: Optional[SeasonManifest] = None,
        lexicon: Optional[Dict[str, str]] = None,
    ) -> None:
        source = self.manifest if manifest is None else manifest
        target = self._ocr_lexicon if lexicon is None else lexicon
        build_ocr_lexicon(source, target)

    def _resolve_canonical_name(
        self,
        raw_label_or_text: str,
        canonical_map: Dict[str, Any],
        alias_map: Dict[str, str],
        sorted_keys: Optional[List[str]] = None,
    ) -> str:
        return resolve_canonical_name(
            raw_label_or_text,
            canonical_map,
            alias_map,
            sorted_keys=sorted_keys,
        )

    _RESOLVE_CACHE_MAX = 4096

    def _cached_resolve(
        self,
        cache_attr: str,
        raw: str,
        canonical_map: Dict[str, Any],
        alias_map: Dict[str, str],
        sorted_keys: Optional[List[str]] = None,
    ) -> str:
        return cached_resolve(
            self,
            cache_attr,
            raw,
            canonical_map,
            alias_map,
            sorted_keys=sorted_keys,
            max_size=self._RESOLVE_CACHE_MAX,
        )

    def _clear_resolve_caches(self) -> None:
        for attr in ("_resolve_cache_char", "_resolve_cache_equip"):
            cache = getattr(self, attr, None)
            if cache is not None:
                cache.clear()

    def resolve_character_name(
        self,
        role_name: str = "",
        *,
        raw_label_or_text: Optional[str] = None,
    ) -> str:
        """将任意拼音缩写 (如 agly_v2)、英文名、OCR 近似词解析为标准角色中文名"""
        target = raw_label_or_text if raw_label_or_text is not None else role_name
        return self._cached_resolve(
            "_resolve_cache_char",
            target,
            self.manifest.characters,
            self._alias_to_char_name,
            sorted_keys=getattr(self, "_sorted_char_keys", None),
        )

    def resolve_equipment_name(
        self,
        item_name: str = "",
        *,
        raw_label_or_text: Optional[str] = None,
    ) -> str:
        """将任意装备缩写 (如 lhx)、OCR 识别词、特权/Max增强件解析为本体标准装备中文名"""
        target = raw_label_or_text if raw_label_or_text is not None else item_name
        resolved = self._cached_resolve(
            "_resolve_cache_equip",
            target,
            self.manifest.equipment,
            self._alias_to_equip_name,
            sorted_keys=getattr(self, "_sorted_equip_keys", None),
        )
        return normalize_equipment_variant_name(resolved, self.manifest.equipment)

    def resolve_alias(
        self,
        name: str,
        *,
        kind: str = "auto",
    ) -> str:
        """统一别名归一入口：支持 character / equipment / env / strategy / auto。"""
        clean = str(name or "").strip()
        if not clean:
            return ""
        k = str(kind or "auto").strip().lower()
        if k in ("char", "character", "role"):
            return self.resolve_character_name(clean)
        if k in ("equip", "equipment", "item"):
            return self.resolve_equipment_name(clean)
        if k in ("env", "environment", "strategy", "card"):
            expected_type = (
                "ENVIRONMENT"
                if k in ("env", "environment")
                else ("STRATEGY" if k == "strategy" else None)
            )
            card = self.manifest.strategy_cards.get(clean)
            if card is not None and (expected_type is None or card.card_type == expected_type):
                return card.name
            for card_cfg in self.manifest.strategy_cards.values():
                if expected_type is not None and card_cfg.card_type != expected_type:
                    continue
                if card_cfg.card_id == clean or card_cfg.name == clean:
                    return card_cfg.name
            return clean

        # auto 模式：优先精确命中，再逐类尝试别名归并
        if clean in self.manifest.characters or clean in self.manifest.equipment:
            return clean
        char_resolved = self.resolve_character_name(clean)
        if char_resolved in self.manifest.characters or (
            char_resolved and char_resolved != clean
        ):
            return char_resolved
        eq_resolved = self.resolve_equipment_name(clean)
        if eq_resolved in self.manifest.equipment or (
            eq_resolved and eq_resolved != clean
        ):
            return eq_resolved
        for card_cfg in self.manifest.strategy_cards.values():
            if card_cfg.card_id == clean or card_cfg.name == clean:
                return card_cfg.name
        return clean

    def get_character(self, name_or_id: str) -> Optional[CharacterConfig]:
        std_name = self.resolve_character_name(name_or_id)
        return self.manifest.characters.get(std_name)

    def get_equipment(self, name_or_id: str) -> Optional[EquipmentConfig]:
        std_name = self.resolve_equipment_name(name_or_id)
        return self.manifest.equipment.get(std_name)

    def get_bond(self, bond_name: str) -> Optional[BondConfig]:
        return self.manifest.bonds.get(bond_name.strip())

    def get_strategy_card(self, card_name: str) -> Optional[StrategyCardConfig]:
        clean = card_name.strip()
        if clean in self.manifest.strategy_cards:
            return self.manifest.strategy_cards[clean]
        for name, cfg in self.manifest.strategy_cards.items():
            if name in clean or clean in name:
                return cfg
        return None

    def get_synthesis_product(self, item_a: str, item_b: str) -> Optional[str]:
        na = self.resolve_equipment_name(item_a)
        nb = self.resolve_equipment_name(item_b)
        if not na or not nb:
            return None
        pair = (na, nb) if na <= nb else (nb, na)
        return self._recipe_lookup.get(pair)

    def is_basic_equipment(self, item_name: str) -> bool:
        eq = self.get_equipment(item_name)
        return eq is not None and eq.category in (EquipmentCategory.BASIC, EquipmentCategory.DIAMOND)

    def is_advanced_equipment(self, item_name: str) -> bool:
        eq = self.get_equipment(item_name)
        return eq is not None and eq.category in (EquipmentCategory.ADVANCED, EquipmentCategory.EMBLEM)

    def is_functional_item(self, item_name: str) -> bool:
        eq = self.get_equipment(item_name)
        return eq is not None and eq.category == EquipmentCategory.FUNCTIONAL

    def is_emblem(self, item_name: str) -> bool:
        eq = self.get_equipment(item_name)
        return eq is not None and eq.category == EquipmentCategory.EMBLEM

    def get_emblem_bond(self, item_name: str) -> Optional[str]:
        eq = self.get_equipment(item_name)
        return eq.granted_bond if (eq and eq.category == EquipmentCategory.EMBLEM) else None

    @property
    def characters(self) -> Dict[str, CharacterConfig]:
        return self.manifest.characters

    @property
    def bonds(self) -> Dict[str, BondConfig]:
        return self.manifest.bonds

    @property
    def equipment(self) -> Dict[str, EquipmentConfig]:
        return self.manifest.equipment

    @property
    def strategy_cards(self) -> Dict[str, StrategyCardConfig]:
        return self.manifest.strategy_cards

    @property
    def hyperparams(self) -> PolicyHyperParams:
        return self.manifest.hyperparams

    @property
    def environment_matcher(self) -> Any:
        if self._env_matcher is None:
            from core.season.environment_matcher import EnvironmentMatcher

            season_data_dir = (
                (self.season_dir / "data")
                if (self.season_dir and (self.season_dir / "data").exists())
                else self.legacy_data_dir
            )
            self._env_matcher = EnvironmentMatcher(
                season_data_dir=season_data_dir,
                legacy_data_dir=self.legacy_data_dir,
            )
        return self._env_matcher

    @property
    def strategy_matcher(self) -> Any:
        if self._strat_matcher is None:
            from core.season.strategy_matcher import StrategyMatcher

            season_data_dir = (
                (self.season_dir / "data")
                if (self.season_dir and (self.season_dir / "data").exists())
                else self.legacy_data_dir
            )
            self._strat_matcher = StrategyMatcher(
                season_data_dir=season_data_dir,
                legacy_data_dir=self.legacy_data_dir,
            )
        return self._strat_matcher

    def match_environment(
        self, raw_text: str, tokens: Optional[List[Dict[str, Any]]] = None
    ) -> Tuple[Optional[Dict[str, Any]], float]:
        return self.environment_matcher.match(raw_text, tokens=tokens)

    def match_strategy(
        self, raw_text: str, tokens: Optional[List[Dict[str, Any]]] = None
    ) -> Tuple[Optional[Dict[str, Any]], float]:
        return self.strategy_matcher.match(raw_text, tokens=tokens)

    # -----------------------------------------------------------------
    # Season Rules, UI Keywords & Dynamic Synergy Dataset Helpers
    # -----------------------------------------------------------------

    def get_hero_root_mapping(self) -> Dict[str, str]:
        """获取跨形态/变体角色 -> 规范根英雄名映射"""
        return {
            str(k).strip(): str(v).strip()
            for k, v in self.manifest.rules.hero_root_mapping.items()
            if str(k).strip() and str(v).strip()
        }

    def get_same_hero_equiv_groups(self) -> Tuple[frozenset[str], ...]:
        """获取场上互斥的同名/跨形态英雄等价集合元组"""
        groups: List[frozenset[str]] = []
        for grp in self.manifest.rules.same_hero_equiv_groups:
            cleaned = frozenset(str(x).strip() for x in grp if str(x).strip())
            if cleaned:
                groups.append(cleaned)
        return tuple(groups)

    def get_twin_unit_groups(self) -> Tuple[Tuple[str, ...], ...]:
        """获取双生同体角色组元组（同组多实体在场共占 1 人口）"""
        groups: List[Tuple[str, ...]] = []
        for grp in self.manifest.rules.twin_unit_groups:
            cleaned = tuple(str(x).strip() for x in grp if str(x).strip())
            if cleaned:
                groups.append(cleaned)
        return tuple(groups)

    def get_ranger_excluded_roles(self) -> Tuple[str, ...]:
        """获取巡海游侠赋能排除角色名单"""
        return tuple(
            dict.fromkeys(
                str(r).strip() for r in self.manifest.rules.ranger_excluded_roles if str(r).strip()
            )
        )

    def get_dreamweave_default_roles(self) -> Tuple[str, ...]:
        """获取梦境交织多选默认基础角色名单"""
        return tuple(
            dict.fromkeys(
                str(r).strip() for r in self.manifest.rules.dreamweave_default_roles if str(r).strip()
            )
        )

    def get_role_traits(self) -> Dict[str, Dict[str, Any]]:
        """获取特殊机制角色元数据定义字典"""
        out: Dict[str, Dict[str, Any]] = {}
        for role_name, cfg in (self.manifest.rules.role_traits or {}).items():
            if hasattr(cfg, "model_dump"):
                out[str(role_name)] = cfg.model_dump()
            elif isinstance(cfg, dict):
                out[str(role_name)] = dict(cfg)
        return out

    def get_ui_keywords(self, section: Optional[str] = None) -> Dict[str, Any]:
        """获取 data/ui_keywords.yaml 分组文案词典"""
        return self._repo.get_ui_keywords(section=section)

    def get_candidate_main_bonds(self) -> Tuple[str, ...]:
        """获取候选主羁绊池"""
        return tuple(
            str(b).strip()
            for b in self.manifest.rules.candidate_main_bonds
            if str(b).strip()
        )

    def get_high_cost_support_roles(self) -> Tuple[str, ...]:
        """获取用户显式指定的高费辅助角色名单（去重保序）"""
        roles: List[str] = []
        seen: set[str] = set()
        for r in self.manifest.rules.high_cost_support_roles:
            clean = str(r).strip()
            if clean and clean not in seen:
                seen.add(clean)
                roles.append(clean)
        return tuple(roles)

    def get_bond_special_interactions(self) -> Dict[str, Dict[str, Any]]:
        """获取羁绊特殊交互模式配置表（深拷贝字典）"""
        out: Dict[str, Dict[str, Any]] = {}
        for bond_name, cfg in (self.manifest.rules.bond_special_interactions or {}).items():
            if hasattr(cfg, "model_dump"):
                out[str(bond_name)] = cfg.model_dump()
            elif isinstance(cfg, dict):
                out[str(bond_name)] = dict(cfg)
        return out

    def get_bond_special_interaction(self, bond_name: str) -> Optional[Dict[str, Any]]:
        """获取指定羁绊的特殊交互配置；未配置时返回 None"""
        clean = str(bond_name or "").strip()
        if not clean:
            return None
        cfg = (self.manifest.rules.bond_special_interactions or {}).get(clean)
        if cfg is None:
            return None
        if hasattr(cfg, "model_dump"):
            return cfg.model_dump()
        return dict(cfg) if isinstance(cfg, dict) else None

    def get_static_synergy_dataset(
        self,
    ) -> Tuple[Dict[str, StaticSynergyDefinition], Dict[str, StaticChampionData]]:
        """基于已加载的 manifest.bonds 与 manifest.characters 动态构建 Tier-1 静态底表"""
        return build_static_synergy_dataset(self.manifest)


def get_season_manager() -> SeasonAssetManager:
    """获取全局单例 SeasonAssetManager"""
    global _GLOBAL_SEASON_MGR
    if _GLOBAL_SEASON_MGR is None:
        _GLOBAL_SEASON_MGR = SeasonAssetManager()
    return _GLOBAL_SEASON_MGR


def resolve_alias(
    name: str,
    *,
    kind: str = "auto",
    season_mgr: Optional[SeasonAssetManager] = None,
) -> str:
    """全局唯一别名归一函数（委托至 SeasonAssetManager.resolve_alias）。"""
    clean = str(name or "").strip()
    if not clean:
        return ""
    mgr = season_mgr if season_mgr is not None else get_season_manager()
    return mgr.resolve_alias(clean, kind=kind)


__all__ = [
    "SeasonAssetManager",
    "get_season_manager",
    "resolve_alias",
    "normalize_equipment_variant_name",
]
