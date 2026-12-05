"""core/season/manager.py - 赛季数据与图库资产统一加载门面 (基于 data/ SSOT 与 DataRepository)"""
from __future__ import annotations
import logging, threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from core.infra.config import get_data_dir
from core.season._manager import (build_ocr_lexicon, build_static_synergy_dataset, cached_resolve, load_aliases, load_bonds, load_characters, load_equipment, load_strategies, normalize_equipment_variant_name)
from core.season.dynamic_schema import StaticChampionData, StaticSynergyDefinition
from core.season.repository import DataRepository, get_data_repository
from core.season.schema import (BondConfig, CharacterConfig, EquipmentCategory, EquipmentConfig, PolicyHyperParams, SeasonManifest, SeasonRulesConfig, StrategyCardConfig)
logger = logging.getLogger("SeasonAssetManager")
_GLOBAL_SEASON_MGR: Optional["SeasonAssetManager"] = None
_MANAGER_LOCK = threading.RLock()
_MANAGED_DATA_FILES: Tuple[str, ...] = (
    "manifest.json", "characters.json", "character_alias.json", "character_equipment.json", "bonds.json",
    "bond_tiers.json", "equipment.json", "sr_wiki_investment_strategies.json",
    "investment_strategy_weights.json", "investment_environment_weights.json", "season_rules.yaml")
def _dump_map(src: Any) -> Dict[str, Dict[str, Any]]:
    """把 Pydantic 模型/字典混合映射统一导出为纯字典（深拷贝）。"""
    out: Dict[str, Dict[str, Any]] = {}
    for key, cfg in (src or {}).items():
        if hasattr(cfg, "model_dump"): out[str(key)] = cfg.model_dump()
        elif isinstance(cfg, dict): out[str(key)] = dict(cfg)
    return out
def _dedup_str(values: Any) -> Tuple[str, ...]:
    return tuple(dict.fromkeys(str(r).strip() for r in values if str(r).strip()))
class SeasonAssetManager:
    """全局单例/依赖注入的赛季资产中枢：以 data/ 为唯一真源 (SSOT)，通过 DataRepository 缓存加载。"""
    _RESOLVE_CACHE_MAX = 4096
    def __init__(self, season_dir: Optional[Path] = None, legacy_data_dir: Optional[Path] = None) -> None:
        self.workspace_root = Path(__file__).resolve().parent.parent.parent; self.seasons_root = self.workspace_root / "assets" / "seasons"; self.legacy_data_dir = Path(legacy_data_dir) if legacy_data_dir is not None else Path(get_data_dir()); self._repo: DataRepository = get_data_repository(self.legacy_data_dir)
        self._explicit_season_dir = season_dir is not None; self.season_dir = Path(season_dir) if season_dir is not None else self._detect_active_season_dir(); self.manifest = SeasonManifest(season_id="season_2", season_name="S2_入画奇航"); self._alias_to_char_name: Dict[str, str] = {}; self._alias_to_equip_name: Dict[str, str] = {}
        self._recipe_lookup: Dict[Tuple[str, str], str] = {}; self._ocr_lexicon: Dict[str, str] = {}; self._env_matcher: Optional[Any] = None; self._strat_matcher: Optional[Any] = None; self._sorted_char_keys: List[str] = []; self._sorted_equip_keys: List[str] = []; self.load()
    def _detect_active_season_dir(self) -> Optional[Path]:
        if self.seasons_root.exists():
            content = get_data_repository(self.seasons_root).get_yaml("active_season.yaml", default={})
            if isinstance(content, dict) and content.get("active_season"):
                season_folder = self.seasons_root / str(content["active_season"]).strip()
                if season_folder.exists(): return season_folder
            for cand in sorted(self.seasons_root.iterdir()):
                if cand.is_dir() and (cand / "manifest.json").exists(): return cand
        return None
    def _resolve_data_file(self, filename: str) -> Path:
        if self._explicit_season_dir and self.season_dir: explicit_candidate = self.season_dir / "data" / filename; return explicit_candidate if explicit_candidate.exists() else self.legacy_data_dir / filename
        primary = self.legacy_data_dir / filename
        if primary.exists(): return primary
        if self.season_dir:
            fallback = self.season_dir / "data" / filename
            if fallback.exists(): return fallback
        return primary
    def _read_json(self, path: Path, default: Any = None) -> Any: return get_data_repository(path.parent).get_json(path.name, default=default) if path.exists() else default
    def _read_yaml(self, path: Path, default: Any = None) -> Any: return get_data_repository(path.parent).get_yaml(path.name, default=default) if path.exists() else default
    def _invalidate_managed_files(self) -> None:
        """仅失效本管理器自身托管的赛季文件，不清空无关配置缓存。"""
        for rel_name in _MANAGED_DATA_FILES:
            try: self._repo.invalidate(rel_name)
            except Exception: continue
    def load(self) -> None:
        """加载赛季 JSON/YAML 数据并构建双向快速索引与多源合成配方表（原子加载）"""
        with _MANAGER_LOCK:
            try: self._invalidate_managed_files(); self._load_staged()
            except Exception as exc: logger.error(f"SeasonAssetManager 加载流程异常，已保留旧数据: {exc}", exc_info=True)
            finally: self._clear_resolve_caches()
    @staticmethod
    def _seg(failed: set[str], name: str, fn: Any, rollback: Any = None) -> None:
        try: fn()
        except Exception as exc:
            failed.add(name)
            if rollback is not None: rollback()
            logger.error(f"加载 {name} 数据段失败，跳过该段并保留旧数据: {exc}")
    def _load_staged(self) -> None:
        base = self.manifest
        staging = SeasonManifest(season_id=base.season_id, season_name=base.season_name, version=base.version, data_ssot=base.data_ssot, base_resolution=base.base_resolution, hyperparams=base.hyperparams)
        chars: Dict[str, CharacterConfig] = {}; bonds: Dict[str, BondConfig] = {}; equips: Dict[str, EquipmentConfig] = {}; cards: Dict[str, StrategyCardConfig] = {}
        rules = SeasonRulesConfig(); recipes: Dict[Tuple[str, str], str] = {}; alias_c: Dict[str, str] = {}; alias_e: Dict[str, str] = {}; lexicon: Dict[str, str] = {}; failed: set[str] = set(); manifest_ok = True
        mfile = ((self.season_dir / "manifest.json") if (self.season_dir and (self.season_dir / "manifest.json").exists()) else (self.legacy_data_dir / "manifest.json"))
        raw_manifest = self._read_json(mfile)
        if isinstance(raw_manifest, dict):
            try:
                staging.season_id = raw_manifest.get("season_id", staging.season_id); staging.season_name = raw_manifest.get("season_name", staging.season_name); staging.version = raw_manifest.get("version", staging.version)
                if "data_ssot" in raw_manifest: staging.data_ssot = raw_manifest.get("data_ssot")
                if "base_resolution" in raw_manifest: staging.base_resolution = tuple(raw_manifest["base_resolution"])
                if "hyperparams" in raw_manifest: staging.hyperparams = PolicyHyperParams(**raw_manifest["hyperparams"])
            except Exception as exc: manifest_ok = False; logger.error(f"解析 manifest.json 失败，保留旧元数据: {exc}")
        self._seg(failed, "aliases", lambda: load_aliases(self._read_json(self._resolve_data_file("character_alias.json")), char_alias=alias_c), alias_c.clear)
        alias_c_snap = dict(alias_c)
        def _load_chars() -> None:
            ce_path = self._resolve_data_file("character_equipment.json")
            load_characters(self._read_json(self._resolve_data_file("characters.json")), self._read_json(ce_path, default={}) if ce_path.exists() else {}, characters=chars, char_alias=alias_c)
        self._seg(failed, "characters", _load_chars, lambda: (chars.clear(), alias_c.clear(), alias_c.update(alias_c_snap)))
        self._seg(failed, "bonds", lambda: load_bonds(self._read_json(self._resolve_data_file("bonds.json"), default=[]), self._read_json(self._resolve_data_file("bond_tiers.json"), default={}), bonds=bonds), bonds.clear)
        alias_e_snap = dict(alias_e); recipe_snap = dict(recipes)
        def _load_eq() -> None:
            load_equipment(self._read_json(self._resolve_data_file("equipment.json"), default=[]), equipment=equips, equip_alias=alias_e, recipe_lookup=recipes)
            for al_k, al_v in alias_c.items():
                if al_v in equips and al_v not in chars: alias_e.setdefault(al_k, al_v)
        def _rollback_eq() -> None: equips.clear(); alias_e.clear(); alias_e.update(alias_e_snap); recipes.clear(); recipes.update(recipe_snap)
        self._seg(failed, "equipment", _load_eq, _rollback_eq)
        self._seg(failed, "strategies", lambda: load_strategies(
            self._read_json(self._resolve_data_file("sr_wiki_investment_strategies.json"), default=[]),
            self._read_json(self._resolve_data_file("investment_environment_weights.json"), default={}),
            strategy_cards=cards), cards.clear)
        def _load_rules() -> None:
            nonlocal rules; rules_path = self._resolve_data_file("season_rules.yaml")
            if rules_path.exists():
                raw_rules = self._read_yaml(rules_path, default={})
                if isinstance(raw_rules, dict): rules = SeasonRulesConfig(**raw_rules)
        self._seg(failed, "rules", _load_rules); lexicon_manifest = SeasonManifest(season_id=staging.season_id, season_name=staging.season_name); lexicon_manifest.characters = base.characters if "characters" in failed else chars; lexicon_manifest.bonds = base.bonds if "bonds" in failed else bonds
        lexicon_manifest.equipment = base.equipment if "equipment" in failed else equips; lexicon_manifest.strategy_cards = base.strategy_cards if "strategies" in failed else cards; self._seg(failed, "lexicon", lambda: build_ocr_lexicon(lexicon_manifest, lexicon), lexicon.clear)
        new_manifest = SeasonManifest(
            season_id=staging.season_id if manifest_ok else base.season_id,
            season_name=staging.season_name if manifest_ok else base.season_name,
            version=staging.version if manifest_ok else base.version,
            data_ssot=staging.data_ssot if manifest_ok else base.data_ssot,
            base_resolution=staging.base_resolution if manifest_ok else base.base_resolution,
            hyperparams=staging.hyperparams if manifest_ok else base.hyperparams,
            characters=dict(base.characters) if "characters" in failed else dict(chars),
            bonds=dict(base.bonds) if "bonds" in failed else dict(bonds),
            equipment=dict(base.equipment) if "equipment" in failed else dict(equips),
            strategy_cards=dict(base.strategy_cards) if "strategies" in failed else dict(cards),
            rules=base.rules if "rules" in failed else rules,
        )
        sorted_chars = sorted([k for k in new_manifest.characters if len(k) >= 2], key=len, reverse=True)
        sorted_equips = sorted([k for k in new_manifest.equipment if len(k) >= 2], key=len, reverse=True)
        if "aliases" not in failed and "characters" not in failed: self._alias_to_char_name = dict(alias_c)
        if "equipment" not in failed: self._alias_to_equip_name = dict(alias_e); self._recipe_lookup = dict(recipes)
        if "lexicon" not in failed: self._ocr_lexicon = dict(lexicon)
        self._sorted_char_keys = sorted_chars; self._sorted_equip_keys = sorted_equips
        self.manifest = new_manifest; self._clear_resolve_caches()
        for matcher in (self._env_matcher, self._strat_matcher):
            if matcher is not None:
                try: matcher.reload()
                except Exception as exc: logger.error(f"重新加载共享匹配器失败: {exc}")
        logger.info(f"SeasonAssetManager 加载完成: 赛季={new_manifest.season_id}, 角色数={len(new_manifest.characters)}, " f"装备数={len(new_manifest.equipment)}, 合成配方数={len(self._recipe_lookup)}, 羁绊数={len(new_manifest.bonds)}")
    def _cached_resolve(self, cache_attr: str, raw: str, canonical_map: Dict[str, Any], alias_map: Dict[str, str], sorted_keys: Optional[List[str]] = None) -> str:
        return cached_resolve(self, cache_attr, raw, canonical_map, alias_map, sorted_keys=sorted_keys, max_size=self._RESOLVE_CACHE_MAX)
    def _clear_resolve_caches(self) -> None:
        for attr in ("_resolve_cache_char", "_resolve_cache_equip"):
            setattr(self, attr, {})
    def resolve_character_name(self, role_name: str = "", *, raw_label_or_text: Optional[str] = None) -> str:
        """将拼音缩写/英文名/OCR 近似词解析为标准角色中文名"""
        target = raw_label_or_text if raw_label_or_text is not None else role_name
        return self._cached_resolve("_resolve_cache_char", target, self.manifest.characters, self._alias_to_char_name, sorted_keys=getattr(self, "_sorted_char_keys", None))
    def resolve_equipment_name(self, item_name: str = "", *, raw_label_or_text: Optional[str] = None) -> str:
        """将装备缩写/OCR 词/特权增强件解析为本体标准装备中文名"""
        target = raw_label_or_text if raw_label_or_text is not None else item_name
        resolved = self._cached_resolve("_resolve_cache_equip", target, self.manifest.equipment, self._alias_to_equip_name, sorted_keys=getattr(self, "_sorted_equip_keys", None))
        return normalize_equipment_variant_name(resolved, self.manifest.equipment)
    def _find_card(self, clean: str, expected_type: Optional[str]) -> Optional[str]:
        card = self.manifest.strategy_cards.get(clean)
        if card is not None and (expected_type is None or card.card_type == expected_type): return card.name
        for card_cfg in self.manifest.strategy_cards.values():
            if expected_type is not None and card_cfg.card_type != expected_type: continue
            if card_cfg.card_id == clean or card_cfg.name == clean: return card_cfg.name
        return None
    def resolve_alias(self, name: str, *, kind: str = "auto") -> str:
        """统一别名归一入口：支持 character / equipment / env / strategy / auto。"""
        clean = str(name or "").strip()
        if not clean: return ""
        k = str(kind or "auto").strip().lower()
        if k in ("char", "character", "role"): return self.resolve_character_name(clean)
        if k in ("equip", "equipment", "item"): return self.resolve_equipment_name(clean)
        if k in ("env", "environment", "strategy", "card"): expected_type = "ENVIRONMENT" if k in ("env", "environment") else ("STRATEGY" if k == "strategy" else None); found = self._find_card(clean, expected_type); return clean if found is None else found
        if clean in self.manifest.characters or clean in self.manifest.equipment: return clean
        char_resolved = self.resolve_character_name(clean)
        if char_resolved in self.manifest.characters or (char_resolved and char_resolved != clean): return char_resolved
        eq_resolved = self.resolve_equipment_name(clean)
        if eq_resolved in self.manifest.equipment or (eq_resolved and eq_resolved != clean): return eq_resolved
        found = self._find_card(clean, None); return clean if found is None else found
    def get_character(self, name_or_id: str) -> Optional[CharacterConfig]: return self.manifest.characters.get(self.resolve_character_name(name_or_id))
    def get_equipment(self, name_or_id: str) -> Optional[EquipmentConfig]: return self.manifest.equipment.get(self.resolve_equipment_name(name_or_id))
    def get_bond(self, bond_name: str) -> Optional[BondConfig]: return self.manifest.bonds.get(bond_name.strip())
    def get_strategy_card(self, card_name: str) -> Optional[StrategyCardConfig]:
        clean = card_name.strip()
        if clean in self.manifest.strategy_cards: return self.manifest.strategy_cards[clean]
        for name, cfg in self.manifest.strategy_cards.items():
            if name in clean or clean in name: return cfg
        return None
    def get_synthesis_product(self, item_a: str, item_b: str) -> Optional[str]:
        na, nb = self.resolve_equipment_name(item_a), self.resolve_equipment_name(item_b)
        if not na or not nb: return None
        return self._recipe_lookup.get((na, nb) if na <= nb else (nb, na))
    def _cat(self, item_name: str, cats: Tuple[EquipmentCategory, ...]) -> bool: eq = self.get_equipment(item_name); return eq is not None and eq.category in cats
    def is_basic_equipment(self, item_name: str) -> bool: return self._cat(item_name, (EquipmentCategory.BASIC, EquipmentCategory.DIAMOND))
    def is_advanced_equipment(self, item_name: str) -> bool: return self._cat(item_name, (EquipmentCategory.ADVANCED, EquipmentCategory.EMBLEM))
    def is_functional_item(self, item_name: str) -> bool: return self._cat(item_name, (EquipmentCategory.FUNCTIONAL,))
    def is_emblem(self, item_name: str) -> bool: return self._cat(item_name, (EquipmentCategory.EMBLEM,))
    def get_emblem_bond(self, item_name: str) -> Optional[str]: eq = self.get_equipment(item_name); return eq.granted_bond if (eq and eq.category == EquipmentCategory.EMBLEM) else None
    def _shared_data_dir(self) -> Path: return (self.season_dir / "data") if (self.season_dir and (self.season_dir / "data").exists()) else self.legacy_data_dir
    @property
    def environment_matcher(self) -> Any:
        if self._env_matcher is None:
            from core.season.environment_matcher import EnvironmentMatcher
            self._env_matcher = EnvironmentMatcher(season_data_dir=self._shared_data_dir(), legacy_data_dir=self.legacy_data_dir)
        return self._env_matcher
    @property
    def strategy_matcher(self) -> Any:
        if self._strat_matcher is None:
            from core.season.strategy_matcher import StrategyMatcher
            self._strat_matcher = StrategyMatcher(season_data_dir=self._shared_data_dir(), legacy_data_dir=self.legacy_data_dir)
        return self._strat_matcher
    def match_environment(self, raw_text: str, tokens: Optional[List[Dict[str, Any]]] = None) -> Tuple[Optional[Dict[str, Any]], float]: return self.environment_matcher.match(raw_text, tokens=tokens)
    def match_strategy(self, raw_text: str, tokens: Optional[List[Dict[str, Any]]] = None) -> Tuple[Optional[Dict[str, Any]], float]: return self.strategy_matcher.match(raw_text, tokens=tokens)
    def get_hero_root_mapping(self) -> Dict[str, str]:
        """跨形态/变体角色 -> 规范根英雄名映射"""
        return {str(k).strip(): str(v).strip() for k, v in self.manifest.rules.hero_root_mapping.items() if str(k).strip() and str(v).strip()}
    def get_same_hero_equiv_groups(self) -> Tuple[frozenset[str], ...]:
        """场上互斥的同名/跨形态英雄等价集合元组"""
        return tuple(g for g in (frozenset(str(x).strip() for x in grp if str(x).strip()) for grp in self.manifest.rules.same_hero_equiv_groups) if g)
    def get_twin_unit_groups(self) -> Tuple[Tuple[str, ...], ...]:
        """双生同体角色组元组（同组多实体在场共占 1 人口）"""
        return tuple(g for g in (tuple(str(x).strip() for x in grp if str(x).strip()) for grp in self.manifest.rules.twin_unit_groups) if g)
    def get_ranger_excluded_roles(self) -> Tuple[str, ...]: return _dedup_str(self.manifest.rules.ranger_excluded_roles)
    def get_dreamweave_default_roles(self) -> Tuple[str, ...]: return _dedup_str(self.manifest.rules.dreamweave_default_roles)
    def get_role_traits(self) -> Dict[str, Dict[str, Any]]: return _dump_map(self.manifest.rules.role_traits)
    def get_ui_keywords(self, section: Optional[str] = None) -> Dict[str, Any]: return self._repo.get_ui_keywords(section=section)
    def get_candidate_main_bonds(self) -> Tuple[str, ...]: return tuple(str(b).strip() for b in self.manifest.rules.candidate_main_bonds if str(b).strip())
    def get_high_cost_support_roles(self) -> Tuple[str, ...]: return _dedup_str(self.manifest.rules.high_cost_support_roles)
    def get_bond_special_interactions(self) -> Dict[str, Dict[str, Any]]: return _dump_map(self.manifest.rules.bond_special_interactions)
    def get_bond_special_interaction(self, bond_name: str) -> Optional[Dict[str, Any]]:
        clean = str(bond_name or "").strip()
        if not clean: return None
        cfg = (self.manifest.rules.bond_special_interactions or {}).get(clean)
        if cfg is None: return None
        if hasattr(cfg, "model_dump"): return cfg.model_dump()
        return dict(cfg) if isinstance(cfg, dict) else None
    def get_static_synergy_dataset(self) -> Tuple[Dict[str, StaticSynergyDefinition], Dict[str, StaticChampionData]]:
        """基于已加载的 manifest.bonds 与 manifest.characters 动态构建 Tier-1 静态底表"""
        return build_static_synergy_dataset(self.manifest)
for _prop in ("characters", "bonds", "equipment", "strategy_cards", "hyperparams", "repository"):
    setattr(SeasonAssetManager, _prop, property( (lambda self, _a=("_repo" if _prop == "repository" else _prop): getattr(self, _a)) if _prop == "repository" else (lambda self, _a=_prop: getattr(self.manifest, _a))))
SeasonAssetManager.equipment_aliases = property(lambda self: self._alias_to_equip_name)
def get_season_manager() -> SeasonAssetManager:
    """获取全局单例 SeasonAssetManager（双检锁，线程安全且无重复构建）。"""
    global _GLOBAL_SEASON_MGR
    if _GLOBAL_SEASON_MGR is not None: return _GLOBAL_SEASON_MGR
    with _MANAGER_LOCK:
        if _GLOBAL_SEASON_MGR is None: _GLOBAL_SEASON_MGR = SeasonAssetManager()
        return _GLOBAL_SEASON_MGR
def resolve_alias(name: str, *, kind: str = "auto", season_mgr: Optional[SeasonAssetManager] = None) -> str:
    """全局唯一别名归一函数（委托至 SeasonAssetManager.resolve_alias）。"""
    clean = str(name or "").strip()
    if not clean: return ""
    return (season_mgr if season_mgr is not None else get_season_manager()).resolve_alias(clean, kind=kind)
__all__ = ["SeasonAssetManager", "get_season_manager", "resolve_alias", "normalize_equipment_variant_name"]
