"""api/season_service.py - 赛季静态资产与策略权重服务"""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import threading
from typing import Any, Dict, List, Optional, Tuple

from api.event_bus import EventBus
from api.schemas import SeasonBond, SeasonCatalog, SeasonCharacter, WeightItem
from core.season.config_write_service import get_config_write_service
from core.settings import GLOBAL_SETTINGS

_WEIGHT_FILES = {
    "environment": "investment_environment_weights.json",
    "strategy": "investment_strategy_weights.json",
}

class SeasonDataService:
    """加载与持久化当前激活赛季的角色、羁绊、高费留牌与投资权重数据"""
    def __init__(self, project_root: Optional[Path] = None, event_bus: Optional[EventBus] = None) -> None:
        self.project_root = (project_root or Path(__file__).resolve().parent.parent).resolve()
        self.data_dir = self.project_root / "data"
        self.seasons_dir = self.project_root / "assets" / "seasons"
        self._event_bus, self._lock = event_bus, threading.RLock()
        self._writer = get_config_write_service(self.data_dir)
    def _read_json(self, path: Path, default: Any) -> Any:
        if not path.exists():
            return default
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return default
    def _write_json_atomic(self, path: Path, payload: Any) -> None:
        self._writer.write_json(path, payload)
    def _publish(self, topic: str, payload: Any) -> None:
        if self._event_bus is not None:
            self._event_bus.publish(topic, payload)
    def _resolve_active_season(self) -> Tuple[str, str, str]:
        """解析当前激活赛季元数据 (season_id, season_name, version)"""
        season_id = "season_2"
        active_yaml = self.seasons_dir / "active_season.yaml"
        if active_yaml.exists():
            try:
                for line in active_yaml.read_text(encoding="utf-8").splitlines():
                    clean = line.strip()
                    if clean.startswith("active_season:") or clean.startswith("season_id:"):
                        val = clean.split(":", 1)[1].strip().strip('"').strip("'")
                        if val:
                            season_id = val
                            break
            except Exception:
                pass
        manifest = self._read_json(self.seasons_dir / season_id / "manifest.json", {})
        return season_id, str(manifest.get("season_name") or "S2_入画奇航"), str(manifest.get("version") or "4.7")
    def load_characters(self) -> List[SeasonCharacter]:
        raw = self._read_json(self.data_dir / "characters.json", [])
        result: List[SeasonCharacter] = []
        if not isinstance(raw, list):
            return result
        for row in raw:
            if not isinstance(row, dict) or row.get("status", "active") != "active":
                continue
            name = str(row.get("name") or "").strip()
            if not name:
                continue
            costs_raw = row.get("costs")
            costs = ([int(x) for x in costs_raw if isinstance(x, (int, float))] if isinstance(costs_raw, list) and costs_raw
                     else [int(row.get("cost") or 1)])
            sb = row.get("single_bond")
            result.append(SeasonCharacter(
                id=str(row.get("id") or name), name=name,
                cost=int(row.get("cost") or (costs[0] if costs else 1)), costs=costs,
                position=str(row.get("position") or ""),
                multi_bonds=[str(b.get("name")).strip() for b in (row.get("multi_bonds") or [])
                             if isinstance(b, dict) and b.get("name")],
                single_bond=str(sb.get("name")).strip() if isinstance(sb, dict) and sb.get("name") else None,
                recommended_items=[str(i) for i in (row.get("recommended_items") or [])],
                tags=[str(t) for t in (row.get("tags") or [])],
            ))
        return result
    def load_bonds(self) -> List[SeasonBond]:
        raw_bonds = self._read_json(self.data_dir / "bonds.json", [])
        raw_tiers = self._read_json(self.data_dir / "bond_tiers.json", {})
        tier_map: Dict[str, List[int]] = {}
        if isinstance(raw_tiers, dict) and isinstance(raw_tiers.get("tiers"), dict):
            for k, v in raw_tiers["tiers"].items():
                if isinstance(v, list):
                    tier_map[str(k)] = [int(x) for x in v if isinstance(x, (int, float))]
        iterable = raw_bonds if isinstance(raw_bonds, list) else list(raw_bonds.values()) if isinstance(raw_bonds, dict) else []
        items: List[SeasonBond] = []
        for row in iterable:
            if not isinstance(row, dict):
                continue
            bid, name = str(row.get("id") or "").strip(), str(row.get("name") or "").strip()
            if not name:
                continue
            thresholds = tier_map.get(bid)
            if not thresholds:
                raw_bps = row.get("breakpoints")
                thresholds = [int(x) for x in raw_bps if isinstance(x, (int, float))] if isinstance(raw_bps, list) else []
            raw_type = str(row.get("type") or "").strip()
            is_single = (("单人" in raw_type) or raw_type.lower() in ("single", "sole")) if raw_type else bid.startswith("S")
            items.append(SeasonBond(id=bid or name, name=name, thresholds=thresholds, is_single=is_single))
        return items
    def load_weights(self, kind: str) -> List[WeightItem]:
        raw = self._read_json(self.data_dir / _WEIGHT_FILES.get(kind, _WEIGHT_FILES["strategy"]), {})
        by_title = raw.get("by_title") if isinstance(raw, dict) else {}
        if not isinstance(by_title, dict):
            return []
        items = [WeightItem(
            title=str(title), tier=str(info.get("tier") or "T2"), weight=float(info.get("weight", 50.0)),
            rarity=str(info.get("rarity") or ""), category=str(info.get("category") or ""),
            description=str(info.get("description") or ""),
        ) for title, info in by_title.items() if isinstance(info, dict)]
        items.sort(key=lambda x: (-x.weight, x.title))
        return items
    def update_weights(self, kind: str, updates: Dict[str, float]) -> List[WeightItem]:
        """更新投资环境或策略权重并原子写回对应 JSON 文件"""
        filename = _WEIGHT_FILES.get(kind, _WEIGHT_FILES["strategy"])
        path = self.data_dir / filename
        with self._lock:
            raw = self._read_json(path, {})
            if not isinstance(raw, dict):
                raise ValueError(f"权重文件格式异常: {filename}")
            by_title = raw.get("by_title")
            if not isinstance(by_title, dict):
                by_title = raw["by_title"] = {}
            changed: Dict[str, float] = {}
            for title, val in updates.items():
                clamped = round(max(0.0, min(100.0, float(val))), 1)
                if title in by_title and isinstance(by_title[title], dict):
                    by_title[title]["weight"] = clamped
                    changed[title] = clamped
            if isinstance(raw.get("environments"), list):
                for entry in raw["environments"]:
                    if isinstance(entry, dict) and entry.get("title") in changed:
                        entry["weight"] = changed[entry["title"]]
            if changed:
                self._write_json_atomic(path, raw)
                self._publish("strategy.updated", {"kind": kind, "updates": changed})
            return self.load_weights(kind)
    def get_wishlist(self) -> List[str]:
        """读取当前高费留牌名单（同步自 user_account_profile.json / GLOBAL_SETTINGS.bench）"""
        profile = self._read_json(self.data_dir / "user_account_profile.json", {})
        if isinstance(profile, dict) and isinstance(profile.get("high_cost_support_roles"), list):
            return [str(x).strip() for x in profile["high_cost_support_roles"] if str(x).strip()]
        return [str(x) for x in getattr(GLOBAL_SETTINGS.bench, "high_cost_support_roles", ()) if str(x).strip()]
    def update_wishlist(self, heroes: List[str]) -> List[str]:
        """保存高费留牌名单并热更新至 GLOBAL_SETTINGS.bench"""
        clean = list(dict.fromkeys(str(h).strip() for h in heroes if str(h).strip()))
        with self._lock:
            profile = self._read_json(self.data_dir / "user_account_profile.json", {})
            if not isinstance(profile, dict):
                profile = {}
            profile["high_cost_support_roles"] = clean
            self._write_json_atomic(self.data_dir / "user_account_profile.json", profile)
            try:
                GLOBAL_SETTINGS.bench = replace(GLOBAL_SETTINGS.bench, high_cost_support_roles=tuple(clean))
            except Exception:
                pass
            self._publish("strategy.updated", {"kind": "wishlist", "heroes": clean})
            return clean
    def get_aliases(self) -> Dict[str, str]:
        """读取角色与装备简称映射 (data/character_alias.json)"""
        raw = self._read_json(self.data_dir / "character_alias.json", {})
        return {str(k): str(v) for k, v in raw.items()} if isinstance(raw, dict) else {}
    def upsert_alias(self, alias: str, target: str) -> Dict[str, str]:
        """新增或修改一条简称映射并原子写回"""
        k, v = str(alias or "").strip(), str(target or "").strip()
        if not k or not v:
            raise ValueError("简称和目标名称均不能为空")
        with self._lock:
            data = dict(self._writer.upsert_aliases({k: v})["aliases"])
            self._publish("strategy.updated", {"kind": "aliases", "count": len(data)})
            return data
    def delete_alias(self, alias: str) -> Dict[str, str]:
        """删除一条简称映射"""
        k = str(alias or "").strip()
        with self._lock:
            data = self.get_aliases()
            if k in data:
                data = dict(self._writer.upsert_aliases({}, remove=[k])["aliases"])
                self._publish("strategy.updated", {"kind": "aliases", "count": len(data)})
            return data
    def get_catalog(self) -> SeasonCatalog:
        """汇总当前激活赛季完整数据，供前端初始化一次性拉取"""
        season_id, season_name, version = self._resolve_active_season()
        characters = self.load_characters()
        high_cost = [c for c in characters if max(c.costs or [c.cost]) >= 4]
        high_cost.sort(key=lambda c: (-max(c.costs or [c.cost]), c.name))
        return SeasonCatalog(
            season_id=season_id, season_name=season_name, version=version, characters=characters,
            bonds=self.load_bonds(), high_cost_characters=high_cost, wishlist=self.get_wishlist(),
            environments=self.load_weights("environment"), strategies=self.load_weights("strategy"),
        )