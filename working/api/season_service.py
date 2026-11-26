# -*- coding: utf-8 -*-
"""
api/season_service.py - 赛季静态资产与策略权重服务

完全基于磁盘真实赛季数据（当前为 Season 2 入画奇航），不在代码中硬编码任何角色、羁绊或权重。
未来切换 Season 3/4 时只需更新 assets/seasons/active_season.yaml 与 data/ 目录即可自动生效。
"""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import threading
from typing import Any, Dict, List, Optional, Tuple

from api.event_bus import EventBus
from api.schemas import (
    SeasonBond,
    SeasonCatalog,
    SeasonCharacter,
    WeightItem,
)
from core.settings import GLOBAL_SETTINGS


class SeasonDataService:
    """加载与持久化当前激活赛季的角色、羁绊、高费留牌与投资权重数据"""

    def __init__(
        self,
        project_root: Optional[Path] = None,
        event_bus: Optional[EventBus] = None,
    ) -> None:
        self.project_root = (project_root or Path(__file__).resolve().parent.parent).resolve()
        self.data_dir = self.project_root / "data"
        self.seasons_dir = self.project_root / "assets" / "seasons"
        self._event_bus = event_bus
        self._lock = threading.RLock()

    def _read_json(self, path: Path, default: Any) -> Any:
        if not path.exists():
            return default
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return default

    def _write_json_atomic(self, path: Path, payload: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        tmp.replace(path)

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

        manifest_path = self.seasons_dir / season_id / "manifest.json"
        manifest = self._read_json(manifest_path, {})
        season_name = str(manifest.get("season_name") or "S2_入画奇航")
        version = str(manifest.get("version") or "4.7")
        return season_id, season_name, version

    def load_characters(self) -> List[SeasonCharacter]:
        raw = self._read_json(self.data_dir / "characters.json", [])
        result: List[SeasonCharacter] = []
        if not isinstance(raw, list):
            return result
        for row in raw:
            if not isinstance(row, dict):
                continue
            if row.get("status", "active") != "active":
                continue
            name = str(row.get("name") or "").strip()
            if not name:
                continue
            costs_raw = row.get("costs")
            if isinstance(costs_raw, list) and costs_raw:
                costs = [int(x) for x in costs_raw if isinstance(x, (int, float))]
            else:
                costs = [int(row.get("cost") or 1)]
            multi_bonds = [
                str(b.get("name")).strip()
                for b in (row.get("multi_bonds") or [])
                if isinstance(b, dict) and b.get("name")
            ]
            sb = row.get("single_bond")
            single_bond = str(sb.get("name")).strip() if isinstance(sb, dict) and sb.get("name") else None
            result.append(
                SeasonCharacter(
                    id=str(row.get("id") or name),
                    name=name,
                    cost=int(row.get("cost") or (costs[0] if costs else 1)),
                    costs=costs,
                    position=str(row.get("position") or ""),
                    multi_bonds=multi_bonds,
                    single_bond=single_bond,
                    recommended_items=[str(i) for i in (row.get("recommended_items") or [])],
                    tags=[str(t) for t in (row.get("tags") or [])],
                )
            )
        return result

    def load_bonds(self) -> List[SeasonBond]:
        raw_bonds = self._read_json(self.data_dir / "bonds.json", [])
        raw_tiers = self._read_json(self.data_dir / "bond_tiers.json", {})
        tier_map: Dict[str, List[int]] = {}
        if isinstance(raw_tiers, dict) and isinstance(raw_tiers.get("tiers"), dict):
            for k, v in raw_tiers["tiers"].items():
                if isinstance(v, list):
                    tier_map[str(k)] = [int(x) for x in v if isinstance(x, (int, float))]

        items: List[SeasonBond] = []
        iterable = raw_bonds if isinstance(raw_bonds, list) else list(raw_bonds.values()) if isinstance(raw_bonds, dict) else []
        for row in iterable:
            if not isinstance(row, dict):
                continue
            bid = str(row.get("id") or "").strip()
            name = str(row.get("name") or "").strip()
            if not name:
                continue
            thresholds = tier_map.get(bid, [])
            is_single = bid.startswith("S") or str(row.get("type", "")).lower() == "single"
            items.append(
                SeasonBond(
                    id=bid or name,
                    name=name,
                    thresholds=thresholds,
                    is_single=is_single,
                )
            )
        return items

    def load_weights(self, kind: str) -> List[WeightItem]:
        filename = (
            "investment_environment_weights.json"
            if kind == "environment"
            else "investment_strategy_weights.json"
        )
        raw = self._read_json(self.data_dir / filename, {})
        by_title = raw.get("by_title") if isinstance(raw, dict) else {}
        if not isinstance(by_title, dict):
            return []

        items: List[WeightItem] = []
        for title, info in by_title.items():
            if not isinstance(info, dict):
                continue
            items.append(
                WeightItem(
                    title=str(title),
                    tier=str(info.get("tier") or "T2"),
                    weight=float(info.get("weight", 50.0)),
                    rarity=str(info.get("rarity") or ""),
                    category=str(info.get("category") or ""),
                    description=str(info.get("description") or ""),
                )
            )
        items.sort(key=lambda x: (-x.weight, x.title))
        return items

    def update_weights(self, kind: str, updates: Dict[str, float]) -> List[WeightItem]:
        """更新投资环境或策略权重并原子写回对应 JSON 文件"""
        filename = (
            "investment_environment_weights.json"
            if kind == "environment"
            else "investment_strategy_weights.json"
        )
        path = self.data_dir / filename
        with self._lock:
            raw = self._read_json(path, {})
            if not isinstance(raw, dict):
                raise ValueError(f"权重文件格式异常: {filename}")
            by_title = raw.get("by_title")
            if not isinstance(by_title, dict):
                by_title = {}
                raw["by_title"] = by_title

            changed: Dict[str, float] = {}
            for title, val in updates.items():
                clamped = round(max(0.0, min(100.0, float(val))), 1)
                if title in by_title and isinstance(by_title[title], dict):
                    by_title[title]["weight"] = clamped
                    changed[title] = clamped

            # 若环境中同时维护 environments 列表也同步更新
            if isinstance(raw.get("environments"), list):
                for entry in raw["environments"]:
                    if isinstance(entry, dict) and entry.get("title") in changed:
                        entry["weight"] = changed[entry["title"]]

            if changed:
                self._write_json_atomic(path, raw)
                if self._event_bus is not None:
                    self._event_bus.publish(
                        "strategy.updated",
                        {"kind": kind, "updates": changed},
                    )
            return self.load_weights(kind)

    def get_wishlist(self) -> List[str]:
        """读取当前高费留牌名单（同步自 user_account_profile.json / GLOBAL_SETTINGS.bench）"""
        profile_path = self.data_dir / "user_account_profile.json"
        profile = self._read_json(profile_path, {})
        if isinstance(profile, dict) and isinstance(profile.get("high_cost_support_roles"), list):
            return [str(x).strip() for x in profile["high_cost_support_roles"] if str(x).strip()]
        roles = getattr(GLOBAL_SETTINGS.bench, "high_cost_support_roles", ())
        return [str(x) for x in roles if str(x).strip()]

    def update_wishlist(self, heroes: List[str]) -> List[str]:
        """保存高费留牌名单并热更新至 GLOBAL_SETTINGS.bench"""
        clean = list(dict.fromkeys(str(h).strip() for h in heroes if str(h).strip()))
        profile_path = self.data_dir / "user_account_profile.json"
        with self._lock:
            profile = self._read_json(profile_path, {})
            if not isinstance(profile, dict):
                profile = {}
            profile["high_cost_support_roles"] = clean
            self._write_json_atomic(profile_path, profile)
            try:
                GLOBAL_SETTINGS.bench = replace(
                    GLOBAL_SETTINGS.bench,
                    high_cost_support_roles=tuple(clean),
                )
            except Exception:
                pass
            if self._event_bus is not None:
                self._event_bus.publish("strategy.updated", {"kind": "wishlist", "heroes": clean})
            return clean

    def get_aliases(self) -> Dict[str, str]:
        """读取角色与装备简称映射 (data/character_alias.json)"""
        raw = self._read_json(self.data_dir / "character_alias.json", {})
        if not isinstance(raw, dict):
            return {}
        return {str(k): str(v) for k, v in raw.items()}

    def upsert_alias(self, alias: str, target: str) -> Dict[str, str]:
        """新增或修改一条简称映射并原子写回"""
        k = str(alias or "").strip()
        v = str(target or "").strip()
        if not k or not v:
            raise ValueError("简称和目标名称均不能为空")
        path = self.data_dir / "character_alias.json"
        with self._lock:
            data = self.get_aliases()
            data[k] = v
            self._write_json_atomic(path, data)
            if self._event_bus is not None:
                self._event_bus.publish("strategy.updated", {"kind": "aliases", "count": len(data)})
            return data

    def delete_alias(self, alias: str) -> Dict[str, str]:
        """删除一条简称映射"""
        k = str(alias or "").strip()
        path = self.data_dir / "character_alias.json"
        with self._lock:
            data = self.get_aliases()
            if k in data:
                del data[k]
                self._write_json_atomic(path, data)
                if self._event_bus is not None:
                    self._event_bus.publish("strategy.updated", {"kind": "aliases", "count": len(data)})
            return data

    def get_catalog(self) -> SeasonCatalog:
        """汇总当前激活赛季完整数据，供前端初始化一次性拉取"""
        season_id, season_name, version = self._resolve_active_season()
        characters = self.load_characters()
        high_cost = [c for c in characters if max(c.costs or [c.cost]) >= 4]
        high_cost.sort(key=lambda c: (-max(c.costs or [c.cost]), c.name))
        return SeasonCatalog(
            season_id=season_id,
            season_name=season_name,
            version=version,
            characters=characters,
            bonds=self.load_bonds(),
            high_cost_characters=high_cost,
            wishlist=self.get_wishlist(),
            environments=self.load_weights("environment"),
            strategies=self.load_weights("strategy"),
        )
