# -*- coding: utf-8 -*-
"""
core/season/recommender.py - 基于 SeasonAssetManager / DynamicSynergyEngine 的只读推荐适配层

已清除对已归档 currency_war_data.json 的依赖及冗余读盘逻辑，统一通过
DataRepository 与 SeasonAssetManager 获取 data/ 唯一真源 (SSOT)。
"""
from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from core.infra.config import get_data_dir
from core.season.manager import SeasonAssetManager, get_season_manager
from core.season.repository import DataRepository, get_data_repository

logger = logging.getLogger("Recommender")

# 预编译装备描述羁绊限定匹配正则
_BOND_RESTRICTED_EQUIP_PATTERN = re.compile(r"仅供【([^】]+)】羁绊队员穿戴")


class Recommender:
    """只读推荐适配器：封装 SeasonAssetManager 与 DynamicSynergyEngine 为 Web/CLI 提供统一只读视图。"""

    def __init__(
        self,
        data_dir: Optional[str] = None,
        season_manager: Optional[SeasonAssetManager] = None,
    ) -> None:
        default_dir = Path(get_data_dir()).resolve()
        if data_dir is not None:
            resolved_dir = Path(data_dir).resolve()
            self.data_dir = str(resolved_dir)
            if season_manager is not None:
                self._season_mgr = season_manager
            elif resolved_dir == default_dir:
                self._season_mgr = get_season_manager()
            else:
                self._season_mgr = SeasonAssetManager(legacy_data_dir=resolved_dir)
        else:
            self._season_mgr = season_manager or get_season_manager()
            self.data_dir = str(Path(self._season_mgr.legacy_data_dir).resolve())

        self._repo: DataRepository = get_data_repository(self.data_dir)
        self.characters: Dict[str, Any] = {}
        self.char_by_id: Dict[str, Any] = {}
        self.bonds: Dict[str, Any] = {}
        self.equipment: Dict[str, Any] = {}
        self.bond_tiers: Dict[str, List[int]] = {}
        self.bond_tiers_version = "dynamic"
        self.bond_tiers_source = "SeasonAssetManager"

        self._build_views_from_manager()

    @staticmethod
    def _clean_breakpoints(values: Any) -> List[int]:
        if not isinstance(values, list):
            return []
        return sorted({int(v) for v in values if isinstance(v, (int, float)) and int(v) > 0})

    def _build_views_from_manager(self) -> None:
        """从 SeasonAssetManager 与 DataRepository 构建只读兼容字典视图（零直接文件 I/O）。"""
        sm = self._season_mgr
        raw_chars = self._repo.get_json("characters.json", default=[])
        raw_bonds = self._repo.get_json("bonds.json", default=[])
        raw_equip = self._repo.get_json("equipment.json", default=[])
        tiers_payload = self._repo.get_json("bond_tiers.json", default={})

        # 1. 羁绊视图
        bonds_by_id: Dict[str, Any] = {}
        bonds_by_name: Dict[str, Any] = {}
        bond_list = (
            raw_bonds.get("bonds", list(raw_bonds.values()))
            if isinstance(raw_bonds, dict)
            else (raw_bonds if isinstance(raw_bonds, list) else [])
        )
        for b in bond_list:
            if isinstance(b, dict) and (b.get("id") or b.get("name")):
                bid = str(b.get("id") or b.get("name"))
                bname = str(b.get("name") or bid)
                bonds_by_id[bid] = dict(b)
                bonds_by_name[bname] = dict(b)

        for bname, bcfg in sm.bonds.items():
            if bcfg.bond_id not in bonds_by_id:
                entry = {
                    "id": bcfg.bond_id,
                    "name": bname,
                    "type": "单人专属羁绊" if bcfg.category == "INDEPENDENT" else "多人羁绊",
                    "breakpoints": list(bcfg.breakpoints),
                    "base_weight": bcfg.base_weight,
                    "tier_weight": bcfg.tier_weight,
                }
                bonds_by_id[bcfg.bond_id] = entry
                bonds_by_name[bname] = entry
        self.bonds = bonds_by_id
        self._bonds_by_name = bonds_by_name

        # 2. 角色视图
        chars_by_name: Dict[str, Any] = {}
        chars_by_id: Dict[str, Any] = {}
        char_list = (
            raw_chars.get("characters", list(raw_chars.values()))
            if isinstance(raw_chars, dict)
            else (raw_chars if isinstance(raw_chars, list) else [])
        )
        for c in char_list:
            if isinstance(c, dict) and c.get("name"):
                cname = str(c["name"])
                chars_by_name[cname] = dict(c)
                if c.get("id"):
                    chars_by_id[str(c["id"])] = chars_by_name[cname]

        for cname, ccfg in sm.characters.items():
            if cname not in chars_by_name:
                mb_objs = [
                    {
                        "id": (bonds_by_name[b]["id"] if b in bonds_by_name else b),
                        "name": b,
                    }
                    for b in ccfg.multi_bonds
                ]
                sb_obj = (
                    {
                        "id": (
                            bonds_by_name[ccfg.independent_bond]["id"]
                            if ccfg.independent_bond in bonds_by_name
                            else ccfg.independent_bond
                        ),
                        "name": ccfg.independent_bond,
                    }
                    if ccfg.independent_bond
                    else None
                )
                entry = {
                    "id": ccfg.char_id,
                    "name": cname,
                    "cost": ccfg.cost,
                    "multi_bonds": mb_objs,
                    "single_bond": sb_obj,
                    "base_score": ccfg.base_score,
                }
                chars_by_name[cname] = entry
                chars_by_id[ccfg.char_id] = entry
        self.characters = chars_by_name
        self.char_by_id = chars_by_id

        # 3. 装备视图
        equip_by_name: Dict[str, Any] = {}
        if isinstance(raw_equip, list):
            for e in raw_equip:
                if isinstance(e, dict) and e.get("name"):
                    equip_by_name[str(e["name"])] = dict(e)
        for ename, ecfg in sm.equipment.items():
            if ename not in equip_by_name:
                equip_by_name[ename] = {
                    "id": ecfg.equip_id,
                    "name": ename,
                    "category": ecfg.category.value,
                    "weight": ecfg.weight,
                    "description": "",
                }
        self.equipment = equip_by_name

        # 4. 动态羁绊档位表
        self.bond_tiers = {}
        sources: List[str] = []
        for bname, bcfg in sm.bonds.items():
            clean = self._clean_breakpoints(list(bcfg.breakpoints))
            if clean:
                self.bond_tiers[bcfg.bond_id] = clean
                sources.append("SeasonAssetManager")

        if isinstance(tiers_payload, dict) and isinstance(tiers_payload.get("tiers"), dict):
            for bid, vals in tiers_payload["tiers"].items():
                clean = self._clean_breakpoints(vals)
                if clean:
                    self.bond_tiers[str(bid)] = clean
            self.bond_tiers_version = str(tiers_payload.get("data_version", "dynamic"))
            sources.append(str(self._repo.resolve_path("bond_tiers.json")))

        for bid in self.bonds:
            if bid not in self.bond_tiers:
                self.bond_tiers[bid] = [1] if str(bid).startswith("S") else [2, 4, 6]

        self.bond_tiers_source = "+".join(dict.fromkeys(sources)) or "SeasonAssetManager"

    def load_data(self) -> None:
        """重新从 DataRepository 与 SeasonAssetManager 同步只读资产视图。"""
        self._repo.invalidate()
        self._season_mgr.load()
        self._build_views_from_manager()

    def _find_character(self, name: str) -> Optional[Dict[str, Any]]:
        clean_name = name.strip()
        if not clean_name:
            return None
        char = self.characters.get(clean_name)
        if char:
            return char
        resolved = self._season_mgr.resolve_character_name(clean_name)
        if resolved in self.characters:
            return self.characters[resolved]
        for cname, cobj in self.characters.items():
            if clean_name in cname or cname in clean_name:
                return cobj
        return None

    def get_bond_tiers(self, bond_id: str, total_chars: int = 1) -> List[int]:
        if str(bond_id).startswith("S"):
            return [1]
        return list(self.bond_tiers.get(bond_id, [2, 4, 6]))

    def get_active_bond_tier(self, count: int, tiers: List[int]) -> int:
        active_tier = 0
        for t in tiers:
            if count >= t:
                active_tier = t
            else:
                break
        return active_tier

    def get_next_bond_tier(self, count: int, tiers: List[int]) -> Optional[int]:
        for t in tiers:
            if count < t:
                return t
        return None

    def _evaluate_with_synergy_engine(
        self, board_chars: List[Dict[str, Any]]
    ) -> Optional[Dict[str, Any]]:
        """委托 DynamicSynergyEngine 执行四级去重与羁绊激活态计算（若可用）。"""
        try:
            from core.decision.dynamic_synergy_engine import DynamicSynergyEngine

            static_bonds, static_champs = self._season_mgr.get_static_synergy_dataset()
            if not static_bonds or not static_champs:
                return None
            engine = DynamicSynergyEngine(
                static_bonds=static_bonds,
                static_champions=static_champs,
                hero_root_mapping=self._season_mgr.get_hero_root_mapping(),
            )
            slots = [
                {"role_name": c["name"], "star": 1, "is_occupied": True}
                for c in board_chars
                if c.get("name")
            ]
            return engine.evaluate_board(slots)
        except Exception as exc:
            logger.debug("DynamicSynergyEngine 适配评估回退: %s", exc)
            return None

    def analyze_board(
        self, board_char_names: List[str]
    ) -> Tuple[List[Dict[str, Any]], Dict[str, int], List[Dict[str, Any]]]:
        """分析当前棋盘状态：在场英雄、各羁绊计数与激活状态（优先委托 DynamicSynergyEngine）。"""
        board_chars: List[Dict[str, Any]] = []
        for name in board_char_names:
            char = self._find_character(name)
            if char:
                board_chars.append(char)

        active_counts: Dict[str, int] = {}
        active_bonds_status: List[Dict[str, Any]] = []

        synergy_states = self._evaluate_with_synergy_engine(board_chars)
        if synergy_states is not None:
            for bname, st in synergy_states.items():
                if st.total_effective_count <= 0:
                    continue
                bond = self._bonds_by_name.get(bname) or self.bonds.get(st.synergy_id)
                bid = bond["id"] if bond else st.synergy_id
                active_counts[bid] = st.total_effective_count
                total_chars = bond.get("character_count", 1) if bond else 1
                tiers = self.get_bond_tiers(bid, total_chars)
                active_tier = self.get_active_bond_tier(st.total_effective_count, tiers)
                next_tier = self.get_next_bond_tier(st.total_effective_count, tiers)
                active_bonds_status.append({
                    "id": bid,
                    "name": bname,
                    "type": bond.get("type", "多人羁绊") if bond else "多人羁绊",
                    "current_count": st.total_effective_count,
                    "max_count": total_chars,
                    "tiers": tiers,
                    "active_tier": active_tier,
                    "next_tier": next_tier,
                    "is_active": active_tier > 0,
                })
        else:
            seen_char_ids = set()
            distinct_chars = []
            for char in board_chars:
                cid = char.get("id") or char.get("name")
                if cid not in seen_char_ids:
                    seen_char_ids.add(cid)
                    distinct_chars.append(char)

            for char in distinct_chars:
                char_bonds: List[str] = []
                if char.get("single_bond"):
                    char_bonds.append(char["single_bond"]["id"])
                for mb in char.get("multi_bonds", []):
                    char_bonds.append(mb["id"])
                for bid in char_bonds:
                    active_counts[bid] = active_counts.get(bid, 0) + 1

            for bid, count in active_counts.items():
                bond = self.bonds.get(bid)
                if not bond:
                    continue
                total_chars = bond.get("character_count", 1)
                tiers = self.get_bond_tiers(bid, total_chars)
                active_tier = self.get_active_bond_tier(count, tiers)
                next_tier = self.get_next_bond_tier(count, tiers)
                active_bonds_status.append({
                    "id": bid,
                    "name": bond["name"],
                    "type": bond["type"],
                    "current_count": count,
                    "max_count": total_chars,
                    "tiers": tiers,
                    "active_tier": active_tier,
                    "next_tier": next_tier,
                    "is_active": active_tier > 0,
                })

        active_bonds_status.sort(key=lambda x: (x["is_active"], x["current_count"]), reverse=True)
        return board_chars, active_counts, active_bonds_status

    def get_recommendations(
        self, board_char_names: List[str], shop_char_names: List[str]
    ) -> Dict[str, Any]:
        """生成商店角色购买优先级与场上羁绊协同推荐"""
        board_chars, active_counts, active_bonds = self.analyze_board(board_char_names)
        board_names_set = {c["name"] for c in board_chars}

        shop_recommendations: List[Dict[str, Any]] = []
        for sname in shop_char_names:
            sname = sname.strip()
            if not sname or sname == "-":
                continue

            char = self._find_character(sname)
            if not char:
                shop_recommendations.append({
                    "name": sname,
                    "priority": "LOW",
                    "reason": "未知角色，无法评估（不在配置表中）",
                    "cost": 0,
                })
                continue

            char_bonds: List[Dict[str, Any]] = []
            if char.get("single_bond"):
                char_bonds.append(char["single_bond"])
            for mb in char.get("multi_bonds", []):
                char_bonds.append(mb)

            reasons: List[str] = []
            score = 0
            is_duplicate = char["name"] in board_names_set

            for b in char_bonds:
                bid = b["id"]
                bname = b["name"]
                bond_info = self.bonds.get(bid)
                total_chars = bond_info.get("character_count", 1) if bond_info else 1
                tiers = self.get_bond_tiers(bid, total_chars)

                current_cnt = active_counts.get(bid, 0)
                new_cnt = current_cnt if is_duplicate else current_cnt + 1

                old_tier = self.get_active_bond_tier(current_cnt, tiers)
                new_tier = self.get_active_bond_tier(new_cnt, tiers)

                if new_tier > old_tier:
                    if new_tier == tiers[0]:
                        reasons.append(f"激活【{bname}】羁绊({new_cnt}/{tiers[0]})")
                    else:
                        reasons.append(f"升级【{bname}】羁绊至下一档({current_cnt} -> {new_cnt})")
                    score += 100
                elif new_cnt > current_cnt:
                    next_t = self.get_next_bond_tier(new_cnt, tiers)
                    if next_t:
                        reasons.append(f"提升【{bname}】人数({new_cnt}/{next_t})")
                        score += 30
                    else:
                        reasons.append(f"增加【{bname}】成员({new_cnt})")
                        score += 10

            if is_duplicate:
                reasons.append("已有该角色（可用于升星）")
                score += 5

            if score >= 100:
                priority = "VERY HIGH"
            elif score >= 30:
                priority = "HIGH"
            elif score >= 5:
                priority = "MEDIUM"
            else:
                priority = "LOW"
                reasons.append("无共用羁绊，不推荐购买")

            shop_recommendations.append({
                "name": char["name"],
                "priority": priority,
                "reason": "；".join(reasons),
                "cost": char.get("cost", 1),
            })

        equip_recommendations = self.get_equipment_recommendations(board_chars, active_counts)

        return {
            "active_bonds": active_bonds,
            "shop_recommendations": shop_recommendations,
            "equipment_recommendations": equip_recommendations,
        }

    def get_equipment_recommendations(
        self, board_chars: List[Dict[str, Any]], active_counts: Dict[str, int]
    ) -> List[Dict[str, Any]]:
        """为场上角色计算适用的专属装备与转职星徽推荐"""
        recommendations: List[Dict[str, Any]] = []

        for char in board_chars:
            char_bonds = [mb["name"] for mb in char.get("multi_bonds", [])]
            for item_name, item_obj in self.equipment.items():
                desc = item_obj.get("description", "")
                if not desc:
                    continue
                match = _BOND_RESTRICTED_EQUIP_PATTERN.search(desc)
                if match and match.group(1) in char_bonds:
                    recommendations.append({
                        "character": char["name"],
                        "equipment": item_name,
                        "reason": f"限定【{match.group(1)}】队员穿戴的强力羁绊专属装备。",
                        "priority": "HIGH",
                    })

        for bid, count in active_counts.items():
            bond_info = self.bonds.get(bid)
            if not bond_info:
                continue
            total_chars = bond_info.get("character_count", 1)
            tiers = self.get_bond_tiers(bid, total_chars)
            next_t = self.get_next_bond_tier(count, tiers)

            if next_t and (next_t - count == 1):
                badge_name = f"{bond_info['name']}星徽"
                if badge_name in self.equipment:
                    for char in board_chars:
                        char_bond_ids = [mb["id"] for mb in char.get("multi_bonds", [])]
                        if bid not in char_bond_ids:
                            recommendations.append({
                                "character": char["name"],
                                "equipment": badge_name,
                                "reason": f"为此角色佩戴可直接让【{bond_info['name']}】羁绊人数增加1人，触发下一档({count} -> {next_t})！",
                                "priority": "HIGH",
                            })
                            break

        return recommendations


__all__ = ["Recommender"]
