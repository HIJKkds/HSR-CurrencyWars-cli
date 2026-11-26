# -*- coding: utf-8 -*-
"""
core/telemetry/combat_analytics.py - 全息战报统计、经济曲线与可视化复盘报告生成器

核心功能：
1. 局内全周期时序 Telemetry 采集：金币、人口、利息获取率、D 牌收益比 (Roll-ROI)、核心升星时序；
2. 战报深度量化分析：经济利息效率 (% >=50金币回合数)、对战胜率、血量衰减模型；
3. 交互式 HTML 复盘大盘与 JSON 数据沉淀导出（RLock 线程安全 + html.escape XSS 防护）。
"""
from __future__ import annotations

import html
import json
import logging
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger("CombatAnalytics")


@dataclass
class RoundSnapshot:
    round_num: int
    gold: int
    pop: int
    player_hp: int
    won: bool
    rolls_count: int = 0
    units_bought: int = 0
    timestamp: float = field(default_factory=time.time)


@dataclass
class StarUpgradeEvent:
    role_name: str
    target_star: int
    round_num: int
    timestamp: float = field(default_factory=time.time)


class CombatTelemetryCollector:
    """
    全息对局数据采集与战报分析引擎（线程安全）
    """

    def __init__(self, match_id: Optional[str] = None):
        self._lock = threading.RLock()
        self.match_id = match_id or f"match_{int(time.time())}"
        self.round_snapshots: List[RoundSnapshot] = []
        self.star_events: List[StarUpgradeEvent] = []
        self.start_time = time.time()
        self.end_time: Optional[float] = None
        self.final_rank: Optional[int] = None

    def record_round_snapshot(
        self,
        round_num: int,
        gold: int,
        pop: int,
        player_hp: int,
        won: bool,
        rolls_count: int = 0,
        units_bought: int = 0,
    ) -> None:
        """记录单个回合结束时的经济与战斗快照"""
        snap = RoundSnapshot(
            round_num=round_num,
            gold=gold,
            pop=pop,
            player_hp=player_hp,
            won=won,
            rolls_count=rolls_count,
            units_bought=units_bought,
        )
        with self._lock:
            self.round_snapshots.append(snap)

    def record_star_upgrade(self, role_name: str, target_star: int, round_num: int) -> None:
        """记录升星时间轴节点"""
        evt = StarUpgradeEvent(
            role_name=role_name,
            target_star=target_star,
            round_num=round_num,
        )
        with self._lock:
            self.star_events.append(evt)

    def complete_match(self, final_rank: int = 1) -> None:
        with self._lock:
            self.end_time = time.time()
            self.final_rank = final_rank

    def _compute_analytics_locked(
        self,
        snapshots: List[RoundSnapshot],
        star_events: List[StarUpgradeEvent],
    ) -> Dict[str, Any]:
        total_rounds = len(snapshots)
        if total_rounds == 0:
            return {
                "match_id": self.match_id,
                "total_rounds": 0,
                "win_rate": 0.0,
                "interest_efficiency": 0.0,
                "total_rolls": 0,
                "roll_roi": 0.0,
                "star_3_count": 0,
            }

        wins = sum(1 for s in snapshots if s.won)
        win_rate = round(wins / total_rounds, 4)

        # 利息获取效率：金币 >= 50 (吃满+5利息) 的回合占比
        max_interest_rounds = sum(1 for s in snapshots if s.gold >= 50)
        interest_efficiency = round(max_interest_rounds / total_rounds, 4)

        total_rolls = sum(s.rolls_count for s in snapshots)
        total_buys = sum(s.units_bought for s in snapshots)
        roll_roi = round(total_buys / max(1, total_rolls), 2)

        star_3_upgrades = [e for e in star_events if e.target_star == 3]

        return {
            "match_id": self.match_id,
            "duration_sec": round((self.end_time or time.time()) - self.start_time, 1),
            "total_rounds": total_rounds,
            "win_rate": win_rate,
            "interest_efficiency": interest_efficiency,
            "max_interest_rounds": max_interest_rounds,
            "total_rolls": total_rolls,
            "total_buys": total_buys,
            "roll_roi": roll_roi,
            "star_3_count": len(star_3_upgrades),
            "final_rank": self.final_rank,
            "star_3_units": [e.role_name for e in star_3_upgrades],
        }

    def compute_analytics(self) -> Dict[str, Any]:
        """计算全息量化统计指标"""
        with self._lock:
            snapshots = list(self.round_snapshots)
            star_events = list(self.star_events)
            return self._compute_analytics_locked(snapshots, star_events)

    def export_json(self, output_path: str) -> None:
        """沉淀导出结构化 JSON 战报"""
        with self._lock:
            snapshots = list(self.round_snapshots)
            star_events = list(self.star_events)
            analytics = self._compute_analytics_locked(snapshots, star_events)
        data = {
            "analytics": analytics,
            "rounds": [asdict(s) for s in snapshots],
            "star_events": [asdict(e) for e in star_events],
        }
        p = Path(output_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def export_html_report(self, output_path: str) -> str:
        """生成交互式现代化 HTML 复盘战报（所有动态字段均经过 html.escape 转义）"""
        with self._lock:
            snapshots = list(self.round_snapshots)
            star_events = list(self.star_events)
            stats = self._compute_analytics_locked(snapshots, star_events)

        safe_match_id = html.escape(str(stats.get("match_id", "")))
        safe_final_rank = html.escape(str(stats.get("final_rank", 1)))
        safe_total_rounds = html.escape(str(stats.get("total_rounds", 0)))

        rounds_rows = ""
        for r in snapshots:
            res_tag = (
                "<span style='color:#4caf50;font-weight:bold;'>胜利</span>"
                if r.won
                else "<span style='color:#f44336;'>失败</span>"
            )
            rounds_rows += f"""
            <tr>
                <td>R{html.escape(str(r.round_num))}</td>
                <td>{html.escape(str(r.gold))} G</td>
                <td>{html.escape(str(r.pop))} 级</td>
                <td>{html.escape(str(r.player_hp))} HP</td>
                <td>{res_tag}</td>
                <td>{html.escape(str(r.rolls_count))}</td>
                <td>{html.escape(str(r.units_bought))}</td>
            </tr>
            """

        upgrades_rows = ""
        for u in star_events:
            star_badge = "★★★" if u.target_star == 3 else "★★"
            color = "#ffd700" if u.target_star == 3 else "#c0c0c0"
            safe_role = html.escape(str(u.role_name))
            safe_round = html.escape(str(u.round_num))
            upgrades_rows += (
                f"<li>第 {safe_round} 回合: "
                f"<strong style='color:{color};'>{safe_role}</strong> 升至 {star_badge}</li>"
            )

        html_content = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <title>入画奇航 - 全息战报复盘 ({safe_match_id})</title>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #121418; color: #e0e0e0; margin: 0; padding: 24px; }}
        .card {{ background: #1b1e24; border-radius: 12px; padding: 20px; margin-bottom: 20px; box-shadow: 0 4px 16px rgba(0,0,0,0.4); }}
        h1, h2 {{ color: #ffffff; margin-top: 0; }}
        .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 16px; margin-bottom: 16px; }}
        .metric-box {{ background: #252a33; border-radius: 8px; padding: 14px; text-align: center; }}
        .metric-val {{ font-size: 26px; font-weight: bold; color: #4fc3f7; margin-top: 6px; }}
        table {{ width: 100%; border-collapse: collapse; margin-top: 12px; }}
        th, td {{ padding: 10px; text-align: center; border-bottom: 1px solid #2a2f3a; }}
        th {{ background: #252a33; color: #90caf9; }}
        ul {{ padding-left: 20px; }}
    </style>
</head>
<body>
    <div class="card">
        <h1>📊 崩坏：星穹铁道「货币战争：入画奇航」全息战报</h1>
        <p>对局编号: <code>{safe_match_id}</code> | 对局总轮次: <strong>{safe_total_rounds}</strong> | 最终排名: <strong>第 {safe_final_rank} 名</strong></p>
        <div class="grid">
            <div class="metric-box"><div>战斗胜率</div><div class="metric-val">{stats['win_rate']*100:.1f}%</div></div>
            <div class="metric-box"><div>利息获取率</div><div class="metric-val">{stats['interest_efficiency']*100:.1f}%</div></div>
            <div class="metric-box"><div>搜卡 ROI</div><div class="metric-val">{stats['roll_roi']} 购/刷</div></div>
            <div class="metric-box"><div>3星角色数</div><div class="metric-val" style="color:#ffd700;">{stats['star_3_count']}</div></div>
        </div>
    </div>

    <div class="card">
        <h2>⭐ 核心升星时序里程碑</h2>
        <ul>{upgrades_rows if upgrades_rows else "<li>本局无升星记录</li>"}</ul>
    </div>

    <div class="card">
        <h2>📈 对局逐回合明细</h2>
        <table>
            <thead>
                <tr><th>回合</th><th>金币</th><th>人口</th><th>血量</th><th>胜负</th><th>搜卡次数</th><th>买入张数</th></tr>
            </thead>
            <tbody>{rounds_rows}</tbody>
        </table>
    </div>
</body>
</html>"""
        p = Path(output_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            f.write(html_content)
        return html_content


__all__ = [
    "RoundSnapshot",
    "StarUpgradeEvent",
    "CombatTelemetryCollector",
]
