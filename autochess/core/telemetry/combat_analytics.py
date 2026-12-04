# -*- coding: utf-8 -*-
"""core/telemetry/combat_analytics.py - 全息战报采集、量化分析与 HTML/JSON 恢复导出（RLock 线程安全）。"""
from __future__ import annotations
import html, json, threading, time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

@dataclass
class RoundSnapshot:
    round_num: int; gold: int; pop: int; player_hp: int
    won: Optional[bool]  # None = 已开战但胜负未结算（统计胜率时排除）
    rolls_count: int = 0; units_bought: int = 0; timestamp: float = field(default_factory=time.time)

@dataclass
class StarUpgradeEvent:
    role_name: str; target_star: int; round_num: int; timestamp: float = field(default_factory=time.time)

class CombatTelemetryCollector:
    """全息对局数据采集与战报分析引擎（线程安全）。"""

    def __init__(self, match_id: Optional[str] = None):
        self._lock = threading.RLock(); self.match_id = match_id or f"match_{int(time.time())}"  # 对局唯一标识
        self.round_snapshots: List[RoundSnapshot] = []; self.star_events: List[StarUpgradeEvent] = []
        self.start_time = time.time(); self.end_time: Optional[float] = None; self.final_rank: Optional[int] = None
        self._round_index: Dict[Tuple[str, int], int] = {}  # (match_id, round_num) -> 快照索引

    def reset_for_new_match(self, match_id: Optional[str] = None) -> None:
        with self._lock:
            self.match_id = str(match_id or "").strip() or f"match_{int(time.time())}"
            self.round_snapshots, self.star_events, self._round_index = [], [], {}
            self.start_time, self.end_time, self.final_rank = time.time(), None, None

    def record_round_snapshot(self, round_num: int, gold: int, pop: int, player_hp: int,
                              won: Optional[bool] = None, rolls_count: int = 0, units_bought: int = 0) -> None:
        try: key_round = int(round_num)
        except (TypeError, ValueError): key_round = 0
        with self._lock:
            key = (str(self.match_id or ""), key_round); idx = self._round_index.get(key)
            if idx is not None and 0 <= idx < len(self.round_snapshots):
                s = self.round_snapshots[idx]
                for attr, val in (("gold", gold), ("pop", pop), ("player_hp", player_hp)): setattr(s, attr, int(val))
                if won is not None: s.won = bool(won)
                for attr, val in (("rolls_count", rolls_count), ("units_bought", units_bought)):
                    if val: setattr(s, attr, int(val))
                s.timestamp = time.time(); return
            self._round_index[key] = len(self.round_snapshots)
            self.round_snapshots.append(RoundSnapshot(key_round, int(gold), int(pop), int(player_hp), won,
                                                      int(rolls_count or 0), int(units_bought or 0)))

    def record_star_upgrade(self, role_name: str, target_star: int, round_num: int) -> None:
        with self._lock: self.star_events.append(StarUpgradeEvent(role_name, target_star, round_num))

    def complete_match(self, final_rank: int = 1) -> None:
        with self._lock: self.end_time, self.final_rank = time.time(), final_rank

    def _compute_analytics_locked(self, snapshots: List[RoundSnapshot], star_events: List[StarUpgradeEvent]) -> Dict[str, Any]:
        decided = [s for s in snapshots if s.won is not None]; wins = sum(1 for s in decided if s.won)
        tr = len(snapshots); mi = sum(1 for s in snapshots if s.gold >= 50)  # 吃满 +5 利息的回合数
        rolls = sum(s.rolls_count for s in snapshots); buys = sum(s.units_bought for s in snapshots)
        star3 = [e for e in star_events if e.target_star == 3]
        return {  # 空局与正常局返回完全一致的键集与顺序
            "match_id": self.match_id, "duration_sec": round((self.end_time or time.time()) - self.start_time, 1),
            "total_rounds": tr, "decided_rounds": len(decided), "wins": wins,
            "win_rate": round(wins / len(decided), 4) if decided else 0.0,
            "interest_efficiency": round(mi / tr, 4) if tr else 0.0, "max_interest_rounds": mi,
            "total_rolls": rolls, "total_buys": buys, "roll_roi": round(buys / max(1, rolls), 2) if rolls else 0.0,
            "star_3_count": len(star3), "final_rank": self.final_rank, "star_3_units": [e.role_name for e in star3]}

    def compute_analytics(self) -> Dict[str, Any]:
        with self._lock: return self._compute_analytics_locked(list(self.round_snapshots), list(self.star_events))

    def export_json(self, output_path: str) -> None:
        with self._lock: snaps, events = list(self.round_snapshots), list(self.star_events)
        analytics = self._compute_analytics_locked(snaps, events)
        p = Path(output_path); p.parent.mkdir(parents=True, exist_ok=True)  # 自动创建父目录
        with open(p, "w", encoding="utf-8") as f:
            json.dump({"analytics": analytics, "rounds": [asdict(s) for s in snaps],
                       "star_events": [asdict(e) for e in events]}, f, ensure_ascii=False, indent=2)

    def export_html_report(self, output_path: str) -> str:
        with self._lock: snaps, events = list(self.round_snapshots), list(self.star_events)
        stats = self._compute_analytics_locked(snaps, events)
        esc = html.escape; mid, rk = esc(str(stats.get("match_id", ""))), esc(str(stats.get("final_rank", 1)))
        tr = esc(str(stats.get("total_rounds", 0))); nobs = "<li>本局无升星记录</li>"
        rows = "".join("\n            <tr>" + "".join(f"\n                <td>{c}</td>" for c in (
            f"R{esc(str(r.round_num))}", f"{esc(str(r.gold))} G", f"{esc(str(r.pop))} 级", f"{esc(str(r.player_hp))} HP",
            "<span style='color:#9e9e9e;'>待结算</span>" if r.won is None else ("<span style='color:#4caf50;font-weight:bold;'>胜利</span>" if r.won else "<span style='color:#f44336;'>失败</span>"),
            esc(str(r.rolls_count)), esc(str(r.units_bought)))) + "\n            </tr>\n            " for r in snaps)
        ups = "".join(f"<li>第 {esc(str(u.round_num))} 回合: <strong style='color:{'#ffd700' if u.target_star == 3 else '#c0c0c0'};'>"
                      f"{esc(str(u.role_name))}</strong> 升至 {'★★★' if u.target_star == 3 else '★★'}</li>" for u in events)
        html_content = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="UTF-8"><title>入画奇航 - 全息战报复盘 ({mid})</title>
<style>body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #121418; color: #e0e0e0; margin: 0; padding: 24px; }} .card {{ background: #1b1e24; border-radius: 12px; padding: 20px; margin-bottom: 20px; box-shadow: 0 4px 16px rgba(0,0,0,0.4); }} h1, h2 {{ color: #ffffff; margin-top: 0; }} .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 16px; margin-bottom: 16px; }} .metric-box {{ background: #252a33; border-radius: 8px; padding: 14px; text-align: center; }} .metric-val {{ font-size: 26px; font-weight: bold; color: #4fc3f7; margin-top: 6px; }} table {{ width: 100%; border-collapse: collapse; margin-top: 12px; }} th, td {{ padding: 10px; text-align: center; border-bottom: 1px solid #2a2f3a; }} th {{ background: #252a33; color: #90caf9; }} ul {{ padding-left: 20px; }}</style></head><body>
<div class="card"><h1>📊 崩坏：星穹铁道「货币战争：入画奇航」全息战报</h1>
<p>对局编号: <code>{mid}</code> | 对局总轮次: <strong>{tr}</strong> | 最终排名: <strong>第 {rk} 名</strong></p>
<div class="grid">
    <div class="metric-box"><div>战斗胜率</div><div class="metric-val">{stats['win_rate']*100:.1f}%</div></div> <div class="metric-box"><div>利息获取率</div><div class="metric-val">{stats['interest_efficiency']*100:.1f}%</div></div> <div class="metric-box"><div>搜卡 ROI</div><div class="metric-val">{stats['roll_roi']} 购/刷</div></div> <div class="metric-box"><div>3星角色数</div><div class="metric-val" style="color:#ffd700;">{stats['star_3_count']}</div></div>
</div></div>
<div class="card"><h2>⭐ 核心升星时序里程碑</h2>
    <ul>{ups if ups else nobs}</ul></div>
<div class="card"><h2>📈 对局逐回合明细</h2>
    <table><thead><tr><th>回合</th><th>金币</th><th>人口</th><th>血量</th><th>胜负</th><th>搜卡次数</th><th>买入张数</th></tr></thead>
        <tbody>{rows}</tbody></table></div>
</body></html>"""
        p = Path(output_path); p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f: f.write(html_content)
        return html_content

__all__ = ["RoundSnapshot", "StarUpgradeEvent", "CombatTelemetryCollector"]
