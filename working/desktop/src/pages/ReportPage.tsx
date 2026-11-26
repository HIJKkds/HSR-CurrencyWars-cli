import { useState } from "react";
import { apiClient } from "../services/apiClient";
import { useAppStore } from "../store/appStore";

export function ReportPage() {
  const { tools, updateTools, matchState, showToast } = useAppStore();
  const [lineupCode, setLineupCode] = useState("");
  const [decodePreview, setDecodePreview] = useState("");

  const handleGenerateCode = async () => {
    try {
      const res = await apiClient.encodeLineup();
      setLineupCode(res.code);
      if (navigator.clipboard) {
        await navigator.clipboard.writeText(res.code);
        showToast("已生成并复制当前阵容码");
      } else {
        showToast("已生成当前阵容码");
      }
    } catch (e) {
      showToast(e instanceof Error ? e.message : "生成阵容码失败");
    }
  };

  const handleDecodeCode = async () => {
    if (!lineupCode.trim()) return;
    try {
      const res = await apiClient.decodeLineup(lineupCode);
      setDecodePreview(JSON.stringify(res.data));
      showToast("阵容码校验通过");
    } catch (e) {
      setDecodePreview("");
      showToast(e instanceof Error ? e.message : "阵容码无效");
    }
  };

  const handleExportReport = async (fmt: "html" | "json") => {
    try {
      const res = await apiClient.exportReport(fmt);
      const target = fmt === "html" ? res.html_path : res.json_path;
      showToast(res.exists ? `战报已导出: ${target}` : "当前暂无可导出的对局战报");
    } catch (e) {
      showToast(e instanceof Error ? e.message : "导出失败");
    }
  };

  const handleOpenReportsDir = async () => {
    try {
      await apiClient.openDirectory("reports");
    } catch (e) {
      showToast(e instanceof Error ? e.message : "打开目录失败");
    }
  };

  const history = matchState.gold_history;
  const maxGold = Math.max(60, ...history.map((h) => h.gold));
  const points =
    history.length >= 2
      ? history
          .map((h, idx) => {
            const x = 20 + (idx / (history.length - 1)) * 375;
            const y = 120 - (h.gold / maxGold) * 95;
            return `${x.toFixed(1)},${y.toFixed(1)}`;
          })
          .join(" ")
      : "";

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-3.5">
      <div className="lg:col-span-5 surface-card rounded-xl p-4 space-y-3">
        <h3 className="text-sm font-semibold">对局道具与阵容码</h3>
        <div className="space-y-2.5 text-xs">
          <label
            className="flex items-center justify-between p-2.5 rounded-lg cursor-pointer"
            style={{ background: "var(--inset)", border: "1px solid var(--border)" }}
          >
            <div>
              <div className="font-medium">拆装扳手保护</div>
              <div className="text-[11px]" style={{ color: "var(--text-3)" }}>
                装备栏空位不足 2 格时暂不拆装
              </div>
            </div>
            <input
              type="checkbox"
              checked={tools.enable_wrench_guard}
              onChange={(e) => void updateTools({ enable_wrench_guard: e.target.checked })}
              className="accent-amber-500 w-4 h-4"
            />
          </label>

          <label
            className="flex items-center justify-between p-2.5 rounded-lg cursor-pointer"
            style={{ background: "var(--inset)", border: "1px solid var(--border)" }}
          >
            <div>
              <div className="font-medium">自动冶金炉重铸</div>
              <div className="text-[11px]" style={{ color: "var(--text-3)" }}>
                对不契合当前阵容的装备自动重铸
              </div>
            </div>
            <input
              type="checkbox"
              checked={tools.enable_furnace_reforge}
              onChange={(e) => void updateTools({ enable_furnace_reforge: e.target.checked })}
              className="accent-amber-500 w-4 h-4"
            />
          </label>

          <div
            className="p-2.5 rounded-lg space-y-2"
            style={{ background: "var(--inset)", border: "1px solid var(--border)" }}
          >
            <div className="flex items-center justify-between">
              <span className="font-medium">S2 阵容码</span>
              <div className="flex gap-1.5">
                <button
                  onClick={() => void handleGenerateCode()}
                  className="text-[11px] px-2 py-0.5 rounded cursor-pointer"
                  style={{ background: "var(--accent-soft)", color: "var(--accent)" }}
                >
                  生成并复制
                </button>
                <button
                  onClick={() => void handleDecodeCode()}
                  className="text-[11px] px-2 py-0.5 rounded cursor-pointer"
                  style={{ background: "var(--card)", border: "1px solid var(--border)", color: "var(--text-2)" }}
                >
                  解析
                </button>
              </div>
            </div>
            <input
              value={lineupCode}
              onChange={(e) => setLineupCode(e.target.value)}
              placeholder="粘贴或生成 S2 阵容码..."
              className="w-full px-2 py-1 rounded text-[11px] font-mono-code outline-none"
              style={{ background: "var(--card)", border: "1px solid var(--border)", color: "var(--text)" }}
            />
            {decodePreview && (
              <div className="text-[11px] font-mono-code break-all" style={{ color: "var(--ok)" }}>
                {decodePreview}
              </div>
            )}
          </div>
        </div>
      </div>

      <div className="lg:col-span-7 surface-card rounded-xl p-4 flex flex-col justify-between">
        <div className="flex items-center justify-between">
          <div>
            <h3 className="text-sm font-semibold">本局金币走势</h3>
            <p className="text-xs mt-0.5" style={{ color: "var(--text-3)" }}>
              各节点结余金币记录
            </p>
          </div>
          <div className="flex items-center gap-1.5">
            <button
              onClick={() => void handleExportReport("html")}
              className="px-2.5 py-1 rounded-lg text-xs cursor-pointer hover:opacity-85"
              style={{ background: "var(--inset)", border: "1px solid var(--border)", color: "var(--text-2)" }}
            >
              导出 HTML
            </button>
            <button
              onClick={() => void handleExportReport("json")}
              className="px-2.5 py-1 rounded-lg text-xs cursor-pointer hover:opacity-85"
              style={{ background: "var(--inset)", border: "1px solid var(--border)", color: "var(--text-2)" }}
            >
              导出 JSON
            </button>
            <button
              onClick={() => void handleOpenReportsDir()}
              className="px-2.5 py-1 rounded-lg text-xs cursor-pointer hover:opacity-85"
              style={{ background: "var(--inset)", border: "1px solid var(--border)", color: "var(--text-2)" }}
            >
              打开目录
            </button>
          </div>
        </div>

        {points ? (
          <svg className="w-full h-44 mt-3" viewBox="0 0 420 140">
            <line x1="20" y1="30" x2="400" y2="30" stroke="var(--border)" strokeDasharray="3 3" />
            <line x1="20" y1="75" x2="400" y2="75" stroke="var(--border)" strokeDasharray="3 3" />
            <line x1="20" y1="120" x2="400" y2="120" stroke="var(--border)" />
            <polyline
              points={points}
              fill="none"
              stroke="var(--accent)"
              strokeWidth="2"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          </svg>
        ) : (
          <div className="h-44 flex items-center justify-center text-xs" style={{ color: "var(--text-3)" }}>
            对局开始后将自动记录各节点金币曲线
          </div>
        )}
      </div>
    </div>
  );
}
