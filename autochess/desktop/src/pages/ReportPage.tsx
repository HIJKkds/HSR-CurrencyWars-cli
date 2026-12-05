import { useState, type ReactNode } from "react";
import { Copy, FolderOpen } from "lucide-react";
import { Button, Panel, Switch } from "../components/ui";
import { apiClient } from "../services/apiClient";
import { useAppStore } from "../store/appStore";
import type { ToolSwitches } from "../types/api";
import { formatDecodedLineup, formatError } from "../utils/format";
const Row = ({ title, desc, children }: { title: ReactNode; desc?: ReactNode; children?: ReactNode }) => (
  <div className="grid grid-cols-[1fr_auto] items-center gap-3 py-2 border-t border-line first:border-t-0 first:pt-0 last:pb-0">
    <div className="min-w-0"><div className="text-[12px] text-fg">{title}</div>{desc !== undefined && <div className="mt-0.5 text-[11px] text-fg-3">{desc}</div>}</div>
    {children !== undefined && <div className="flex items-center gap-2 shrink-0">{children}</div>}
  </div>
);
async function copyTextToClipboard(text: string): Promise<boolean> {
  try {
    if (navigator.clipboard?.writeText) {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch {
    // 剪贴板 API 不可用或被拒时尝试降级 execCommand
  }
  try {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.setAttribute("readonly", "");
    ta.style.position = "fixed";
    ta.style.left = "-9999px";
    document.body.appendChild(ta);
    ta.select();
    const ok = document.execCommand("copy");
    document.body.removeChild(ta);
    return ok;
  } catch {
    return false;
  }
}
function GoldChart({ history }: { history: Array<{ stage: string; gold: number }> }) {
  const n = history.length;
  if (n === 0) return (
    <div className="h-[200px] flex flex-col items-center justify-center gap-1 text-center">
      <div className="text-[12px] text-fg-2">暂无金币记录</div>
      <div className="text-[11px] text-fg-3">对局开始后将自动记录各节点金币曲线</div>
    </div>
  );
  const yMax = Math.max(10, Math.ceil(Math.max(1, ...history.map((h) => h.gold)) / 10) * 10);
  const yMid = Math.round(yMax / 2);
  const xPct = (idx: number) => (n === 1 ? 50 : (idx / (n - 1)) * 100);
  const coords = history.map((h, idx) => ({ x: xPct(idx), y: 100 - Math.max(0, Math.min(100, (h.gold / yMax) * 100)) }));
  const linePoints = coords.map((p) => `${p.x.toFixed(2)},${p.y.toFixed(2)}`).join(" ");
  const last = coords[coords.length - 1];
  const labelStep = n > 8 ? Math.ceil(n / 8) : 1;
  const labelIdx: number[] = [];
  for (let i = 0; i < n; i += labelStep) labelIdx.push(i);
  if (labelIdx[labelIdx.length - 1] !== n - 1) { if (n - 1 - labelIdx[labelIdx.length - 1] < labelStep) labelIdx.pop(); labelIdx.push(n - 1); }
  return (
    <div className="relative h-[200px]">
      <div className="absolute" style={{ left: 30, right: 6, top: 22, bottom: 20 }}>
        {["top-0", "top-1/2", "bottom-0"].map((pos) => (<div key={pos} className={`absolute inset-x-0 ${pos} h-px`} style={{ background: "var(--border)" }} />))}
        <svg className="absolute inset-0 w-full h-full overflow-visible" viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
          {n >= 2 && <polygon points={`0,100 ${linePoints} 100,100`} fill="var(--accent-soft)" stroke="none" />}
          {n >= 2 && <polyline points={linePoints} fill="none" stroke="var(--accent)" strokeWidth={1.5} strokeLinecap="round" strokeLinejoin="round" vectorEffect="non-scaling-stroke" />}
        </svg>
        <span className="absolute rounded-full" style={{ left: `${last.x}%`, top: `${last.y}%`, width: 6, height: 6, transform: "translate(-50%, -50%)", background: "var(--accent)", boxShadow: "0 0 0 2px var(--card)" }} />
        <span
          className="absolute text-[11px] font-mono-code num text-accent whitespace-nowrap"
          style={n === 1
            ? { left: "50%", top: `${last.y}%`, transform: "translate(-50%, -140%)" }
            : { right: 0, top: `${last.y}%`, transform: "translate(0, -140%)" }}
        >
          {history[n - 1].gold}
        </span>
      </div>
      <div className="absolute w-[26px] flex flex-col justify-between text-right text-[11px] font-mono-code num text-fg-3" style={{ left: 0, top: 22, bottom: 20 }}>
        <span className="leading-none">{yMax}</span><span className="leading-none">{yMid}</span><span className="leading-none">0</span>
      </div>
      <div className="absolute" style={{ left: 30, right: 6, bottom: 0, height: 16 }}>
        {labelIdx.map((idx) => {
          const align = n === 1 ? -50 : idx === 0 ? 0 : idx === n - 1 ? -100 : -50;
          return (
            <span key={`${history[idx].stage}-${idx}`} className="absolute bottom-0 text-[11px] font-mono-code num text-fg-3 whitespace-nowrap"
              style={{ left: `${xPct(idx)}%`, transform: `translateX(${align}%)` }} title={history[idx].stage}>
              {history[idx].stage || "--"}
            </span>
          );
        })}
      </div>
    </div>
  );
}
export function ReportPage() {
  const tools = useAppStore((s) => s.tools);
  const updateTools = useAppStore((s) => s.updateTools);
  const goldHistory = useAppStore((s) => s.matchState.gold_history);
  const showToast = useAppStore((s) => s.showToast);
  const [lineupCode, setLineupCode] = useState("");
  const [decodePreview, setDecodePreview] = useState("");
  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [lastExport, setLastExport] = useState<{ format: "html" | "json"; path: string } | null>(null);
  const handleGenerateCode = async () => {
    if (busyAction) return;
    setBusyAction("encode");
    try {
      const res = await apiClient.encodeLineup();
      setLineupCode(res.code);
      setDecodePreview("");
      const copied = await copyTextToClipboard(res.code);
      showToast(copied ? "已生成并复制当前阵容码" : "已生成当前阵容码（请手动复制）");
    } catch (e) { showToast(formatError(e, "生成阵容码失败")); }
    finally { setBusyAction(null); }
  };
  const handleDecodeCode = async () => {
    if (busyAction) return;
    const trimmed = lineupCode.trim();
    if (!trimmed) {
      showToast("请先输入 S2 阵容码");
      return;
    }
    setBusyAction("decode");
    try {
      const res = await apiClient.decodeLineup(trimmed);
      setDecodePreview(formatDecodedLineup(res.data));
      showToast("阵容码校验通过");
    } catch (e) { setDecodePreview(""); showToast(formatError(e, "阵容码无效")); }
    finally { setBusyAction(null); }
  };
  const handleExportReport = async (fmt: "html" | "json") => {
    if (busyAction) return;
    setBusyAction(`export_${fmt}`);
    try {
      const res = await apiClient.exportReport(fmt);
      if (res.ok === true && res.exists === true) {
        const exportedPath = fmt === "html" ? res.html_path : res.json_path;
        setLastExport({ format: fmt, path: exportedPath });
        showToast(`战报已导出: ${exportedPath}`);
        return;
      }
      const reason = (res.reason || "").trim() || (!res.exists ? "后端未生成战报文件，请先完整打完一局后再导出" : "后端未确认导出成功");
      showToast(`导出失败：${reason}`);
    } catch (e) { showToast(formatError(e, "导出失败")); }
    finally { setBusyAction(null); }
  };
  const handleCopyExportPath = async (path: string) => {
    const copied = await copyTextToClipboard(path);
    showToast(copied ? "已复制战报文件路径" : "复制失败，请手动选中路径复制");
  };
  const handleOpenReportsDir = async () => {
    try { await apiClient.openDirectory("reports"); } catch (e) { showToast(formatError(e, "打开目录失败")); }
  };
  const toolSwitches: Array<{ key: string; title: string; desc: string; label: string; checked: boolean; patch: (next: boolean) => Partial<ToolSwitches> }> = [
    { key: "wrench", title: "拆装扳手保护", desc: "装备栏空位不足 2 格时暂不拆装", label: "拆装扳手保护", checked: tools.enable_wrench_guard, patch: (next) => ({ enable_wrench_guard: next }) },
    { key: "furnace", title: "自动冶金炉重铸", desc: "对不契合当前阵容的装备自动重铸", label: "自动冶金炉重铸", checked: tools.enable_furnace_reforge, patch: (next) => ({ enable_furnace_reforge: next }) },
  ];
  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-3">
      <div className="lg:col-span-5">
        <Panel title="对局道具与阵容码">
          {toolSwitches.map((item) => (
            <Row key={item.key} title={item.title} desc={item.desc}>
              <Switch checked={item.checked} onChange={(next) => void updateTools(item.patch(next))} label={item.label} />
            </Row>
          ))}
          <div className="mt-3 pt-3 border-t border-line space-y-2">
            <div className="text-[11px] text-fg-3">S2 阵容码</div>
            <div className="flex flex-wrap items-center gap-1.5">
              <input value={lineupCode} onChange={(e) => setLineupCode(e.target.value)} placeholder="粘贴或生成 S2 阵容码…" aria-label="S2 阵容码" className="field font-mono-code flex-1 min-w-[140px]" />
              <Button variant="primary" size="sm" disabled={busyAction !== null} onClick={() => void handleGenerateCode()}>{busyAction === "encode" ? "生成中…" : "生成并复制"}</Button>
              <Button variant="secondary" size="sm" disabled={busyAction !== null} onClick={() => void handleDecodeCode()}>{busyAction === "decode" ? "解析中…" : "解析"}</Button>
            </div>
            {decodePreview && <div className="card-inset px-2.5 py-2 text-[11px] font-mono-code text-fg-2 break-all">{decodePreview}</div>}
          </div>
        </Panel>
      </div>
      <div className="lg:col-span-7">
        <Panel
          title="本局金币走势"
          meta="各节点结余"
          actions={
            <>
              {(["html", "json"] as const).map((fmt) => (
                <Button key={fmt} variant="ghost" size="sm" disabled={busyAction !== null} onClick={() => void handleExportReport(fmt)} title={`导出 ${fmt.toUpperCase()} 战报`}>{busyAction === `export_${fmt}` ? "导出中…" : fmt.toUpperCase()}</Button>
              ))}
              <Button variant="ghost" size="sm" icon={<FolderOpen className="w-3 h-3" />} onClick={() => void handleOpenReportsDir()} title="打开战报目录">目录</Button>
            </>
          }
        >
          <GoldChart history={goldHistory} />
          {lastExport && (
            <div className="mt-3 pt-2.5 border-t border-line flex items-center justify-between gap-2">
              <div className="min-w-0 flex-1">
                <div className="text-[11px] text-fg-3">最近导出 ({lastExport.format.toUpperCase()})</div>
                <div className="text-[11px] font-mono-code text-fg-2 truncate select-all" title={lastExport.path}>{lastExport.path}</div>
              </div>
              <Button variant="ghost" size="sm" icon={<Copy className="w-3 h-3" />} onClick={() => void handleCopyExportPath(lastExport.path)}>复制路径</Button>
            </div>
          )}
        </Panel>
      </div>
    </div>
  );
}
