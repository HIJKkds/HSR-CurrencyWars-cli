import { Camera, LoaderCircle, Minus, OctagonX, PanelTopOpen, Pause, Play, Search, Square, X } from "lucide-react";
import { useShallow } from "zustand/react/shallow";
import { exitApp, minimizeWindow, startDraggingWindow, toggleMaximizeWindow } from "../services/tauriBridge";
import { useAppStore } from "../store/appStore";
import { formatSeasonName } from "../utils/format";
import { Button, Kbd } from "./ui";
const WIN_BTN = "w-10 h-10 flex items-center justify-center text-fg-3 transition-colors hover:bg-[var(--hover)] hover:text-fg";
const CLOSE_BTN = "w-10 h-10 flex items-center justify-center text-fg-3 transition-colors hover:bg-[#c42b1c] hover:text-white";
const WIN_BUTTONS = [
  { key: "min", label: "最小化", title: "最小化", cls: WIN_BTN, icon: <Minus className="w-3.5 h-3.5" />, run: minimizeWindow },
  { key: "max", label: "最大化", title: "最大化 / 还原", cls: WIN_BTN, icon: <Square className="w-3 h-3" />, run: toggleMaximizeWindow },
  { key: "close", label: "退出程序", title: "彻底关闭程序与后台服务", cls: CLOSE_BTN, icon: <X className="w-3.5 h-3.5" />, run: exitApp },
];
function resolveStatus(apiConnected: boolean, detected: boolean, agentTakeover: boolean, running: boolean, paused: boolean, foreground: boolean, starting = false, stopping = false) {
  if (!apiConnected) return { bg: "var(--danger-soft)", fg: "var(--danger)", text: "连接服务中", pulse: true };
  if (!detected) return { bg: "var(--warn-soft)", fg: "var(--warn)", text: "未检测到游戏", pulse: false };
  if (agentTakeover) return { bg: "var(--accent-soft)", fg: "var(--accent)", text: "Agent 接管中", pulse: true };
  if (starting) return { bg: "var(--accent-soft)", fg: "var(--accent)", text: "引擎启动中", pulse: true };
  if (stopping) return { bg: "var(--warn-soft)", fg: "var(--warn)", text: "引擎停止中", pulse: true };
  if (running && !foreground) return { bg: "var(--warn-soft)", fg: "var(--warn)", text: "未置顶暂停", pulse: false };
  if (running) return { bg: "var(--ok-soft)", fg: "var(--ok)", text: "运行中", pulse: true };
  if (paused) return { bg: "var(--accent-soft)", fg: "var(--accent)", text: "已暂停", pulse: false };
  return { bg: "var(--accent-soft)", fg: "var(--accent)", text: "已连接游戏", pulse: false };
}
export function TitleBar() {
  const { apiConnected, gameStatus, engineStatus, agentFeed, seasonCatalog, hudVisible, dryRunMode, targetMatches, pendingAction, setDryRunMode, setTargetMatches, toggleRun, captureOnce, toggleHud, emergencyAbort, setCmdPaletteOpen } = useAppStore(
    useShallow((s) => ({
      apiConnected: s.apiConnected, gameStatus: s.gameStatus, engineStatus: s.engineStatus, agentFeed: s.agentFeed, seasonCatalog: s.seasonCatalog, hudVisible: s.hudVisible,
      dryRunMode: s.dryRunMode, targetMatches: s.targetMatches, pendingAction: s.pendingAction, setDryRunMode: s.setDryRunMode, setTargetMatches: s.setTargetMatches,
      toggleRun: s.toggleRun, captureOnce: s.captureOnce, toggleHud: s.toggleHud, emergencyAbort: s.emergencyAbort, setCmdPaletteOpen: s.setCmdPaletteOpen,
    })),
  );
  const isRunning = engineStatus.state === "running", isPaused = engineStatus.state === "paused";
  // 启停过渡态（starting / stopping）：后端正在切换运行态，此时任何启停/截图操作都必须禁用
  const isStarting = engineStatus.state === "starting", isStopping = engineStatus.state === "stopping";
  const isTransitioning = isStarting || isStopping;
  const agentTakeover = agentFeed.takeover === true;
  const locked = !gameStatus.detected;
  const runBlocked = locked || isTransitioning || (agentTakeover && !isRunning && !isPaused);
  const canStop = !locked || engineStatus.state !== "idle";
  const busy = isTransitioning || pendingAction !== null;
  const status = resolveStatus(apiConnected, gameStatus.detected, agentTakeover, isRunning, isPaused, gameStatus.is_foreground, isStarting, isStopping);
  const runLabel = isStarting ? "启动中…" : isStopping ? "停止中…" : isRunning ? "暂停" : isPaused ? "继续" : "开始";
  return (
    <header
      className="h-10 pl-3 flex items-center gap-3 select-none shrink-0 overflow-hidden"
      style={{ background: "var(--shell)", borderBottom: "1px solid var(--border)" }}
      onMouseDown={(e) => {
        const el = e.target as HTMLElement;
        if (el.closest("button") || el.closest("input")) return;
        void startDraggingWindow();
      }}
    >
      <div className="flex items-center gap-2 min-w-0 shrink">
        <div className="w-5 h-5 rounded-[4px] flex items-center justify-center text-[11px] font-semibold shrink-0" style={{ background: "var(--accent-soft)", color: "var(--accent)" }}>币</div>
        <span className="text-[12px] font-semibold shrink-0">货币战争</span>
        <span className="hidden md:inline text-[11px] text-fg-3 truncate max-w-[130px]">{formatSeasonName(seasonCatalog?.season_name)}</span>
        <span className="hidden sm:inline-flex items-center gap-1.5 h-[18px] px-2 rounded-full text-[11px] shrink-0" style={{ background: status.bg, color: status.fg }}>
          <span className={`w-1.5 h-1.5 rounded-full shrink-0 ${status.pulse ? "dot-pulse" : ""}`} style={{ background: status.fg }} />
          <span className="truncate">{status.text}</span>
        </span>
      </div>
      <button onClick={() => setCmdPaletteOpen(true)} title="命令面板 (Ctrl K)"
        className="hidden md:flex items-center justify-between gap-2 w-56 h-7 px-2 rounded-md text-[11px] text-fg-3 shrink-0 mx-auto transition-colors hover:text-fg-2"
        style={{ background: "var(--inset)", border: "1px solid var(--border)" }}>
        <span className="inline-flex items-center gap-1.5 min-w-0"><Search className="w-3 h-3 shrink-0" /><span className="truncate">搜索功能或角色…</span></span>
        <Kbd>Ctrl K</Kbd>
      </button>
      <div className="flex items-center gap-1 ml-auto shrink-0">
        <label
          title={isRunning || isPaused ? `当前定量进度：${engineStatus.matches_started ?? 0}/${engineStatus.target_matches || "∞"} 局` : "定量对局数（0 表示无限局，达到设定局数后自动暂停）"}
          className="hidden sm:inline-flex items-center gap-1 h-7 px-1.5 rounded-md text-[11px] text-fg-2 shrink-0"
          style={{ background: "var(--inset)", border: "1px solid var(--border)" }}
        >
          <span className="text-fg-3">局数</span>
          {isRunning || isPaused ? (
            <span className="font-mono text-[11px] px-0.5">
              {(engineStatus.target_matches ?? 0) > 0 ? `${engineStatus.matches_started ?? 1}/${engineStatus.target_matches}` : "∞"}
            </span>
          ) : (
            <input
              type="number"
              min={0}
              max={999}
              value={targetMatches}
              disabled={isTransitioning}
              onChange={(e) => setTargetMatches(Number(e.target.value))}
              aria-label="定量对局数"
              className="w-9 bg-transparent text-center font-mono text-[11px] text-fg outline-none [appearance:textfield] [&::-webkit-outer-spin-button]:appearance-none [&::-webkit-inner-spin-button]:appearance-none"
            />
          )}
        </label>
        <button
          type="button"
          disabled={isRunning || isPaused || isTransitioning}
          onClick={() => {
            if (dryRunMode) {
              const confirmed = window.confirm("关闭演练模式后将真实控制键鼠操作游戏（随时可按 Shift+Esc 急停），确认切换为实机模式？");
              if (!confirmed) return;
            }
            setDryRunMode(!dryRunMode);
          }}
          title={dryRunMode ? "当前为演练模式（仅识别与决策，不控制键鼠）；点击切换为实机模式" : "当前为实机模式（真实控制键鼠）；点击切换为演练模式"}
          className="h-7 px-2 rounded-md text-[11px] font-medium shrink-0 transition-colors disabled:opacity-50"
          style={{
            background: dryRunMode ? "var(--warn-soft)" : "var(--inset)",
            color: dryRunMode ? "var(--warn)" : "var(--fg-2)",
            border: "1px solid var(--border)",
          }}
        >
          {dryRunMode ? "演练模式" : "实机模式"}
        </button>
        <Button
          variant="primary"
          onClick={() => void toggleRun()}
          disabled={runBlocked || pendingAction !== null}
          title={locked ? "请先启动《崩坏：星穹铁道》" : isTransitioning ? engineStatus.text || "引擎状态切换中，请稍候" : agentTakeover ? engineStatus.block_reason || "Agent 接管中，已隔离内置自动对局" : dryRunMode ? "演练模式开始 / 暂停 (F7)" : "开始 / 暂停自动对局 (F7)"}
          icon={isTransitioning ? <LoaderCircle className="w-3.5 h-3.5 animate-spin" /> : isRunning ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
          kbd="F7"
        >
          <span className="hidden lg:inline">{pendingAction === "toggleRun" ? "处理中…" : runLabel}</span>
        </Button>
        <Button className="btn-icon" icon={<Camera className="w-3.5 h-3.5" />} title={isTransitioning ? "引擎状态切换中，暂不可截图" : "截图识别 (F8)"} aria-label="截图识别" disabled={locked || busy} onClick={() => void captureOnce()} />
        <Button className="btn-icon" icon={<PanelTopOpen className="w-3.5 h-3.5" />} pressed={hudVisible} title="显示 / 隐藏悬浮窗 (F9)" aria-label="悬浮窗" disabled={locked} onClick={() => void toggleHud()} />
        <Button variant="danger" className="btn-icon" icon={<OctagonX className="w-3.5 h-3.5" />} title="紧急停止 (Shift+Esc)" aria-label="停止" disabled={!canStop} onClick={() => void emergencyAbort()} />
        <div className="h-4 w-px mx-1.5" style={{ background: "var(--border)" }} />
        <div className="flex items-center shrink-0">
          {WIN_BUTTONS.map((btn) => (<button key={btn.key} onClick={() => void btn.run()} className={btn.cls} aria-label={btn.label} title={btn.title}>{btn.icon}</button>))}
        </div>
      </div>
    </header>
  );
}
