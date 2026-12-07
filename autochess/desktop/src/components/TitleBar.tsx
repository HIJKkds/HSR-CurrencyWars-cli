import { Camera, LoaderCircle, Minus, OctagonX, PanelTopOpen, Pause, Play, Search, Square, X } from "lucide-react";
import { useEffect, useState } from "react";
import { useShallow } from "zustand/react/shallow";
import { exitApp, minimizeWindow, startDraggingWindow, toggleMaximizeWindow } from "../services/tauriBridge";
import { useAppStore } from "../store/appStore";
import type { BackendState, EngineState } from "../types/api";
import { formatSeasonName } from "../utils/format";
import { Button, Kbd } from "./ui";
const WIN_BTN = "w-10 h-10 flex items-center justify-center text-fg-3 transition-colors hover:bg-[var(--hover)] hover:text-fg";
const CLOSE_BTN = "w-10 h-10 flex items-center justify-center text-fg-3 transition-colors hover:bg-[#c42b1c] hover:text-white";
function resolveStatus(
  backendState: BackendState,
  apiConnected: boolean,
  detected: boolean,
  agentTakeover: boolean,
  engineState: EngineState,
  foreground: boolean,
) {
  if (backendState.state === "failed") return { bg: "var(--danger-soft)", fg: "var(--danger)", text: "服务启动失败", pulse: false };
  if (!apiConnected) return { bg: "var(--danger-soft)", fg: "var(--danger)", text: "连接服务中", pulse: true };
  if (!detected) return { bg: "var(--warn-soft)", fg: "var(--warn)", text: "未检测到游戏", pulse: false };
  if (agentTakeover) return { bg: "var(--accent-soft)", fg: "var(--accent)", text: "Agent 接管中", pulse: true };
  if (engineState === "starting") return { bg: "var(--accent-soft)", fg: "var(--accent)", text: "引擎启动中", pulse: true };
  if (engineState === "stopping") return { bg: "var(--warn-soft)", fg: "var(--warn)", text: "引擎停止中", pulse: true };
  if (engineState === "aborted") return { bg: "var(--warn-soft)", fg: "var(--warn)", text: "已急停", pulse: false };
  if (engineState === "error") return { bg: "var(--danger-soft)", fg: "var(--danger)", text: "引擎异常", pulse: false };
  if (engineState === "running" && !foreground) return { bg: "var(--warn-soft)", fg: "var(--warn)", text: "未置顶暂停", pulse: false };
  if (engineState === "running") return { bg: "var(--ok-soft)", fg: "var(--ok)", text: "运行中", pulse: true };
  if (engineState === "paused") return { bg: "var(--accent-soft)", fg: "var(--accent)", text: "已暂停", pulse: false };
  return { bg: "var(--accent-soft)", fg: "var(--accent)", text: "已连接游戏", pulse: false };
}
export function TitleBar() {
  const {
    apiConnected, backendState, gameStatus, engineStatus, agentFeed, seasonCatalog, preferences, hudVisible,
    dryRunMode, targetMatches, pendingAction, setDryRunMode, setTargetMatches, setActiveTab,
    toggleRun, captureOnce, toggleHud, emergencyAbort, setCmdPaletteOpen,
  } = useAppStore(
    useShallow((s) => ({
      apiConnected: s.apiConnected, backendState: s.backendState, gameStatus: s.gameStatus, engineStatus: s.engineStatus,
      agentFeed: s.agentFeed, seasonCatalog: s.seasonCatalog, preferences: s.preferences, hudVisible: s.hudVisible,
      dryRunMode: s.dryRunMode, targetMatches: s.targetMatches, pendingAction: s.pendingAction,
      setDryRunMode: s.setDryRunMode, setTargetMatches: s.setTargetMatches, setActiveTab: s.setActiveTab,
      toggleRun: s.toggleRun, captureOnce: s.captureOnce, toggleHud: s.toggleHud,
      emergencyAbort: s.emergencyAbort, setCmdPaletteOpen: s.setCmdPaletteOpen,
    })),
  );
  const [matchesDraft, setMatchesDraft] = useState(() => (targetMatches > 0 ? String(targetMatches) : ""));
  const [confirmModal, setConfirmModal] = useState<"live" | "close" | null>(null);
  useEffect(() => {
    setMatchesDraft(targetMatches > 0 ? String(targetMatches) : "");
  }, [targetMatches]);
  useEffect(() => {
    if (!confirmModal) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setConfirmModal(null);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [confirmModal]);
  const isRunning = engineStatus.state === "running", isPaused = engineStatus.state === "paused";
  const isStarting = engineStatus.state === "starting", isStopping = engineStatus.state === "stopping";
  const isTransitioning = isStarting || isStopping;
  const isActiveOrStarting = isRunning || isPaused || isStarting;
  const effectiveDryRun = isActiveOrStarting || isStopping ? engineStatus.dry_run : dryRunMode;
  const agentTakeover = agentFeed.takeover === true;
  const offline = !apiConnected;
  const locked = offline || !gameStatus.detected;
  const runBlocked = locked || isTransitioning || (agentTakeover && !isRunning && !isPaused);
  const canStop = isRunning || isPaused || isTransitioning;
  const busy = isTransitioning || pendingAction !== null;
  const status = resolveStatus(backendState, apiConnected, gameStatus.detected, agentTakeover, engineStatus.state, gameStatus.is_foreground);
  const runLabel = isStarting ? "启动中…" : isStopping ? "停止中…" : isRunning ? "暂停" : isPaused ? "继续" : "开始";
  const hk = preferences.hotkeys;
  const toggleRunKey = hk.toggle_run || "F7";
  const captureKey = hk.capture || "F8";
  const hudKey = hk.toggle_hud || "F9";
  const abortKey = hk.emergency_abort || "Shift+Esc";
  const commitMatchesDraft = () => {
    const parsed = matchesDraft.trim() === "" ? 0 : Number(matchesDraft.trim());
    const clamped = Number.isFinite(parsed) ? Math.max(0, Math.min(999, Math.trunc(parsed))) : 0;
    setTargetMatches(clamped);
    setMatchesDraft(clamped > 0 ? String(clamped) : "");
  };
  const handleCloseClick = () => {
    if (isActiveOrStarting) {
      setConfirmModal("close");
      return;
    }
    void exitApp();
  };
  const winButtons = [
    { key: "min", label: "最小化", title: "最小化", cls: WIN_BTN, icon: <Minus className="w-3.5 h-3.5" />, run: () => void minimizeWindow() },
    { key: "max", label: "最大化", title: "最大化 / 还原", cls: WIN_BTN, icon: <Square className="w-3 h-3" />, run: () => void toggleMaximizeWindow() },
    { key: "close", label: "退出程序", title: "彻底关闭程序与后台服务", cls: CLOSE_BTN, icon: <X className="w-3.5 h-3.5" />, run: handleCloseClick },
  ];
  return (
    <>
      <header
        className="h-10 pl-3 flex items-center gap-2 lg:gap-3 select-none shrink-0 overflow-hidden"
        style={{ background: "var(--shell)", borderBottom: "1px solid var(--border)" }}
        onMouseDown={(e) => {
          if (e.button !== 0) return;
          const el = e.target as HTMLElement;
          if (el.closest("button, input, label")) return;
          void startDraggingWindow();
        }}
      >
        <div className="flex items-center gap-2 min-w-0 shrink">
          <div className="w-5 h-5 rounded-[4px] flex items-center justify-center text-[11px] font-semibold shrink-0" style={{ background: "var(--accent-soft)", color: "var(--accent)" }}>币</div>
          <span className="text-[12px] font-semibold shrink-0">货币战争</span>
          <span className="hidden xl:inline text-[11px] text-fg-3 truncate max-w-[130px]">{formatSeasonName(seasonCatalog?.season_name)}</span>
          <button
            type="button"
            onClick={() => { if (backendState.state === "failed") setActiveTab("settings"); }}
            title={backendState.state === "failed" ? (backendState.reason || "点击前往设置页排查") : status.text}
            className={`hidden sm:inline-flex items-center gap-1.5 h-[18px] px-2 rounded-full text-[11px] shrink-0 ${backendState.state === "failed" ? "cursor-pointer hover:opacity-85" : "cursor-default"}`}
            style={{ background: status.bg, color: status.fg }}
          >
            <span className={`w-1.5 h-1.5 rounded-full shrink-0 ${status.pulse ? "dot-pulse" : ""}`} style={{ background: status.fg }} />
            <span className="truncate">{status.text}</span>
          </button>
        </div>
        <button
          type="button"
          onClick={() => setCmdPaletteOpen(true)}
          title="命令面板 (Ctrl K)"
          className="hidden md:flex items-center justify-between gap-2 min-w-0 flex-1 max-w-[220px] h-7 px-2 rounded-md text-[11px] text-fg-3 mx-auto transition-colors hover:text-fg-2"
          style={{ background: "var(--inset)", border: "1px solid var(--border)" }}
        >
          <span className="inline-flex items-center gap-1.5 min-w-0"><Search className="w-3 h-3 shrink-0" /><span className="truncate">搜索功能或角色…</span></span>
          <Kbd>Ctrl K</Kbd>
        </button>
        <div className="flex items-center gap-1 ml-auto shrink-0">
          <label
            title={isActiveOrStarting ? `当前定量进度：${engineStatus.matches_started ?? 0}/${engineStatus.target_matches || "∞"} 局` : "定量对局数（留空或 0 表示无限局，达到设定局数后自动暂停）"}
            className="hidden sm:inline-flex items-center gap-1 h-7 px-1.5 rounded-md text-[11px] text-fg-2 shrink-0"
            style={{ background: "var(--inset)", border: "1px solid var(--border)" }}
          >
            <span className="text-fg-3">局数</span>
            {isActiveOrStarting || isStopping ? (
              <span className="font-mono text-[11px] px-0.5">
                {(engineStatus.target_matches ?? 0) > 0 ? `${engineStatus.matches_started ?? 0}/${engineStatus.target_matches}` : "∞"}
              </span>
            ) : (
              <input
                type="text"
                inputMode="numeric"
                placeholder="∞"
                value={matchesDraft}
                disabled={isTransitioning}
                onChange={(e) => setMatchesDraft(e.target.value.replace(/\D/g, "").slice(0, 3))}
                onBlur={commitMatchesDraft}
                onKeyDown={(e) => {
                  if (e.key === "Enter") {
                    commitMatchesDraft();
                    e.currentTarget.blur();
                  }
                }}
                aria-label="定量对局数"
                className="w-9 bg-transparent text-center font-mono text-[11px] text-fg placeholder:text-fg-3 outline-none"
              />
            )}
          </label>
          <button
            type="button"
            disabled={isActiveOrStarting || isTransitioning}
            onClick={() => {
              if (effectiveDryRun) {
                setConfirmModal("live");
                return;
              }
              setDryRunMode(true);
            }}
            title={effectiveDryRun ? "当前为测试模式（仅识别与决策，不控制键鼠）；点击切换为自动模式" : "当前为自动模式（真实控制键鼠）；点击切换为测试模式"}
            className="h-7 px-2 rounded-md text-[11px] font-medium shrink-0 transition-colors disabled:opacity-50"
            style={{
              background: effectiveDryRun ? "var(--warn-soft)" : "var(--inset)",
              color: effectiveDryRun ? "var(--warn)" : "var(--fg-2)",
              border: "1px solid var(--border)",
            }}
          >
            {effectiveDryRun ? "测试模式" : "自动模式"}
          </button>
          <Button
            variant="primary"
            onClick={() => void toggleRun()}
            disabled={runBlocked || pendingAction !== null}
            title={
              backendState.state === "failed" ? (backendState.reason || "本地后端启动失败")
                : offline ? "正在连接本地后端服务，请稍候"
                  : !gameStatus.detected ? "请先启动《崩坏：星穹铁道》"
                    : isTransitioning ? engineStatus.text || "引擎状态切换中，请稍候"
                      : agentTakeover ? engineStatus.block_reason || "Agent 接管中，已隔离内置自动对局"
                        : effectiveDryRun ? `测试模式开始 / 暂停 (${toggleRunKey})`
                          : `开始 / 暂停自动对局 (${toggleRunKey})`
            }
            icon={isTransitioning ? <LoaderCircle className="w-3.5 h-3.5 animate-spin" /> : isRunning ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
            kbd={toggleRunKey}
          >
            <span className="hidden lg:inline">{pendingAction === "toggleRun" ? "处理中…" : runLabel}</span>
          </Button>
          <Button
            className="btn-icon"
            icon={<Camera className="w-3.5 h-3.5" />}
            title={offline ? "正在连接本地后端服务" : isTransitioning ? "引擎状态切换中，暂不可截图" : `截图识别 (${captureKey})`}
            aria-label="截图识别"
            disabled={locked || busy}
            onClick={() => void captureOnce()}
          />
          <Button
            className="btn-icon"
            icon={<PanelTopOpen className="w-3.5 h-3.5" />}
            pressed={hudVisible}
            title={`显示 / 隐藏悬浮窗 (${hudKey})`}
            aria-label="悬浮窗"
            disabled={locked}
            onClick={() => void toggleHud()}
          />
          <Button
            variant="danger"
            className="btn-icon"
            icon={<OctagonX className="w-3.5 h-3.5" />}
            title={canStop ? `紧急停止 (${abortKey})` : "引擎未在运行"}
            aria-label="停止"
            disabled={!canStop}
            onClick={() => void emergencyAbort()}
          />
          <div className="h-4 w-px mx-1.5" style={{ background: "var(--border)" }} />
          <div className="flex items-center shrink-0">
            {winButtons.map((btn) => (
              <button key={btn.key} type="button" onClick={btn.run} className={btn.cls} aria-label={btn.label} title={btn.title}>{btn.icon}</button>
            ))}
          </div>
        </div>
      </header>
      {confirmModal !== null && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center px-4"
          style={{ background: "rgba(0, 0, 0, 0.5)" }}
          onClick={(e) => { if (e.target === e.currentTarget) setConfirmModal(null); }}
        >
          <div
            className="anim-pop w-full max-w-sm rounded-lg p-4 space-y-3"
            style={{ background: "var(--raised)", border: "1px solid var(--border-top)", boxShadow: "var(--shadow-pop)" }}
            role="dialog"
            aria-modal="true"
            aria-label={confirmModal === "live" ? "确认切换为自动模式" : "确认退出程序"}
          >
            <div className="text-[13px] font-semibold text-fg">
              {confirmModal === "live" ? "切换为自动模式" : "退出程序确认"}
            </div>
            <p className="text-[12px] text-fg-2 leading-relaxed">
              {confirmModal === "live"
                ? `关闭测试模式后将真实控制键鼠操作游戏（随时可按 ${abortKey} 急停），确认切换为自动模式？`
                : "当前自动对局正在运行或已暂停，退出程序将同时停止后台服务，确认继续退出？"}
            </p>
            <div className="flex items-center justify-end gap-2 pt-1">
              <Button size="sm" variant="secondary" onClick={() => setConfirmModal(null)}>取消</Button>
              <Button
                size="sm"
                variant={confirmModal === "close" ? "danger" : "primary"}
                onClick={() => {
                  const action = confirmModal;
                  setConfirmModal(null);
                  if (action === "live") setDryRunMode(false);
                  else void exitApp();
                }}
              >
                {confirmModal === "live" ? "确认切换" : "确认退出"}
              </Button>
            </div>
          </div>
        </div>
      )}
    </>
  );
}
