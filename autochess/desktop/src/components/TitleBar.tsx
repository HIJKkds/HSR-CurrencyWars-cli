import { Minus, Square, X, Search } from "lucide-react";
import { useAppStore } from "../store/appStore";
import {
  exitApp,
  minimizeWindow,
  startDraggingWindow,
  toggleMaximizeWindow,
} from "../services/tauriBridge";
import { formatSeasonName } from "../utils/format";

export function TitleBar() {
  const {
    apiConnected,
    gameStatus,
    engineStatus,
    seasonCatalog,
    hudVisible,
    toggleRun,
    captureOnce,
    toggleHud,
    emergencyAbort,
    setCmdPaletteOpen,
  } = useAppStore();

  const isRunning = engineStatus.state === "running";
  const isPaused = engineStatus.state === "paused";
  const locked = !gameStatus.detected;
  const canStop = !locked || engineStatus.state !== "idle";

  const pillStyle = !apiConnected
    ? { bg: "var(--danger-soft)", fg: "var(--danger)", text: "连接服务中", pulse: true }
    : locked
      ? { bg: "var(--warn-soft)", fg: "var(--warn)", text: "未检测到游戏", pulse: false }
      : isRunning && !gameStatus.is_foreground
        ? { bg: "var(--warn-soft)", fg: "var(--warn)", text: "未置顶暂停", pulse: false }
        : isRunning
          ? { bg: "var(--ok-soft)", fg: "var(--ok)", text: "运行中", pulse: true }
          : isPaused
            ? { bg: "var(--accent-soft)", fg: "var(--accent)", text: "已暂停", pulse: false }
            : { bg: "var(--accent-soft)", fg: "var(--accent)", text: "已连接游戏", pulse: false };

  const seasonLabel = formatSeasonName(seasonCatalog?.season_name);

  return (
    <header
      className="h-11 px-3.5 flex items-center justify-between select-none shrink-0"
      style={{ background: "var(--shell)", borderBottom: "1px solid var(--border)" }}
      onMouseDown={(e) => {
        if ((e.target as HTMLElement).closest("button")) return;
        void startDraggingWindow();
      }}
    >
      <div className="flex items-center gap-2.5 min-w-0">
        <div
          className="w-6 h-6 rounded-md flex items-center justify-center text-xs font-semibold shrink-0"
          style={{ background: "var(--accent-soft)", color: "var(--accent)" }}
        >
          币
        </div>
        <span className="text-xs font-semibold shrink-0">货币战争</span>
        <span
          className="text-[11px] px-1.5 py-0.5 rounded shrink-0"
          style={{ background: "var(--inset)", color: "var(--text-3)" }}
        >
          {seasonLabel}
        </span>
        <div className="h-3.5 w-px mx-0.5 shrink-0" style={{ background: "var(--border)" }} />
        <div
          className="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-xs shrink-0"
          style={{ background: pillStyle.bg, color: pillStyle.fg }}
        >
          <span
            className={`w-1.5 h-1.5 rounded-full ${pillStyle.pulse ? "dot-pulse" : ""}`}
            style={{ background: pillStyle.fg }}
          />
          <span className="font-medium">{pillStyle.text}</span>
        </div>
      </div>

      <button
        onClick={() => setCmdPaletteOpen(true)}
        className="hidden md:flex items-center justify-between w-52 px-2.5 py-1 rounded-lg text-xs transition hover:opacity-85 cursor-pointer"
        style={{
          background: "var(--inset)",
          border: "1px solid var(--border)",
          color: "var(--text-3)",
        }}
      >
        <span className="inline-flex items-center gap-1.5">
          <Search className="w-3.5 h-3.5" />
          <span>搜索功能或角色...</span>
        </span>
        <span className="kbd-badge">Ctrl K</span>
      </button>

      <div className="flex items-center gap-1.5 shrink-0">
        <button
          disabled={locked}
          onClick={() => void toggleRun()}
          className="px-2.5 py-1 rounded-lg text-xs font-medium inline-flex items-center gap-1.5 transition cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed"
          style={{ background: "var(--accent)", color: "var(--accent-fg)" }}
          title={locked ? "请先启动《崩坏：星穹铁道》" : "开始或暂停自动对局"}
        >
          <span>{isRunning ? "暂停" : isPaused ? "继续" : "开始运行"}</span>
          <span className="opacity-70 text-[11px] font-mono-code">F7</span>
        </button>

        <button
          disabled={locked}
          onClick={() => void captureOnce()}
          className="px-2 py-1 rounded-lg text-xs transition cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed"
          style={{
            background: "var(--card)",
            border: "1px solid var(--border)",
            color: "var(--text-2)",
          }}
        >
          截图识别 <span className="opacity-60 font-mono-code">F8</span>
        </button>

        <button
          disabled={locked}
          onClick={() => void toggleHud()}
          className="px-2 py-1 rounded-lg text-xs transition cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed"
          style={{
            background: hudVisible ? "var(--accent-soft)" : "var(--card)",
            border: `1px solid ${hudVisible ? "var(--accent)" : "var(--border)"}`,
            color: hudVisible ? "var(--accent)" : "var(--text-2)",
          }}
        >
          悬浮窗 <span className="opacity-60 font-mono-code">F9</span>
        </button>

        <button
          disabled={!canStop}
          onClick={() => void emergencyAbort()}
          className="px-2 py-1 rounded-lg text-xs font-medium transition cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed"
          style={{ background: "var(--danger-soft)", color: "var(--danger)" }}
          title="Shift+Esc 紧急停止"
        >
          停止
        </button>

        <div className="h-3.5 w-px mx-1" style={{ background: "var(--border)" }} />

        <div className="flex items-center gap-0.5" style={{ color: "var(--text-3)" }}>
          <button
            onClick={() => void minimizeWindow()}
            className="w-7 h-7 rounded-md flex items-center justify-center hover:bg-black/10 transition cursor-pointer"
            aria-label="最小化"
          >
            <Minus className="w-3.5 h-3.5" />
          </button>
          <button
            onClick={() => void toggleMaximizeWindow()}
            className="w-7 h-7 rounded-md flex items-center justify-center hover:bg-black/10 transition cursor-pointer"
            aria-label="最大化"
          >
            <Square className="w-3 h-3" />
          </button>
          <button
            onClick={() => void exitApp()}
            className="w-7 h-7 rounded-md flex items-center justify-center hover:bg-red-500/20 hover:text-red-400 transition cursor-pointer"
            aria-label="退出程序"
            title="彻底关闭程序与后台服务"
          >
            <X className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>
    </header>
  );
}
