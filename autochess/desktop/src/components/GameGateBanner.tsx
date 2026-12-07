import { AlertCircle, RefreshCw, ShieldAlert, type LucideIcon } from "lucide-react";
import { useState, type ReactNode } from "react";
import { useShallow } from "zustand/react/shallow";
import { relaunchAsAdmin } from "../services/tauriBridge";
import { useAppStore } from "../store/appStore";
import { formatError } from "../utils/format";
import { Button } from "./ui";
type Tone = "danger" | "warn";
interface Notice { key: string; tone: Tone; icon: LucideIcon; title: string; desc: string; action?: ReactNode }
const BANNER_ROW = "relative flex items-center gap-2 min-h-9 py-1.5 pl-3.5 pr-2";
const STRIPE = "absolute left-0 top-0 bottom-0 w-[3px]";
const toneColor = (tone: Tone): string => (tone === "danger" ? "var(--danger)" : "var(--warn)");
const actionBtn = (text: string, onClick: () => void, disabled: boolean, variant: "primary" | "secondary") => (
  <Button size="sm" variant={variant} onClick={onClick} disabled={disabled}>{text}</Button>
);
/** 单条最高优先级状态通知（后端失败/未连接 > 需要管理员 > 未检测到游戏 > Agent 接管 > 前台守护暂停），其余折叠为 +N。 */
export function GameGateBanner() {
  const { backendState, gameStatus, engineStatus, agentFeed, apiConnected, recheckGame, releaseAgentTakeover, setActiveTab, showToast } = useAppStore(
    useShallow((s) => ({
      backendState: s.backendState, gameStatus: s.gameStatus, engineStatus: s.engineStatus, agentFeed: s.agentFeed,
      apiConnected: s.apiConnected, recheckGame: s.recheckGame, releaseAgentTakeover: s.releaseAgentTakeover,
      setActiveTab: s.setActiveTab, showToast: s.showToast,
    })),
  );
  const [checking, setChecking] = useState(false);
  const [elevating, setElevating] = useState(false);
  const [releasing, setReleasing] = useState(false);
  const [expanded, setExpanded] = useState(false);
  const handleRecheck = async () => { setChecking(true); try { await recheckGame(); } finally { setChecking(false); } };
  const handleRelaunchAdmin = async () => {
    setElevating(true);
    try { await relaunchAsAdmin(); } catch (e) { showToast(formatError(e, "未能以管理员身份重启")); } finally { setElevating(false); }
  };
  const handleReleaseTakeover = async () => { setReleasing(true); try { await releaseAgentTakeover(); } finally { setReleasing(false); } };
  const handleCopyLogPath = async (logPath: string) => {
    try {
      await navigator.clipboard.writeText(logPath);
      showToast("已复制后端日志路径");
    } catch {
      showToast(logPath);
    }
  };
  const backendFailed = backendState.state === "failed";
  const needsAdmin = apiConnected && !gameStatus.is_admin;
  const agentTakeover = apiConnected && agentFeed.takeover === true;
  const pausedByFocus = gameStatus.detected && engineStatus.state === "running" && !gameStatus.is_foreground;
  const recheckButton = (text: string) => (
    <Button size="sm" variant="secondary" onClick={() => void handleRecheck()} disabled={checking} icon={<RefreshCw className={`w-3 h-3 ${checking ? "animate-spin" : ""}`} />}>
      {text}
    </Button>
  );
  const candidates: Array<Notice | null> = [
    backendFailed ? {
      key: "backend_failed",
      tone: "danger",
      icon: AlertCircle,
      title: "本地服务启动失败",
      desc: backendState.reason || "本地后端进程未能启动，请前往设置页查看诊断信息或日志。",
      action: (
        <div className="flex items-center gap-1.5">
          {backendState.log_path && (
            <Button size="sm" variant="secondary" onClick={() => void handleCopyLogPath(backendState.log_path!)}>复制日志路径</Button>
          )}
          <Button size="sm" variant="primary" onClick={() => setActiveTab("settings")}>前往设置</Button>
        </div>
      ),
    } : null,
    !backendFailed && !apiConnected ? {
      key: "backend", tone: "danger", icon: AlertCircle, title: "正在连接本地服务…",
      desc: "本地后端服务尚未就绪，连接成功后自动解锁控制；也可手动重试。", action: recheckButton("重新连接"),
    } : null,
    needsAdmin ? {
      key: "admin", tone: "danger", icon: ShieldAlert, title: "需要管理员权限", desc: "游戏以高权限运行时，模拟鼠标/键盘会被系统拦截（自动模式已锁定，可切换为测试模式）。",
      action: actionBtn(elevating ? "拉起授权…" : "以管理员重启", () => void handleRelaunchAdmin(), elevating, "primary"),
    } : null,
    apiConnected && !gameStatus.detected ? {
      key: "game", tone: "warn", icon: AlertCircle, title: gameStatus.window_minimized ? "游戏窗口已最小化" : "未检测到《崩坏：星穹铁道》",
      desc: gameStatus.message, action: recheckButton("重新检测"),
    } : null,
    agentTakeover ? {
      key: "agent_takeover", tone: "warn", icon: ShieldAlert, title: "Agent 接管中（已隔离内置自动对局）",
      desc: "外部 Agent 正在独占操控，内置推理模型与自动战斗已自动锁定；无需启动自动对局。",
      action: actionBtn(releasing ? "释放中…" : "释放接管", () => void handleReleaseTakeover(), releasing, "secondary"),
    } : null,
    pausedByFocus ? { key: "focus", tone: "warn", icon: AlertCircle, title: "前台安全守护生效中", desc: "当前最前窗口不是游戏，已暂停模拟操作与悬浮窗；切回游戏窗口后自动恢复。" } : null,
  ];
  const notices = candidates.filter((item): item is Notice => item !== null);
  if (notices.length === 0) return null;
  const top = notices[0];
  const extra = notices.length - 1;
  const Icon = top.icon;
  const color = toneColor(top.tone);
  const soft = top.tone === "danger" ? "var(--danger-soft)" : "var(--warn-soft)";
  const expandLabel = expanded ? "收起其余告警" : `展开其余 ${extra} 条告警`;
  return (
    <div className="relative rounded-md overflow-hidden" style={{ background: soft, border: "1px solid var(--border)" }} role="status">
      <div className={BANNER_ROW}>
        <span className={STRIPE} style={{ background: color }} />
        <Icon className="w-3.5 h-3.5 shrink-0" style={{ color }} />
        <span className="text-[12px] font-semibold shrink-0" style={{ color }}>{top.title}</span>
        <span className="text-[11px] text-fg-2 break-words min-w-0 flex-1 leading-snug">{top.desc}</span>
        {extra > 0 && (
          <button onClick={() => setExpanded((prev) => !prev)} className="text-[11px] text-fg-3 shrink-0 transition-colors hover:text-fg" aria-expanded={expanded} aria-label={expandLabel} title={expandLabel}>
            {expanded ? "收起" : `+${extra}`}
          </button>
        )}
        {top.action !== undefined && <div className="shrink-0">{top.action}</div>}
      </div>
      {expanded && extra > 0 && (
        <div style={{ borderTop: "1px solid var(--border)" }}>
          {notices.slice(1).map((item, idx) => {
            const RowIcon = item.icon;
            const rowColor = toneColor(item.tone);
            return (
              <div key={item.key} className={BANNER_ROW} style={idx > 0 ? { borderTop: "1px solid var(--border)" } : undefined}>
                <span className={STRIPE} style={{ background: rowColor }} />
                <RowIcon className="w-3.5 h-3.5 shrink-0" style={{ color: rowColor }} />
                <span className="text-[12px] font-semibold shrink-0" style={{ color: rowColor }}>{item.title}</span>
                <span className="text-[11px] text-fg-2 break-words min-w-0 flex-1 leading-snug">{item.desc}</span>
                {item.action !== undefined && <div className="shrink-0">{item.action}</div>}
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
