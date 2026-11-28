import { AlertCircle, RefreshCw, ShieldAlert } from "lucide-react";
import { useState } from "react";
import { relaunchAsAdmin } from "../services/tauriBridge";
import { useAppStore } from "../store/appStore";
import { formatError } from "../utils/format";

export function GameGateBanner() {
  const { gameStatus, engineStatus, apiConnected, recheckGame, showToast } = useAppStore();
  const [checking, setChecking] = useState(false);
  const [elevating, setElevating] = useState(false);

  const handleRecheck = async () => {
    setChecking(true);
    try {
      await recheckGame();
    } finally {
      setChecking(false);
    }
  };

  const handleRelaunchAdmin = async () => {
    setElevating(true);
    try {
      await relaunchAsAdmin();
    } catch (e) {
      showToast(formatError(e, "未能以管理员身份重启"));
    } finally {
      setElevating(false);
    }
  };

  const needsAdmin = apiConnected && !gameStatus.is_admin;
  const pausedByFocus = gameStatus.detected && engineStatus.state === "running" && !gameStatus.is_foreground;

  if (gameStatus.detected && !needsAdmin && !pausedByFocus) {
    return null;
  }

  return (
    <div className="space-y-2">
      {needsAdmin && (
        <div
          className="rounded-xl px-4 py-2.5 flex flex-wrap items-center justify-between gap-3"
          style={{
            border: "1px solid var(--danger)",
            background: "var(--danger-soft)",
          }}
        >
          <div className="flex items-start gap-2.5 min-w-0 flex-1">
            <ShieldAlert className="w-4 h-4 shrink-0 mt-0.5" style={{ color: "var(--danger)" }} />
            <div className="text-xs leading-relaxed min-w-0">
              <div className="font-semibold" style={{ color: "var(--danger)" }}>
                请以管理员身份启动 currency-war-desktop.exe
              </div>
              <div style={{ color: "var(--text)" }}>
                《崩坏：星穹铁道》以高权限运行，普通权限下模拟鼠标/键盘会被系统拦截。建议右键项目主文件夹下的{" "}
                <code className="font-mono-code">currency-war-desktop.exe</code> 选择「以管理员身份运行」（或在属性 → 兼容性中勾选「以管理员身份运行此程序」），也可直接点击右侧按钮切换：
              </div>
            </div>
          </div>

          <button
            onClick={() => void handleRelaunchAdmin()}
            disabled={elevating}
            className="px-3 py-1.5 rounded-lg text-xs font-medium shrink-0 transition hover:opacity-90 cursor-pointer disabled:opacity-50"
            style={{ background: "var(--danger)", color: "#ffffff" }}
          >
            {elevating ? "正在拉起授权..." : "以管理员身份重启"}
          </button>
        </div>
      )}

      {pausedByFocus && (
        <div
          className="rounded-xl px-4 py-2.5 flex items-center gap-3"
          style={{
            border: "1px solid var(--warn)",
            background: "var(--warn-soft)",
          }}
        >
          <AlertCircle className="w-4 h-4 shrink-0" style={{ color: "var(--warn)" }} />
          <div className="text-xs" style={{ color: "var(--text)" }}>
            <span className="font-semibold" style={{ color: "var(--warn)" }}>
              前台安全守护生效中：
            </span>
            当前最上方窗口不是《崩坏：星穹铁道》，已暂停模拟操作与悬浮窗显示；切回游戏窗口后自动恢复。
          </div>
        </div>
      )}

      {!gameStatus.detected && (
        <div
          className="rounded-xl px-4 py-3 flex flex-wrap items-center justify-between gap-3"
          style={{
            border: "1px solid var(--warn)",
            background: "var(--warn-soft)",
          }}
        >
          <div className="flex items-center gap-3 min-w-0">
            <div
              className="w-8 h-8 rounded-lg flex items-center justify-center shrink-0"
              style={{ background: "var(--card)", color: "var(--warn)" }}
            >
              <AlertCircle className="w-4 h-4" />
            </div>
            <div className="min-w-0">
              <div className="text-xs font-semibold">
                {apiConnected
                  ? gameStatus.window_minimized
                    ? "《崩坏：星穹铁道》窗口已最小化"
                    : "未检测到《崩坏：星穹铁道》"
                  : "正在连接本地服务..."}
              </div>
              <div className="text-xs mt-0.5" style={{ color: "var(--text-2)" }}>
                {apiConnected
                  ? `${gameStatus.message}；检测到游戏窗口后自动解锁运行并挂载右上角悬浮窗，游戏关闭时本程序将自动退出。`
                  : "正在初始化本地后端服务 (127.0.0.1:18765)，通常 3~5 秒内自动就绪。"}
              </div>
            </div>
          </div>

          <button
            onClick={() => void handleRecheck()}
            disabled={checking}
            className="px-3 py-1.5 rounded-lg text-xs font-medium inline-flex items-center gap-1.5 shrink-0 transition hover:opacity-90 cursor-pointer disabled:opacity-50"
            style={{
              background: "var(--card)",
              border: "1px solid var(--border)",
              color: "var(--text)",
            }}
          >
            <RefreshCw className={`w-3.5 h-3.5 ${checking ? "animate-spin" : ""}`} />
            <span>重新检测</span>
          </button>
        </div>
      )}
    </div>
  );
}
