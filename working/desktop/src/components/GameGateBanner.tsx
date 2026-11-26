import { AlertCircle, RefreshCw } from "lucide-react";
import { useState } from "react";
import { useAppStore } from "../store/appStore";

export function GameGateBanner() {
  const { gameStatus, apiConnected, recheckGame } = useAppStore();
  const [checking, setChecking] = useState(false);

  if (gameStatus.detected) return null;

  const handleRecheck = async () => {
    setChecking(true);
    try {
      await recheckGame();
    } finally {
      setChecking(false);
    }
  };

  return (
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
              ? `${gameStatus.message}；检测到游戏窗口后自动解锁运行，在此期间仍可调整策略与设置。`
              : "请确认已通过启动脚本拉起本地后端服务 (127.0.0.1:18765)。"}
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
  );
}
