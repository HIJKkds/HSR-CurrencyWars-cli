import { X } from "lucide-react";
import { useAppStore } from "../../store/appStore";
/** 全局 Toast：位于右下角，避免遮挡顶部 GameGateBanner，支持点击关闭 */
export function Toast() {
  const toast = useAppStore((s) => s.toast);
  const clearToast = useAppStore((s) => s.clearToast);
  if (!toast) return null;
  return (
    <div
      key={toast}
      role="status"
      aria-live="polite"
      className="anim-pop fixed bottom-4 right-4 z-50 max-w-[360px] pl-3 pr-2 py-2 rounded-md text-[12px] text-fg flex items-start gap-2"
      style={{ background: "var(--raised)", border: "1px solid var(--border-top)", boxShadow: "var(--shadow-pop)" }}
    >
      <span className="flex-1 break-words leading-snug">{toast}</span>
      <button
        type="button"
        onClick={clearToast}
        aria-label="关闭提示"
        title="关闭提示"
        className="w-4 h-4 mt-0.5 shrink-0 flex items-center justify-center rounded text-fg-3 transition-colors hover:text-fg hover:bg-[var(--hover)]"
      >
        <X className="w-3 h-3" />
      </button>
    </div>
  );
}
