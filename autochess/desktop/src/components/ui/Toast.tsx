import { useAppStore } from "../../store/appStore";
/** 全局 Toast：位于标题栏下方右侧，避开底部日志抽屉 */
export function Toast() {
  const toast = useAppStore((s) => s.toast);
  if (!toast) return null;
  return (
    <div key={toast} role="status" aria-live="polite"
      className="anim-pop fixed top-12 right-4 z-50 max-w-[360px] px-3 py-2 rounded-md text-[12px] text-fg"
      style={{ background: "var(--raised)", border: "1px solid var(--border-top)", boxShadow: "var(--shadow-pop)" }}>
      {toast}
    </div>
  );
}
