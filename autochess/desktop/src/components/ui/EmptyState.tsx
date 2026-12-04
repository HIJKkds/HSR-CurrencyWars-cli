import type { ReactNode } from "react";
export interface EmptyStateProps { title: ReactNode; hint?: ReactNode; action?: ReactNode }
/** 空状态：一行标题（+ 可选一行提示），高度不超过 96px */
export const EmptyState = ({ title, hint, action }: EmptyStateProps) => (
  <div className="flex flex-col items-center justify-center gap-1.5 py-5 text-center min-h-[64px] max-h-24">
    <div className="text-[12px] text-fg-2">{title}</div>
    {hint !== undefined && <div className="text-[11px] text-fg-3">{hint}</div>}
    {action}
  </div>
);
