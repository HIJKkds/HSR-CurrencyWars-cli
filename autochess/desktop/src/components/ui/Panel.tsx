import type { ReactNode } from "react";
export interface PanelProps { title?: ReactNode; meta?: ReactNode; actions?: ReactNode; children: ReactNode; className?: string; bodyClassName?: string }
/** 卡片：头部固定 36px（标题 13px/600 + meta 11px fg-3 + 右侧 actions），内容区 padding 12px */
export function Panel({ title, meta, actions, children, className = "", bodyClassName = "" }: PanelProps) {
  const hasHeader = title !== undefined || actions !== undefined;
  return (
    <section className={`card flex flex-col ${className}`}>
      {hasHeader && (
        <header className="h-9 px-3 flex items-center justify-between gap-2 min-w-0 shrink-0">
          <div className="flex items-baseline gap-2 min-w-0">
            {title !== undefined && <h2 className="text-[13px] font-semibold text-fg truncate">{title}</h2>}
            {meta !== undefined && <span className="text-[11px] text-fg-3 truncate shrink-0">{meta}</span>}
          </div>
          {actions !== undefined && <div className="flex items-center gap-1.5 shrink-0">{actions}</div>}
        </header>
      )}
      <div className={`flex-1 px-3 pb-3 ${hasHeader ? "" : "pt-3"} ${bodyClassName}`}>{children}</div>
    </section>
  );
}
