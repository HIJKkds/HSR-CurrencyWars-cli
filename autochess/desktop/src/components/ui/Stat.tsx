import type { ReactNode } from "react";
export type StatTone = "default" | "accent" | "ok" | "warn" | "danger";
const TONE_CLASS: Record<StatTone, string> = { default: "text-fg", accent: "text-accent", ok: "text-ok", warn: "text-warn", danger: "text-danger" };
export interface StatProps { label: ReactNode; value: ReactNode; sub?: ReactNode; tone?: StatTone }
/** 指标单元：标签 11px fg-3，数值 20px/600 tabular */
export const Stat = ({ label, value, sub, tone = "default" }: StatProps) => (
  <div className="min-w-0">
    <div className="text-[11px] text-fg-3 truncate">{label}</div>
    <div className={`mt-0.5 text-[20px] font-semibold leading-tight num truncate ${TONE_CLASS[tone]}`}>{value}</div>
    {sub !== undefined && <div className="mt-0.5 text-[11px] text-fg-3 truncate">{sub}</div>}
  </div>
);
