import { clampPct } from "../../utils/match";
export type MeterTone = "ok" | "accent" | "warn" | "danger" | "muted";
const TONE_BG: Record<MeterTone, string> = { ok: "var(--ok)", accent: "var(--accent)", warn: "var(--warn)", danger: "var(--danger)", muted: "var(--text-4)" };
export interface MeterProps { pct: number; tone?: MeterTone; className?: string; height?: number }
/** 数值条：.meter 类，宽度按百分比过渡 */
export const Meter = ({ pct, tone = "ok", className = "", height }: MeterProps) => (
  <div className={`meter ${className}`} style={height === undefined ? undefined : { height }}>
    <i style={{ width: `${clampPct(pct)}%`, background: TONE_BG[tone] }} />
  </div>
);
