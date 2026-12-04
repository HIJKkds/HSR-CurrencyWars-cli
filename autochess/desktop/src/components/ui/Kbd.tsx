import type { ReactNode } from "react";
export interface KbdProps { children: ReactNode; className?: string }
/** 真实按键提示 */
export function Kbd({ children, className = "" }: KbdProps) { return <span className={`kbd-badge ${className}`}>{children}</span>; }
