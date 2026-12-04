import type { ButtonHTMLAttributes, ReactNode } from "react";
import { Kbd } from "./Kbd";
export type ButtonVariant = "primary" | "secondary" | "ghost" | "danger";
export interface ButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> { variant?: ButtonVariant; size?: "sm" | "md"; icon?: ReactNode; kbd?: string; pressed?: boolean }
const VARIANT_CLASS: Record<ButtonVariant, string> = { primary: "btn-primary", secondary: "btn-secondary", ghost: "", danger: "btn-danger" };
export function Button({ variant = "ghost", size = "md", icon, kbd, pressed, className = "", type = "button", children, ...rest }: ButtonProps) {
  const classes = ["btn", VARIANT_CLASS[variant], size === "sm" ? "btn-sm" : "", className].filter(Boolean).join(" ");
  return (
    <button {...rest} type={type} className={classes} aria-pressed={pressed === undefined ? rest["aria-pressed"] : pressed}>
      {icon}{children}{kbd ? <Kbd>{kbd}</Kbd> : null}
    </button>
  );
}
