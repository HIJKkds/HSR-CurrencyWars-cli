export interface SwitchProps { checked: boolean; onChange?: (next: boolean) => void; disabled?: boolean; label?: string; className?: string }
/** 开关：<button role="switch"> 实现，替换所有原生 checkbox */
export const Switch = ({ checked, onChange, disabled, label, className = "" }: SwitchProps) => (
  <button
    type="button" role="switch" aria-checked={checked} aria-label={label} disabled={disabled}
    onClick={() => onChange?.(!checked)}
    className={`switch border-0 p-0 ${disabled ? "opacity-40 cursor-not-allowed" : ""} ${className}`}
  />
);
