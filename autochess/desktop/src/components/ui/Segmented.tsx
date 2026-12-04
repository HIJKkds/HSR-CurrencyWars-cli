import { useRef } from "react";
export interface SegmentedProps<T extends string> {
  value: T; options: ReadonlyArray<readonly [T, string]>; onChange: (value: T) => void; className?: string; ariaLabel?: string;
}
/** 分段控件：.seg 类 + role=tablist，左右方向键切换 */
export function Segmented<T extends string>({ value, options, onChange, className = "", ariaLabel }: SegmentedProps<T>) {
  const refs = useRef<Array<HTMLButtonElement | null>>([]);
  return (
    <div role="tablist" aria-label={ariaLabel} className={`seg ${className}`}>
      {options.map(([key, label], idx) => (
        <button
          key={key} type="button" role="tab"
          ref={(el) => { refs.current[idx] = el; }}
          aria-selected={value === key} tabIndex={value === key ? 0 : -1}
          onClick={() => onChange(key)}
          onKeyDown={(e) => {
            if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
            e.preventDefault();
            const next = (idx + (e.key === "ArrowRight" ? 1 : -1) + options.length) % options.length;
            onChange(options[next][0]); refs.current[next]?.focus();
          }}
        >
          {label}
        </button>
      ))}
    </div>
  );
}
