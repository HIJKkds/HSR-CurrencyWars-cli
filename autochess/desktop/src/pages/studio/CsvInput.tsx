import { useEffect, useState } from "react";
import type { InputHTMLAttributes } from "react";

export const splitCsv = (raw: string): string[] =>
  raw
    .split(/[,，]/)
    .map((s) => s.trim())
    .filter(Boolean);

interface CsvInputProps extends Omit<InputHTMLAttributes<HTMLInputElement>, "value" | "onChange"> {
  values: string[] | undefined;
  onChangeValues: (next: string[]) => void;
}

/**
 * 逗号分隔文本输入框：聚焦编辑期间保留用户原始输入（不吞末尾逗号/空格），
 * 实时向上游同步去空后的数组，失焦时再规范化展示为 ", " 分隔。
 */
export function CsvInput({ values, onChangeValues, onFocus, onBlur, ...rest }: CsvInputProps) {
  const joined = (values || []).join(", ");
  const [focused, setFocused] = useState(false);
  const [draft, setDraft] = useState(joined);

  useEffect(() => {
    if (!focused) setDraft(joined);
  }, [joined, focused]);

  return (
    <input
      {...rest}
      value={focused ? draft : joined}
      onFocus={(e) => {
        setFocused(true);
        setDraft(joined);
        onFocus?.(e);
      }}
      onChange={(e) => {
        const raw = e.target.value;
        setDraft(raw);
        onChangeValues(splitCsv(raw));
      }}
      onBlur={(e) => {
        setFocused(false);
        const parsed = splitCsv(e.target.value);
        setDraft(parsed.join(", "));
        onChangeValues(parsed);
        onBlur?.(e);
      }}
    />
  );
}
