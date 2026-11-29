/**
 * utils/format.ts - 前端公共格式化与颜色工具函数
 */

export function formatError(err: unknown, fallback: string): string {
  if (err instanceof Error && err.message) {
    return err.message;
  }
  if (typeof err === "string" && err.trim()) {
    return err.trim();
  }
  return fallback;
}

export function formatSeasonName(raw?: string | null): string {
  if (!raw || !raw.trim()) return "S2 入画奇航";
  return raw.replace(/_/g, " ");
}

export function costBorderColor(cost: number): string {
  if (cost >= 5) return "#d8b36c";
  if (cost === 4) return "#a98be8";
  if (cost === 3) return "#68aee0";
  if (cost === 2) return "#52be8c";
  return "#8a94a6";
}

export function formatDecodedLineup(data: unknown): string {
  if (!data || typeof data !== "object") {
    return String(data ?? "");
  }
  const obj = data as Record<string, unknown>;
  const parts: string[] = [];

  if (typeof obj.name === "string" && obj.name) {
    parts.push(`阵容：${obj.name}`);
  }
  if (typeof obj.carry === "string" && obj.carry) {
    parts.push(`主C：${obj.carry}`);
  }
  if (Array.isArray(obj.core_bonds) && obj.core_bonds.length > 0) {
    parts.push(`羁绊：${obj.core_bonds.join(" / ")}`);
  }
  if (Array.isArray(obj.heroes) && obj.heroes.length > 0) {
    parts.push(`角色：${obj.heroes.join("、")}`);
  }
  if (obj.formation && typeof obj.formation === "object") {
    const fm = obj.formation as Record<string, unknown>;
    const front = Array.isArray(fm.front) ? fm.front.filter(Boolean) : [];
    const back = Array.isArray(fm.back) ? fm.back.filter(Boolean) : [];
    const merged = [...front, ...back];
    if (merged.length > 0) {
      parts.push(`编队：${merged.join("、")}`);
    }
  }
  return parts.length > 0 ? parts.join(" ｜ ") : JSON.stringify(data);
}
