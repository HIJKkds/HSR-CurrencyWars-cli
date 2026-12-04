export function formatError(err: unknown, fallback: string): string {
  if (err instanceof Error && err.message) return err.message;
  return typeof err === "string" && err.trim() ? err.trim() : fallback;
}
export function formatSeasonName(raw?: string | null): string {
  if (!raw || !raw.trim()) return "S2 入画奇航";
  return raw.replace(/_/g, " ");
}
const COST_BORDER: Record<number, string> = { 1: "#8a94a6", 2: "#52be8c", 3: "#68aee0", 4: "#a98be8", 5: "#d8b36c" };
export function costBorderColor(cost: number): string { return cost >= 5 ? COST_BORDER[5] : COST_BORDER[cost] ?? COST_BORDER[1]; }
export function formatDecodedLineup(data: unknown): string {
  if (!data || typeof data !== "object") return String(data ?? "");
  const obj = data as Record<string, unknown>;
  const parts: string[] = [];
  if (typeof obj.name === "string" && obj.name) parts.push(`阵容：${obj.name}`);
  if (typeof obj.carry === "string" && obj.carry) parts.push(`主C：${obj.carry}`);
  if (Array.isArray(obj.core_bonds) && obj.core_bonds.length > 0) parts.push(`羁绊：${obj.core_bonds.join(" / ")}`);
  if (Array.isArray(obj.heroes) && obj.heroes.length > 0) parts.push(`角色：${obj.heroes.join("、")}`);
  if (obj.formation && typeof obj.formation === "object") {
    const fm = obj.formation as Record<string, unknown>;
    const merged = [...(Array.isArray(fm.front) ? fm.front.filter(Boolean) : []), ...(Array.isArray(fm.back) ? fm.back.filter(Boolean) : [])];
    if (merged.length > 0) parts.push(`编队：${merged.join("、")}`);
  }
  return parts.length > 0 ? parts.join(" ｜ ") : JSON.stringify(data);
}
