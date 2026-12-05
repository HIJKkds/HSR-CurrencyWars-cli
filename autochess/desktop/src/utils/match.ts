import type { ActiveBondItem, LineupModelStatus, MatchState } from "../types/api";
/** 当前位面索引（0/1/2，未知 -1）：先看 stage 前缀，再用 current_boss 在 match_bosses 的序号兜底 */
export function getActivePlaneIdx(ms: MatchState): number {
  const stage = ms.stage || "";
  for (let i = 0; i < 3; i += 1) if (stage.startsWith(`${i + 1}-`)) return i;
  const currentBoss = ms.current_boss || "";
  if (currentBoss) {
    const idx = (ms.match_bosses || []).findIndex((b) => Boolean(b) && b === currentBoss);
    if (idx >= 0) return idx;
  }
  return -1;
}
export function clampPct(value: number): number { return Number.isFinite(value) ? Math.max(0, Math.min(100, value)) : 0; }
export function bondPct(bond: ActiveBondItem): number {
  if (bond.count <= 0) return 0;
  return !bond.next_tier || bond.next_tier <= 0 ? 100 : clampPct(Math.round((bond.count / bond.next_tier) * 100));
}
export function bondReached(bond: ActiveBondItem): boolean {
  if (bond.active_tier > 0) return true;
  if (bond.count <= 0) return false;
  return !bond.next_tier || bond.next_tier <= 0 || bond.count >= bond.next_tier;
}
export function supportBonds(model: LineupModelStatus | null | undefined): string[] {
  if (!model) return [];
  if (model.support_bonds && model.support_bonds.length > 0) return model.support_bonds;
  return model.support_bond ? [model.support_bond] : [];
}
export function isOfflineTestMode(
  gameDetected: boolean,
  matchState: Pick<MatchState, "stage" | "action_hint" | "updated_at" | "shop_slots" | "active_bonds" | "field_units" | "bench_units">,
): boolean {
  if (gameDetected) return false;
  return Boolean(
    matchState.stage ||
      matchState.action_hint ||
      matchState.updated_at > 0 ||
      (matchState.shop_slots?.length ?? 0) > 0 ||
      (matchState.active_bonds?.length ?? 0) > 0 ||
      (matchState.field_units?.length ?? 0) > 0 ||
      (matchState.bench_units?.length ?? 0) > 0,
  );
}
