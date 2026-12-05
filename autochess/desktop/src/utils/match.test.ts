import type { ActiveBondItem, LineupModelStatus, MatchState } from "../types/api";
import { bondPct, bondReached, clampPct, getActivePlaneIdx, isOfflineTestMode, supportBonds } from "./match.ts";
interface NodeTestApi { test: (name: string, fn: () => void | Promise<void>) => void }
interface NodeAssertApi { default: { deepEqual(a: unknown, b: unknown, m?: string): void; equal(a: unknown, b: unknown, m?: string): void; ok(v: unknown, m?: string): void; throws(fn: () => unknown, m?: string): void } }
const testModuleId: string = "node:test", assertModuleId: string = "node:assert/strict";
const testApi = (await import(testModuleId)) as NodeTestApi;
const assertApi = (await import(assertModuleId)) as NodeAssertApi;
const { test } = testApi;
const assert = assertApi.default;
const BOND_BASE: ActiveBondItem = { id: "bond", name: "示例羁绊", count: 0, active_tier: 0, next_tier: 0, thresholds: [], is_single: false };
const makeBond = (patch: Partial<ActiveBondItem>): ActiveBondItem => ({ ...BOND_BASE, ...patch });
const MATCH_BASE: MatchState = {
  stage: "", phase: "", round: 0, gold: 0, interest: 0, hp: 0, streak: 0, level: 0, board_count: 0, board_cap: 0, bench_count: 0, bench_cap: 0,
  partner: "", partner_name: "", match_bosses: [], current_boss: "", enemy_affixes: [], action_hint: "", field_units: [], bench_units: [], active_bonds: [],
  shop_slots: [], shop_highlights: {}, gold_history: [], updated_at: 0,
};
const makeMatch = (patch: Partial<MatchState>): MatchState => ({ ...MATCH_BASE, ...patch });
const LINEUP_BASE: LineupModelStatus = {
  available: false, guides_count: 0, model_type: "", exported_at: "", val_metrics: {}, main_bond: "", support_bond: "", support_bonds: [], active_guide_summary: {},
  boss_counter_plan: { match_bosses: [], active_count: 0, need_healer: false, need_cleanse: false, counter_bonds: [], avoid_bonds: [], alerts: [] },
  lineup_commitment: {},
};
const makeLineup = (patch: Partial<LineupModelStatus>): LineupModelStatus => ({ ...LINEUP_BASE, ...patch });
test("getActivePlaneIdx: stage 前缀 1-/2-/3- 映射 0/1/2，严格起始且优先于首领兜底", () => {
  assert.equal(getActivePlaneIdx(makeMatch({ stage: "1-2" })), 0); assert.equal(getActivePlaneIdx(makeMatch({ stage: "2-3" })), 1);
  assert.equal(getActivePlaneIdx(makeMatch({ stage: "3-1" })), 2); assert.equal(getActivePlaneIdx(makeMatch({ stage: "2-3", phase: "combat" })), 1);
  assert.equal(getActivePlaneIdx(makeMatch({ stage: "2-1", match_bosses: ["A"], current_boss: "A" })), 1);
  assert.equal(getActivePlaneIdx(makeMatch({ stage: "12-3" })), -1); assert.equal(getActivePlaneIdx(makeMatch({ stage: " 2-3" })), -1);
  assert.equal(getActivePlaneIdx(makeMatch({ stage: "0-1" })), -1); assert.equal(getActivePlaneIdx(makeMatch({ stage: "4-1" })), -1);
});
test("getActivePlaneIdx: stage 无法识别时用 current_boss 在 match_bosses 的序号兜底", () => {
  assert.equal(getActivePlaneIdx(makeMatch({ stage: "", match_bosses: ["A", "B", "C"], current_boss: "C" })), 2);
  assert.equal(getActivePlaneIdx(makeMatch({ stage: "?", match_bosses: ["A", "B", "C"], current_boss: "B" })), 1);
  assert.equal(getActivePlaneIdx(makeMatch({ match_bosses: [null, "", "C"], current_boss: "C" })), 2);
  assert.equal(getActivePlaneIdx(makeMatch({ match_bosses: ["A", "B", "A"], current_boss: "A" })), 0);
});
test("getActivePlaneIdx: 完全未知返回 -1（不改写成 0），undefined 字段按未知处理", () => {
  assert.equal(getActivePlaneIdx(makeMatch({})), -1);
  assert.equal(getActivePlaneIdx(makeMatch({ match_bosses: ["", "", ""], current_boss: "" })), -1);
  assert.equal(getActivePlaneIdx(makeMatch({ match_bosses: ["A", "B"], current_boss: "Z" })), -1);
  const broken = { ...MATCH_BASE, stage: undefined, current_boss: undefined, match_bosses: undefined } as unknown as MatchState;
  assert.equal(getActivePlaneIdx(broken), -1);
});
test("clampPct: 区间内原样返回（含小数），越界钳制，NaN/±Infinity 归一为 0", () => {
  assert.equal(clampPct(0), 0); assert.equal(clampPct(0.5), 0.5); assert.equal(clampPct(33.3), 33.3); assert.equal(clampPct(33.4), 33.4); assert.equal(clampPct(100), 100);
  assert.equal(clampPct(-0.1), 0); assert.equal(clampPct(-9999), 0); assert.equal(clampPct(100.1), 100); assert.equal(clampPct(1e9), 100);
  assert.equal(clampPct(Number.NaN), 0); assert.equal(clampPct(Number.POSITIVE_INFINITY), 0); assert.equal(clampPct(Number.NEGATIVE_INFINITY), 0);
});
test("bondPct: 按 count/next_tier 四舍五入为整数百分比，count<=0 恒为 0%，有数量且无下一档封顶 100%", () => {
  assert.equal(bondPct(makeBond({ count: 2, next_tier: 4 })), 50); assert.equal(bondPct(makeBond({ count: 1, next_tier: 3 })), 33);
  assert.equal(bondPct(makeBond({ count: 2, next_tier: 3 })), 67); assert.equal(bondPct(makeBond({ count: 7, next_tier: 8 })), 88);
  assert.equal(bondPct(makeBond({ count: 0, next_tier: 5 })), 0); assert.equal(bondPct(makeBond({ count: 4, next_tier: 4 })), 100);
  assert.equal(bondPct(makeBond({ count: 9, next_tier: 4 })), 100);
  assert.equal(bondPct(makeBond({ count: 0, next_tier: 0 })), 0); assert.equal(bondPct(makeBond({ count: -1, next_tier: -2 })), 0);
  assert.equal(bondPct(makeBond({ count: 0, next_tier: undefined })), 0);
  assert.equal(bondPct(makeBond({ count: 6, next_tier: 0 })), 100); assert.equal(bondPct(makeBond({ count: 6, next_tier: -1 })), 100);
});
test("bondReached: 优先判定 active_tier>0，count<=0 恒为 false，有数量且无下一档为满级 true", () => {
  assert.equal(bondReached(makeBond({ count: 2, next_tier: 4, active_tier: 1 })), true);
  assert.equal(bondReached(makeBond({ count: 0, next_tier: 0, active_tier: 1 })), true);
  assert.equal(bondReached(makeBond({ count: 3, next_tier: 3 })), true); assert.equal(bondReached(makeBond({ count: 5, next_tier: 3 })), true);
  assert.equal(bondReached(makeBond({ count: 2, next_tier: 3 })), false); assert.equal(bondReached(makeBond({ count: 0, next_tier: 1 })), false);
  assert.equal(bondReached(makeBond({ count: 0, next_tier: 0 })), false); assert.equal(bondReached(makeBond({ count: 0, next_tier: -1 })), false);
  assert.equal(bondReached(makeBond({ count: 0, next_tier: undefined })), false);
  assert.equal(bondReached(makeBond({ count: 6, next_tier: 0 })), true);
  const atTier = makeBond({ count: 6, next_tier: 6 }); assert.equal(bondPct(atTier), 100); assert.equal(bondReached(atTier), true);
  const belowTier = makeBond({ count: 5, next_tier: 6 }); assert.ok(bondPct(belowTier) < 100); assert.equal(bondReached(belowTier), false);
});
test("supportBonds: null/undefined 空数组，数组优先并保序，数组为空回退单值，全空返回 []", () => {
  assert.deepEqual(supportBonds(null), []); assert.deepEqual(supportBonds(undefined), []);
  assert.deepEqual(supportBonds(makeLineup({ support_bonds: ["击破", "巡猎"], support_bond: "巡猎" })), ["击破", "巡猎"]);
  assert.deepEqual(supportBonds(makeLineup({ support_bonds: [], support_bond: "存护" })), ["存护"]);
  assert.deepEqual(supportBonds(makeLineup({ support_bonds: [], support_bond: "" })), []);
  assert.deepEqual(supportBonds(makeLineup({ support_bonds: [""], support_bond: "存护" })), [""]);
});
test("isOfflineTestMode: 游戏已连接时为 false，未连接但有对局数据时为 true", () => {
  assert.equal(isOfflineTestMode(true, makeMatch({ stage: "2-1" })), false);
  assert.equal(isOfflineTestMode(false, makeMatch({})), false);
  assert.equal(isOfflineTestMode(false, makeMatch({ stage: "1-2" })), true);
  assert.equal(isOfflineTestMode(false, makeMatch({ action_hint: "买卡" })), true);
  assert.equal(isOfflineTestMode(false, makeMatch({ updated_at: 123 })), true);
  assert.equal(isOfflineTestMode(false, makeMatch({ shop_slots: ["流萤"] })), true);
  assert.equal(isOfflineTestMode(false, makeMatch({ active_bonds: [makeBond({ id: "a" })] })), true);
});
