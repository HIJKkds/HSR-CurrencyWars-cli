import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { cleanup, render, screen } from "@testing-library/react";
import { HudOverlayPage, isAgentControlling, pickRecentEntries, resolveHudMetrics } from "./HudOverlayPage";
import { createEmptyAgentFeed, normalizeAgentFeed } from "../services/apiClient";
import { useAppStore, type AppState } from "../store/appStore";
import type { AgentFeedEntry, AgentFeedState, EngineStatus, GameProcessStatus, MatchState } from "../types/api";
const makeMatch = (patch: Partial<MatchState> = {}): MatchState => ({
  stage: "2-3", phase: "prep", round: 4, gold: 12, interest: 2, hp: 88, streak: 0, level: 6, board_count: 4, board_cap: 6,
  bench_count: 2, bench_cap: 9, partner: "砂金", partner_name: "砂金", match_bosses: ["史瓦罗", null, null], current_boss: "史瓦罗", enemy_affixes: [],
  action_hint: "优先补前排", field_units: [], bench_units: [], active_bonds: [], shop_slots: [], shop_highlights: {}, gold_history: [], updated_at: 0, ...patch,
});
const makeGame = (patch: Partial<GameProcessStatus> = {}): GameProcessStatus => ({
  detected: true, process_running: true, window_found: true, window_minimized: false, is_foreground: true, is_admin: true,
  pid: 1234, hwnd: 5678, window_title: "崩坏：星穹铁道", width: 1920, height: 1080, client_x: 0, client_y: 0,
  win_x: 0, win_y: 0, win_width: 1920, win_height: 1080, message: "已检测到游戏", checked_at: 0, ...patch,
});
const makeEngine = (state: EngineStatus["state"], patch: Partial<EngineStatus> = {}): EngineStatus => ({ state, text: state, dry_run: false, can_start: true, block_reason: null, ...patch });
const makeEntry = (seq: number, patch: Partial<AgentFeedEntry> = {}): AgentFeedEntry => ({ seq, ts: 1_700_000_000 + seq, time_str: `12:00:0${seq}`, kind: "action", ...patch });
const makeFeed = (patch: Partial<AgentFeedState> = {}): AgentFeedState => ({
  ...createEmptyAgentFeed(), ok: true, seq: 42, updated_at: 1_700_000_100, takeover: true,
  latest_thinking: "敌方二星前排偏多，先保血量再存利息", latest_next_plan: "优先补二星输出，锁定 4 费核心", latest_output: "已购入 3 费辅助",
  hud: { stage: "3-2", gold: 37, hp: 68, current_pop: 5, max_pop: 6, dry_run: false },
  entries: [
    makeEntry(1, { output: "第一条旧记录" }), makeEntry(2, { output: "第二条旧记录" }), makeEntry(3, { output: "第三条记录" }),
    makeEntry(4, { output: "第四条记录", action: "buy", ok: true }), makeEntry(5, { output: "第五条最新记录", action: "deploy", ok: false }),
  ], ...patch,
});
const seedStore = (patch: Partial<AppState> = {}): void => {
  useAppStore.setState({ apiConnected: true, bootstrap: vi.fn(async () => {}), gameStatus: makeGame(), engineStatus: makeEngine("idle"), matchState: makeMatch(), agentFeed: createEmptyAgentFeed(), ...patch });
};
beforeEach(() => { seedStore(); });
afterEach(() => { cleanup(); });
describe("HudOverlayPage：渲染场景", () => {
  it("无 Agent 推流：保持原对局 HUD 原样，且不渲染 Agent 区块", () => {
    render(<HudOverlayPage />);
    expect(screen.queryByTestId("hud-agent-feed")).toBeNull(); expect(screen.queryByText("Agent 接管中")).toBeNull();
    expect(screen.queryByText("🎯 下一步计划")).toBeNull(); expect(screen.queryByText("💭 思考")).toBeNull();
    expect(screen.queryByText("💬 输出 / 动作流")).toBeNull();
    expect(screen.getByText("待机就绪")).toBeTruthy(); expect(screen.getByText("2-3")).toBeTruthy();
    expect(screen.getByText("12")).toBeTruthy(); expect(screen.getByText("88")).toBeTruthy();
    expect(screen.getByText("4/6")).toBeTruthy(); expect(screen.getByText("暂无羁绊")).toBeTruthy();
    expect(screen.getByText(/伙伴待识别|砂金/)).toBeTruthy();
  });
  it("服务断开时展示“服务已断开”状态提示", () => {
    seedStore({ apiConnected: false });
    render(<HudOverlayPage />);
    expect(screen.getByText("服务已断开")).toBeTruthy();
  });
  it("引擎运行态展示 [演练]、定量局数进度、急停/异常态、达标暂停与底部急停提示", () => {
    seedStore({ engineStatus: makeEngine("running", { dry_run: true, target_matches: 5, matches_started: 2 }) });
    render(<HudOverlayPage />);
    expect(screen.getByText("自动运行中")).toBeTruthy();
    expect(screen.getByText("[演练]")).toBeTruthy();
    expect(screen.getByText("第 2/5 局")).toBeTruthy();
    expect(screen.getByText("Shift+Esc 急停 · F7 暂停")).toBeTruthy();
    cleanup();
    seedStore({ engineStatus: makeEngine("aborted", { text: "已触发紧急停止" }) });
    render(<HudOverlayPage />);
    expect(screen.getByText("已触发紧急停止")).toBeTruthy();
    cleanup();
    seedStore({ engineStatus: makeEngine("error", { text: "OCR 初始化失败" }) });
    render(<HudOverlayPage />);
    expect(screen.getByText("OCR 初始化失败")).toBeTruthy();
    cleanup();
    seedStore({ engineStatus: makeEngine("paused", { quota_reached: true, text: "已达设定 3 局上限" }) });
    render(<HudOverlayPage />);
    expect(screen.getByText("已达设定 3 局上限")).toBeTruthy();
  });
  it("连胜为 0 时隐藏，负连败格式化为“N连败”", () => {
    seedStore({ matchState: makeMatch({ streak: 0 }) });
    render(<HudOverlayPage />);
    expect(screen.queryByText(/0连/)).toBeNull();
    cleanup();
    seedStore({ matchState: makeMatch({ streak: -3 }) });
    render(<HudOverlayPage />);
    expect(screen.getByText("3连败")).toBeTruthy();
  });
  it("商店高亮按契约渲染 high/medium 英雄名，不渲染档位名", () => {
    seedStore({
      matchState: makeMatch({ shop_highlights: { 流萤: "high", 阮梅: "medium", 卡芙卡: "low", 银狼: "" } }),
    });
    render(<HudOverlayPage />);
    expect(screen.getByText("流萤 · 阮梅")).toBeTruthy();
    expect(screen.queryByText(/high|medium/)).toBeNull();
  });
  it("有 Agent 思考与输出流：接管胶囊 + 计划 + 思考 + 最新 3 条（底部最新）", () => {
    seedStore({ agentFeed: makeFeed(), engineStatus: makeEngine("idle") });
    render(<HudOverlayPage />);
    const panel = screen.getByTestId("hud-agent-feed");
    expect(panel).toBeTruthy(); expect(screen.getByText("Agent 接管中")).toBeTruthy(); expect(screen.queryByText("[演练]")).toBeNull();
    expect(screen.getByText("F9 显隐 · Agent 接管中")).toBeTruthy();
    expect(screen.getByText("🎯 下一步计划")).toBeTruthy(); expect(screen.getByText("优先补二星输出，锁定 4 费核心")).toBeTruthy();
    expect(screen.getByText("💭 思考")).toBeTruthy(); expect(screen.getByText("敌方二星前排偏多，先保血量再存利息")).toBeTruthy();
    expect(screen.getByText("💬 输出 / 动作流")).toBeTruthy();
    const rows = screen.getAllByTestId("hud-agent-entry");
    expect(rows).toHaveLength(3);
    expect(screen.queryByText("第一条旧记录")).toBeNull(); expect(screen.queryByText("第二条旧记录")).toBeNull();
    const texts = rows.map((row) => row.textContent ?? "");
    expect(texts[0]).toContain("第三条记录"); expect(texts[1]).toContain("第四条记录"); expect(texts[2]).toContain("第五条最新记录");
    expect(texts[1]).toContain("✓"); expect(texts[2]).toContain("✗"); expect(texts[2]).toContain("12:00:05");
    const latestRow = screen.getByTestId("hud-agent-latest-output");
    expect(latestRow.textContent).toContain("已购入 3 费辅助");
    expect(panel.lastElementChild?.lastElementChild?.lastElementChild).toBe(latestRow);
    expect(screen.queryByText("优先补前排")).toBeNull();
  });
  it("dry_run 带 [演练] 标签；内置引擎运行时绝不接管", () => {
    seedStore({ agentFeed: makeFeed({ hud: { ...makeFeed().hud, dry_run: true } }), engineStatus: makeEngine("idle") });
    render(<HudOverlayPage />);
    expect(screen.getByText("Agent 接管中")).toBeTruthy(); expect(screen.getByText("[演练]")).toBeTruthy();
    cleanup();
    seedStore({ agentFeed: makeFeed(), engineStatus: makeEngine("running") });
    render(<HudOverlayPage />);
    expect(screen.queryByText("Agent 接管中")).toBeNull(); expect(screen.queryByTestId("hud-agent-feed")).toBeNull();
    expect(screen.getByText("自动运行中")).toBeTruthy();
  });
  it("指标回退：内置引擎待机（全 0）时改用 agentFeed.hud，缺失字段回落 matchState 且隔离陈旧派生字段", () => {
    seedStore({
      matchState: makeMatch({ stage: "", round: 9, gold: 0, hp: 0, board_count: 0, board_cap: 0, interest: 5, streak: 3, bench_count: 4 }),
      agentFeed: makeFeed(), engineStatus: makeEngine("idle"),
    });
    render(<HudOverlayPage />);
    expect(screen.getByText("3-2")).toBeTruthy(); expect(screen.getByText("37")).toBeTruthy();
    expect(screen.getByText("68")).toBeTruthy(); expect(screen.getByText("5/6")).toBeTruthy();
    expect(screen.queryByText("0/0")).toBeNull();
    expect(screen.queryByText("R9")).toBeNull();
    expect(screen.queryByText("+5")).toBeNull();
    expect(screen.queryByText("3连")).toBeNull();
    expect(screen.queryByText(/备战 4\//)).toBeNull();
    cleanup();
    seedStore({ matchState: makeMatch({ gold: 21, hp: 77, board_count: 3, board_cap: 5 }), agentFeed: makeFeed({ hud: { stage: "3-2" } }), engineStatus: makeEngine("idle") });
    render(<HudOverlayPage />);
    expect(screen.getByText("21")).toBeTruthy(); expect(screen.getByText("77")).toBeTruthy(); expect(screen.getByText("3/5")).toBeTruthy();
  });
});
describe("纯函数单测（边界）", () => {
  it("resolveHudMetrics：非接管用内置数据，hud 为 null 安全回落，人口与上限成对回退", () => {
    const plain = resolveHudMetrics(makeMatch({ gold: 5, hp: 10, board_count: 1, board_cap: 3, stage: "1-1" }), makeFeed(), false);
    expect(plain).toMatchObject({ gold: 5, hp: 10, popCurrent: 1, popCap: 3, stage: "1-1", fromAgentFeed: false });
    const nullHud = resolveHudMetrics(makeMatch({ gold: 5, hp: 10, board_count: 1, board_cap: 3 }), makeFeed({ hud: { gold: null, hp: null, current_pop: null, max_pop: null, stage: "  " } }), true);
    expect(nullHud).toMatchObject({ gold: 5, hp: 10, popCurrent: 1, popCap: 3, stage: "2-3" });
    expect(nullHud.fromAgentFeed).toBe(false);
    const partialPop = resolveHudMetrics(makeMatch({ board_count: 2, board_cap: 4 }), makeFeed({ hud: { current_pop: 7, max_pop: null } }), true);
    expect(partialPop).toMatchObject({ popCurrent: 2, popCap: 4, fromAgentFeed: false });
    expect(resolveHudMetrics(makeMatch(), makeFeed(), true)).toMatchObject({ gold: 37, hp: 68, popCurrent: 5, popCap: 6, stage: "3-2", fromAgentFeed: true });
  });
  it("isAgentControlling 只在引擎 idle、takeover=true 且有内容时为真", () => {
    expect(isAgentControlling(createEmptyAgentFeed(), "idle")).toBe(false); expect(isAgentControlling(makeFeed(), "idle")).toBe(true);
    expect(isAgentControlling(makeFeed({ takeover: false }), "idle")).toBe(false);
    expect(isAgentControlling(makeFeed(), "running")).toBe(false); expect(isAgentControlling(makeFeed(), "error")).toBe(false);
    expect(isAgentControlling(null, "idle")).toBe(false);
  });
  it("pickRecentEntries 按 seq 升序取最后 N 条，忽略空记录", () => {
    const entries: AgentFeedEntry[] = [
      makeEntry(3, { output: "c" }), makeEntry(1, { output: "a" }), makeEntry(2, {}), makeEntry(5, { output: "e" }), makeEntry(4, { output: "d" }),
    ];
    expect(pickRecentEntries(entries).map((e) => e.output ?? "")).toEqual(["c", "d", "e"]);
    expect(pickRecentEntries(entries, 1)).toHaveLength(1); expect(pickRecentEntries(entries, 1)[0]?.output).toBe("e");
    expect(pickRecentEntries([])).toEqual([]); expect(pickRecentEntries(null)).toEqual([]);
  });
});
describe("normalizeAgentFeed（后端契约兜底）", () => {
  it("非对象 / 空值返回干净空态；字段类型不符时逐项回落，不抛异常", () => {
    expect(normalizeAgentFeed(null)).toEqual(createEmptyAgentFeed());
    expect(normalizeAgentFeed("nope")).toEqual(createEmptyAgentFeed());
    expect(normalizeAgentFeed(undefined)).toEqual(createEmptyAgentFeed());
    const feed = normalizeAgentFeed({
      ok: "yes", seq: "9", latest_thinking: 42, hud: { gold: "37", hp: 68, max_pop: null },
      entries: [null, 5, { seq: 1, time_str: "10:00", kind: "action", action: "buy", ok: true }],
    });
    expect(feed.ok).toBe(false); expect(feed.seq).toBe(0); expect(feed.latest_thinking).toBe("");
    expect(feed.hud.gold).toBeNull(); expect(feed.hud.hp).toBe(68); expect(feed.entries).toHaveLength(1);
    expect(feed.entries[0]).toMatchObject({ time_str: "10:00", kind: "action", ok: true });
  });
});
