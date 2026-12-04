import { describe, expect, it, vi } from "vitest";
import { ApiClient, ApiError, createEmptyAgentFeed } from "./apiClient";
describe("ApiClient.getAgentFeed（后端契约 + 优雅降级）", () => {
  it("旧后端 404 与网络未就绪都降级为干净空态，绝不抛错打断 hydrateAll", async () => {
    const client = new ApiClient("http://127.0.0.1:18765");
    const request = vi.spyOn(client, "request").mockRejectedValue(new ApiError(404, "NOT_FOUND", "not implemented"));
    await expect(client.getAgentFeed()).resolves.toEqual(createEmptyAgentFeed());
    expect(request).toHaveBeenCalledWith("/api/v1/agent/overlay/feed", undefined, 6000);
    vi.spyOn(client, "request").mockRejectedValue(new ApiError(0, "NETWORK_ERROR", "无法连接本地后端服务"));
    await expect(client.getAgentFeed()).resolves.toEqual(createEmptyAgentFeed());
  });
  it("成功响应被归一化并按 since 追加参数；since 为 0/负数/未传时不拼参数", async () => {
    const client = new ApiClient("http://127.0.0.1:18765");
    const request = vi.spyOn(client, "request").mockResolvedValue({
      ok: true, seq: 12, updated_at: 1_700_000, latest_thinking: "先手卖血换经济", latest_next_plan: "4-1 升 8 搜核心", latest_output: "买牌成功",
      hud: { stage: "4-1", gold: 41, hp: 62, current_pop: 7, max_pop: 8, dry_run: true },
      entries: [{ seq: 1, ts: 1, time_str: "12:01", kind: "thought", thinking: "观察对手" }, { seq: 2, ts: 2, time_str: "12:02", kind: "action", action: "buy", ok: true, output: "买牌" }],
    });
    const feed = await client.getAgentFeed(12);
    expect(request).toHaveBeenCalledWith("/api/v1/agent/overlay/feed?since=12", undefined, 6000);
    expect(feed.ok).toBe(true); expect(feed.seq).toBe(12); expect(feed.latest_next_plan).toBe("4-1 升 8 搜核心");
    expect(feed.hud).toMatchObject({ stage: "4-1", gold: 41, dry_run: true });
    expect(feed.entries).toHaveLength(2); expect(feed.entries[1]).toMatchObject({ kind: "action", action: "buy", ok: true });
    const plain = vi.spyOn(client, "request").mockResolvedValue(createEmptyAgentFeed());
    await client.getAgentFeed(); await client.getAgentFeed(0); await client.getAgentFeed(-5);
    expect(plain.mock.calls.every((call) => call[0] === "/api/v1/agent/overlay/feed")).toBe(true);
  });
});
