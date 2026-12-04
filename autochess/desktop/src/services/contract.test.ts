import type { BackendLifecycle, BackendState } from "../types/api";
import { BACKEND_STATE_EVENT, getHotkeyStatuses, isTauriEnv, normalizeBackendState, setHudVisible, toggleHudWindow, updateHotkeys } from "./tauriBridge.ts";
interface NodeTestApi { test: (name: string, fn: () => void | Promise<void>) => void }
interface NodeAssertApi { default: {
  deepEqual(actual: unknown, expected: unknown, message?: string): void; equal(actual: unknown, expected: unknown, message?: string): void;
  ok(value: unknown, message?: string): void; throws(fn: () => unknown, message?: string): void;
  rejects(fn: () => Promise<unknown>, error?: unknown, message?: string): Promise<void>;
} }
const testModuleId: string = "node:test", assertModuleId: string = "node:assert/strict";
const testApi = (await import(testModuleId)) as NodeTestApi;
const assertApi = (await import(assertModuleId)) as NodeAssertApi;
const { test } = testApi;
const assert = assertApi.default;
const LEGAL_LIFECYCLES: BackendLifecycle[] = ["starting", "ready", "failed", "idle"];
const ILLEGAL_STRINGS = ["", " ", "ready ", " ready", "READY", "Ready", "running", "startingx", "starting-it", "__proto__", "constructor"];
test("BACKEND_STATE_EVENT 固定为 backend://state；四种合法生命周期（字符串与对象形态）全部归一", () => {
  assert.equal(BACKEND_STATE_EVENT, "backend://state");
  for (const state of LEGAL_LIFECYCLES) {
    const parsed: BackendState | null = normalizeBackendState(state);
    assert.deepEqual(parsed, { state });
    assert.deepEqual(normalizeBackendState({ state }), { state });
    assert.deepEqual(normalizeBackendState({ status: state }), { state });
  }
});
test("normalizeBackendState: 非法状态字符串、非字符串原始值、数组/函数/Symbol/Date 一律被拒", () => {
  for (const payload of ILLEGAL_STRINGS) assert.equal(normalizeBackendState(payload), null, `应拒绝状态字符串: ${payload}`);
  const raw: unknown[] = [null, undefined, 0, 1, -1, 99, Number.NaN, Number.POSITIVE_INFINITY, true, false];
  for (const payload of raw) assert.equal(normalizeBackendState(payload), null);
  const nonPlain: unknown[] = [[], ["ready"], () => "ready", Symbol("ready"), new Date()];
  for (const payload of nonPlain) assert.equal(normalizeBackendState(payload), null);
});
test("normalizeBackendState: 对象里的非法 state 与缺字段被拒", () => {
  const bad: unknown[] = [{ state: 0 }, { state: 3 }, { state: Number.NaN }, { state: true }, { state: "" }, { state: "READY" }, { state: "ready " }];
  for (const payload of bad) assert.equal(normalizeBackendState(payload), null);
  assert.equal(normalizeBackendState({}), null); assert.equal(normalizeBackendState({ reason: "端口占用" }), null);
  assert.equal(normalizeBackendState({ state: undefined, status: undefined }), null);
  assert.equal(normalizeBackendState({ state: null, status: null }), null);
});
test("normalizeBackendState: state 是权威字段，非法时不回退 status；类型错误时才回退合法 status", () => {
  assert.equal(normalizeBackendState({ state: "bogus", status: "ready" }), null);
  assert.equal(normalizeBackendState({ state: "nope", status: "nope2" }), null);
  assert.equal(normalizeBackendState({ state: "", status: "ready" }), null);
  assert.deepEqual(normalizeBackendState({ state: "ready", status: "failed" }), { state: "ready" });
  assert.deepEqual(normalizeBackendState({ state: 3, status: "starting" }), { state: "starting" });
  assert.deepEqual(normalizeBackendState({ state: null, status: "idle" }), { state: "idle" });
  assert.deepEqual(normalizeBackendState({ state: Number.NaN, status: "failed" }), { state: "failed" });
});
test("normalizeBackendState: 只透出 state/reason/log_path，空白与类型不符的 reason/log_path 丢弃", () => {
  const full = { state: "failed", reason: "18766 端口被占用", log_path: "C:/logs/backend.log", status: "ready", code: 500, extra: { nested: true }, pid: 4242 };
  assert.deepEqual(normalizeBackendState(full), { state: "failed", reason: "18766 端口被占用", log_path: "C:/logs/backend.log" });
  assert.deepEqual(normalizeBackendState({ state: "failed", reason: "   ", log_path: "  " }), { state: "failed" });
  assert.deepEqual(normalizeBackendState({ state: "failed", reason: "", log_path: "" }), { state: "failed" });
  assert.deepEqual(normalizeBackendState({ state: "failed", reason: 42, log_path: null }), { state: "failed" });
  assert.deepEqual(normalizeBackendState({ state: "failed", reason: {}, log_path: [] }), { state: "failed" });
});
test("normalizeBackendState: 非空 reason/log_path 原样保留（不做 trim），结果幂等且继承属性同样被采纳", () => {
  assert.deepEqual(normalizeBackendState({ state: "failed", reason: " 端口占用 ", log_path: "/tmp/a.log" }), { state: "failed", reason: " 端口占用 ", log_path: "/tmp/a.log" });
  const once = normalizeBackendState({ state: "starting", reason: "boot" });
  assert.deepEqual(once, { state: "starting", reason: "boot" });
  assert.deepEqual(once === null ? null : normalizeBackendState(once), once);
  const inherited = Object.assign(Object.create({ state: "ready", reason: "prototype" }), { status: "idle" });
  assert.deepEqual(normalizeBackendState(inherited), { state: "ready", reason: "prototype" });
});
test("isTauriEnv / setHudVisible / toggleHudWindow / getHotkeyStatuses: Node 环境走安全降级路径", async () => {
  assert.equal(isTauriEnv(), false);
  assert.deepEqual(await setHudVisible(true), { visible: true });
  assert.deepEqual(await setHudVisible(false), { visible: false });
  assert.equal(await toggleHudWindow(), false);
  assert.deepEqual(await getHotkeyStatuses(), []);
});
test("updateHotkeys: 非 Tauri 环境显式拒绝，而不是假装注册成功", async () => {
  await assert.rejects(() => updateHotkeys({ toggle_run: "F7", capture: "F8" }), (err: unknown) => err instanceof Error && err.message.includes("仅桌面端支持修改全局快捷键"));
  await assert.rejects(() => updateHotkeys({}), (err: unknown) => err instanceof Error && err.message.length > 0);
});
