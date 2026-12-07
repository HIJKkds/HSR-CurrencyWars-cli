import type {
  AgentFeedEntry, AgentFeedState, EngineStatus, ExtensionModuleInfo, GameProcessStatus, LineupModelStatus, LogEntry, MatchState,
  ReportExportResult, SavedMatchSession, SeasonCatalog, ToolSwitches, UserPreferences, WeightItem,
} from "../types/api";
import { getApiToken, isTauriEnv, proxyApiRequest } from "./tauriBridge";
const DEFAULT_API_BASE = (import.meta.env.VITE_API_BASE as string | undefined) || "http://127.0.0.1:18765";
const NETWORK_ERROR = "无法连接本地后端服务 (127.0.0.1:18765)";
const UNAUTHORIZED_MESSAGE = "本地服务会话令牌无效或已失配，请重启桌面端以重建令牌";
const FORBIDDEN_MESSAGE = "本地服务拒绝了该请求（来源 / 主机校验未通过）";
export class ApiError extends Error {
  status: number;
  code: string;
  constructor(status: number, code: string, message: string) { super(message); this.status = status; this.code = code; }
  /** 鉴权类失败（HTTP 401 / code=unauthorized）：调用方必须把它当错误提示透出，绝不静默降级 */
  get unauthorized(): boolean { return this.status === 401 || /unauthor|invalid[_ ]?token|token/i.test(this.code); }
}
/** 把后端错误体（FastAPI detail 形态 或 本地安全中间件的 {code,message} 形态）统一解析成 ApiError */
function parseErrorPayload(status: number, rawText: string): ApiError {
  let code = status === 401 ? "UNAUTHORIZED" : status === 403 ? "FORBIDDEN" : "HTTP_ERROR";
  let msg = status === 401 ? UNAUTHORIZED_MESSAGE : status === 403 ? FORBIDDEN_MESSAGE
    : status === 422 ? "请求参数校验失败 (422)" : `请求失败 (${status})`;
  try {
    const root = asRecord(JSON.parse(rawText) as unknown);
    const detail = root?.detail;
    const detailObj = asRecord(detail);
    const source = detailObj ?? root;
    const serverCode = typeof source?.code === "string" ? source.code.trim() : "";
    const serverMsg =
      (typeof source?.message === "string" ? source.message.trim() : "")
      || (typeof source?.error === "string" ? source.error.trim() : "")
      || (typeof detail === "string" ? detail.trim() : "");
    if (serverCode) code = serverCode;
    if (serverMsg) msg = status === 401 || code.toLowerCase().includes("unauthor") ? `${UNAUTHORIZED_MESSAGE}（${serverMsg}）` : serverMsg;
  } catch { /* 忽略 JSON 解析异常，回落到按状态码生成的默认文案 */ }
  return new ApiError(status, code, msg);
}
/** 旧后端 / 后端未就绪时的干净空态：绝不携带任何伪造数值 */
export const createEmptyAgentFeed = (): AgentFeedState => ({
  ok: false, seq: 0, updated_at: 0, takeover: false, latest_thinking: "", latest_next_plan: "", latest_output: "", hud: {}, entries: [],
});
const asRecord = (value: unknown): Record<string, unknown> | null =>
  value !== null && typeof value === "object" && !Array.isArray(value) ? (value as Record<string, unknown>) : null;
const asText = (value: unknown): string => (typeof value === "string" ? value : "");
const asFiniteNumber = (value: unknown): number | null => (typeof value === "number" && Number.isFinite(value) ? value : null);
const asOptionalBool = (value: unknown): boolean | undefined => (typeof value === "boolean" ? value : undefined);
function normalizeAgentFeedEntry(value: unknown): AgentFeedEntry | null {
  const src = asRecord(value);
  if (!src) return null;
  return {
    seq: asFiniteNumber(src.seq) ?? 0, ts: asFiniteNumber(src.ts) ?? 0, time_str: asText(src.time_str), kind: asText(src.kind).trim() || "info",
    thinking: asText(src.thinking) || undefined, next_plan: asText(src.next_plan) || undefined, output: asText(src.output) || undefined,
    action: asText(src.action) || undefined, ok: asOptionalBool(src.ok), dry_run: asOptionalBool(src.dry_run),
    repeat_count: asFiniteNumber(src.repeat_count) ?? undefined,
  };
}
/** 把后端（或 WS bootstrap.data.agent_feed）的不受信 JSON 归一化成 AgentFeedState：字段缺失/类型不符一律回落为空值 */
export function normalizeAgentFeed(raw: unknown): AgentFeedState {
  const src = asRecord(raw);
  if (!src) return createEmptyAgentFeed();
  const hud = asRecord(src.hud) ?? {};
  const entries = Array.isArray(src.entries) ? src.entries.map(normalizeAgentFeedEntry).filter((entry): entry is AgentFeedEntry => entry !== null) : [];
  return {
    ok: src.ok === true, seq: asFiniteNumber(src.seq) ?? 0, updated_at: asFiniteNumber(src.updated_at) ?? 0, takeover: src.takeover === true,
    latest_thinking: asText(src.latest_thinking), latest_next_plan: asText(src.latest_next_plan), latest_output: asText(src.latest_output),
    hud: {
      stage: asText(hud.stage) || undefined, gold: asFiniteNumber(hud.gold), hp: asFiniteNumber(hud.hp),
      current_pop: asFiniteNumber(hud.current_pop), max_pop: asFiniteNumber(hud.max_pop),
      in_action: asOptionalBool(hud.in_action), modal_title: asText(hud.modal_title) || undefined,
      state_id: asText(hud.state_id) || undefined, dry_run: asOptionalBool(hud.dry_run), admin: asOptionalBool(hud.admin),
    },
    entries,
  };
}
export class ApiClient {
  baseUrl: string;
  private preferNativeIpc = false;
  private authToken: string | null = null;
  private tokenListeners = new Set<(token: string | null) => void>();
  constructor(baseUrl: string = DEFAULT_API_BASE) { this.baseUrl = baseUrl.replace(/\/$/, ""); }
  onTokenChange(fn: (token: string | null) => void): () => void {
    this.tokenListeners.add(fn);
    return () => { this.tokenListeners.delete(fn); };
  }
  private notifyTokenChange(): void { this.tokenListeners.forEach((fn) => fn(this.authToken)); }
  getCurrentAuthToken(): string | null { return this.authToken; }
  setAuthToken(token: string | null): void {
    const next = token && token.trim() ? token.trim() : null;
    if (next === this.authToken) return;
    this.authToken = next;
    this.notifyTokenChange();
  }
  async syncAuthToken(): Promise<string | null> {
    if (!isTauriEnv()) return this.authToken;
    const tok = await getApiToken();
    if (tok && tok !== this.authToken) {
      this.authToken = tok;
      this.notifyTokenChange();
    }
    return this.authToken;
  }
  private appendTokenQuery(url: string): string {
    if (!this.authToken) return url;
    const sep = url.includes("?") ? "&" : "?";
    return `${url}${sep}token=${encodeURIComponent(this.authToken)}`;
  }
  wsUrl(): string { return this.appendTokenQuery(this.baseUrl.replace(/^http/, "ws") + "/ws/events"); }
  usesNativeIpc(): boolean { return this.preferNativeIpc; }
  previewUrl(ts: number): string { return this.appendTokenQuery(`${this.baseUrl}/api/v1/engine/preview.jpg?t=${ts}`); }
  getPreviewDataUrl(): Promise<{ ok: boolean; ts: number; data_url: string | null }> { return this.request("/api/v1/engine/preview-data-url"); }
  private async requestViaNativeIpc<T>(path: string, method: string, bodyStr?: string, timeoutMs = 8000): Promise<T> {
    try {
      const resp = await proxyApiRequest(method, path, bodyStr, timeoutMs);
      if (resp.status < 200 || resp.status >= 300) throw parseErrorPayload(resp.status, resp.body);
      if (resp.status === 204 || !resp.body.trim()) return undefined as T;
      return JSON.parse(resp.body) as T;
    } catch (e) {
      if (e instanceof ApiError) throw e;
      throw new ApiError(0, "NETWORK_ERROR", NETWORK_ERROR);
    }
  }
  async request<T>(path: string, init?: RequestInit, timeoutMs = 8000): Promise<T> {
    const method = (init?.method || "GET").toUpperCase();
    const bodyStr = typeof init?.body === "string" ? init.body : undefined;
    // 若此前检测到 WebView2 被第三方系统代理拦截，直接走 Rust 原生直连 IPC（零重试延迟）
    if (this.preferNativeIpc && isTauriEnv()) return this.requestViaNativeIpc<T>(path, method, bodyStr, timeoutMs);
    if (!this.authToken && isTauriEnv()) await this.syncAuthToken();
    const buildHeaders = (): Record<string, string> => {
      const h: Record<string, string> = {};
      if (this.authToken) h["X-CW-Token"] = this.authToken;
      if (bodyStr !== undefined || method === "POST" || method === "PUT" || method === "PATCH") h["Content-Type"] = "application/json";
      if (init?.headers && typeof init.headers === "object" && !Array.isArray(init.headers)) Object.assign(h, init.headers as Record<string, string>);
      return h;
    };
    const ctrl = new AbortController();
    const timer = window.setTimeout(() => ctrl.abort(), timeoutMs);
    try {
      let resp = await fetch(`${this.baseUrl}${path}`, { ...init, method, headers: buildHeaders(), signal: ctrl.signal });
      if (resp.status === 401 && isTauriEnv()) {
        const prev = this.authToken;
        await this.syncAuthToken();
        if (this.authToken && this.authToken !== prev) {
          resp = await fetch(`${this.baseUrl}${path}`, { ...init, method, headers: buildHeaders(), signal: ctrl.signal });
        }
      }
      if (!resp.ok) {
        if ((resp.status === 502 || resp.status === 503) && isTauriEnv()) {
          const fallbackResult = await this.requestViaNativeIpc<T>(path, method, bodyStr, timeoutMs);
          this.preferNativeIpc = true;
          return fallbackResult;
        }
        throw parseErrorPayload(resp.status, await resp.text().catch(() => ""));
      }
      if (resp.status === 204) return undefined as T;
      return (await resp.json()) as T;
    } catch (e) {
      if (e instanceof ApiError) throw e;
      // Tauri 环境下若 WebView2 网络栈因系统代理/防火墙失败，自动无缝切换至原生 TcpStream IPC
      if (isTauriEnv()) {
        const fallbackResult = await this.requestViaNativeIpc<T>(path, method, bodyStr, timeoutMs);
        this.preferNativeIpc = true;
        return fallbackResult;
      }
      if (e instanceof DOMException && e.name === "AbortError") throw new ApiError(0, "REQUEST_TIMEOUT", "本地服务请求超时");
      throw new ApiError(0, "NETWORK_ERROR", NETWORK_ERROR);
    } finally { window.clearTimeout(timer); }
  }
  private send<T>(method: string, path: string, body?: unknown, timeoutMs?: number): Promise<T> {
    const init: RequestInit = { method };
    if (body !== undefined) init.body = JSON.stringify(body);
    return this.request<T>(path, init, timeoutMs);
  }
  private post<T>(path: string, body?: unknown, timeoutMs?: number): Promise<T> { return this.send<T>("POST", path, body, timeoutMs); }
  private patch<T>(path: string, body?: unknown): Promise<T> { return this.send<T>("PATCH", path, body); }
  getGameStatus(refresh = false): Promise<GameProcessStatus> { return this.request(`/api/v1/system/game-status?refresh=${refresh}`); }
  recheckGameStatus(): Promise<GameProcessStatus> { return this.post("/api/v1/system/game-status/recheck"); }
  getExtensions(): Promise<{ extensions: ExtensionModuleInfo[] }> { return this.request("/api/v1/system/extensions"); }
  openDirectory(target: "captures" | "snapshots" | "reports"): Promise<{ ok: boolean; path: string }> { return this.post(`/api/v1/system/open-dir?target=${target}`); }
  getEngineStatus(): Promise<EngineStatus> { return this.request("/api/v1/engine/status"); }
  getMatchState(): Promise<MatchState> { return this.request("/api/v1/engine/state"); }
  getLineupModelStatus(): Promise<LineupModelStatus> { return this.request("/api/v1/engine/lineup-model"); }
  /** Agent 思考链 / 下一步计划 / 近况输出流。旧后端 404 或后端未就绪时返回干净空态，绝不抛错打断主流程 */
  async getAgentFeed(since?: number): Promise<AgentFeedState> {
    const query = typeof since === "number" && since > 0 ? `?since=${Math.floor(since)}` : "";
    try { return normalizeAgentFeed(await this.request<unknown>(`/api/v1/agent/overlay/feed${query}`, undefined, 6000)); }
    catch { return createEmptyAgentFeed(); }
  }
  releaseAgentTakeover(reason = "desktop_ui"): Promise<{ ok: boolean; agent_takeover: boolean; message?: string }> { return this.post("/api/v1/agent/release", { reason }); }
  getLogs(limit = 100): Promise<{ logs: LogEntry[] }> { return this.request(`/api/v1/engine/logs?limit=${limit}`); }
  async getSavedSession(): Promise<SavedMatchSession> {
    try { return await this.request<SavedMatchSession>("/api/v1/engine/session", undefined, 5000); }
    catch { return { exists: false }; }
  }
  deleteSavedSession(): Promise<{ ok: boolean; deleted: boolean }> { return this.send("DELETE", "/api/v1/engine/session"); }
  startEngine(dryRun = false, targetMatches = 0, resumeSession = false): Promise<EngineStatus> {
    return this.post("/api/v1/engine/start", {
      dry_run: dryRun,
      target_matches: Math.max(0, Math.min(999, Math.trunc(targetMatches || 0))),
      resume_session: Boolean(resumeSession),
    });
  }
  pauseEngine(): Promise<EngineStatus> { return this.post("/api/v1/engine/pause"); }
  resumeEngine(): Promise<EngineStatus> { return this.post("/api/v1/engine/resume"); }
  stopEngine(): Promise<EngineStatus> { return this.post("/api/v1/engine/stop"); }
  abortEngine(): Promise<EngineStatus> { return this.post("/api/v1/engine/abort"); }
  captureOnce(): Promise<{ ok: boolean }> { return this.post("/api/v1/engine/capture", undefined, 30000); }
  saveSnapshot(): Promise<{ path: string; filename: string }> { return this.post("/api/v1/engine/save-snapshot"); }
  async testUploadedImage(file: File, timeoutMs = 30000): Promise<{ ok: boolean; file: string }> {
    if (!this.authToken && isTauriEnv()) await this.syncAuthToken();
    const payload = await file.arrayBuffer();
    const ctrl = new AbortController();
    const timer = window.setTimeout(() => ctrl.abort(), timeoutMs);
    const sendUpload = () => fetch(`${this.baseUrl}/api/v1/engine/test-image-upload?filename=${encodeURIComponent(file.name)}`, {
      method: "POST",
      headers: { "Content-Type": "application/octet-stream", ...(this.authToken ? { "X-CW-Token": this.authToken } : {}) },
      body: payload,
      signal: ctrl.signal,
    });
    try {
      let resp = await sendUpload();
      if (resp.status === 401 && isTauriEnv()) {
        const prev = this.authToken;
        await this.syncAuthToken();
        if (this.authToken && this.authToken !== prev) resp = await sendUpload();
      }
      if (!resp.ok) {
        // 鉴权失败必须原样透出（否则用户只看到"本地图片识别失败"，无法定位是令牌失配）
        const err = parseErrorPayload(resp.status, await resp.text().catch(() => ""));
        throw err.unauthorized ? err : new ApiError(resp.status, err.code, err.message || "本地图片识别失败");
      }
      return (await resp.json()) as { ok: boolean; file: string };
    } catch (e) {
      if (e instanceof ApiError) throw e;
      if (e instanceof DOMException && e.name === "AbortError") throw new ApiError(0, "REQUEST_TIMEOUT", "本地图片识别请求超时");
      throw new ApiError(0, "NETWORK_ERROR", NETWORK_ERROR);
    } finally {
      window.clearTimeout(timer);
    }
  }
  getSeasonCatalog(): Promise<SeasonCatalog> { return this.request("/api/v1/season/catalog"); }
  updateWishlist(heroes: string[]): Promise<{ heroes: string[] }> { return this.send("PUT", "/api/v1/season/wishlist", { heroes }); }
  updateWeights(kind: "environment" | "strategy", updates: Record<string, number>): Promise<{ kind: string; items: WeightItem[] }> { return this.patch("/api/v1/season/weights", { kind, updates }); }
  getAliases(): Promise<{ aliases: Record<string, string> }> { return this.request("/api/v1/season/aliases"); }
  upsertAlias(alias: string, target: string): Promise<{ aliases: Record<string, string> }> { return this.send("PUT", "/api/v1/season/aliases", { alias, target }); }
  deleteAlias(alias: string): Promise<{ aliases: Record<string, string> }> { return this.send("DELETE", `/api/v1/season/aliases/${encodeURIComponent(alias)}`); }
  getToolSwitches(): Promise<ToolSwitches> { return this.request("/api/v1/tools/switches"); }
  updateToolSwitches(patch: Partial<ToolSwitches>): Promise<ToolSwitches> { return this.patch("/api/v1/tools/switches", patch); }
  encodeLineup(heroes?: string[]): Promise<{ code: string; heroes: string[] }> { return this.post("/api/v1/tools/lineup/encode", { heroes }); }
  decodeLineup(code: string): Promise<{ valid: boolean; data: unknown }> { return this.post("/api/v1/tools/lineup/decode", { code }); }
  exportReport(fmt: "html" | "json" | "both" = "both"): Promise<ReportExportResult> { return this.post(`/api/v1/tools/report/export?fmt=${fmt}`); }
  getPreferences(): Promise<UserPreferences> { return this.request("/api/v1/preferences"); }
  updatePreferences(patch: Partial<UserPreferences>): Promise<UserPreferences> { return this.patch("/api/v1/preferences", patch); }
  exportUserConfig(): Promise<Record<string, unknown>> { return this.request("/api/v1/preferences/export"); }
  importUserConfig(payload: Record<string, unknown>): Promise<{ preferences: UserPreferences; tools: ToolSwitches; wishlist: string[] }> {
    return this.post("/api/v1/preferences/import", payload);
  }
  resetUserDefaults(): Promise<{ preferences: UserPreferences; tools: ToolSwitches }> { return this.post("/api/v1/preferences/reset"); }
}
export const apiClient = new ApiClient();
