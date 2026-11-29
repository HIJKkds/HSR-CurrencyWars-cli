import type {
  EngineStatus,
  ExtensionModuleInfo,
  GameProcessStatus,
  LineupModelStatus,
  LogEntry,
  MatchState,
  SeasonCatalog,
  ToolSwitches,
  UserPreferences,
  WeightItem,
} from "../types/api";
import { isTauriEnv, proxyApiRequest } from "./tauriBridge";

const DEFAULT_API_BASE =
  (import.meta.env.VITE_API_BASE as string | undefined) || "http://127.0.0.1:18765";

export class ApiError extends Error {
  status: number;
  code: string;

  constructor(status: number, code: string, message: string) {
    super(message);
    this.status = status;
    this.code = code;
  }
}

function parseErrorPayload(status: number, rawText: string): ApiError {
  let code = "HTTP_ERROR";
  let msg = `请求失败 (${status})`;
  try {
    const body = JSON.parse(rawText);
    const detail = body?.detail;
    if (detail && typeof detail === "object") {
      code = detail.code || code;
      msg = detail.message || msg;
    } else if (typeof detail === "string") {
      msg = detail;
    }
  } catch {
    // ignore JSON parse errors
  }
  return new ApiError(status, code, msg);
}

export class ApiClient {
  baseUrl: string;
  private preferNativeIpc = false;

  constructor(baseUrl: string = DEFAULT_API_BASE) {
    this.baseUrl = baseUrl.replace(/\/$/, "");
  }

  wsUrl(): string {
    return this.baseUrl.replace(/^http/, "ws") + "/ws/events";
  }

  previewUrl(ts: number): string {
    return `${this.baseUrl}/api/v1/engine/preview.jpg?t=${ts}`;
  }

  private async requestViaNativeIpc<T>(
    path: string,
    method: string,
    bodyStr?: string,
    timeoutMs = 8000,
  ): Promise<T> {
    try {
      const resp = await proxyApiRequest(method, path, bodyStr, timeoutMs);
      if (resp.status < 200 || resp.status >= 300) {
        throw parseErrorPayload(resp.status, resp.body);
      }
      if (resp.status === 204 || !resp.body.trim()) {
        return undefined as T;
      }
      return JSON.parse(resp.body) as T;
    } catch (e) {
      if (e instanceof ApiError) throw e;
      throw new ApiError(0, "NETWORK_ERROR", "无法连接本地后端服务 (127.0.0.1:18765)");
    }
  }

  async request<T>(path: string, init?: RequestInit, timeoutMs = 8000): Promise<T> {
    const method = (init?.method || "GET").toUpperCase();
    const bodyStr = typeof init?.body === "string" ? init.body : undefined;

    // 若此前检测到 WebView2 被第三方系统代理拦截，直接走 Rust 原生直连 IPC（零重试延迟）
    if (this.preferNativeIpc && isTauriEnv()) {
      return this.requestViaNativeIpc<T>(path, method, bodyStr, timeoutMs);
    }

    const headers: Record<string, string> = {};
    // 仅在携带请求体时附加 Content-Type，避免 GET 请求触发多余 CORS / PNA 预检
    if (bodyStr !== undefined) {
      headers["Content-Type"] = "application/json";
    }
    if (init?.headers && typeof init.headers === "object" && !Array.isArray(init.headers)) {
      Object.assign(headers, init.headers as Record<string, string>);
    }

    const ctrl = new AbortController();
    const timer = window.setTimeout(() => ctrl.abort(), timeoutMs);
    try {
      const resp = await fetch(`${this.baseUrl}${path}`, {
        ...init,
        method,
        headers,
        signal: ctrl.signal,
      });
      if (!resp.ok) {
        if ((resp.status === 502 || resp.status === 503) && isTauriEnv()) {
          const fallbackResult = await this.requestViaNativeIpc<T>(path, method, bodyStr, timeoutMs);
          this.preferNativeIpc = true;
          return fallbackResult;
        }
        const rawText = await resp.text().catch(() => "");
        throw parseErrorPayload(resp.status, rawText);
      }
      if (resp.status === 204) return undefined as T;
      return (await resp.json()) as T;
    } catch (e) {
      if (e instanceof ApiError) {
        throw e;
      }
      // Tauri 环境下若 WebView2 网络栈因系统代理/防火墙失败，自动无缝切换至原生 TcpStream IPC
      if (isTauriEnv()) {
        const fallbackResult = await this.requestViaNativeIpc<T>(path, method, bodyStr, timeoutMs);
        this.preferNativeIpc = true;
        return fallbackResult;
      }
      if (e instanceof DOMException && e.name === "AbortError") {
        throw new ApiError(0, "REQUEST_TIMEOUT", "本地服务请求超时");
      }
      throw new ApiError(0, "NETWORK_ERROR", "无法连接本地后端服务 (127.0.0.1:18765)");
    } finally {
      window.clearTimeout(timer);
    }
  }

  // System & Game Launch Gate
  getGameStatus(refresh = false): Promise<GameProcessStatus> {
    return this.request(`/api/v1/system/game-status?refresh=${refresh}`);
  }

  recheckGameStatus(): Promise<GameProcessStatus> {
    return this.request("/api/v1/system/game-status/recheck", { method: "POST" });
  }

  getExtensions(): Promise<{ extensions: ExtensionModuleInfo[] }> {
    return this.request("/api/v1/system/extensions");
  }

  openDirectory(target: "captures" | "snapshots" | "reports"): Promise<{ ok: boolean; path: string }> {
    return this.request(`/api/v1/system/open-dir?target=${target}`, { method: "POST" });
  }

  // Engine lifecycle
  getEngineStatus(): Promise<EngineStatus> {
    return this.request("/api/v1/engine/status");
  }

  getMatchState(): Promise<MatchState> {
    return this.request("/api/v1/engine/state");
  }

  getLineupModelStatus(): Promise<LineupModelStatus> {
    return this.request("/api/v1/engine/lineup-model");
  }

  getLogs(limit = 100): Promise<{ logs: LogEntry[] }> {
    return this.request(`/api/v1/engine/logs?limit=${limit}`);
  }

  startEngine(dryRun = false): Promise<EngineStatus> {
    return this.request("/api/v1/engine/start", {
      method: "POST",
      body: JSON.stringify({ dry_run: dryRun }),
    });
  }

  pauseEngine(): Promise<EngineStatus> {
    return this.request("/api/v1/engine/pause", { method: "POST" });
  }

  resumeEngine(): Promise<EngineStatus> {
    return this.request("/api/v1/engine/resume", { method: "POST" });
  }

  stopEngine(): Promise<EngineStatus> {
    return this.request("/api/v1/engine/stop", { method: "POST" });
  }

  abortEngine(): Promise<EngineStatus> {
    return this.request("/api/v1/engine/abort", { method: "POST" });
  }

  captureOnce(): Promise<{ ok: boolean }> {
    return this.request("/api/v1/engine/capture", { method: "POST" }, 30000);
  }

  stepOnce(): Promise<{ ok: boolean }> {
    return this.request("/api/v1/engine/step", { method: "POST" }, 30000);
  }

  saveSnapshot(): Promise<{ path: string; filename: string }> {
    return this.request("/api/v1/engine/save-snapshot", { method: "POST" });
  }

  testLocalImage(imagePath: string): Promise<{ ok: boolean; file: string }> {
    return this.request("/api/v1/engine/test-image", {
      method: "POST",
      body: JSON.stringify({ image_path: imagePath }),
    });
  }

  async testUploadedImage(file: File): Promise<{ ok: boolean; file: string }> {
    const resp = await fetch(
      `${this.baseUrl}/api/v1/engine/test-image-upload?filename=${encodeURIComponent(file.name)}`,
      {
        method: "POST",
        body: await file.arrayBuffer(),
      },
    );
    if (!resp.ok) {
      throw new ApiError(resp.status, "IMAGE_TEST_FAILED", "本地图片识别失败");
    }
    return (await resp.json()) as { ok: boolean; file: string };
  }

  // Season data & weights
  getSeasonCatalog(): Promise<SeasonCatalog> {
    return this.request("/api/v1/season/catalog");
  }

  updateWishlist(heroes: string[]): Promise<{ heroes: string[] }> {
    return this.request("/api/v1/season/wishlist", {
      method: "PUT",
      body: JSON.stringify({ heroes }),
    });
  }

  updateWeights(
    kind: "environment" | "strategy",
    updates: Record<string, number>,
  ): Promise<{ kind: string; items: WeightItem[] }> {
    return this.request("/api/v1/season/weights", {
      method: "PATCH",
      body: JSON.stringify({ kind, updates }),
    });
  }

  getAliases(): Promise<{ aliases: Record<string, string> }> {
    return this.request("/api/v1/season/aliases");
  }

  upsertAlias(alias: string, target: string): Promise<{ aliases: Record<string, string> }> {
    return this.request("/api/v1/season/aliases", {
      method: "PUT",
      body: JSON.stringify({ alias, target }),
    });
  }

  deleteAlias(alias: string): Promise<{ aliases: Record<string, string> }> {
    return this.request(`/api/v1/season/aliases/${encodeURIComponent(alias)}`, {
      method: "DELETE",
    });
  }

  // Tools & reports
  getToolSwitches(): Promise<ToolSwitches> {
    return this.request("/api/v1/tools/switches");
  }

  updateToolSwitches(patch: Partial<ToolSwitches>): Promise<ToolSwitches> {
    return this.request("/api/v1/tools/switches", {
      method: "PATCH",
      body: JSON.stringify(patch),
    });
  }

  encodeLineup(heroes?: string[]): Promise<{ code: string; heroes: string[] }> {
    return this.request("/api/v1/tools/lineup/encode", {
      method: "POST",
      body: JSON.stringify({ heroes }),
    });
  }

  decodeLineup(code: string): Promise<{ valid: boolean; data: unknown }> {
    return this.request("/api/v1/tools/lineup/decode", {
      method: "POST",
      body: JSON.stringify({ code }),
    });
  }

  exportReport(
    fmt: "html" | "json" | "both" = "both",
  ): Promise<{ html_path: string; json_path: string; exists: boolean }> {
    return this.request(`/api/v1/tools/report/export?fmt=${fmt}`, { method: "POST" });
  }

  // Preferences
  getPreferences(): Promise<UserPreferences> {
    return this.request("/api/v1/preferences");
  }

  updatePreferences(patch: Partial<UserPreferences>): Promise<UserPreferences> {
    return this.request("/api/v1/preferences", {
      method: "PATCH",
      body: JSON.stringify(patch),
    });
  }

  exportUserConfig(): Promise<Record<string, unknown>> {
    return this.request("/api/v1/preferences/export");
  }

  importUserConfig(payload: Record<string, unknown>): Promise<{
    preferences: UserPreferences;
    tools: ToolSwitches;
    wishlist: string[];
  }> {
    return this.request("/api/v1/preferences/import", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  }

  resetUserDefaults(): Promise<{ preferences: UserPreferences; tools: ToolSwitches }> {
    return this.request("/api/v1/preferences/reset", { method: "POST" });
  }
}

export const apiClient = new ApiClient();
